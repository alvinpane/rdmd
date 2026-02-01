"""
DMD2 Agent - Agentic loop for answering questions from session data.

Based on Hindsight's reflect/agent.py, adapted for file-based session tools.
"""

import asyncio
import json
import logging
import time
from typing import Any, Dict, List, Optional

from models import DMDAgentResult, LLMCall, LLMToolCall, ToolCall
from prompts import FINAL_SYSTEM_PROMPT, build_final_prompt, build_system_prompt
from store import ArtifactStore
from tools import ToolExecutor, get_tool_definitions
from llm import OpenAIChatModel


logger = logging.getLogger(__name__)

DEFAULT_MAX_ITERATIONS = 10


def _tool_call_to_dict(tc: LLMToolCall) -> Dict[str, Any]:
    """Convert LLMToolCall to OpenAI message format."""
    return {
        "id": tc.id,
        "type": "function",
        "function": {
            "name": tc.name,
            "arguments": json.dumps(tc.arguments),
        },
    }


def _summarize_input(tool_name: str, args: Dict[str, Any]) -> str:
    """Create a summary of tool input for logging."""
    if tool_name == "list_sessions":
        return "()"
    elif tool_name == "search_sessions":
        pattern = args.get("pattern", "")
        pattern_preview = f"'{pattern[:30]}...'" if len(pattern) > 30 else f"'{pattern}'"
        limit = args.get("limit", 50)
        return f"(pattern={pattern_preview}, limit={limit})"
    elif tool_name == "read_session_snippet":
        session_id = args.get("session_id", "?")
        line_num = args.get("line_num", "?")
        radius = args.get("radius", 5)
        return f"(session_id='{session_id}', line_num={line_num}, radius={radius})"
    elif tool_name == "open_session":
        session_id = args.get("session_id", "?")
        return f"(session_id='{session_id}')"
    elif tool_name == "done":
        answer = args.get("answer", "")
        answer_preview = f"'{answer[:30]}...'" if len(answer) > 30 else f"'{answer}'"
        session_ids = args.get("session_ids", [])
        return f"(answer={answer_preview}, session_ids={len(session_ids)})"
    return str(args)


def _extract_keywords(text: str) -> List[str]:
    """Extract simple keyword tokens from text for relevance checks."""
    if not text:
        return []
    stop_words = {
        "what", "when", "where", "which", "who", "whom", "why", "how",
        "the", "and", "for", "with", "that", "this", "from", "have", "has",
        "been", "were", "are", "was", "will", "would", "could", "should",
        "about", "into", "your", "you", "they", "them", "their", "there",
        "than", "then", "just", "like", "also", "still", "need", "needs",
    }
    tokens = []
    current = []
    for ch in text.lower():
        if ch.isalnum():
            current.append(ch)
        else:
            if current:
                token = "".join(current)
                if len(token) >= 4 and token not in stop_words:
                    tokens.append(token)
                current = []
    if current:
        token = "".join(current)
        if len(token) >= 4 and token not in stop_words:
            tokens.append(token)
    return tokens


def _snippet_to_text(output_dict: Dict[str, Any]) -> str:
    """Flatten snippet output into plain text for relevance checks."""
    data = output_dict.get("data", {})
    snippet = data.get("snippet", [])
    if isinstance(snippet, list):
        parts = []
        for entry in snippet:
            if isinstance(entry, dict):
                text = entry.get("text", "")
                if text:
                    parts.append(text)
            elif isinstance(entry, str):
                parts.append(entry)
        return "\n".join(parts)
    return ""


def _snippet_seems_relevant(query: str, output_dict: Dict[str, Any]) -> bool:
    """Heuristic: snippet contains any meaningful query keyword."""
    snippet_text = _snippet_to_text(output_dict).lower()
    if not snippet_text:
        return False
    keywords = _extract_keywords(query)
    return any(word in snippet_text for word in keywords)


async def run_dmd_agent(
    store: ArtifactStore,
    llm: OpenAIChatModel,
    query: str,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    logger_callback: Optional[Any] = None,
) -> DMDAgentResult:
    """
    Execute the DMD agent loop.
    
    The agent iteratively calls tools to search session data and gather evidence,
    then provides a final answer via the done() tool.
    
    Args:
        store: ArtifactStore for session data
        llm: OpenAI client for LLM calls
        query: Question to answer
        max_iterations: Maximum iterations before forcing response
        logger_callback: Optional callback for logging tool calls
        
    Returns:
        DMDAgentResult with final answer and metadata
    """
    agent_id = f"dmd-{int(time.time() * 1000) % 100000}"
    start_time = time.time()
    
    # Get tools
    tools = get_tool_definitions()
    executor = ToolExecutor(store)
    
    # Build initial messages
    system_prompt = build_system_prompt()
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]
    
    # Tracking
    total_tools_called = 0
    tool_trace: List[ToolCall] = []
    tool_trace_summary: List[Dict[str, Any]] = []
    llm_trace: List[Dict[str, Any]] = []
    context_history: List[Dict[str, Any]] = []
    pending_followup_session_id: Optional[str] = None
    pending_followup_line_num: Optional[int] = None
    pending_followup_radius: Optional[int] = None
    
    # Track available session IDs (prevents hallucinated citations)
    available_session_ids: set = set()
    
    # Pre-fetch session list so agent starts with this knowledge
    prefetch_start = time.time()
    sessions_result = await executor.list_sessions(limit=100)
    prefetch_duration = int((time.time() - prefetch_start) * 1000)
    
    # Track available session IDs
    if sessions_result.success:
        for sid in sessions_result.data.get("sessions", []):
            available_session_ids.add(sid)
    
    # Add to context history
    context_history.append({"tool": "list_sessions", "output": sessions_result.to_dict()})
    
    # Add to tool trace
    tool_trace.append(ToolCall(
        tool="list_sessions",
        input={"tool": "list_sessions"},
        output=sessions_result.to_dict(),
        duration_ms=prefetch_duration,
        iteration=0,
    ))
    tool_trace_summary.append({
        "tool": "list_sessions",
        "input_summary": "(prefetch)",
        "duration_ms": prefetch_duration,
        "output_chars": len(json.dumps(sessions_result.to_dict(), default=str)),
    })
    total_tools_called += 1
    
    # Include prefetch in user message
    sessions_info = json.dumps(sessions_result.to_dict(), indent=2, default=str)
    messages[1]["content"] = f"{query}\n\n## Available Sessions (pre-fetched)\n```json\n{sessions_info}\n```"
    
    def _get_llm_trace() -> List[LLMCall]:
        return [LLMCall(scope=c["scope"], duration_ms=c["duration_ms"]) for c in llm_trace]
    
    def _log_completion(answer: str, iterations: int, forced: bool = False):
        elapsed_ms = int((time.time() - start_time) * 1000)
        tools_summary = (
            ", ".join(
                f"{t['tool']}({t['input_summary']})={t['duration_ms']}ms/{t.get('output_chars', 0)}c"
                for t in tool_trace_summary
            )
            or "none"
        )
        llm_summary = ", ".join(f"{c['scope']}={c['duration_ms']}ms" for c in llm_trace) or "none"
        
        answer_preview = answer[:100] + "..." if len(answer) > 100 else answer
        mode = "forced" if forced else "done"
        logger.info(
            f"[AGENT {agent_id}] {mode} | "
            f"query='{query[:50]}...' | "
            f"iterations={iterations} | "
            f"tools=[{tools_summary}] | "
            f"llm=[{llm_summary}] | "
            f"answer='{answer_preview}' | "
            f"total={elapsed_ms}ms"
        )
    
    # Main iteration loop
    for iteration in range(max_iterations):
        is_last = iteration == max_iterations - 1
        
        if is_last:
            # Force text response on last iteration - no tools
            prompt = build_final_prompt(query, context_history)
            llm_start = time.time()
            answer = await llm.call_text(
                messages=[
                    {"role": "system", "content": FINAL_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
            llm_trace.append({"scope": "final", "duration_ms": int((time.time() - llm_start) * 1000)})
            answer = answer.strip()
            
            _log_completion(answer, iteration + 1, forced=True)
            return DMDAgentResult(
                text=answer,
                iterations=iteration + 1,
                tools_called=total_tools_called,
                tool_trace=tool_trace,
                llm_trace=_get_llm_trace(),
                used_session_ids=list(available_session_ids),
            )
        
        # Call LLM with tools
        llm_start = time.time()
        
        try:
            result = await llm.call_with_tools(
                messages=messages,
                tools=tools,
                tool_choice="required" if iteration == 0 else "auto",
            )
            llm_duration = int((time.time() - llm_start) * 1000)
            llm_trace.append({"scope": f"agent_{iteration + 1}", "duration_ms": llm_duration})
            
        except Exception as e:
            llm_trace.append({
                "scope": f"agent_{iteration + 1}_err",
                "duration_ms": int((time.time() - llm_start) * 1000),
            })
            logger.error(f"[AGENT {agent_id}] LLM call failed: {e}")
            
            # Guardrail: If no evidence gathered yet, retry
            has_gathered_evidence = len(available_session_ids) > 0 and total_tools_called > 1
            if not has_gathered_evidence and iteration < max_iterations - 1:
                continue
            
            # Force final answer
            prompt = build_final_prompt(query, context_history)
            llm_start = time.time()
            answer = await llm.call_text(
                messages=[
                    {"role": "system", "content": FINAL_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
            llm_trace.append({"scope": "final", "duration_ms": int((time.time() - llm_start) * 1000)})
            answer = answer.strip()
            
            _log_completion(answer, iteration + 1, forced=True)
            return DMDAgentResult(
                text=answer,
                iterations=iteration + 1,
                tools_called=total_tools_called,
                tool_trace=tool_trace,
                llm_trace=_get_llm_trace(),
                used_session_ids=list(available_session_ids),
                error=str(e),
            )
        
        # No tool calls - LLM wants to respond with text
        if not result.tool_calls:
            if result.content:
                answer = result.content.strip()
                _log_completion(answer, iteration + 1)
                return DMDAgentResult(
                    text=answer,
                    iterations=iteration + 1,
                    tools_called=total_tools_called,
                    tool_trace=tool_trace,
                    llm_trace=_get_llm_trace(),
                    used_session_ids=list(available_session_ids),
                )
            
            # Empty response, force final
            prompt = build_final_prompt(query, context_history)
            llm_start = time.time()
            answer = await llm.call_text(
                messages=[
                    {"role": "system", "content": FINAL_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
            llm_trace.append({"scope": "final", "duration_ms": int((time.time() - llm_start) * 1000)})
            answer = answer.strip()
            
            _log_completion(answer, iteration + 1, forced=True)
            return DMDAgentResult(
                text=answer,
                iterations=iteration + 1,
                tools_called=total_tools_called,
                tool_trace=tool_trace,
                llm_trace=_get_llm_trace(),
                used_session_ids=list(available_session_ids),
            )
        
        # Check for done() tool call
        done_call = next(
            (tc for tc in result.tool_calls if tc.name == "done" or tc.name == "functions.done"),
            None,
        )
        if done_call:
            # Guardrail: Require evidence before done
            has_gathered_evidence = total_tools_called > 1  # More than just list_sessions
            if not has_gathered_evidence and iteration < max_iterations - 1:
                # Reject done, ask for evidence
                messages.append({
                    "role": "assistant",
                    "tool_calls": [_tool_call_to_dict(done_call)],
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": done_call.id,
                    "content": json.dumps({
                        "error": "You must call search_sessions() or open_session() to gather evidence before providing your final answer."
                    }),
                })
                continue
            
            # Process done tool
            args = done_call.arguments
            answer = args.get("answer", "").strip()
            if not answer:
                answer = "No answer provided."
            
            # Validate session IDs
            used_session_ids = [
                sid for sid in args.get("session_ids", [])
                if sid in available_session_ids
            ]
            
            _log_completion(answer, iteration + 1)
            return DMDAgentResult(
                text=answer,
                iterations=iteration + 1,
                tools_called=total_tools_called,
                tool_trace=tool_trace,
                llm_trace=_get_llm_trace(),
                used_session_ids=used_session_ids,
            )
        
        # Execute other tools in parallel
        other_tools = [tc for tc in result.tool_calls if tc.name not in ("done", "functions.done")]
        if other_tools:
            def _is_followup_request(tc: LLMToolCall) -> bool:
                if tc.name == "open_session":
                    return tc.arguments.get("session_id") == pending_followup_session_id
                if tc.name == "read_session_snippet":
                    if tc.arguments.get("session_id") != pending_followup_session_id:
                        return False
                    line_num = tc.arguments.get("line_num")
                    radius = tc.arguments.get("radius")
                    if line_num is not None and pending_followup_line_num is not None:
                        if line_num != pending_followup_line_num:
                            return True
                    if radius is not None and pending_followup_radius is not None:
                        if radius > pending_followup_radius:
                            return True
                return False

            followup_requested = (
                pending_followup_session_id is not None
                and any(_is_followup_request(tc) for tc in other_tools)
            )
            blocked_tools: List[LLMToolCall] = []
            allowed_tools: List[LLMToolCall] = other_tools
            if pending_followup_session_id and not followup_requested:
                blocked_tools = [tc for tc in other_tools if tc.name == "search_sessions"]
                if blocked_tools:
                    allowed_tools = [tc for tc in other_tools if tc not in blocked_tools]

            # Add assistant message with tool calls
            messages.append({
                "role": "assistant",
                "tool_calls": [_tool_call_to_dict(tc) for tc in other_tools],
            })

            # If we blocked search calls, respond with a follow-up requirement
            if blocked_tools:
                for tc in blocked_tools:
                    error_output = {
                        "error": "Snippet appears relevant. Follow up within the same session before launching new searches.",
                        "session_id": pending_followup_session_id,
                    }
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(error_output),
                    })
                    tool_trace.append(ToolCall(
                        tool=tc.name,
                        input={"tool": tc.name, **tc.arguments},
                        output=error_output,
                        duration_ms=0,
                        iteration=iteration + 1,
                    ))
                    tool_trace_summary.append({
                        "tool": tc.name,
                        "input_summary": _summarize_input(tc.name, tc.arguments),
                        "duration_ms": 0,
                        "output_chars": len(json.dumps(error_output)),
                    })
                    context_history.append({
                        "tool": tc.name,
                        "input": {"tool": tc.name, **tc.arguments},
                        "output": error_output,
                    })
                if not allowed_tools:
                    continue
            
            # Execute tools in parallel
            async def execute_tool_with_timing(tc: LLMToolCall):
                start = time.time()
                result = await executor.execute(tc.name, tc.arguments)
                duration_ms = int((time.time() - start) * 1000)
                return tc, result, duration_ms
            
            tool_tasks = [execute_tool_with_timing(tc) for tc in allowed_tools]
            tool_results = await asyncio.gather(*tool_tasks, return_exceptions=True)
            total_tools_called += len(allowed_tools)
            
            # Process results
            for result_data in tool_results:
                if isinstance(result_data, Exception):
                    logger.error(f"[AGENT {agent_id}] Tool execution failed: {result_data}")
                    continue
                
                tc, output, duration_ms = result_data
                output_dict = output.to_dict()
                
                # Track session IDs from search/open results
                if tc.name == "search_sessions":
                    for match in output_dict.get("data", {}).get("matches", []):
                        if "session_id" in match:
                            available_session_ids.add(match["session_id"])
                elif tc.name == "open_session" or tc.name == "read_session_snippet":
                    if "session_id" in output_dict.get("data", {}):
                        available_session_ids.add(output_dict["data"]["session_id"])

                # Follow-up tracking for relevant snippets
                if tc.name == "read_session_snippet":
                    session_id = output_dict.get("data", {}).get("session_id")
                    if session_id and pending_followup_session_id == session_id:
                        line_num = tc.arguments.get("line_num")
                        radius = tc.arguments.get("radius")
                        if line_num is not None and pending_followup_line_num is not None:
                            if line_num != pending_followup_line_num:
                                pending_followup_session_id = None
                                pending_followup_line_num = None
                                pending_followup_radius = None
                        if radius is not None and pending_followup_radius is not None:
                            if radius > pending_followup_radius:
                                pending_followup_session_id = None
                                pending_followup_line_num = None
                                pending_followup_radius = None
                    if session_id and _snippet_seems_relevant(query, output_dict):
                        if pending_followup_session_id is None:
                            pending_followup_session_id = session_id
                            pending_followup_line_num = tc.arguments.get("line_num")
                            pending_followup_radius = tc.arguments.get("radius")
                elif tc.name == "open_session":
                    session_id = output_dict.get("data", {}).get("session_id")
                    if session_id and pending_followup_session_id == session_id:
                        pending_followup_session_id = None
                        pending_followup_line_num = None
                        pending_followup_radius = None
                
                # Add tool result message
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(output_dict, default=str),
                })
                
                # Track for logging
                input_dict = {"tool": tc.name, **tc.arguments}
                input_summary = _summarize_input(tc.name, tc.arguments)
                
                tool_trace.append(ToolCall(
                    tool=tc.name,
                    input=input_dict,
                    output=output_dict,
                    duration_ms=duration_ms,
                    iteration=iteration + 1,
                ))
                
                try:
                    output_chars = len(json.dumps(output_dict))
                except (TypeError, ValueError):
                    output_chars = len(str(output_dict))
                
                tool_trace_summary.append({
                    "tool": tc.name,
                    "input_summary": input_summary,
                    "duration_ms": duration_ms,
                    "output_chars": output_chars,
                })
                
                # Keep context history for fallback final prompt
                context_history.append({
                    "tool": tc.name,
                    "input": input_dict,
                    "output": output_dict,
                })
    
    # Should not reach here
    answer = "I was unable to formulate a complete answer within the iteration limit."
    _log_completion(answer, max_iterations, forced=True)
    return DMDAgentResult(
        text=answer,
        iterations=max_iterations,
        tools_called=total_tools_called,
        tool_trace=tool_trace,
        llm_trace=_get_llm_trace(),
        used_session_ids=list(available_session_ids),
    )
