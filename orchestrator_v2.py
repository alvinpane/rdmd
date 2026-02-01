"""
DMD2 Orchestrator V2 - OpenCode-style orchestrator.

Uses the new tools_v2, prompts_v3, and subagent_v2 modules.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Dict, List, Optional

from models import DMDAgentResult, LLMCall, ToolCall
from store import ArtifactStore
from llm import OpenAIChatModel
from subagent_v2 import SubAgentType, SubAgentResult, run_subagent, run_subagents_parallel
from prompts_v3 import (
    ORCHESTRATOR_PROMPT,
    FINAL_SYNTHESIS_PROMPT,
    build_final_synthesis,
    format_subagent_result,
)
from tracing import Tracer, get_tracer, set_tracer


logger = logging.getLogger(__name__)

DEFAULT_MAX_ITERATIONS = 12


def _save_trace(tracer: Tracer, trace_output_dir: Optional[str] = None):
    """Save trace to file."""
    output_dir = trace_output_dir or "data/traces"
    import os
    os.makedirs(output_dir, exist_ok=True)
    filepath = f"{output_dir}/{tracer.trace_id}.json"
    tracer.save(filepath)
    logger.info(f"Trace saved to {filepath}")


# Orchestrator tools
TOOL_TASK = {
    "type": "function",
    "name": "task",
    "description": """Spawn a sub-agent to search or read sessions.

Types:
- explore: Fast SEARCH across all sessions - returns snippets only, CANNOT read full sessions
- search: Deep READER - reads full session content and extracts exact values
- verify: Checks if findings are complete, finds missed items

IMPORTANT: After explore finds relevant sessions, spawn search agents to READ them fully.
Explore only shows ~100 char snippets - the actual answer may be elsewhere in the session.

Spawn multiple tasks in one response to run them in parallel.""",
    "parameters": {
        "type": "object",
        "properties": {
            "agent_type": {
                "type": "string",
                "enum": ["explore", "search", "verify"],
            },
            "prompt": {
                "type": "string",
                "description": "What to search for or do",
            },
            "context": {
                "type": "object",
                "description": "Optional context (e.g., session IDs to read)",
            },
        },
        "required": ["agent_type", "prompt"],
    },
}

TOOL_DONE = {
    "type": "function",
    "name": "done",
    "description": "Provide final answer with evidence.",
    "parameters": {
        "type": "object",
        "properties": {
            "answer": {
                "type": "string",
                "description": "Your answer to the question",
            },
            "evidence": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Session IDs supporting your answer",
            },
        },
        "required": ["answer"],
    },
}


async def run_orchestrator(
    store: ArtifactStore,
    llm: OpenAIChatModel,
    query: str,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    subagent_iterations: int = 8,
    enable_tracing: bool = False,
    trace_output_dir: Optional[str] = None,
    question_date: Optional[str] = None,
) -> DMDAgentResult:
    """
    Run the orchestrator agent.
    
    Args:
        enable_tracing: If True, creates detailed trace of agent execution
        trace_output_dir: Directory to save trace files (default: data/traces)
        question_date: Optional date when the question was asked (for temporal reasoning)
    """
    agent_id = f"orch-{int(time.time() * 1000) % 100000}"
    start_time = time.time()
    
    # Initialize tracer
    tracer: Optional[Tracer] = None
    if enable_tracing:
        tracer = Tracer(query=query, trace_id=agent_id)
        set_tracer(tracer)
        tracer.orchestrator_start()
    
    logger.info(f"[{agent_id}] Starting: {query[:50]}...")
    
    tools = [TOOL_TASK, TOOL_DONE]
    
    # Build user message with optional date context
    user_content = query
    if question_date:
        user_content = f"[Today's date: {question_date}]\n\n{query}"
    
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": ORCHESTRATOR_PROMPT},
        {"role": "user", "content": user_content},
    ]
    
    tool_trace: List[ToolCall] = []
    subagent_results: List[Dict[str, Any]] = []
    all_sessions: List[str] = []
    total_subagents = 0
    
    # Track repeated prompts for doom loop detection
    prompt_history: List[str] = []
    
    # Token tracking (safe - never crash on token tracking errors)
    total_prompt_tokens = 0
    total_completion_tokens = 0
    
    for iteration in range(max_iterations):
        is_last = iteration == max_iterations - 1
        
        if tracer:
            tracer.orchestrator_iteration(iteration + 1)
        
        # Force synthesis on last iteration
        if is_last and subagent_results:
            logger.info(f"[{agent_id}] Forcing synthesis")
            prompt = build_final_synthesis(query, subagent_results)
            
            answer = await llm.call_text(messages=[
                {"role": "system", "content": FINAL_SYNTHESIS_PROMPT},
                {"role": "user", "content": prompt},
            ])
            
            latency_ms = int((time.time() - start_time) * 1000)
            result = DMDAgentResult(
                text=answer.strip(),
                iterations=iteration + 1,
                tools_called=total_subagents,
                tool_trace=tool_trace,
                used_session_ids=list(set(all_sessions)),
                total_tokens=total_prompt_tokens + total_completion_tokens,
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                latency_ms=latency_ms,
            )
            
            if tracer:
                tracer.orchestrator_end(answer.strip(), list(set(all_sessions)))
                _save_trace(tracer, trace_output_dir)
            
            return result
        
        # Call LLM
        try:
            result = await llm.call_with_tools(
                messages=messages,
                tools=tools,
                tool_choice="auto",
            )
            # Safe token tracking
            if result.usage:
                total_prompt_tokens += result.usage.prompt_tokens
                total_completion_tokens += result.usage.completion_tokens
        except Exception as e:
            logger.error(f"[{agent_id}] LLM error: {e}")
            latency_ms = int((time.time() - start_time) * 1000)
            return DMDAgentResult(
                text=f"Error: {e}",
                iterations=iteration + 1,
                tools_called=total_subagents,
                error=str(e),
                total_tokens=total_prompt_tokens + total_completion_tokens,
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                latency_ms=latency_ms,
            )
        
        # Check for done()
        done_call = next((tc for tc in result.tool_calls if tc.name == "done"), None)
        if done_call:
            args = done_call.arguments
            answer = args.get("answer", "").strip()
            evidence = args.get("evidence", [])
            
            if evidence:
                all_sessions.extend(evidence)
            
            logger.info(f"[{agent_id}] Done: {answer[:50]}...")
            
            latency_ms = int((time.time() - start_time) * 1000)
            result_obj = DMDAgentResult(
                text=answer or "No answer provided.",
                iterations=iteration + 1,
                tools_called=total_subagents,
                tool_trace=tool_trace,
                used_session_ids=list(set(all_sessions)),
                total_tokens=total_prompt_tokens + total_completion_tokens,
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                latency_ms=latency_ms,
            )
            
            if tracer:
                tracer.orchestrator_end(answer or "No answer", list(set(all_sessions)))
                _save_trace(tracer, trace_output_dir)
            
            return result_obj
        
        # No tool calls
        if not result.tool_calls:
            messages.append({"role": "assistant", "content": result.content or ""})
            
            if subagent_results:
                messages.append({
                    "role": "user",
                    "content": "You have findings. Call done() with your answer, or spawn more agents if needed.",
                })
            else:
                messages.append({
                    "role": "user", 
                    "content": "Spawn explore agents to search for information. Use task() with agent_type='explore'.",
                })
            continue
        
        # Process task() calls
        task_calls = [tc for tc in result.tool_calls if tc.name == "task"]
        
        if not task_calls:
            messages.append({
                "role": "assistant",
                "content": result.content or "",
                "tool_calls": [
                    {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)}}
                    for tc in result.tool_calls
                ],
            })
            for tc in result.tool_calls:
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps({"error": f"Unknown tool: {tc.name}"}),
                })
            continue
        
        # Check for doom loop (same prompt repeated)
        for tc in task_calls:
            prompt = tc.arguments.get("prompt", "")
            if prompt in prompt_history[-5:]:
                # Doom loop - force different approach
                messages.append({
                    "role": "assistant",
                    "content": result.content or "",
                    "tool_calls": [
                        {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)}}
                        for tc in task_calls
                    ],
                })
                for tc in task_calls:
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps({
                            "error": "Similar search already done. Try DIFFERENT terms or call done() with findings.",
                        }),
                    })
                continue
            prompt_history.append(prompt)
        
        # Build sub-agent tasks
        subagent_tasks = []
        for tc in task_calls:
            args = tc.arguments
            agent_type_str = args.get("agent_type", "explore")
            prompt = args.get("prompt", "")
            context = args.get("context")
            
            try:
                agent_type = SubAgentType(agent_type_str)
            except ValueError:
                agent_type = SubAgentType.EXPLORE
            
            subagent_tasks.append({
                "agent_type": agent_type,
                "prompt": prompt,
                "context": context,
                "tool_call_id": tc.id,
            })
        
        # Add assistant message
        messages.append({
            "role": "assistant",
            "content": result.content or "",
            "tool_calls": [
                {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)}}
                for tc in task_calls
            ],
        })
        
        # Run sub-agents
        logger.info(f"[{agent_id}] Spawning {len(subagent_tasks)} sub-agents")
        
        subagent_start = time.time()
        results = await run_subagents_parallel(
            tasks=[
                {"agent_type": t["agent_type"], "prompt": t["prompt"], "context": t["context"]}
                for t in subagent_tasks
            ],
            store=store,
            llm=llm,
            max_iterations=subagent_iterations,
            tracer=tracer,
        )
        subagent_duration = int((time.time() - subagent_start) * 1000)
        
        total_subagents += len(results)
        
        # Process results
        for task, sub_result in zip(subagent_tasks, results):
            result_dict = sub_result.to_dict()
            subagent_results.append(result_dict)
            all_sessions.extend(sub_result.sessions)
            
            tool_trace.append(ToolCall(
                tool="task",
                input={"agent_type": task["agent_type"].value, "prompt": task["prompt"][:100]},
                output={"summary": sub_result.summary[:200], "findings": len(sub_result.findings)},
                duration_ms=subagent_duration // len(results),
                iteration=iteration + 1,
            ))
            
            # Format for orchestrator
            summary = format_subagent_result(result_dict)
            
            messages.append({
                "role": "tool",
                "tool_call_id": task["tool_call_id"],
                "content": summary,
            })
        
        logger.info(f"[{agent_id}] Sub-agents done: {sum(len(r.findings) for r in results)} total findings")
    
    # Fallback
    result = DMDAgentResult(
        text="Max iterations reached.",
        iterations=max_iterations,
        tools_called=total_subagents,
        tool_trace=tool_trace,
        used_session_ids=list(set(all_sessions)),
        error="max_iterations",
    )
    
    if tracer:
        tracer.orchestrator_end("Max iterations reached.", list(set(all_sessions)))
        _save_trace(tracer, trace_output_dir)
    
    return result
