"""
DMD2 Orchestrator Agent - Sub-Agent Based Architecture.

Replaces the single-agent loop with an orchestrator that spawns
specialized sub-agents for parallel exploration.

Based on OpenCode's Task tool pattern.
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
from subagent import (
    SubAgentType,
    SubAgentResult,
    run_subagent,
    run_subagents_parallel,
)
from task_tool import get_orchestrator_tools, thoroughness_to_iterations
from doom_loop import DoomLoopDetector, TaskLoopDetector
from prompts_v2 import (
    build_orchestrator_prompt,
    build_final_synthesis_prompt,
    format_subagent_summary,
    FINAL_SYNTHESIS_PROMPT,
)


logger = logging.getLogger(__name__)

DEFAULT_MAX_ITERATIONS = 10


def _tool_call_to_dict(tc) -> Dict[str, Any]:
    """Convert LLMToolCall to OpenAI message format."""
    return {
        "id": tc.id,
        "type": "function",
        "function": {
            "name": tc.name,
            "arguments": json.dumps(tc.arguments),
        },
    }


async def run_orchestrator(
    store: ArtifactStore,
    llm: OpenAIChatModel,
    query: str,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    logger_callback: Optional[Any] = None,
) -> DMDAgentResult:
    """
    Execute the orchestrator agent loop.
    
    The orchestrator:
    1. Receives a question
    2. Spawns sub-agents to search/explore (in parallel when possible)
    3. Receives summaries from sub-agents (not raw search results)
    4. Decides to spawn more agents or synthesize answer
    5. Calls done() with final answer
    
    Args:
        store: ArtifactStore for session data
        llm: OpenAI client for LLM calls
        query: Question to answer
        max_iterations: Maximum iterations before forcing response
        logger_callback: Optional callback for logging
    
    Returns:
        DMDAgentResult with final answer and metadata
    """
    agent_id = f"orch-{int(time.time() * 1000) % 100000}"
    start_time = time.time()
    
    logger.info(f"[{agent_id}] Starting orchestrator for: {query[:50]}...")
    
    # Get orchestrator tools
    tools = get_orchestrator_tools()
    
    # Build initial messages
    system_prompt = build_orchestrator_prompt()
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]
    
    # Tracking
    tool_trace: List[ToolCall] = []
    llm_trace: List[LLMCall] = []
    subagent_results: List[Dict[str, Any]] = []
    all_evidence_sessions: List[str] = []
    total_subagents_spawned = 0
    
    # Doom loop detection
    doom_detector = DoomLoopDetector(threshold=3)
    task_detector = TaskLoopDetector(threshold=2)
    
    def _log_completion(answer: str, iterations: int, forced: bool = False):
        elapsed_ms = int((time.time() - start_time) * 1000)
        mode = "forced" if forced else "done"
        answer_preview = answer[:100] + "..." if len(answer) > 100 else answer
        logger.info(
            f"[{agent_id}] {mode} | "
            f"iterations={iterations} | "
            f"subagents={total_subagents_spawned} | "
            f"answer='{answer_preview}' | "
            f"total={elapsed_ms}ms"
        )
    
    # Main orchestrator loop
    for iteration in range(max_iterations):
        is_last = iteration == max_iterations - 1
        
        # On last iteration, force synthesis
        if is_last:
            logger.info(f"[{agent_id}] Forcing synthesis on last iteration")
            prompt = build_final_synthesis_prompt(query, subagent_results)
            
            llm_start = time.time()
            answer = await llm.call_text(
                messages=[
                    {"role": "system", "content": FINAL_SYNTHESIS_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
            llm_trace.append(LLMCall(
                scope="final_synthesis",
                duration_ms=int((time.time() - llm_start) * 1000),
            ))
            answer = answer.strip()
            
            _log_completion(answer, iteration + 1, forced=True)
            return DMDAgentResult(
                text=answer,
                iterations=iteration + 1,
                tools_called=total_subagents_spawned,
                tool_trace=tool_trace,
                llm_trace=llm_trace,
                used_session_ids=all_evidence_sessions,
            )
        
        # Call LLM with orchestrator tools
        llm_start = time.time()
        try:
            result = await llm.call_with_tools(
                messages=messages,
                tools=tools,
                tool_choice="auto",
            )
            llm_duration = int((time.time() - llm_start) * 1000)
            llm_trace.append(LLMCall(scope=f"orchestrator_{iteration + 1}", duration_ms=llm_duration))
        except Exception as e:
            logger.error(f"[{agent_id}] LLM call failed: {e}")
            answer = f"Error communicating with LLM: {e}"
            _log_completion(answer, iteration + 1, forced=True)
            return DMDAgentResult(
                text=answer,
                iterations=iteration + 1,
                tools_called=total_subagents_spawned,
                tool_trace=tool_trace,
                llm_trace=llm_trace,
                used_session_ids=all_evidence_sessions,
                error=str(e),
            )
        
        # Check for done() call
        done_call = next(
            (tc for tc in result.tool_calls if tc.name == "done"),
            None,
        )
        if done_call:
            args = done_call.arguments
            answer = args.get("answer", "").strip()
            evidence = args.get("evidence", [])
            
            if not answer:
                answer = "No answer provided."
            
            # Collect evidence from done() call
            if evidence:
                all_evidence_sessions.extend(evidence)
            
            _log_completion(answer, iteration + 1)
            return DMDAgentResult(
                text=answer,
                iterations=iteration + 1,
                tools_called=total_subagents_spawned,
                tool_trace=tool_trace,
                llm_trace=llm_trace,
                used_session_ids=list(set(all_evidence_sessions)),
            )
        
        # No tool calls - prompt orchestrator to take action
        if not result.tool_calls:
            messages.append({"role": "assistant", "content": result.content or ""})
            
            if subagent_results:
                # Have results, prompt to answer
                messages.append({
                    "role": "user",
                    "content": (
                        "You have received sub-agent results. Please either:\n"
                        "1. Call done() with your answer based on the findings\n"
                        "2. Spawn more sub-agents if you need more information\n"
                        "Don't describe what you would do - actually call the tools."
                    ),
                })
            else:
                # No results yet, prompt to search
                messages.append({
                    "role": "user",
                    "content": (
                        "Please spawn at least one 'explore' sub-agent to search for relevant information. "
                        "Use the task() tool with agent_type='explore' and a search prompt."
                    ),
                })
            continue
        
        # Process task() calls
        task_calls = [tc for tc in result.tool_calls if tc.name == "task"]
        
        if not task_calls:
            # Non-task, non-done calls - shouldn't happen but handle gracefully
            messages.append({
                "role": "assistant",
                "content": result.content or "",
                "tool_calls": [_tool_call_to_dict(tc) for tc in result.tool_calls],
            })
            for tc in result.tool_calls:
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps({"error": f"Unknown tool: {tc.name}"}),
                })
            continue
        
        # Check for doom loop
        doom_loop_detected = False
        for tc in task_calls:
            args = tc.arguments
            agent_type = args.get("agent_type", "explore")
            prompt = args.get("prompt", "")
            
            if task_detector.check_task(agent_type, prompt):
                doom_loop_detected = True
                suggestion = task_detector.suggest_alternative(agent_type, prompt)
                logger.warning(f"[{agent_id}] Task doom loop detected: {agent_type}")
                break
        
        if doom_loop_detected:
            messages.append({
                "role": "assistant",
                "content": result.content or "",
                "tool_calls": [_tool_call_to_dict(tc) for tc in task_calls],
            })
            # Return error for the repeated task
            for tc in task_calls:
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps({
                        "error": "Doom loop detected - you've made similar searches repeatedly.",
                        "suggestion": suggestion,
                    }),
                })
            continue
        
        # Prepare sub-agent tasks
        subagent_tasks = []
        for tc in task_calls:
            args = tc.arguments
            agent_type_str = args.get("agent_type", "explore")
            prompt = args.get("prompt", "")
            thoroughness = args.get("thoroughness", "medium")
            context = args.get("context")
            
            try:
                agent_type = SubAgentType(agent_type_str)
            except ValueError:
                agent_type = SubAgentType.EXPLORE
            
            max_iter = thoroughness_to_iterations(thoroughness)
            
            subagent_tasks.append({
                "agent_type": agent_type,
                "prompt": prompt,
                "context": context,
                "max_iterations": max_iter,
                "tool_call_id": tc.id,
            })
        
        # Add assistant message with task calls
        messages.append({
            "role": "assistant",
            "content": result.content or "",
            "tool_calls": [_tool_call_to_dict(tc) for tc in task_calls],
        })
        
        # Execute sub-agents in parallel
        logger.info(f"[{agent_id}] Spawning {len(subagent_tasks)} sub-agents")
        
        subagent_start = time.time()
        results = await run_subagents_parallel(
            tasks=[
                {
                    "agent_type": t["agent_type"],
                    "prompt": t["prompt"],
                    "context": t["context"],
                }
                for t in subagent_tasks
            ],
            store=store,
            llm=llm,
            max_iterations=subagent_tasks[0]["max_iterations"] if subagent_tasks else 5,
        )
        subagent_duration = int((time.time() - subagent_start) * 1000)
        
        total_subagents_spawned += len(results)
        
        # Process results and add tool responses
        for task, sub_result in zip(subagent_tasks, results):
            result_dict = sub_result.to_dict()
            subagent_results.append(result_dict)
            
            # Collect evidence sessions
            all_evidence_sessions.extend(sub_result.sessions_searched)
            all_evidence_sessions.extend(sub_result.sessions_opened)
            
            # Track tool calls
            tool_trace.append(ToolCall(
                tool="task",
                input={
                    "agent_type": task["agent_type"].value,
                    "prompt": task["prompt"][:100],
                },
                output={
                    "summary": sub_result.summary[:200],
                    "findings_count": len(sub_result.findings),
                },
                duration_ms=subagent_duration // len(results),
                iteration=iteration + 1,
            ))
            
            # Format summary for orchestrator
            summary = format_subagent_summary(result_dict)
            
            messages.append({
                "role": "tool",
                "tool_call_id": task["tool_call_id"],
                "content": summary,
            })
        
        logger.info(
            f"[{agent_id}] Sub-agents completed in {subagent_duration}ms, "
            f"total findings: {sum(len(r.findings) for r in results)}"
        )
    
    # Should not reach here
    answer = "Max iterations reached without providing an answer."
    _log_completion(answer, max_iterations, forced=True)
    return DMDAgentResult(
        text=answer,
        iterations=max_iterations,
        tools_called=total_subagents_spawned,
        tool_trace=tool_trace,
        llm_trace=llm_trace,
        used_session_ids=list(set(all_evidence_sessions)),
        error="max_iterations",
    )
