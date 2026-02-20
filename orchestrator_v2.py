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
from doom_loop import TaskLoopDetector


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

TOOL_UPDATE_PLAN = {
    "type": "function",
    "name": "update_plan",
    "description": """Update your search plan with findings, entity tracking, and next steps.

Format your plan as:
```
# Search Plan

## Items to Find
- [ ] Item 1 description
- [x] Item 2 → FOUND
- [-] Item 3 → NOT FOUND

## Raw Findings (append ALL quotes here)
### Session: session_xxx (date)
- "full quote with context..."

## Entity Map (deduplicate here)
| Entity | AKA (aliases) | Details | Sessions |
|--------|---------------|---------|----------|
| Person: Alice | "friend Alice", "coworker" | works at TechCorp | s1, s2 |

## Ambiguities to Investigate
- Is "friend Alice" same as "coworker Alice"?

## Dedup Check
- If same NAME + same VENUE → MERGE (different relationship labels don't make different people)

## Confidence Assessment
- Confirmed: X items
- Uncertain: Y items
```

CRITICAL: Before finalizing counts, review the Entity Map for duplicates!""",
    "parameters": {
        "type": "object",
        "properties": {
            "plan": {
                "type": "string",
                "description": "Your updated plan in markdown format",
            },
        },
        "required": ["plan"],
    },
}


def _read_plan(plan_path: str) -> str:
    """Read current plan from file."""
    try:
        with open(plan_path, "r") as f:
            return f.read()
    except FileNotFoundError:
        return ""


def _write_plan(plan_path: str, content: str) -> None:
    """Write plan to file."""
    import os
    os.makedirs(os.path.dirname(plan_path), exist_ok=True)
    with open(plan_path, "w") as f:
        f.write(content)


def _initialize_plan(plan_path: str, query: str) -> None:
    """Initialize plan with query."""
    initial = f"""# Search Plan

## Query
{query}

## Items to Find
- [ ] (to be determined after initial exploration)

## Raw Findings

## Entity Map
| Entity | AKA | Details | Sessions |
|--------|-----|---------|----------|

## Ambiguities to Investigate

## Confidence Assessment
- Confirmed: 0
- Uncertain: 0
"""
    _write_plan(plan_path, initial)


async def run_orchestrator(
    store: ArtifactStore,
    llm: OpenAIChatModel,
    query: str,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    subagent_iterations: int = 8,
    enable_tracing: bool = False,
    trace_output_dir: Optional[str] = None,
    question_date: Optional[str] = None,
    subagent_llm: Optional[OpenAIChatModel] = None,
    event_callback: Optional[Any] = None,
) -> DMDAgentResult:
    """
    Run the orchestrator agent.
    
    Args:
        enable_tracing: If True, creates detailed trace of agent execution
        trace_output_dir: Directory to save trace files (default: data/traces)
        question_date: Optional date when the question was asked (for temporal reasoning)
        subagent_llm: Optional separate LLM for sub-agents (cheaper/faster model)
        event_callback: Optional async callback for real-time events: async def cb(event_type, data)
    """
    # Use main LLM for sub-agents if not specified
    subagent_llm = subagent_llm or llm
    
    # Helper to emit events (fire-and-forget, non-blocking)
    def emit(event_type: str, **data):
        if event_callback:
            asyncio.create_task(_safe_emit(event_callback, event_type, data))
    
    async def _safe_emit(cb, event_type, data):
        try:
            await cb(event_type, data)
        except:
            pass
    
    agent_id = f"orch-{int(time.time() * 1000) % 100000}"
    start_time = time.time()
    
    # Initialize tracer
    tracer: Optional[Tracer] = None
    if enable_tracing:
        tracer = Tracer(query=query, trace_id=agent_id)
        set_tracer(tracer)
        tracer.orchestrator_start()
    
    logger.info(f"[{agent_id}] Starting: {query[:50]}...")
    emit("orch_start", agent_id=agent_id, query=query[:100])
    
    # Initialize plan file
    plan_dir = trace_output_dir or "data/traces"
    plan_path = f"{plan_dir}/{agent_id}_plan.md"
    _initialize_plan(plan_path, query)
    
    tools = [TOOL_TASK, TOOL_UPDATE_PLAN, TOOL_DONE]
    
    # Build base messages
    base_system = ORCHESTRATOR_PROMPT
    user_content = query
    if question_date:
        user_content = f"[Today's date: {question_date}]\n\n{query}"
    
    # Conversation history (tool calls and results)
    conversation: List[Dict[str, Any]] = []
    
    tool_trace: List[ToolCall] = []
    subagent_results: List[Dict[str, Any]] = []
    all_sessions: List[str] = []
    total_subagents = 0
    
    # Robust doom loop detection
    doom_detector = TaskLoopDetector(threshold=2)
    
    # Token tracking (safe - never crash on token tracking errors)
    total_prompt_tokens = 0
    total_completion_tokens = 0
    
    for iteration in range(max_iterations):
        is_last = iteration == max_iterations - 1
        
        if tracer:
            tracer.orchestrator_iteration(iteration + 1)
        
        emit("orch_iteration", iteration=iteration + 1, max_iterations=max_iterations)
        
        # Force synthesis on last iteration
        if is_last and subagent_results:
            logger.info(f"[{agent_id}] Forcing synthesis")
            prompt = build_final_synthesis(query, subagent_results)
            
            synth_start = time.time()
            answer = await llm.call_text(messages=[
                {"role": "system", "content": FINAL_SYNTHESIS_PROMPT},
                {"role": "user", "content": prompt},
            ])
            synth_duration_ms = (time.time() - synth_start) * 1000
            
            if tracer:
                tracer.orchestrator_llm_call(synth_duration_ms, ["synthesis"])
            
            latency_ms = int((time.time() - start_time) * 1000)
            result = DMDAgentResult(
                text=answer.strip(),
                iterations=iteration + 1,
                tools_called=total_subagents,
                subagent_count=total_subagents,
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
        
        # Build messages with current plan
        current_plan = _read_plan(plan_path)
        system_with_plan = f"{base_system}\n\n## Current Plan\n{current_plan}"
        
        messages = [
            {"role": "system", "content": system_with_plan},
            {"role": "user", "content": user_content},
        ] + conversation
        
        # Call LLM
        try:
            llm_start = time.time()
            result = await llm.call_with_tools(
                messages=messages,
                tools=tools,
                tool_choice="auto",
            )
            llm_duration_ms = (time.time() - llm_start) * 1000
            
            # Record orchestrator LLM call in trace
            if tracer:
                tool_names = [tc.name for tc in result.tool_calls] if result.tool_calls else []
                tracer.orchestrator_llm_call(llm_duration_ms, tool_names)
            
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
                subagent_count=total_subagents,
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
            conversation.append({"role": "assistant", "content": result.content or ""})
            
            if subagent_results:
                conversation.append({
                    "role": "user",
                    "content": "You have findings. Call done() with your answer, or spawn more agents if needed.",
                })
            else:
                conversation.append({
                    "role": "user", 
                    "content": "Spawn explore agents to search for information. Use task() with agent_type='explore'.",
                })
            continue
        
        # Separate tool call types
        task_calls = [tc for tc in result.tool_calls if tc.name == "task"]
        plan_calls = [tc for tc in result.tool_calls if tc.name == "update_plan"]
        other_calls = [tc for tc in result.tool_calls if tc.name not in ("task", "update_plan", "done")]
        
        # Handle plan updates first
        if plan_calls:
            for pc in plan_calls:
                plan_content = pc.arguments.get("plan", "")
                _write_plan(plan_path, plan_content)
                logger.info(f"[{agent_id}] Plan updated")
                emit("plan_update", plan=plan_content)
        
        # Handle unknown tools
        if other_calls and not task_calls:
            conversation.append({
                "role": "assistant",
                "content": result.content or "",
                "tool_calls": [
                    {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)}}
                    for tc in result.tool_calls
                ],
            })
            for tc in other_calls:
                conversation.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps({"error": f"Unknown tool: {tc.name}"}),
                })
            # Respond to plan calls
            for pc in plan_calls:
                conversation.append({
                    "role": "tool",
                    "tool_call_id": pc.id,
                    "content": json.dumps({"status": "Plan updated"}),
                })
            continue
        
        # If only plan calls, respond and continue
        if plan_calls and not task_calls:
            conversation.append({
                "role": "assistant",
                "content": result.content or "",
                "tool_calls": [
                    {"id": pc.id, "type": "function", "function": {"name": pc.name, "arguments": json.dumps(pc.arguments)}}
                    for pc in plan_calls
                ],
            })
            for pc in plan_calls:
                conversation.append({
                    "role": "tool",
                    "tool_call_id": pc.id,
                    "content": json.dumps({"status": "Plan updated"}),
                })
            continue
        
        # Check for doom loop using robust detector
        doom_loop = False
        doom_suggestion = ""
        for tc in task_calls:
            agent_type = tc.arguments.get("agent_type", "explore")
            prompt = tc.arguments.get("prompt", "")
            if doom_detector.check_task(agent_type, prompt):
                doom_loop = True
                doom_suggestion = doom_detector.suggest_alternative(agent_type, prompt)
                break
        
        if doom_loop:
            conversation.append({
                "role": "assistant",
                "content": result.content or "",
                "tool_calls": [
                    {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)}}
                    for tc in task_calls
                ] + [
                    {"id": pc.id, "type": "function", "function": {"name": pc.name, "arguments": json.dumps(pc.arguments)}}
                    for pc in plan_calls
                ],
            })
            for tc in task_calls:
                conversation.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps({"error": f"Doom loop detected: {doom_suggestion}"}),
                })
            for pc in plan_calls:
                conversation.append({
                    "role": "tool",
                    "tool_call_id": pc.id,
                    "content": json.dumps({"status": "Plan updated"}),
                })
            continue
        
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
        
        # Add assistant message with both task and plan calls
        all_tool_calls = [
            {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)}}
            for tc in task_calls
        ] + [
            {"id": pc.id, "type": "function", "function": {"name": pc.name, "arguments": json.dumps(pc.arguments)}}
            for pc in plan_calls
        ]
        conversation.append({
            "role": "assistant",
            "content": result.content or "",
            "tool_calls": all_tool_calls,
        })
        
        # Run sub-agents
        logger.info(f"[{agent_id}] Spawning {len(subagent_tasks)} sub-agents")
        emit("subagent_spawn", count=len(subagent_tasks), 
                   tasks=[{"type": t["agent_type"].value, "prompt": t["prompt"]} for t in subagent_tasks])
        
        subagent_start = time.time()
        results = await run_subagents_parallel(
            tasks=[
                {"agent_type": t["agent_type"], "prompt": t["prompt"], "context": t["context"]}
                for t in subagent_tasks
            ],
            store=store,
            llm=subagent_llm,  # Use separate model for sub-agents
            max_iterations=subagent_iterations,
            tracer=tracer,
            event_callback=event_callback,
        )
        subagent_duration = int((time.time() - subagent_start) * 1000)
        
        total_subagents += len(results)
        
        emit("subagent_complete", count=len(results), duration_ms=subagent_duration,
                   findings=[{"summary": r.summary, "sessions": r.sessions, "count": len(r.findings)} for r in results])
        
        # Process results
        for task, sub_result in zip(subagent_tasks, results):
            result_dict = sub_result.to_dict()
            subagent_results.append(result_dict)
            all_sessions.extend(sub_result.sessions)
            
            tool_trace.append(ToolCall(
                tool="task",
                input={"agent_type": task["agent_type"].value, "prompt": task["prompt"][:100]},
                output={"summary": sub_result.summary[:200], "findings": len(sub_result.findings)},
                duration_ms=subagent_duration // max(len(results), 1),  # Guard against division by zero
                iteration=iteration + 1,
            ))
            
            # Format for orchestrator
            summary = format_subagent_result(result_dict)
            
            conversation.append({
                "role": "tool",
                "tool_call_id": task["tool_call_id"],
                "content": summary,
            })
        
        # Respond to plan calls
        for pc in plan_calls:
            conversation.append({
                "role": "tool",
                "tool_call_id": pc.id,
                "content": json.dumps({"status": "Plan updated"}),
            })
        
        logger.info(f"[{agent_id}] Sub-agents done: {sum(len(r.findings) for r in results)} total findings")
    
    # Fallback
    latency_ms = int((time.time() - start_time) * 1000)
    result = DMDAgentResult(
        text="Max iterations reached.",
        iterations=max_iterations,
        tools_called=total_subagents,
        subagent_count=total_subagents,
        tool_trace=tool_trace,
        used_session_ids=list(set(all_sessions)),
        total_tokens=total_prompt_tokens + total_completion_tokens,
        prompt_tokens=total_prompt_tokens,
        completion_tokens=total_completion_tokens,
        latency_ms=latency_ms,
        error="max_iterations",
    )
    
    if tracer:
        tracer.orchestrator_end("Max iterations reached.", list(set(all_sessions)))
        _save_trace(tracer, trace_output_dir)
    
    return result
