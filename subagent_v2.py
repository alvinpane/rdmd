"""
DMD2 Sub-Agent V2 - OpenCode-style sub-agents.

Cleaner implementation using the new tools_v2 module.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, TYPE_CHECKING

from models import LLMCall, ToolCall
from store import ArtifactStore
from llm import OpenAIChatModel
from tools_v2 import (
    ToolExecutor,
    get_explore_tools,
    get_search_tools,
    get_verify_tools,
)
from prompts_v3 import EXPLORE_PROMPT, SEARCH_PROMPT, VERIFY_PROMPT

if TYPE_CHECKING:
    from tracing import Tracer, SubAgentTrace, ToolTrace


logger = logging.getLogger(__name__)


class SubAgentType(Enum):
    EXPLORE = "explore"
    SEARCH = "search"  
    VERIFY = "verify"


@dataclass
class SubAgentFinding:
    """A single finding."""
    item: str
    source: str
    quote: str = ""
    lines: List[int] = field(default_factory=list)
    why: str = ""


@dataclass
class SubAgentResult:
    """Result from sub-agent execution."""
    agent_type: SubAgentType
    summary: str
    findings: List[SubAgentFinding] = field(default_factory=list)
    sessions: List[str] = field(default_factory=list)
    iterations: int = 0
    error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_type": self.agent_type.value,
            "summary": self.summary,
            "findings": [
                {"item": f.item, "source": f.source, "quote": f.quote, "lines": f.lines, "why": f.why}
                for f in self.findings
            ],
            "sessions": self.sessions,
            "iterations": self.iterations,
            "error": self.error,
        }


def _get_tools(agent_type: SubAgentType) -> List[Dict[str, Any]]:
    """Get tools for agent type."""
    if agent_type == SubAgentType.EXPLORE:
        return get_explore_tools()
    elif agent_type == SubAgentType.SEARCH:
        return get_search_tools()
    elif agent_type == SubAgentType.VERIFY:
        return get_verify_tools()
    return get_explore_tools()


def _get_prompt(agent_type: SubAgentType) -> str:
    """Get system prompt for agent type."""
    if agent_type == SubAgentType.EXPLORE:
        return EXPLORE_PROMPT
    elif agent_type == SubAgentType.SEARCH:
        return SEARCH_PROMPT
    elif agent_type == SubAgentType.VERIFY:
        return VERIFY_PROMPT
    return EXPLORE_PROMPT


async def run_subagent(
    agent_type: SubAgentType,
    prompt: str,
    store: ArtifactStore,
    llm: OpenAIChatModel,
    max_iterations: int = 8,
    context: Optional[Dict[str, Any]] = None,
    tracer: Optional["Tracer"] = None,
    event_callback: Optional[Callable] = None,
) -> SubAgentResult:
    """
    Run a sub-agent to completion.
    """
    agent_id = f"sub-{agent_type.value}-{int(time.time() * 1000) % 100000}"
    
    # Helper to emit events (fire-and-forget)
    async def emit(event_type: str, **data):
        if event_callback:
            try:
                await event_callback(event_type, {"agent_id": agent_id, **data})
            except:
                pass
    start_time = time.time()
    
    # Start tracing
    subagent_trace: Optional["SubAgentTrace"] = None
    if tracer:
        subagent_trace = tracer.subagent_start(agent_type.value, prompt, "medium")
    
    tools = _get_tools(agent_type)
    system_prompt = _get_prompt(agent_type)
    
    # Build initial message
    user_content = f"## Task\n{prompt}"
    if context:
        user_content += f"\n\n## Context\n```json\n{json.dumps(context, indent=2)}\n```"
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    
    executor = ToolExecutor(store)
    sessions_touched: List[str] = []
    search_matches: List[Dict[str, Any]] = []  # For auto-extraction if needed
    # Accumulate line numbers from search results for auto-injection into findings
    _lines_by_session: Dict[str, List[int]] = {}
    
    for iteration in range(max_iterations):
        # On second-to-last iteration, nudge to finish
        if iteration == max_iterations - 2:
            messages.append({
                "role": "user",
                "content": "⚠️ Last iteration - call done() NOW with your findings!",
            })
        
        # Emit iteration start
        asyncio.create_task(emit("subagent_iter", iteration=iteration + 1, max_iterations=max_iterations, agent_type=agent_type.value))
        
        # Call LLM
        try:
            result = await llm.call_with_tools(
                messages=messages,
                tools=tools,
                tool_choice="auto",
            )
        except Exception as e:
            logger.error(f"[{agent_id}] LLM error ({type(e).__name__}): {e}")
            return SubAgentResult(
                agent_type=agent_type,
                summary=f"Error: {e}",
                error=str(e),
                iterations=iteration + 1,
            )
        
        # Debug: log and emit what the LLM returned
        tool_names = [tc.name for tc in result.tool_calls] if result.tool_calls else []
        logger.info(f"[{agent_id}] iter={iteration+1}/{max_iterations} tools={tool_names}")
        asyncio.create_task(emit("subagent_tools", tools=tool_names, thinking=result.content[:100] if result.content else None))
        
        # Check for done()
        done_call = next((tc for tc in result.tool_calls if tc.name == "done"), None)
        if done_call:
            args = done_call.arguments
            summary = args.get("summary", "No summary")
            findings_raw = args.get("findings", [])
            
            findings = []
            logger.info(f"[{agent_id}] Processing {len(findings_raw)} findings. _lines_by_session keys: {list(_lines_by_session.keys())}")
            for f in findings_raw:
                if not isinstance(f, dict):
                    continue
                source = f.get("source", "")
                lines_from_llm = f.get("lines", []) if isinstance(f.get("lines"), list) else []
                
                # Log what LLM provided
                logger.info(f"[{agent_id}] Finding source={source}, LLM provided lines={lines_from_llm}")
                
                # Auto-inject line numbers from search results if LLM didn't provide them
                if not lines_from_llm and source in _lines_by_session:
                    lines_from_llm = sorted(set(_lines_by_session[source]))
                    logger.info(f"[{agent_id}] AUTO-INJECTED lines={lines_from_llm} from _lines_by_session")
                elif lines_from_llm:
                    logger.info(f"[{agent_id}] Using LLM-provided lines={lines_from_llm}")
                else:
                    logger.info(f"[{agent_id}] NO LINES: source={source} not in _lines_by_session")
                
                findings.append(SubAgentFinding(
                    item=f.get("item", ""),
                    source=source,
                    quote=f.get("quote", ""),
                    lines=lines_from_llm,
                    why=f.get("why", ""),
                ))
            
            elapsed = int((time.time() - start_time) * 1000)
            logger.info(f"[{agent_id}] done in {elapsed}ms, {len(findings)} findings")
            
            # End trace
            if tracer and subagent_trace:
                tracer.subagent_end(
                    subagent_trace,
                    summary=summary,
                    findings_count=len(findings),
                    findings=[{"item": f.item, "source": f.source, "quote": f.quote, "lines": f.lines, "why": f.why} for f in findings],
                    sessions_touched=list(set(sessions_touched)),
                )

            return SubAgentResult(
                agent_type=agent_type,
                summary=summary,
                findings=findings,
                sessions=sessions_touched,
                iterations=iteration + 1,
            )
        
        # No tool calls - prompt to act
        if not result.tool_calls:
            messages.append({"role": "assistant", "content": result.content or ""})
            messages.append({
                "role": "user",
                "content": "Please call a tool (search, read, find, list) or done() with findings.",
            })
            continue
        
        # Execute tools
        messages.append({
            "role": "assistant",
            "content": result.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                }
                for tc in result.tool_calls
            ],
        })
        
        # Execute tools IN PARALLEL for speed
        non_done_calls = [tc for tc in result.tool_calls if tc.name != "done"]
        
        if non_done_calls:
            # Start traces
            tool_traces = {}
            for tc in non_done_calls:
                if tracer and subagent_trace:
                    tool_traces[tc.id] = tracer.tool_start(subagent_trace, tc.name, tc.arguments)
            
            # Execute all tools in parallel
            async def exec_tool(tc):
                return tc, await executor.execute(tc.name, tc.arguments)
            
            results_list = await asyncio.gather(*[exec_tool(tc) for tc in non_done_calls])
            
            # Process results
            for tc, tool_result in results_list:
                # End trace
                if tracer and tc.id in tool_traces:
                    preview = tool_result.output[:200] if tool_result.output else ""
                    tracer.tool_end(tool_traces[tc.id], result_preview=preview, metadata=tool_result.metadata)
                
                # Track sessions from search/read results
                meta = tool_result.metadata
                if tc.name in ("search", "read", "find"):
                    if "sessions" in meta and isinstance(meta["sessions"], list):
                        sessions_touched.extend(meta["sessions"])
                    if tc.name == "read" and tc.arguments.get("session_id"):
                        sessions_touched.append(tc.arguments["session_id"])
                
                # Accumulate line numbers from search results
                if tc.name in ("search", "search_rg"):
                    lbs = meta.get("lines_by_session", {})
                    if lbs:
                        logger.info(f"[{agent_id}] CAPTURED lines from {tc.name}: {dict(list(lbs.items())[:5])}")
                    for sid, line_nums in lbs.items():
                        _lines_by_session.setdefault(sid, []).extend(line_nums)
                
                # Emit detailed tool result
                if tc.name == "search":
                    pattern = tc.arguments.get("pattern", "?")
                    match_count = meta.get("matches", 0)
                    asyncio.create_task(emit("subagent_search", pattern=pattern, matches=match_count))
                elif tc.name == "read":
                    session_id = tc.arguments.get("session_id", "?")
                    asyncio.create_task(emit("subagent_read", session_id=session_id))
                elif tc.name == "find":
                    pattern = tc.arguments.get("pattern", "?")
                    found = meta.get("count", 0)
                    asyncio.create_task(emit("subagent_find", pattern=pattern, found=found))
                
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": tool_result.output,
                })
    
    # Max iterations - create findings from sessions touched
    logger.warning(f"[{agent_id}] max iterations reached")
    
    sessions_touched = list(set(sessions_touched))
    
    # Create basic findings from sessions touched
    auto_findings = [
        SubAgentFinding(
            item=f"Relevant session: {sid}",
            source=sid,
            quote="",
        )
        for sid in sessions_touched[:15]
    ]
    
    summary = f"Max iterations reached. Found {len(sessions_touched)} potentially relevant sessions."
    if sessions_touched:
        summary += f" Sessions: {', '.join(sessions_touched[:5])}"
    
    # End trace
    if tracer and subagent_trace:
        tracer.subagent_end(
            subagent_trace,
            summary=summary,
            findings_count=len(auto_findings),
            findings=[{"item": f.item, "source": f.source, "quote": f.quote, "lines": f.lines} for f in auto_findings],
            sessions_touched=sessions_touched,
            error="max_iterations",
        )
    
    return SubAgentResult(
        agent_type=agent_type,
        summary=summary,
        findings=auto_findings,
        sessions=sessions_touched,
        iterations=max_iterations,
        error="max_iterations",
    )


async def run_subagents_parallel(
    tasks: List[Dict[str, Any]],
    store: ArtifactStore,
    llm: OpenAIChatModel,
    max_iterations: int = 8,
    tracer: Optional["Tracer"] = None,
    event_callback: Optional[Callable] = None,
) -> List[SubAgentResult]:
    """Run multiple sub-agents in parallel."""
    
    async def run_one(task: Dict[str, Any]) -> SubAgentResult:
        return await run_subagent(
            agent_type=task["agent_type"],
            prompt=task["prompt"],
            store=store,
            llm=llm,
            max_iterations=max_iterations,
            context=task.get("context"),
            tracer=tracer,
            event_callback=event_callback,
        )
    
    results = await asyncio.gather(*[run_one(t) for t in tasks], return_exceptions=True)
    
    final = []
    for i, r in enumerate(results):
        if isinstance(r, Exception):
            final.append(SubAgentResult(
                agent_type=tasks[i]["agent_type"],
                summary=f"Error: {r}",
                error=str(r),
            ))
        else:
            final.append(r)
    
    return final
