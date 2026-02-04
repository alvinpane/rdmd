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
from typing import Any, Dict, List, Optional, TYPE_CHECKING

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
                {"item": f.item, "source": f.source, "quote": f.quote}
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
) -> SubAgentResult:
    """
    Run a sub-agent to completion.
    """
    agent_id = f"sub-{agent_type.value}-{int(time.time() * 1000) % 100000}"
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
    
    for iteration in range(max_iterations):
        # On second-to-last iteration, nudge to finish
        if iteration == max_iterations - 2:
            messages.append({
                "role": "user",
                "content": "⚠️ Last iteration - call done() NOW with your findings!",
            })
        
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
        
        # Check for done()
        done_call = next((tc for tc in result.tool_calls if tc.name == "done"), None)
        if done_call:
            args = done_call.arguments
            summary = args.get("summary", "No summary")
            findings_raw = args.get("findings", [])
            
            findings = [
                SubAgentFinding(
                    item=f.get("item", ""),
                    source=f.get("source", ""),
                    quote=f.get("quote", ""),
                )
                for f in findings_raw
                if isinstance(f, dict)
            ]
            
            elapsed = int((time.time() - start_time) * 1000)
            logger.info(f"[{agent_id}] done in {elapsed}ms, {len(findings)} findings")
            
            # End trace
            if tracer and subagent_trace:
                tracer.subagent_end(
                    subagent_trace,
                    summary=summary,
                    findings_count=len(findings),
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
                if tc.name in ("search", "read", "find"):
                    meta = tool_result.metadata
                    if "sessions" in meta and isinstance(meta["sessions"], list):
                        sessions_touched.extend(meta["sessions"])
                    if tc.name == "read" and tc.arguments.get("session_id"):
                        sessions_touched.append(tc.arguments["session_id"])
                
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
