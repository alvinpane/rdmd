"""
Sub-Agent Infrastructure for DMD2.

Based on OpenCode's Task tool pattern - allows the orchestrator to spawn
specialized sub-agents that run in isolation and return summaries.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from models import LLMToolCall, ToolCall, LLMCall
from store import ArtifactStore
from llm import OpenAIChatModel


logger = logging.getLogger(__name__)


class SubAgentType(Enum):
    """Types of sub-agents that can be spawned."""
    EXPLORE = "explore"    # Fast search specialist - finds relevant sessions
    SEARCH = "search"      # Deep reader - extracts facts from specific sessions
    VERIFY = "verify"      # Gap checker - reviews findings for completeness


@dataclass
class SubAgentFinding:
    """A single finding from a sub-agent."""
    item: str
    source: str  # session_id
    context: str = ""


@dataclass
class SubAgentResult:
    """Result from a sub-agent execution."""
    agent_type: SubAgentType
    summary: str
    findings: List[SubAgentFinding] = field(default_factory=list)
    sessions_searched: List[str] = field(default_factory=list)
    sessions_opened: List[str] = field(default_factory=list)
    tool_trace: List[ToolCall] = field(default_factory=list)
    llm_trace: List[LLMCall] = field(default_factory=list)
    iterations: int = 0
    error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_type": self.agent_type.value,
            "summary": self.summary,
            "findings": [
                {"item": f.item, "source": f.source, "context": f.context}
                for f in self.findings
            ],
            "sessions_searched": self.sessions_searched,
            "sessions_opened": self.sessions_opened,
            "iterations": self.iterations,
            "error": self.error,
        }


# =============================================================================
# Sub-Agent Prompts (short and focused like OpenCode's explore.txt)
# =============================================================================

EXPLORE_PROMPT = """You are a search specialist. Your job is to find ALL sessions that contain relevant information.

## Your Tools
- list_sessions(): See all sessions with message counts and first message previews
- search_sessions(pattern, limit, context_chars): Regex search with context (default: limit=50, context=300)
- peek_session(session_id): Quick look at session metadata without reading full content
- done(summary, findings): Return your findings

## Search Strategy - BE THOROUGH
1. Start with the most specific term from the task
2. Try SYNONYMS and RELATED TERMS (e.g., "car" -> "vehicle", "auto", "automobile")
3. Try PARTIAL WORDS (e.g., "model" if looking for "model kit")
4. Try BRAND NAMES if relevant (e.g., "Revell", "Tamiya" for models)
5. Use peek_session to quickly check if a session is relevant before recommending it

## IMPORTANT
- Run at least 3-4 different searches before calling done()
- Different searches find different sessions - don't assume one search is enough
- For counting tasks: cast a wide net, better to find too many than miss some
- The search returns context around matches - read it carefully!

## When Done
Call done() with:
- summary: What patterns you searched and what sessions you found
- findings: List of {item, source, context} for EACH relevant item found

Include the actual content/quote in your findings, not just session IDs."""

SEARCH_PROMPT = """You are a deep reader. Your job is to extract specific facts from sessions.

## Your Tools
- open_session(session_id): Read full session content
- read_session_snippet(session_id, line_num, radius): Read context around a specific line
- search_sessions(pattern): Search if you need to find additional sessions
- done(summary, findings): Return extracted facts

## Strategy
1. Open the sessions you've been given (or search for relevant ones)
2. Read carefully and extract ALL relevant facts
3. Note EXACT QUOTES and session IDs for evidence
4. If counting things, make a list and verify each item

## When Done
Call done() with:
- summary: What facts you extracted
- findings: List of {item, source, context} with EXACT QUOTES

Be precise. Extract actual values and quotes, not vague descriptions.
For counts: list each item separately with its session."""

VERIFY_PROMPT = """You are a gap checker. Your job is to find MISSING information that other agents missed.

## Your Tools
- search_sessions(pattern, limit): Search with NEW patterns
- open_session(session_id): Read sessions in detail
- done(summary, findings): Return what you found

## Your Task
Given existing findings, search for ADDITIONAL items that might have been missed:
1. Look at what was found - what related things might exist?
2. Search with DIFFERENT patterns than what was already tried
3. Try brand names, abbreviations, partial terms
4. Open sessions and read carefully for mentions that regex might miss

## Search Ideas
- If they found "F-15 model", also search "aircraft", "plane", "jet"
- If they found "camping trip", also search "tent", "outdoors", "hike"
- Search for numbers and scales ("1/72", "1/48", "1/24")

## When Done
Call done() with:
- summary: What additional items you found (or "no additional items after thorough check")
- findings: ONLY new items not in the existing findings

Your job is to find what was MISSED, not to repeat what's already known."""


# =============================================================================
# Sub-Agent Tool Definitions
# =============================================================================

SUBAGENT_TOOL_LIST_SESSIONS = {
    "type": "function",
    "name": "list_sessions",
    "description": "List all available sessions with metadata (ID, message count, preview of first message).",
    "parameters": {
        "type": "object",
        "properties": {
            "limit": {
                "type": "integer",
                "description": "Maximum sessions to return (default: 100)",
            },
            "include_preview": {
                "type": "boolean",
                "description": "Include first message preview (default: true)",
            },
        },
    },
}

SUBAGENT_TOOL_PEEK_SESSION = {
    "type": "function",
    "name": "peek_session",
    "description": "Quick peek at a session - see message count, roles, and first/last message previews without reading the full content.",
    "parameters": {
        "type": "object",
        "properties": {
            "session_id": {
                "type": "string",
                "description": "Session ID to peek at",
            },
        },
        "required": ["session_id"],
    },
}

SUBAGENT_TOOL_SEARCH_SESSIONS = {
    "type": "function",
    "name": "search_sessions",
    "description": "Search all sessions using a regex pattern. Returns matching lines with session ID and surrounding context.",
    "parameters": {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Regex pattern to search for (case-insensitive). Use .* for wildcards.",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum matches to return (default: 50)",
            },
            "context_chars": {
                "type": "integer",
                "description": "Characters of context around match (default: 300)",
            },
        },
        "required": ["pattern"],
    },
}

SUBAGENT_TOOL_OPEN_SESSION = {
    "type": "function",
    "name": "open_session",
    "description": "Read the full content of a session.",
    "parameters": {
        "type": "object",
        "properties": {
            "session_id": {
                "type": "string",
                "description": "Session ID to open",
            },
        },
        "required": ["session_id"],
    },
}

SUBAGENT_TOOL_READ_SNIPPET = {
    "type": "function",
    "name": "read_session_snippet",
    "description": "Read lines around a specific line number in a session.",
    "parameters": {
        "type": "object",
        "properties": {
            "session_id": {
                "type": "string",
                "description": "Session ID to read from",
            },
            "line_num": {
                "type": "integer",
                "description": "Line number to center on (1-indexed)",
            },
            "radius": {
                "type": "integer",
                "description": "Lines before and after to include (default: 5)",
            },
        },
        "required": ["session_id", "line_num"],
    },
}

SUBAGENT_TOOL_DONE = {
    "type": "function",
    "name": "done",
    "description": "Complete and return your findings to the orchestrator.",
    "parameters": {
        "type": "object",
        "properties": {
            "summary": {
                "type": "string",
                "description": "Summary of what you found",
            },
            "findings": {
                "type": "array",
                "description": "List of findings",
                "items": {
                    "type": "object",
                    "properties": {
                        "item": {"type": "string", "description": "What was found"},
                        "source": {"type": "string", "description": "Session ID"},
                        "context": {"type": "string", "description": "Quote or context"},
                    },
                    "required": ["item", "source"],
                },
            },
        },
        "required": ["summary"],
    },
}


def get_subagent_tools(agent_type: SubAgentType) -> List[Dict[str, Any]]:
    """Get tools available to a specific sub-agent type."""
    base_tools = [SUBAGENT_TOOL_DONE]
    
    if agent_type == SubAgentType.EXPLORE:
        # Explore gets broad search + peek capabilities
        return [
            SUBAGENT_TOOL_LIST_SESSIONS,
            SUBAGENT_TOOL_SEARCH_SESSIONS,
            SUBAGENT_TOOL_PEEK_SESSION,  # Can peek without full open
        ] + base_tools
    
    elif agent_type == SubAgentType.SEARCH:
        # Search gets deep reading capabilities
        return [
            SUBAGENT_TOOL_OPEN_SESSION,
            SUBAGENT_TOOL_READ_SNIPPET,
            SUBAGENT_TOOL_SEARCH_SESSIONS,  # Can also search within context
        ] + base_tools
    
    elif agent_type == SubAgentType.VERIFY:
        # Verify gets all reading + search tools
        return [
            SUBAGENT_TOOL_SEARCH_SESSIONS,
            SUBAGENT_TOOL_OPEN_SESSION,
            SUBAGENT_TOOL_PEEK_SESSION,
        ] + base_tools
    
    return base_tools


def get_subagent_prompt(agent_type: SubAgentType) -> str:
    """Get the system prompt for a specific sub-agent type."""
    prompts = {
        SubAgentType.EXPLORE: EXPLORE_PROMPT,
        SubAgentType.SEARCH: SEARCH_PROMPT,
        SubAgentType.VERIFY: VERIFY_PROMPT,
    }
    return prompts.get(agent_type, EXPLORE_PROMPT)


# =============================================================================
# Sub-Agent Execution
# =============================================================================

class SubAgentExecutor:
    """Executes tools for a sub-agent."""
    
    def __init__(self, store: ArtifactStore):
        self.store = store
    
    async def execute(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a tool and return result."""
        if tool_name == "list_sessions":
            return await self._list_sessions(
                args.get("limit", 100),
                args.get("include_preview", True),
            )
        elif tool_name == "search_sessions":
            return await self._search_sessions(
                args.get("pattern", ""),
                args.get("limit", 50),
                args.get("context_chars", 300),
            )
        elif tool_name == "open_session":
            return await self._open_session(args.get("session_id", ""))
        elif tool_name == "read_session_snippet":
            return await self._read_snippet(
                args.get("session_id", ""),
                args.get("line_num", 1),
                args.get("radius", 5),
            )
        elif tool_name == "peek_session":
            return await self._peek_session(args.get("session_id", ""))
        else:
            return {"error": f"Unknown tool: {tool_name}"}
    
    async def _list_sessions(self, limit: int, include_preview: bool) -> Dict[str, Any]:
        """List available sessions with metadata."""
        sessions = await self.store.list_sessions_async()
        total = len(sessions)
        sessions = sessions[:limit]
        
        result = []
        for session_id in sessions:
            info = {"id": session_id}
            
            if include_preview:
                lines = await self.store.read_session_lines_async(session_id)
                info["message_count"] = len(lines)
                
                # Get first user message preview
                for line in lines:
                    try:
                        data = json.loads(line)
                        if data.get("role") == "user":
                            content = data.get("content", "")[:150]
                            info["first_user_msg"] = content
                            break
                    except:
                        pass
            
            result.append(info)
        
        return {"sessions": result, "total": total, "showing": len(result)}
    
    async def _search_sessions(self, pattern: str, limit: int, context_chars: int) -> Dict[str, Any]:
        """Search sessions with regex pattern and context."""
        import re
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error as e:
            return {"error": f"Invalid regex: {e}", "matches": []}
        
        matches = []
        sessions_with_matches = set()
        sessions = await self.store.list_sessions_async()
        
        for session_id in sessions:
            lines = await self.store.read_session_lines_async(session_id)
            for idx, line in enumerate(lines, start=1):
                try:
                    data = json.loads(line)
                    role = data.get('role', '')
                    content = data.get('content', '')
                    text = f"{role}: {content}"
                except:
                    text = line
                    content = line
                
                match = regex.search(text)
                if match:
                    # Get context around the match
                    start = max(0, match.start() - context_chars // 2)
                    end = min(len(text), match.end() + context_chars // 2)
                    context = text[start:end]
                    if start > 0:
                        context = "..." + context
                    if end < len(text):
                        context = context + "..."
                    
                    matches.append({
                        "session_id": session_id,
                        "line_num": idx,
                        "match": match.group()[:100],
                        "context": context,
                    })
                    sessions_with_matches.add(session_id)
                    
                    if len(matches) >= limit:
                        return {
                            "matches": matches,
                            "sessions_found": list(sessions_with_matches),
                            "truncated": True,
                        }
        
        return {
            "matches": matches,
            "sessions_found": list(sessions_with_matches),
            "truncated": False,
        }
    
    async def _peek_session(self, session_id: str) -> Dict[str, Any]:
        """Quick peek at session metadata and previews."""
        lines = await self.store.read_session_lines_async(session_id)
        if not lines:
            return {"error": f"Session not found: {session_id}"}
        
        messages = []
        roles = {"user": 0, "assistant": 0, "system": 0}
        
        for line in lines:
            try:
                data = json.loads(line)
                role = data.get("role", "unknown")
                content = data.get("content", "")
                messages.append({"role": role, "content": content})
                if role in roles:
                    roles[role] += 1
            except:
                messages.append({"role": "unknown", "content": line})
        
        # Get first and last message previews
        first_preview = messages[0]["content"][:200] if messages else ""
        last_preview = messages[-1]["content"][:200] if messages else ""
        
        return {
            "session_id": session_id,
            "message_count": len(messages),
            "role_counts": roles,
            "first_message": {"role": messages[0]["role"], "preview": first_preview} if messages else None,
            "last_message": {"role": messages[-1]["role"], "preview": last_preview} if messages else None,
        }
    
    async def _open_session(self, session_id: str) -> Dict[str, Any]:
        """Open and read a full session."""
        lines = await self.store.read_session_lines_async(session_id)
        if not lines:
            return {"error": f"Session not found: {session_id}"}
        
        content = []
        for line in lines:
            try:
                data = json.loads(line)
                content.append(f"{data.get('role', 'unknown')}: {data.get('content', '')}")
            except:
                content.append(line)
        
        return {
            "session_id": session_id,
            "messages": content,
            "total": len(content),
        }
    
    async def _read_snippet(
        self, session_id: str, line_num: int, radius: int
    ) -> Dict[str, Any]:
        """Read lines around a specific line."""
        lines = await self.store.read_session_lines_async(session_id)
        if not lines:
            return {"error": f"Session not found: {session_id}"}
        
        start = max(1, line_num - radius)
        end = min(len(lines), line_num + radius)
        
        snippet = []
        for idx in range(start, end + 1):
            line = lines[idx - 1]
            try:
                data = json.loads(line)
                text = f"{data.get('role', 'unknown')}: {data.get('content', '')}"
            except:
                text = line
            snippet.append({"line_num": idx, "text": text})
        
        return {
            "session_id": session_id,
            "start": start,
            "end": end,
            "snippet": snippet,
        }


async def run_subagent(
    agent_type: SubAgentType,
    prompt: str,
    store: ArtifactStore,
    llm: OpenAIChatModel,
    max_iterations: int = 5,
    context: Optional[Dict[str, Any]] = None,
) -> SubAgentResult:
    """
    Run a sub-agent to completion.
    
    The sub-agent runs in isolation with its own context and tools,
    returning a summary to the orchestrator.
    
    Args:
        agent_type: Type of sub-agent to run
        prompt: Task description from orchestrator
        store: Session storage
        llm: LLM client
        max_iterations: Maximum tool iterations
        context: Optional context from orchestrator (e.g., session IDs to focus on)
    
    Returns:
        SubAgentResult with summary and findings
    """
    agent_id = f"sub-{agent_type.value}-{int(time.time() * 1000) % 100000}"
    start_time = time.time()
    
    # Get tools and prompt for this agent type
    tools = get_subagent_tools(agent_type)
    system_prompt = get_subagent_prompt(agent_type)
    
    # Build initial message with task and optional context
    user_content = f"## Task\n{prompt}"
    if context:
        user_content += f"\n\n## Context\n```json\n{json.dumps(context, indent=2)}\n```"
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    
    executor = SubAgentExecutor(store)
    tool_trace: List[ToolCall] = []
    llm_trace: List[LLMCall] = []
    sessions_searched: List[str] = []
    sessions_opened: List[str] = []
    
    for iteration in range(max_iterations):
        # On second-to-last iteration, nudge to finish
        if iteration == max_iterations - 2 and sessions_searched:
            messages.append({
                "role": "user",
                "content": (
                    f"IMPORTANT: You have 1 iteration left. You've searched {len(sessions_searched)} sessions. "
                    "Please call done() NOW with your findings. Include all sessions you found as findings."
                ),
            })
        
        # Call LLM
        llm_start = time.time()
        try:
            result = await llm.call_with_tools(
                messages=messages,
                tools=tools,
                tool_choice="auto",
            )
            llm_duration = int((time.time() - llm_start) * 1000)
            llm_trace.append(LLMCall(scope=f"subagent_{iteration}", duration_ms=llm_duration))
        except Exception as e:
            logger.error(f"[{agent_id}] LLM error: {e}")
            return SubAgentResult(
                agent_type=agent_type,
                summary=f"Error: {e}",
                error=str(e),
                iterations=iteration + 1,
                tool_trace=tool_trace,
                llm_trace=llm_trace,
            )
        
        # Check for done() call
        done_call = next(
            (tc for tc in result.tool_calls if tc.name == "done"),
            None,
        )
        if done_call:
            args = done_call.arguments
            summary = args.get("summary", "No summary provided")
            findings_raw = args.get("findings", [])
            
            findings = [
                SubAgentFinding(
                    item=f.get("item", ""),
                    source=f.get("source", ""),
                    context=f.get("context", ""),
                )
                for f in findings_raw
                if isinstance(f, dict)
            ]
            
            elapsed = int((time.time() - start_time) * 1000)
            logger.info(f"[{agent_id}] completed in {elapsed}ms, {len(findings)} findings")
            
            return SubAgentResult(
                agent_type=agent_type,
                summary=summary,
                findings=findings,
                sessions_searched=sessions_searched,
                sessions_opened=sessions_opened,
                tool_trace=tool_trace,
                llm_trace=llm_trace,
                iterations=iteration + 1,
            )
        
        # No tool calls - prompt to complete
        if not result.tool_calls:
            messages.append({"role": "assistant", "content": result.content or ""})
            messages.append({
                "role": "user",
                "content": "Please call done() with your findings, or use a tool to continue searching.",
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
        
        for tc in result.tool_calls:
            if tc.name == "done":
                continue
            
            tool_start = time.time()
            output = await executor.execute(tc.name, tc.arguments)
            tool_duration = int((time.time() - tool_start) * 1000)
            
            tool_trace.append(ToolCall(
                tool=tc.name,
                input=tc.arguments,
                output=output,
                duration_ms=tool_duration,
                iteration=iteration,
            ))
            
            # Track sessions
            if tc.name == "search_sessions":
                for match in output.get("matches", []):
                    sid = match.get("session_id")
                    if sid and sid not in sessions_searched:
                        sessions_searched.append(sid)
            elif tc.name == "open_session":
                sid = tc.arguments.get("session_id")
                if sid and sid not in sessions_opened:
                    sessions_opened.append(sid)
            
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(output, default=str),
            })
    
    # Max iterations reached - extract findings from search results
    logger.warning(f"[{agent_id}] max iterations reached")
    
    # Try to extract findings from tool trace
    auto_findings = []
    for tc in tool_trace:
        if tc.tool == "search_sessions":
            output = tc.output
            if isinstance(output, dict):
                matches = output.get("matches", [])
                for match in matches[:10]:  # Limit auto-extracted findings
                    session_id = match.get("session_id", "")
                    context = match.get("context", match.get("text", ""))[:200]
                    if session_id and context:
                        auto_findings.append(SubAgentFinding(
                            item=f"Search match in {session_id}",
                            source=session_id,
                            context=context,
                        ))
    
    # Deduplicate by session
    seen_sessions = set()
    unique_findings = []
    for f in auto_findings:
        if f.source not in seen_sessions:
            unique_findings.append(f)
            seen_sessions.add(f.source)
    
    summary = f"Max iterations reached. Auto-extracted {len(unique_findings)} findings from {len(sessions_searched)} sessions searched."
    if sessions_searched:
        summary += f" Sessions found: {', '.join(sessions_searched[:10])}"
    
    return SubAgentResult(
        agent_type=agent_type,
        summary=summary,
        findings=unique_findings,
        sessions_searched=sessions_searched,
        sessions_opened=sessions_opened,
        tool_trace=tool_trace,
        llm_trace=llm_trace,
        iterations=max_iterations,
        error="max_iterations",
    )


async def run_subagents_parallel(
    tasks: List[Dict[str, Any]],
    store: ArtifactStore,
    llm: OpenAIChatModel,
    max_iterations: int = 5,
) -> List[SubAgentResult]:
    """
    Run multiple sub-agents in parallel.
    
    Args:
        tasks: List of {"agent_type": SubAgentType, "prompt": str, "context": dict}
        store: Session storage
        llm: LLM client
        max_iterations: Max iterations per sub-agent
    
    Returns:
        List of SubAgentResult in same order as tasks
    """
    async def run_one(task: Dict[str, Any]) -> SubAgentResult:
        return await run_subagent(
            agent_type=task["agent_type"],
            prompt=task["prompt"],
            store=store,
            llm=llm,
            max_iterations=max_iterations,
            context=task.get("context"),
        )
    
    results = await asyncio.gather(*[run_one(t) for t in tasks], return_exceptions=True)
    
    # Convert exceptions to error results
    final_results = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            final_results.append(SubAgentResult(
                agent_type=tasks[i]["agent_type"],
                summary=f"Error: {result}",
                error=str(result),
            ))
        else:
            final_results.append(result)
    
    return final_results
