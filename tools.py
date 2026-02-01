"""
Tool definitions and executor for DMD2 agent.

Provides file-based session tools plus the done() tool for completion.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List, Optional

from store import ArtifactStore


def _parse_jsonl_line(line: str) -> Dict[str, Any]:
    """Parse a JSONL line into a dict."""
    try:
        return json.loads(line)
    except Exception:
        return {"role": "unknown", "content": line}


def _line_to_text(line: str) -> str:
    """Convert a JSONL line to readable text."""
    payload = _parse_jsonl_line(line)
    role = payload.get("role", "unknown")
    content = payload.get("content", "")
    return f"{role}: {content}"


@dataclass
class ToolCallResult:
    """Result from executing a tool."""
    success: bool
    message: str
    data: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {"success": self.success, "message": self.message, "data": self.data}


# =============================================================================
# Tool Definitions (OpenAI format)
# =============================================================================

TOOL_LIST_SESSIONS = {
    "type": "function",
    "name": "list_sessions",
    "description": "List all available session IDs from the session store.",
    "parameters": {
        "type": "object",
        "properties": {
            "limit": {
                "type": "integer",
                "description": "Maximum number of sessions to return (default: 100)",
            },
        },
        "required": [],
    },
}

TOOL_SEARCH_SESSIONS = {
    "type": "function",
    "name": "search_sessions",
    "description": "Search all sessions using a regex pattern. Returns matching lines with session ID and line number.",
    "parameters": {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Regex pattern to search for (case-insensitive)",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of matches to return (default: 50)",
            },
        },
        "required": ["pattern"],
    },
}

TOOL_READ_SESSION_SNIPPET = {
    "type": "function",
    "name": "read_session_snippet",
    "description": "Read lines around a specific line number in a session. Good for getting context around a search match.",
    "parameters": {
        "type": "object",
        "properties": {
            "session_id": {
                "type": "string",
                "description": "Session ID to read from",
            },
            "line_num": {
                "type": "integer",
                "description": "Line number to center the snippet on (1-indexed)",
            },
            "radius": {
                "type": "integer",
                "description": "Number of lines before and after to include (default: 5)",
            },
        },
        "required": ["session_id", "line_num"],
    },
}

TOOL_OPEN_SESSION = {
    "type": "function",
    "name": "open_session",
    "description": "Read the full content of a session. Use this to examine complete session history.",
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

TOOL_DONE = {
    "type": "function",
    "name": "done",
    "description": "Signal completion with your final answer. Use this when you have gathered enough evidence to answer the question.",
    "parameters": {
        "type": "object",
        "properties": {
            "answer": {
                "type": "string",
                "description": "Your final answer as plain text. Do NOT include session IDs in this text - put them in the session_ids array instead.",
            },
            "session_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Array of session IDs that support your answer (for citation)",
            },
        },
        "required": ["answer"],
    },
}


def get_tool_definitions() -> List[Dict[str, Any]]:
    """Get all tool definitions for the agent."""
    return [
        TOOL_LIST_SESSIONS,
        TOOL_SEARCH_SESSIONS,
        TOOL_READ_SESSION_SNIPPET,
        TOOL_OPEN_SESSION,
        TOOL_DONE,
    ]


# =============================================================================
# Tool Executor (Async)
# =============================================================================

class ToolExecutor:
    """Executes tools against the artifact store."""
    
    def __init__(self, store: ArtifactStore):
        self.store = store
    
    def get_tool_definitions(self) -> List[Dict[str, Any]]:
        """Get tool definitions for LLM."""
        return get_tool_definitions()
    
    # -------------------------------------------------------------------------
    # Async Tool Methods
    # -------------------------------------------------------------------------
    
    async def list_sessions(self, limit: int = 100) -> ToolCallResult:
        """List available session IDs."""
        session_ids = await self.store.list_sessions_async()
        session_ids = session_ids[:max(1, limit)]
        return ToolCallResult(
            success=True,
            message=f"Listed {len(session_ids)} sessions",
            data={"sessions": session_ids},
        )
    
    async def search_sessions(self, pattern: str, limit: int = 50) -> ToolCallResult:
        """Search sessions using regex pattern."""
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error as e:
            return ToolCallResult(
                success=False,
                message=f"Invalid regex pattern: {e}",
                data={"pattern": pattern, "matches": []},
            )
        
        matches_by_session: Dict[str, List[Dict[str, Any]]] = {}
        per_session_limit = 3
        per_session_counts: Dict[str, int] = {}
        session_ids = await self.store.list_sessions_async()
        
        for session_id in session_ids:
            lines = await self.store.read_session_lines_async(session_id)
            for idx, line in enumerate(lines, start=1):
                text = _line_to_text(line)
                if regex.search(text):
                    if per_session_counts.get(session_id, 0) >= per_session_limit:
                        continue
                    matches_by_session.setdefault(session_id, []).append({
                        "session_id": session_id,
                        "line_num": idx,
                        "line": text[:200],
                        "pattern": pattern,
                    })
                    per_session_counts[session_id] = per_session_counts.get(session_id, 0) + 1
                    if per_session_counts[session_id] >= per_session_limit:
                        break
        
        matches: List[Dict[str, Any]] = []
        while len(matches) < limit:
            added = False
            for session_id in session_ids:
                if len(matches) >= limit:
                    break
                bucket = matches_by_session.get(session_id)
                if bucket:
                    matches.append(bucket.pop(0))
                    added = True
            if not added:
                break
        
        sessions_with_matches = [
            {"session_id": sid, "match_count": len(bucket)}
            for sid, bucket in matches_by_session.items()
        ]
        sessions_with_matches.sort(key=lambda x: x["match_count"], reverse=True)

        return ToolCallResult(
            success=True,
            message=f"Found {len(matches)} matches for pattern '{pattern}'",
            data={
                "matches": matches,
                "total": len(matches),
                "pattern": pattern,
                "sessions_with_matches": sessions_with_matches,
            },
        )
    
    async def read_session_snippet(
        self,
        session_id: str,
        line_num: int,
        radius: int = 5,
    ) -> ToolCallResult:
        """Read lines around a specific line in a session."""
        lines = await self.store.read_session_lines_async(session_id)
        if not lines:
            return ToolCallResult(
                success=False,
                message=f"Session {session_id} not found",
                data={"session_id": session_id, "snippet": []},
            )
        
        start = max(1, line_num - radius)
        end = min(len(lines), line_num + radius)
        snippet_lines = []
        for idx in range(start, end + 1):
            snippet_lines.append({
                "line_num": idx,
                "text": _line_to_text(lines[idx - 1]),
            })
        
        return ToolCallResult(
            success=True,
            message=f"Read snippet for {session_id} lines {start}-{end}",
            data={
                "session_id": session_id,
                "start": start,
                "end": end,
                "snippet": snippet_lines,
            },
        )
    
    async def open_session(self, session_id: str) -> ToolCallResult:
        """Read full session content."""
        lines = await self.store.read_session_lines_async(session_id)
        if not lines:
            return ToolCallResult(
                success=False,
                message=f"Session {session_id} not found",
                data={"session_id": session_id, "content": []},
            )
        
        content = [_line_to_text(line) for line in lines]
        return ToolCallResult(
            success=True,
            message=f"Opened session {session_id} ({len(content)} lines)",
            data={"session_id": session_id, "content": content},
        )
    
    async def execute(self, tool_name: str, arguments: Dict[str, Any]) -> ToolCallResult:
        """Execute a tool by name with given arguments."""
        if tool_name == "list_sessions":
            return await self.list_sessions(**arguments)
        elif tool_name == "search_sessions":
            return await self.search_sessions(**arguments)
        elif tool_name == "read_session_snippet":
            return await self.read_session_snippet(**arguments)
        elif tool_name == "open_session":
            return await self.open_session(**arguments)
        elif tool_name == "done":
            # done is handled specially in the agent loop
            return ToolCallResult(
                success=True,
                message="Done tool called",
                data=arguments,
            )
        else:
            return ToolCallResult(
                success=False,
                message=f"Unknown tool: {tool_name}",
                data={"tool": tool_name},
            )
    
    # -------------------------------------------------------------------------
    # Sync Tool Methods (for backward compatibility)
    # -------------------------------------------------------------------------
    
    def list_sessions_sync(self, limit: int = 100) -> ToolCallResult:
        """List available session IDs (sync)."""
        session_ids = self.store.list_sessions()[:max(1, limit)]
        return ToolCallResult(
            success=True,
            message=f"Listed {len(session_ids)} sessions",
            data={"sessions": session_ids},
        )
    
    def search_sessions_sync(self, pattern: str, limit: int = 50) -> ToolCallResult:
        """Search sessions using regex pattern (sync)."""
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error as e:
            return ToolCallResult(
                success=False,
                message=f"Invalid regex pattern: {e}",
                data={"pattern": pattern, "matches": []},
            )
        
        matches_by_session: Dict[str, List[Dict[str, Any]]] = {}
        per_session_limit = 3
        per_session_counts: Dict[str, int] = {}
        session_ids = self.store.list_sessions()
        for session_id in session_ids:
            lines = self.store.read_session_lines(session_id)
            for idx, line in enumerate(lines, start=1):
                text = _line_to_text(line)
                if regex.search(text):
                    if per_session_counts.get(session_id, 0) >= per_session_limit:
                        continue
                    matches_by_session.setdefault(session_id, []).append({
                        "session_id": session_id,
                        "line_num": idx,
                        "line": text[:200],
                        "pattern": pattern,
                    })
                    per_session_counts[session_id] = per_session_counts.get(session_id, 0) + 1
                    if per_session_counts[session_id] >= per_session_limit:
                        break
        
        matches: List[Dict[str, Any]] = []
        while len(matches) < limit:
            added = False
            for session_id in session_ids:
                if len(matches) >= limit:
                    break
                bucket = matches_by_session.get(session_id)
                if bucket:
                    matches.append(bucket.pop(0))
                    added = True
            if not added:
                break
        
        sessions_with_matches = [
            {"session_id": sid, "match_count": len(bucket)}
            for sid, bucket in matches_by_session.items()
        ]
        sessions_with_matches.sort(key=lambda x: x["match_count"], reverse=True)

        return ToolCallResult(
            success=True,
            message=f"Found {len(matches)} matches for pattern '{pattern}'",
            data={
                "matches": matches,
                "total": len(matches),
                "pattern": pattern,
                "sessions_with_matches": sessions_with_matches,
            },
        )
