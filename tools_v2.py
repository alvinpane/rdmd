"""
DMD2 Tools - OpenCode-style tool definitions.

Mirrors OpenCode's tool patterns:
- grep → search (regex search across sessions)
- read → read (read session content with line numbers)
- glob → find (find sessions by pattern)
- list → list (list all sessions with metadata)
"""

from __future__ import annotations

import json
import logging
import re
import asyncio
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from store import ArtifactStore

logger = logging.getLogger(__name__)


# =============================================================================
# Tool Definitions (OpenAI function format)
# =============================================================================

TOOL_SEARCH = {
    "type": "function",
    "name": "search",
    "description": """Search across all sessions using a regex pattern. Returns matching lines with context.

Similar to grep/ripgrep - fast regex search across all session content.
- Returns matches with session ID, line number, and surrounding context
- Groups results by session
- Case-insensitive by default
- Use .* for wildcards, | for OR patterns
- Use after/before to limit search to a date range (session dates from metadata)

Examples:
- search("camping") - find mentions of camping
- search("model.*(kit|build)") - find model kit or model build
- search("\\d+ days") - find phrases with numbers and days
- search("moved", after="2024/05/01", before="2024/05/31") - search only May 2024 sessions""",
    "parameters": {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Regex pattern to search for",
            },
            "limit": {
                "type": "integer",
                "description": "Max matches to return (default: 100)",
            },
            "after": {
                "type": "string",
                "description": "Only search sessions on or after this date (e.g. '2024/05/01')",
            },
            "before": {
                "type": "string",
                "description": "Only search sessions on or before this date (e.g. '2024/05/31')",
            },
        },
        "required": ["pattern"],
    },
}

TOOL_SEARCH_RG = {
    "type": "function",
    "name": "search_rg",
    "description": """Fast search across all sessions using ripgrep (rg) on JSONL files.

Uses native ripgrep for speed, then maps file paths back to session IDs.
Notes:
- Searches raw JSONL lines; patterns that rely on "role: " formatting may miss.
- Returns matches grouped by session, with line numbers and context.
- Use after/before to limit search to a date range.
""",
    "parameters": {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Regex pattern to search for",
            },
            "limit": {
                "type": "integer",
                "description": "Max matches to return (default: 100)",
            },
            "after": {
                "type": "string",
                "description": "Only search sessions on or after this date (e.g. '2024/05/01')",
            },
            "before": {
                "type": "string",
                "description": "Only search sessions on or before this date (e.g. '2024/05/31')",
            },
        },
        "required": ["pattern"],
    },
}

TOOL_READ = {
    "type": "function",
    "name": "read",
    "description": """Read the content of a session with line numbers.

Similar to reading a file - returns the full conversation with line numbers.
- Each message is on its own line: "LINE|ROLE: content"
- Use offset/limit to paginate large sessions
- Line numbers are useful for referencing specific parts

Returns formatted output like:
    00001| user: Hello
    00002| assistant: Hi there!
    00003| user: What's the weather?""",
    "parameters": {
        "type": "object",
        "properties": {
            "session_id": {
                "type": "string",
                "description": "Session ID to read",
            },
            "offset": {
                "type": "integer",
                "description": "Line number to start from (0-based, default: 0)",
            },
            "limit": {
                "type": "integer",
                "description": "Number of lines to read (default: 200)",
            },
        },
        "required": ["session_id"],
    },
}

TOOL_FIND = {
    "type": "function",
    "name": "find",
    "description": """Find sessions matching a pattern in their ID or first message.

Similar to glob - find sessions by pattern matching.
- Searches session IDs and first user message
- Returns matching session IDs with preview
- Useful for narrowing down which sessions to read

Examples:
- find("answer") - find sessions with "answer" in the ID
- find("camping") - find sessions that mention camping early on""",
    "parameters": {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Regex pattern to match against session ID or first message",
            },
            "limit": {
                "type": "integer",
                "description": "Max sessions to return (default: 50)",
            },
        },
        "required": ["pattern"],
    },
}

TOOL_LIST = {
    "type": "function",
    "name": "list",
    "description": """List all available sessions with metadata (ID, date, message count).

Returns sessions sorted by date (most recent first) with:
- Session ID
- Date/time of the session
- Number of messages

Useful for getting an overview and finding sessions by time period.""",
    "parameters": {
        "type": "object",
        "properties": {
            "limit": {
                "type": "integer",
                "description": "Max sessions to return (default: 200)",
            },
        },
    },
}

TOOL_DONE = {
    "type": "function",
    "name": "done",
    "description": """Complete your task and return findings to the orchestrator.

Call this when you have gathered enough information.
Include:
- summary: What you found (be specific)
- findings: List of specific items found with session sources
- confidence: How confident you are (high/medium/low)""",
    "parameters": {
        "type": "object",
        "properties": {
            "summary": {
                "type": "string",
                "description": "Summary of what you found",
            },
            "findings": {
                "type": "array",
                "description": "List of specific findings",
                "items": {
                    "type": "object",
                    "properties": {
                        "item": {"type": "string", "description": "What was found (be specific - include values, names, etc.)"},
                        "source": {"type": "string", "description": "Session ID where this was found"},
                        "quote": {"type": "string", "description": "Exact quote from the session"},
                        "lines": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "description": "Line numbers where this was found (from search results)",
                        },
                        "why": {
                            "type": "string",
                            "description": "Brief rationale: which constraints this finding matches",
                        },
                    },
                    "required": ["item", "source"],
                },
            },
            "confidence": {
                "type": "string",
                "enum": ["high", "medium", "low"],
                "description": "How confident are you in these findings?",
            },
        },
        "required": ["summary"],
    },
}


# =============================================================================
# Tool Executor
# =============================================================================

@dataclass
class ToolResult:
    """Result from a tool execution."""
    output: str
    metadata: Dict[str, Any]
    title: Optional[str] = None


class ToolExecutor:
    """Executes tools against the session store."""
    
    def __init__(self, store: ArtifactStore):
        self.store = store
        self._session_cache: Dict[str, List[str]] = {}
    
    async def execute(self, tool_name: str, args: Dict[str, Any]) -> ToolResult:
        """Execute a tool and return formatted result."""
        if tool_name == "search":
            return await self._search(
                args.get("pattern", ""),
                args.get("limit", 100),
                after=args.get("after"),
                before=args.get("before"),
            )
        elif tool_name == "search_rg":
            return await self._search_rg(
                args.get("pattern", ""),
                args.get("limit", 100),
                after=args.get("after"),
                before=args.get("before"),
            )
        elif tool_name == "read":
            return await self._read(
                args.get("session_id", ""),
                args.get("offset", 0),
                args.get("limit", 200),
            )
        elif tool_name == "find":
            return await self._find(
                args.get("pattern", ""),
                args.get("limit", 50),
            )
        elif tool_name == "list":
            return await self._list(args.get("limit", 600))  # Bumped for LongMemEval_M (500 sessions)
        else:
            return ToolResult(
                output=f"Unknown tool: {tool_name}",
                metadata={"error": True},
            )
    
    async def _get_session_lines(self, session_id: str) -> List[str]:
        """Get session lines with caching."""
        if session_id not in self._session_cache:
            lines = await self.store.read_session_lines_async(session_id)
            self._session_cache[session_id] = lines
        return self._session_cache[session_id]
    
    async def _search(self, pattern: str, limit: int, after: str = None, before: str = None) -> ToolResult:
        """Search across all sessions - prefer ripgrep backend."""
        result = await self._search_rg(pattern, limit, after=after, before=before)
        if result.metadata.get("backend") == "python_fallback":
            return result
        return result

    async def _search_python(self, pattern: str, limit: int, after: str = None, before: str = None) -> ToolResult:
        """Search across all sessions - like grep, with dates."""
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error as e:
            return ToolResult(
                output=f"Invalid regex pattern: {e}",
                metadata={"error": True},
            )

        sessions = await self.store.list_sessions_async()
        matches = []
        sessions_with_matches = {}  # session_id -> date
        # Pre-fetch dates for filtering if date range specified
        _date_cache: Dict[str, str] = {}

        for session_id in sessions:
            # Date-range filtering: skip sessions outside the requested range
            # Dates may have time suffixes like "2023/05/20 (Sat) 03:38", so use
            # startswith for boundary inclusion.
            if after or before:
                if session_id not in _date_cache:
                    meta = await self.store.get_session_metadata_async(session_id)
                    _date_cache[session_id] = meta.get("date", "")
                session_date = _date_cache[session_id]
                if not session_date:
                    continue  # Skip sessions with no date when filtering by date
                if after and not session_date.startswith(after) and session_date < after:
                    continue
                if before and not session_date.startswith(before) and session_date > before:
                    continue

            lines = await self._get_session_lines(session_id)
            
            for idx, line in enumerate(lines, start=1):
                try:
                    data = json.loads(line)
                    role = data.get("role", "")
                    content = data.get("content", "")
                    text = f"{role}: {content}"
                except:
                    text = line
                
                if regex.search(text):
                    # Get context around match
                    match_obj = regex.search(text)
                    start = max(0, match_obj.start() - 100)
                    end = min(len(text), match_obj.end() + 100)
                    context = text[start:end]
                    if start > 0:
                        context = "..." + context
                    if end < len(text):
                        context = context + "..."
                    
                    # Get session date if not already fetched
                    if session_id not in sessions_with_matches:
                        meta = await self.store.get_session_metadata_async(session_id)
                        sessions_with_matches[session_id] = meta.get("date", "")
                    
                    matches.append({
                        "session_id": session_id,
                        "line": idx,
                        "context": context,
                        "date": sessions_with_matches[session_id],
                    })
                    
                    if len(matches) >= limit:
                        break
            
            if len(matches) >= limit:
                break
        
        if not matches:
            return ToolResult(
                output="No matches found",
                metadata={"matches": 0, "sessions": 0, "truncated": False},
                title=pattern,
            )
        
        # Sort matches by date (newest first) - OpenCode pattern
        def get_date(m):
            d = m.get("date", "")
            return d if d else "0000/00/00"
        matches.sort(key=get_date, reverse=True)
        
        # Format output grouped by session with dates
        output_lines = [f"Found {len(matches)} matches in {len(sessions_with_matches)} sessions (sorted by date, newest first)"]
        output_lines.append("")
        
        current_session = None
        for match in matches:
            if match["session_id"] != current_session:
                if current_session:
                    output_lines.append("")
                current_session = match["session_id"]
                date_str = f" ({match['date']})" if match["date"] else ""
                output_lines.append(f"{match['session_id']}{date_str}:")
            
            output_lines.append(f"  Line {match['line']}: {match['context']}")
        
        truncated = len(matches) >= limit
        if truncated:
            output_lines.append("")
            output_lines.append("(Results truncated. Try a more specific pattern.)")
        
        # Build lines_by_session so downstream can use targeted reads
        lines_by_session: Dict[str, List[int]] = {}
        for m in matches:
            lines_by_session.setdefault(m["session_id"], []).append(m["line"])
        
        return ToolResult(
            output="\n".join(output_lines),
            metadata={
                "matches": len(matches),
                "sessions": list(sessions_with_matches.keys()),
                "truncated": truncated,
                "backend": "python",
                "lines_by_session": lines_by_session,
            },
            title=pattern,
        )

    async def _search_rg(self, pattern: str, limit: int, after: str = None, before: str = None) -> ToolResult:
        """Fast search using ripgrep over JSONL session files."""
        if not pattern:
            return ToolResult(
                output="Pattern is required",
                metadata={"error": True},
            )

        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error as e:
            return ToolResult(
                output=f"Invalid regex pattern: {e}",
                metadata={"error": True},
            )

        sessions_dir = str(self.store.sessions_dir)
        args = [
            "rg",
            "-nH",
            "-i",  # Case-insensitive to match Python's re.IGNORECASE
            "--no-messages",
            "--field-match-separator=|",
            "--regexp",
            pattern,
            sessions_dir,
        ]

        try:
            proc = await asyncio.create_subprocess_exec(
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError:
            # Fallback to Python search if rg is not available
            result = await self._search_python(pattern, limit, after=after, before=before)
            result.metadata["backend"] = "python_fallback"
            return result

        stdout, stderr = await proc.communicate()
        output = stdout.decode("utf-8", errors="replace")
        error_output = stderr.decode("utf-8", errors="replace")

        # Exit codes: 0 = matches found, 1 = no matches, 2 = errors (may still have output)
        if proc.returncode == 1 or (proc.returncode == 2 and not output.strip()):
            return ToolResult(
                output="No matches found",
                metadata={"matches": 0, "sessions": 0, "truncated": False, "backend": "rg"},
                title=pattern,
            )
        if proc.returncode not in (0, 2):
            return ToolResult(
                output=f"ripgrep failed: {error_output.strip() or 'unknown error'}",
                metadata={"error": True, "backend": "rg"},
            )

        matches = []
        sessions_with_matches: Dict[str, str] = {}

        for line in output.splitlines():
            if not line:
                continue
            # Format: file|line|text
            parts = line.split("|", 2)
            if len(parts) < 3:
                continue
            file_path, line_num_str, line_text = parts
            try:
                line_num = int(line_num_str)
            except ValueError:
                continue

            session_id = Path(file_path).stem

            # Build display text and context around match
            display_text = line_text
            try:
                data = json.loads(line_text)
                role = data.get("role", "")
                content = data.get("content", "")
                display_text = f"{role}: {content}"
            except Exception:
                pass

            match_obj = regex.search(display_text) or regex.search(line_text)
            if not match_obj:
                # rg matched raw JSON; keep a short preview for context
                context = display_text[:200] + ("..." if len(display_text) > 200 else "")
            else:
                start = max(0, match_obj.start() - 100)
                end = min(len(display_text), match_obj.end() + 100)
                context = display_text[start:end]
                if start > 0:
                    context = "..." + context
                if end < len(display_text):
                    context = context + "..."

            if session_id not in sessions_with_matches:
                meta = await self.store.get_session_metadata_async(session_id)
                sessions_with_matches[session_id] = meta.get("date", "")

            # Date-range filtering: skip matches from sessions outside the range
            # Dates may have time suffixes like "2023/05/20 (Sat) 03:38", so use
            # startswith for boundary inclusion: a date starting with "2023/05/20"
            # should match both after="2023/05/20" and before="2023/05/20".
            if after or before:
                session_date = sessions_with_matches[session_id]
                if not session_date:
                    continue  # Skip sessions with no date when filtering
                if after and not session_date.startswith(after) and session_date < after:
                    continue
                if before and not session_date.startswith(before) and session_date > before:
                    continue

            matches.append(
                {
                    "session_id": session_id,
                    "line": line_num,
                    "context": context,
                    "date": sessions_with_matches[session_id],
                }
            )

            if len(matches) >= limit:
                break

        if not matches:
            return ToolResult(
                output="No matches found",
                metadata={"matches": 0, "sessions": 0, "truncated": False, "backend": "rg"},
                title=pattern,
            )

        def get_date(m):
            d = m.get("date", "")
            return d if d else "0000/00/00"

        matches.sort(key=get_date, reverse=True)

        output_lines = [
            f"Found {len(matches)} matches in {len(sessions_with_matches)} sessions (sorted by date, newest first)"
        ]
        output_lines.append("")

        current_session = None
        for match in matches:
            if match["session_id"] != current_session:
                if current_session:
                    output_lines.append("")
                current_session = match["session_id"]
                date_str = f" ({match['date']})" if match["date"] else ""
                output_lines.append(f"{match['session_id']}{date_str}:")
            output_lines.append(f"  Line {match['line']}: {match['context']}")

        truncated = len(matches) >= limit
        if truncated:
            output_lines.append("")
            output_lines.append("(Results truncated. Try a more specific pattern.)")

        # Build lines_by_session so downstream can use targeted reads
        lines_by_session: Dict[str, List[int]] = {}
        for m in matches:
            lines_by_session.setdefault(m["session_id"], []).append(m["line"])

        return ToolResult(
            output="\n".join(output_lines),
            metadata={
                "matches": len(matches),
                "sessions": list(sessions_with_matches.keys()),
                "truncated": truncated,
                "backend": "rg",
                "lines_by_session": lines_by_session,
            },
            title=pattern,
        )
    
    async def _read(self, session_id: str, offset: int, limit: int) -> ToolResult:
        """Read session content - like reading a file, with date header."""
        lines = await self._get_session_lines(session_id)
        
        if not lines:
            return ToolResult(
                output=f"Session not found: {session_id}",
                metadata={"error": True},
            )
        
        # Get session date
        meta = await self.store.get_session_metadata_async(session_id)
        date = meta.get("date", "")
        
        # Parse and format lines with line numbers
        output_lines = ["<session>"]
        if date:
            output_lines.append(f"Session date: {date}")
            output_lines.append("")
        
        end_idx = min(len(lines), offset + limit)
        for idx in range(offset, end_idx):
            line = lines[idx]
            try:
                data = json.loads(line)
                role = data.get("role", "unknown")
                content = data.get("content", "")
                # Truncate very long content
                if len(content) > 2000:
                    content = content[:2000] + "..."
                formatted = f"{role}: {content}"
            except:
                formatted = line
            
            line_num = str(idx + 1).zfill(5)
            output_lines.append(f"{line_num}| {formatted}")
        
        # Add footer
        has_more = len(lines) > end_idx
        if has_more:
            output_lines.append("")
            output_lines.append(f"(Session has {len(lines)} total lines. Showing {offset+1}-{end_idx}. Use offset to read more.)")
        else:
            output_lines.append("")
            output_lines.append(f"(End of session - {len(lines)} total lines)")
        
        output_lines.append("</session>")
        
        return ToolResult(
            output="\n".join(output_lines),
            metadata={
                "total_lines": len(lines),
                "showing": end_idx - offset,
                "truncated": has_more,
                "date": date,
            },
            title=session_id,
        )
    
    async def _find(self, pattern: str, limit: int) -> ToolResult:
        """Find sessions by pattern - like glob."""
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error as e:
            return ToolResult(
                output=f"Invalid regex pattern: {e}",
                metadata={"error": True},
            )
        
        sessions = await self.store.list_sessions_async()
        matches = []
        
        for session_id in sessions:
            # Check if pattern matches session ID
            id_match = regex.search(session_id)
            
            # Also check first user message
            first_msg_match = False
            first_msg_preview = ""
            lines = await self._get_session_lines(session_id)
            
            for line in lines[:5]:  # Check first few messages
                try:
                    data = json.loads(line)
                    if data.get("role") == "user":
                        content = data.get("content", "")
                        first_msg_preview = content[:100]
                        if regex.search(content):
                            first_msg_match = True
                        break
                except:
                    pass
            
            if id_match or first_msg_match:
                matches.append({
                    "id": session_id,
                    "messages": len(lines),
                    "preview": first_msg_preview,
                    "match_in": "id" if id_match else "content",
                })
            
            if len(matches) >= limit:
                break
        
        if not matches:
            return ToolResult(
                output="No sessions found matching pattern",
                metadata={"count": 0, "truncated": False},
                title=pattern,
            )
        
        output_lines = [f"Found {len(matches)} sessions matching '{pattern}'"]
        output_lines.append("")
        
        for m in matches:
            output_lines.append(f"{m['id']} ({m['messages']} msgs)")
            if m['preview']:
                output_lines.append(f"  Preview: {m['preview']}...")
        
        truncated = len(matches) >= limit
        if truncated:
            output_lines.append("")
            output_lines.append("(Results truncated.)")
        
        return ToolResult(
            output="\n".join(output_lines),
            metadata={
                "count": len(matches),
                "sessions": [m["id"] for m in matches],
                "truncated": truncated,
            },
            title=pattern,
        )
    
    async def _list(self, limit: int) -> ToolResult:
        """List all sessions with dates - like ls."""
        all_sessions = await self.store.get_all_sessions_with_metadata_async()
        total = len(all_sessions)
        
        # Sort by date (most recent first) if dates are available
        def get_date(s):
            date = s.get("metadata", {}).get("date", "")
            return date if date else "0000/00/00"
        
        all_sessions.sort(key=get_date, reverse=True)
        sessions = all_sessions[:limit]
        
        output_lines = [f"Total sessions: {total}"]
        if total > limit:
            output_lines[0] += f" (showing first {limit})"
        output_lines.append("")
        
        for s in sessions:
            sid = s["session_id"]
            count = s["line_count"]
            date = s.get("metadata", {}).get("date", "")
            if date:
                output_lines.append(f"{sid} | {date} | {count} messages")
            else:
                output_lines.append(f"{sid} | {count} messages")
        
        return ToolResult(
            output="\n".join(output_lines),
            metadata={"total": total, "showing": len(sessions)},
        )


def get_all_tools() -> List[Dict[str, Any]]:
    """Get all available tools."""
    return [TOOL_SEARCH, TOOL_SEARCH_RG, TOOL_READ, TOOL_FIND, TOOL_LIST, TOOL_DONE]


def get_explore_tools() -> List[Dict[str, Any]]:
    """Tools for explore agent - search and find."""
    return [TOOL_SEARCH, TOOL_SEARCH_RG, TOOL_FIND, TOOL_LIST, TOOL_DONE]


def get_search_tools() -> List[Dict[str, Any]]:
    """Tools for search/read agent - focused reading."""
    return [TOOL_READ, TOOL_SEARCH, TOOL_SEARCH_RG, TOOL_DONE]


def get_verify_tools() -> List[Dict[str, Any]]:
    """Tools for verify agent - all tools."""
    return [TOOL_SEARCH, TOOL_SEARCH_RG, TOOL_READ, TOOL_FIND, TOOL_DONE]
