"""
Task Tool for DMD2 Orchestrator.

The task tool allows the orchestrator to spawn sub-agents for parallel exploration.
Based on OpenCode's Task tool pattern.
"""

from __future__ import annotations

from typing import Any, Dict, List


# =============================================================================
# Task Tool Definition (for orchestrator)
# =============================================================================

TOOL_TASK = {
    "type": "function",
    "name": "task",
    "description": """Spawn a sub-agent to explore or read sessions.

## Sub-agent types - CHOOSE CAREFULLY!
- **explore**: Fast SEARCH across ALL sessions with regex - returns matching snippets (~100 chars)
  - Use for: finding WHICH sessions are relevant
  - CANNOT read full sessions - only returns snippets!
- **search**: Deep READER for specific sessions - reads FULL content and extracts facts
  - Use for: reading sessions that explore found to get COMPLETE information
  - HAS the `read` tool - can see entire session content
- verify: Gap checker - searches with NEW patterns to find missed items

## CRITICAL: Explore vs Search
- EXPLORE = SEARCH (finds sessions, returns snippets only)
- SEARCH = READ (reads full sessions, extracts exact values)

If explore found a relevant session but the snippet doesn't show the answer, you MUST spawn SEARCH to READ that session!

## Thoroughness levels
- quick (4 iterations): Simple questions, single fact lookup
- medium (7 iterations): Standard questions, multiple sessions
- thorough (12 iterations): Counts, temporal, multi-part questions

## Parallel execution
Call MULTIPLE task() tools in one response to run them simultaneously.

## When NOT to use task
- If you already have clear evidence, just call done() instead""",
    "parameters": {
        "type": "object",
        "properties": {
            "agent_type": {
                "type": "string",
                "enum": ["explore", "search", "verify"],
                "description": "Type of sub-agent to spawn",
            },
            "prompt": {
                "type": "string",
                "description": "Detailed task: what to search for, which sessions to read, or what gaps to check",
            },
            "thoroughness": {
                "type": "string",
                "enum": ["quick", "medium", "thorough"],
                "description": "How thorough: quick=4 iter, medium=7 iter, thorough=12 iter",
                "default": "medium",
            },
            "context": {
                "type": "object",
                "description": "Optional context: session IDs to focus on, previous findings to check",
            },
        },
        "required": ["agent_type", "prompt"],
    },
}


# =============================================================================
# Orchestrator Done Tool
# =============================================================================

TOOL_ORCHESTRATOR_DONE = {
    "type": "function",
    "name": "done",
    "description": "Provide your final answer. Use this when you have enough evidence from sub-agent summaries.",
    "parameters": {
        "type": "object",
        "properties": {
            "answer": {
                "type": "string",
                "description": "Your final answer to the question",
            },
            "evidence": {
                "type": "array",
                "description": "Session IDs that support your answer",
                "items": {"type": "string"},
            },
            "confidence": {
                "type": "string",
                "enum": ["high", "medium", "low"],
                "description": "How confident you are in this answer",
            },
        },
        "required": ["answer"],
    },
}


def get_orchestrator_tools() -> List[Dict[str, Any]]:
    """Get tools available to the orchestrator."""
    return [TOOL_TASK, TOOL_ORCHESTRATOR_DONE]


def thoroughness_to_iterations(thoroughness: str) -> int:
    """Convert thoroughness level to max iterations for sub-agent."""
    mapping = {
        "quick": 4,
        "medium": 7,
        "thorough": 12,
    }
    return mapping.get(thoroughness, 7)
