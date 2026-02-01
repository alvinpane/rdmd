"""
Pydantic models for the DMD2 agent.

Based on Hindsight's reflect/models.py, adapted for file-based session tools.
Includes models for both single-agent and orchestrator architectures.
"""

from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from enum import Enum


@dataclass
class ToolCall:
    """A single tool call made during agent execution."""
    
    tool: str
    input: dict
    output: dict
    duration_ms: int
    iteration: int = 0


@dataclass
class LLMCall:
    """A single LLM call made during agent execution."""
    
    scope: str
    duration_ms: int


@dataclass
class LLMToolCall:
    """A tool call returned by the LLM."""
    
    id: str
    name: str
    arguments: dict


@dataclass
class LLMUsage:
    """Token usage from an LLM call."""
    
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class LLMToolCallResult:
    """Result from an LLM call that may include tool calls."""
    
    content: str
    tool_calls: List[LLMToolCall] = field(default_factory=list)
    usage: Optional[LLMUsage] = None


@dataclass
class DMDAgentResult:
    """Result from the DMD agent (works for both architectures)."""
    
    text: str
    iterations: int = 0
    tools_called: int = 0
    tool_trace: List[ToolCall] = field(default_factory=list)
    llm_trace: List[LLMCall] = field(default_factory=list)
    used_session_ids: List[str] = field(default_factory=list)
    error: Optional[str] = None
    # Orchestrator-specific fields
    subagent_count: int = 0
    architecture: str = "single"  # "single" or "orchestrator"
    # Token and latency tracking
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0
    
    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "iterations": self.iterations,
            "tools_called": self.tools_called,
            "tool_trace": [
                {
                    "tool": t.tool,
                    "input": t.input,
                    "output": t.output,
                    "duration_ms": t.duration_ms,
                    "iteration": t.iteration,
                }
                for t in self.tool_trace
            ],
            "llm_trace": [
                {"scope": c.scope, "duration_ms": c.duration_ms}
                for c in self.llm_trace
            ],
            "used_session_ids": self.used_session_ids,
            "error": self.error,
            "subagent_count": self.subagent_count,
            "architecture": self.architecture,
            "total_tokens": self.total_tokens,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "latency_ms": self.latency_ms,
        }


# =============================================================================
# Orchestrator-Specific Models (re-exported from subagent for convenience)
# =============================================================================

# Note: SubAgentType, SubAgentResult, SubAgentFinding are defined in subagent.py
# Import them here for convenient access:
#   from models import SubAgentType, SubAgentResult, SubAgentFinding
# This avoids circular imports while providing a single import point.

def get_subagent_models():
    """
    Lazy import of subagent models to avoid circular imports.
    
    Returns:
        Tuple of (SubAgentType, SubAgentResult, SubAgentFinding)
    """
    from subagent import SubAgentType, SubAgentResult, SubAgentFinding
    return SubAgentType, SubAgentResult, SubAgentFinding


@dataclass
class OrchestratorMetrics:
    """Metrics for orchestrator execution."""
    
    total_iterations: int = 0
    subagents_spawned: int = 0
    parallel_batches: int = 0
    total_findings: int = 0
    sessions_touched: int = 0
    doom_loops_detected: int = 0
    forced_synthesis: bool = False
    total_duration_ms: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_iterations": self.total_iterations,
            "subagents_spawned": self.subagents_spawned,
            "parallel_batches": self.parallel_batches,
            "total_findings": self.total_findings,
            "sessions_touched": self.sessions_touched,
            "doom_loops_detected": self.doom_loops_detected,
            "forced_synthesis": self.forced_synthesis,
            "total_duration_ms": self.total_duration_ms,
        }
