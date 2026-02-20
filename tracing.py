"""
Tracing and logging for DMD2 agent execution.

Provides detailed visibility into:
- Tool calls with arguments and responses
- Sub-agent spawning and results
- Timing and latency for each step
- Full search patterns tried
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from pathlib import Path


class EventType(Enum):
    """Types of trace events."""
    ORCHESTRATOR_START = "orchestrator_start"
    ORCHESTRATOR_ITERATION = "orchestrator_iteration"
    ORCHESTRATOR_LLM_CALL = "orchestrator_llm_call"
    ORCHESTRATOR_END = "orchestrator_end"
    
    SUBAGENT_START = "subagent_start"
    SUBAGENT_ITERATION = "subagent_iteration"
    SUBAGENT_TOOL_CALL = "subagent_tool_call"
    SUBAGENT_TOOL_RESULT = "subagent_tool_result"
    SUBAGENT_LLM_CALL = "subagent_llm_call"
    SUBAGENT_END = "subagent_end"
    
    TASK_SPAWN = "task_spawn"
    TASK_COMPLETE = "task_complete"
    
    ERROR = "error"


@dataclass
class TraceEvent:
    """A single trace event."""
    event_type: EventType
    timestamp: float
    duration_ms: Optional[float] = None
    data: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.event_type.value,
            "timestamp": self.timestamp,
            "time_str": datetime.fromtimestamp(self.timestamp).isoformat(),
            "duration_ms": self.duration_ms,
            **self.data,
        }


@dataclass
class ToolTrace:
    """Trace of a single tool call."""
    tool_name: str
    arguments: Dict[str, Any]
    start_time: float
    end_time: Optional[float] = None
    result_preview: Optional[str] = None
    result_metadata: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    
    @property
    def duration_ms(self) -> Optional[float]:
        if self.end_time is None:
            return None
        return (self.end_time - self.start_time) * 1000
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool": self.tool_name,
            "arguments": self.arguments,
            "duration_ms": self.duration_ms,
            "result_preview": self.result_preview,
            "result_metadata": self.result_metadata,
            "error": self.error,
        }


@dataclass
class SubAgentTrace:
    """Trace of a sub-agent execution."""
    agent_type: str
    prompt: str
    thoroughness: str
    start_time: float
    end_time: Optional[float] = None
    iterations: int = 0
    tool_calls: List[ToolTrace] = field(default_factory=list)
    summary: Optional[str] = None
    findings_count: int = 0
    findings: List[Dict[str, Any]] = field(default_factory=list)
    sessions_touched: List[str] = field(default_factory=list)
    error: Optional[str] = None
    
    @property
    def duration_ms(self) -> Optional[float]:
        if self.end_time is None:
            return None
        return (self.end_time - self.start_time) * 1000
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_type": self.agent_type,
            "prompt": self.prompt[:200] + "..." if len(self.prompt) > 200 else self.prompt,
            "thoroughness": self.thoroughness,
            "duration_ms": self.duration_ms,
            "iterations": self.iterations,
            "tool_calls": [t.to_dict() for t in self.tool_calls],
            "summary": self.summary,
            "findings_count": self.findings_count,
            "findings": self.findings,
            "sessions_touched": self.sessions_touched,
            "error": self.error,
        }


class Tracer:
    """
    Tracer for DMD2 agent execution.
    
    Usage:
        tracer = Tracer(query="What are my hobbies?")
        
        # In orchestrator
        tracer.orchestrator_start()
        tracer.orchestrator_iteration(1)
        
        # When spawning sub-agent
        sub_trace = tracer.subagent_start("explore", "search for hobbies", "medium")
        
        # In sub-agent, for each tool call
        tool_trace = tracer.tool_start(sub_trace, "search", {"pattern": "hobby"})
        # ... execute tool ...
        tracer.tool_end(tool_trace, result_preview="Found 5 matches", metadata={"matches": 5})
        
        # When sub-agent completes
        tracer.subagent_end(sub_trace, summary="Found hiking, photography", findings_count=2)
        
        # When orchestrator completes
        tracer.orchestrator_end(answer="Your hobbies are...")
        
        # Get full trace
        trace_data = tracer.to_dict()
        tracer.save("trace_output.json")
    """
    
    def __init__(self, query: str, trace_id: Optional[str] = None):
        self.query = query
        self.trace_id = trace_id or f"trace_{int(time.time() * 1000)}"
        self.start_time = time.time()
        self.end_time: Optional[float] = None
        
        self.events: List[TraceEvent] = []
        self.subagent_traces: List[SubAgentTrace] = []
        self.orchestrator_iterations: int = 0
        self.answer: Optional[str] = None
        self.error: Optional[str] = None
        
        # Search pattern tracking
        self.all_search_patterns: List[Dict[str, Any]] = []
        self.all_sessions_read: List[str] = []
    
    def _add_event(self, event_type: EventType, duration_ms: Optional[float] = None, **data):
        """Add a trace event."""
        self.events.append(TraceEvent(
            event_type=event_type,
            timestamp=time.time(),
            duration_ms=duration_ms,
            data=data,
        ))
    
    # =========================================================================
    # Orchestrator tracing
    # =========================================================================
    
    def orchestrator_start(self):
        """Record orchestrator start."""
        self._add_event(EventType.ORCHESTRATOR_START, query=self.query)
    
    def orchestrator_iteration(self, iteration: int, llm_response_preview: Optional[str] = None):
        """Record an orchestrator iteration."""
        self.orchestrator_iterations = iteration
        self._add_event(
            EventType.ORCHESTRATOR_ITERATION,
            iteration=iteration,
            llm_response_preview=llm_response_preview,
        )
    
    def orchestrator_llm_call(self, duration_ms: float, tool_calls: List[str]):
        """Record an orchestrator LLM call."""
        self._add_event(
            EventType.ORCHESTRATOR_LLM_CALL,
            duration_ms=duration_ms,
            tool_calls=tool_calls,
        )
    
    def orchestrator_end(self, answer: str, evidence: Optional[List[str]] = None):
        """Record orchestrator completion."""
        self.end_time = time.time()
        self.answer = answer
        self._add_event(
            EventType.ORCHESTRATOR_END,
            duration_ms=(self.end_time - self.start_time) * 1000,
            answer=answer[:500] + "..." if len(answer) > 500 else answer,
            evidence=evidence,
            total_iterations=self.orchestrator_iterations,
            total_subagents=len(self.subagent_traces),
        )
    
    # =========================================================================
    # Sub-agent tracing
    # =========================================================================
    
    def subagent_start(self, agent_type: str, prompt: str, thoroughness: str) -> SubAgentTrace:
        """Start tracing a sub-agent."""
        trace = SubAgentTrace(
            agent_type=agent_type,
            prompt=prompt,
            thoroughness=thoroughness,
            start_time=time.time(),
        )
        self.subagent_traces.append(trace)
        self._add_event(
            EventType.SUBAGENT_START,
            agent_type=agent_type,
            prompt=prompt[:200] + "..." if len(prompt) > 200 else prompt,
            thoroughness=thoroughness,
        )
        return trace
    
    def subagent_iteration(self, trace: SubAgentTrace, iteration: int):
        """Record a sub-agent iteration."""
        trace.iterations = iteration
        self._add_event(
            EventType.SUBAGENT_ITERATION,
            agent_type=trace.agent_type,
            iteration=iteration,
        )
    
    def subagent_end(
        self,
        trace: SubAgentTrace,
        summary: Optional[str] = None,
        findings_count: int = 0,
        findings: Optional[List[Dict[str, Any]]] = None,
        sessions_touched: Optional[List[str]] = None,
        error: Optional[str] = None,
    ):
        """Record sub-agent completion."""
        trace.end_time = time.time()
        trace.summary = summary
        trace.findings_count = findings_count
        trace.findings = findings or []
        trace.sessions_touched = sessions_touched or []
        trace.error = error
        
        # Track all sessions
        self.all_sessions_read.extend(trace.sessions_touched)
        
        self._add_event(
            EventType.SUBAGENT_END,
            duration_ms=trace.duration_ms,
            agent_type=trace.agent_type,
            iterations=trace.iterations,
            tool_calls_count=len(trace.tool_calls),
            findings_count=findings_count,
            sessions_touched=sessions_touched,
            error=error,
        )
    
    # =========================================================================
    # Tool tracing
    # =========================================================================
    
    def tool_start(self, subagent_trace: SubAgentTrace, tool_name: str, arguments: Dict[str, Any]) -> ToolTrace:
        """Start tracing a tool call."""
        tool_trace = ToolTrace(
            tool_name=tool_name,
            arguments=arguments,
            start_time=time.time(),
        )
        subagent_trace.tool_calls.append(tool_trace)
        
        # Track search patterns
        if tool_name == "search" and "pattern" in arguments:
            self.all_search_patterns.append({
                "pattern": arguments["pattern"],
                "agent_type": subagent_trace.agent_type,
                "timestamp": time.time(),
            })
        
        self._add_event(
            EventType.SUBAGENT_TOOL_CALL,
            agent_type=subagent_trace.agent_type,
            tool=tool_name,
            arguments=arguments,
        )
        return tool_trace
    
    def tool_end(
        self,
        tool_trace: ToolTrace,
        result_preview: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ):
        """Record tool completion."""
        tool_trace.end_time = time.time()
        tool_trace.result_preview = result_preview
        tool_trace.result_metadata = metadata
        tool_trace.error = error
        
        self._add_event(
            EventType.SUBAGENT_TOOL_RESULT,
            tool=tool_trace.tool_name,
            duration_ms=tool_trace.duration_ms,
            result_preview=result_preview[:300] + "..." if result_preview and len(result_preview) > 300 else result_preview,
            metadata=metadata,
            error=error,
        )
    
    # =========================================================================
    # Output
    # =========================================================================
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert trace to dictionary."""
        return {
            "trace_id": self.trace_id,
            "query": self.query,
            "start_time": datetime.fromtimestamp(self.start_time).isoformat(),
            "end_time": datetime.fromtimestamp(self.end_time).isoformat() if self.end_time else None,
            "total_duration_ms": (self.end_time - self.start_time) * 1000 if self.end_time else None,
            "answer": self.answer,
            "error": self.error,
            
            "summary": {
                "orchestrator_iterations": self.orchestrator_iterations,
                "subagents_spawned": len(self.subagent_traces),
                "total_tool_calls": sum(len(s.tool_calls) for s in self.subagent_traces),
                "unique_sessions_touched": list(set(self.all_sessions_read)),
                "search_patterns_tried": [p["pattern"] for p in self.all_search_patterns],
            },
            
            "subagent_traces": [s.to_dict() for s in self.subagent_traces],
            "events": [e.to_dict() for e in self.events],
        }
    
    def save(self, filepath: str):
        """Save trace to JSON file."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
    
    def print_summary(self):
        """Print a human-readable summary."""
        print(f"\n{'='*60}")
        print(f"TRACE SUMMARY: {self.trace_id}")
        print(f"{'='*60}")
        print(f"Query: {self.query[:100]}...")
        print(f"Duration: {(self.end_time - self.start_time) * 1000:.0f}ms" if self.end_time else "In progress")
        print(f"Orchestrator iterations: {self.orchestrator_iterations}")
        print(f"Sub-agents spawned: {len(self.subagent_traces)}")
        
        print(f"\n--- Search Patterns Tried ({len(self.all_search_patterns)}) ---")
        for p in self.all_search_patterns:
            print(f"  [{p['agent_type']}] {p['pattern']}")
        
        print(f"\n--- Sub-Agent Details ---")
        for i, sa in enumerate(self.subagent_traces):
            print(f"\n  [{i+1}] {sa.agent_type.upper()} ({sa.thoroughness})")
            print(f"      Prompt: {sa.prompt[:80]}...")
            print(f"      Duration: {sa.duration_ms:.0f}ms" if sa.duration_ms else "      In progress")
            print(f"      Iterations: {sa.iterations}")
            print(f"      Tool calls: {len(sa.tool_calls)}")
            for tc in sa.tool_calls:
                args_str = json.dumps(tc.arguments)[:60]
                print(f"        - {tc.tool}({args_str}...) -> {tc.duration_ms:.0f}ms" if tc.duration_ms else f"        - {tc.tool}({args_str})")
            print(f"      Findings: {sa.findings_count}")
            print(f"      Sessions: {sa.sessions_touched[:5]}{'...' if len(sa.sessions_touched) > 5 else ''}")
        
        print(f"\n--- Sessions Touched ({len(set(self.all_sessions_read))}) ---")
        for s in sorted(set(self.all_sessions_read))[:10]:
            print(f"  {s}")
        if len(set(self.all_sessions_read)) > 10:
            print(f"  ... and {len(set(self.all_sessions_read)) - 10} more")
        
        print(f"\n--- Answer ---")
        if self.answer:
            print(f"  {self.answer[:300]}...")
        print(f"{'='*60}\n")


# Global tracer for convenience (optional)
_current_tracer: Optional[Tracer] = None

def get_tracer() -> Optional[Tracer]:
    """Get the current global tracer."""
    return _current_tracer

def set_tracer(tracer: Optional[Tracer]):
    """Set the current global tracer."""
    global _current_tracer
    _current_tracer = tracer
