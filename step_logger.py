"""
Step logger for DMD2 evaluation.

Logs agent events to JSONL for debugging and analysis.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import aiofiles
    HAS_AIOFILES = True
except ImportError:
    HAS_AIOFILES = False


class StepLogger:
    """
    Logs evaluation steps to a JSONL file.
    
    Events:
    - question_start: New question being evaluated
    - tool_execution: Tool call made by agent
    - step: Generic step event
    - error: Error occurred
    - final_answer: Agent's final answer
    - question_end: Evaluation result
    """
    
    def __init__(self, run_id: str = None, output_dir: str = "data/outputs"):
        self.run_id = run_id or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.trace_file = self.output_dir / "trace_steps.jsonl"
        self._current_question_id: Optional[str] = None
    
    def _write(self, payload: Dict[str, Any]) -> None:
        """Write event to trace file (sync)."""
        payload["timestamp"] = datetime.now().isoformat()
        payload["run_id"] = self.run_id
        if self._current_question_id:
            payload["question_id"] = self._current_question_id
        
        with open(self.trace_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, default=str) + "\n")
    
    async def _write_async(self, payload: Dict[str, Any]) -> None:
        """Write event to trace file (async)."""
        if not HAS_AIOFILES:
            self._write(payload)
            return
        
        payload["timestamp"] = datetime.now().isoformat()
        payload["run_id"] = self.run_id
        if self._current_question_id:
            payload["question_id"] = self._current_question_id
        
        async with aiofiles.open(self.trace_file, "a", encoding="utf-8") as f:
            await f.write(json.dumps(payload, default=str) + "\n")
    
    def clear_trace_file(self) -> None:
        """Clear the trace file."""
        with open(self.trace_file, "w", encoding="utf-8") as f:
            pass
    
    def start_question(
        self,
        question_id: str,
        question: str,
        expected_answer: str,
        question_type: str,
    ) -> None:
        """Log start of question evaluation."""
        self._current_question_id = question_id
        self._write({
            "event": "question_start",
            "question": question,
            "expected_answer": expected_answer,
            "question_type": question_type,
        })
    
    def log_tool_execution(self, **kwargs) -> None:
        """Log a tool execution."""
        self._write({
            "event": "tool_execution",
            **kwargs,
        })
    
    def log_step(self, event_type: str, data: Dict[str, Any]) -> None:
        """Log a generic step."""
        self._write({
            "event": event_type,
            **data,
        })
    
    def log_error(self, error: str) -> None:
        """Log an error."""
        self._write({
            "event": "error",
            "error": error,
        })
    
    def log_final_answer(self, answer: str, evidence_ids: List[str]) -> None:
        """Log the final answer."""
        self._write({
            "event": "final_answer",
            "answer": answer,
            "evidence_ids": evidence_ids,
        })
    
    def end_question(
        self,
        correct: bool,
        judge_correct: Optional[bool] = None,
        judge_rationale: str = "",
    ) -> None:
        """Log end of question evaluation."""
        self._write({
            "event": "question_end",
            "correct": correct,
            "judge_correct": judge_correct,
            "judge_rationale": judge_rationale,
        })
        self._current_question_id = None
    
    def save_summary(self) -> str:
        """Save a summary file and return its path."""
        summary_path = self.output_dir / f"summary_{self.run_id}.json"
        summary = {
            "run_id": self.run_id,
            "trace_file": str(self.trace_file),
            "completed_at": datetime.now().isoformat(),
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        return str(summary_path)


class InstrumentedHarness:
    """
    Wrapper that logs harness calls for evaluation.
    """
    
    def __init__(self, harness, logger: StepLogger):
        self.harness = harness
        self.logger = logger
    
    def query(self, question: str) -> str:
        """Query and log messages."""
        answer = self.harness.query(question)
        
        try:
            state = self.harness.get_state()
            for idx, msg in enumerate(state.get("messages", [])):
                self.logger.log_step("message", {"index": idx, "message": msg})
            
            # Log result metadata if available
            if state.get("last_result"):
                result = state["last_result"]
                self.logger.log_step("agent_result", {
                    "iterations": result.get("iterations"),
                    "tools_called": result.get("tools_called"),
                    "used_session_ids": result.get("used_session_ids"),
                })
        except Exception:
            # Avoid breaking evaluation on logging failures
            pass
        
        return answer
    
    async def query_async(self, question: str) -> str:
        """Query and log messages (async)."""
        answer = await self.harness.query_async(question)
        
        try:
            state = self.harness.get_state()
            for idx, msg in enumerate(state.get("messages", [])):
                self.logger.log_step("message", {"index": idx, "message": msg})
        except Exception:
            pass
        
        return answer
    
    def get_state(self) -> Dict[str, Any]:
        """Get harness state."""
        return self.harness.get_state()


def analyze_failures(trace_file: str) -> List[Dict[str, Any]]:
    """
    Analyze failures from trace file.
    
    Returns list of failure patterns with counts.
    """
    if not os.path.exists(trace_file):
        return []
    
    patterns: Dict[str, int] = {}
    failures: List[Dict[str, Any]] = []
    
    current_question = None
    current_events = []
    
    with open(trace_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            
            if event.get("event") == "question_start":
                current_question = event
                current_events = []
            elif event.get("event") == "question_end":
                if current_question and not event.get("correct"):
                    failures.append({
                        "question_id": event.get("question_id"),
                        "question": current_question.get("question"),
                        "expected": current_question.get("expected_answer"),
                        "events": current_events,
                    })
                current_question = None
                current_events = []
            else:
                current_events.append(event)
    
    # Analyze patterns
    for failure in failures:
        events = failure.get("events", [])
        tool_calls = [e for e in events if e.get("event") == "tool_execution"]
        
        if not tool_calls:
            pattern = "no_tool_calls"
        elif len(tool_calls) == 1:
            pattern = "single_tool_call"
        else:
            pattern = "multiple_tool_calls"
        
        patterns[pattern] = patterns.get(pattern, 0) + 1
    
    return [{"pattern": k, "count": v} for k, v in sorted(patterns.items(), key=lambda x: -x[1])]


def print_failure_analysis(patterns: List[Dict[str, Any]]) -> None:
    """Print failure analysis."""
    if not patterns:
        print("No failure patterns found.")
        return
    
    print("\n" + "=" * 50)
    print("FAILURE PATTERNS")
    print("=" * 50)
    for p in patterns:
        print(f"  {p['pattern']}: {p['count']}")
