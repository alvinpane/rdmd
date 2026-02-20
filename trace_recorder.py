"""
RDMD Trace Recorder — append-only event logger and artifact writer.

Writes to:
  data/rdmd_traces/<run_id>/trace_events.jsonl
  data/rdmd_traces/<run_id>/state_snapshots/step_<n>.json
  data/rdmd_traces/<run_id>/prompts/step_<n>_<role>.txt
  data/rdmd_traces/<run_id>/code/step_<n>.py
  data/rdmd_traces/<run_id>/summary.json
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from trace_schema import TraceEvent
from state_model import RunState


class TraceRecorder:
    """Append-only trace recorder for a single run."""

    def __init__(self, run_id: str, base_dir: str = "data/rdmd_traces"):
        self.run_id = run_id
        self.run_dir = Path(base_dir) / run_id
        self._events: List[TraceEvent] = []
        self._step = 0
        self._ensure_dirs()

    def _ensure_dirs(self):
        for subdir in ["state_snapshots", "prompts", "code", "io"]:
            (self.run_dir / subdir).mkdir(parents=True, exist_ok=True)

    # ---- Event logging ----

    def record(self, event: TraceEvent) -> None:
        """Append event to in-memory list and flush to JSONL."""
        event.run_id = self.run_id
        self._events.append(event)

        jsonl_path = self.run_dir / "trace_events.jsonl"
        with open(jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event.to_dict(), default=str) + "\n")

    def next_step(self) -> int:
        """Increment and return the step counter."""
        self._step += 1
        return self._step

    @property
    def current_step(self) -> int:
        return self._step

    # ---- Artifact writing ----

    def save_state_snapshot(self, step: int, state: RunState) -> str:
        path = self.run_dir / "state_snapshots" / f"step_{step}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(state.to_dict(), f, indent=2, default=str)
        return str(path)

    def save_prompt(self, step: int, role: str, content: str) -> str:
        path = self.run_dir / "prompts" / f"step_{step}_{role}.txt"
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return str(path)

    def save_code(self, step: int, code: str) -> str:
        path = self.run_dir / "code" / f"step_{step}.py"
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
        return str(path)

    def save_tool_io(self, step: int, tool_name: str, data: Dict[str, Any]) -> str:
        path = self.run_dir / "io" / f"tool_{step}_{tool_name}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)
        return str(path)

    def save_summary(self, summary: Dict[str, Any]) -> str:
        path = self.run_dir / "summary.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, default=str)
        return str(path)

    # ---- Query ----

    @property
    def events(self) -> List[TraceEvent]:
        return list(self._events)

    @property
    def event_count(self) -> int:
        return len(self._events)

    def events_of_type(self, event_type: str) -> List[TraceEvent]:
        return [e for e in self._events if e.event_type == event_type]
