"""
RDMD Strategy Orchestrator — prose reasoning over state, producing structured plans.

The orchestrator is the detective: it reads the state summary, reasons about
what's missing/uncertain/contradictory, and outputs a structured prose plan
with required sections that the codegen model translates to executable Python.

Handoff format (structured prose, not rigid JSON):
  ## Phase: phase2|phase3|phase4|phase5|phase6
  ## Reasoning: (free-text detective reasoning — the valuable part)
  ## Intent: (one-line goal)
  ## Constraints: (filters, exclusions, safety limits)
  ## Selection Policy: (what to rank, how many to process)
  ## Expected Outputs: (state fields that must update)
  ## Stop Policy: (continue | evaluate_stop)
"""

from __future__ import annotations

import os
import re
import time
from typing import Any, Dict, Optional, TYPE_CHECKING

from state_ops import render_state_summary
from state_model import ReasoningNote
from trace_schema import orchestrator_decision, reasoning_note_added

if TYPE_CHECKING:
    from llm import OpenAIChatModel
    from state_model import RunState
    from trace_recorder import TraceRecorder


ORCHESTRATOR_SYSTEM_PROMPT = """You are the strategic planner for a memory retrieval system.

You receive a query and a structured state summary showing:
- What has been searched so far (coverage, search terms used)
- What entities have been discovered (with confidence scores)
- What is uncertain or conflicted

Your job is to decide WHAT to do next — not HOW to do it (code handles that).

## Life Credits (Survival Signal)
This run has an engine-enforced life budget (`Life credits`) shown in the state summary.

- Every action spends life credits. If credits hit zero, the run **dies immediately**.
- Credits can only be earned back via engine-verifiable progress (validated evidence with exact
  line numbers matching canonical session text).
- A wrong or unsupported final answer is also fatal.

### Action costs (credits per call)
| Action            | Cost  | Notes                                  |
|-------------------|-------|----------------------------------------|
| search            | 2/cycle | Flat fee per cycle; unlimited searches within a cycle |
| read              | 3     | Read a session's content               |
| find              | 1     | Find sessions by ID/pattern            |
| list_sessions     | 1     | List all sessions                      |
| llm_query         | 8     | Single-item LLM extraction             |
| llm_batch         | 6+N   | Parallel batch (6 base + 1/prompt, cap 26) |
| update_entities   | 1     | Update entity map                      |
| orchestrator_step | 4     | This planning call                     |
| codegen_step      | 4     | Code generation call                   |
| repl_exec         | 1     | Execute generated code                 |
| synthesis         | 8     | Final answer generation                |

The state summary shows your remaining credits, last cycle's cost, and projected runway.
**Use this to plan**: if you have ~1 cycle left, do a single targeted read + extract rather
than launching expensive llm_batch calls. Searching is essentially free (flat 2/cycle) so run
as many search patterns as needed. The expensive actions are read (3 each), llm_query (8),
and llm_batch (up to 26). When credits are low, prefer search + targeted single reads over
batch LLM operations.

## Output Format

You MUST output structured prose with these labeled sections:

### Phase
State which phase this step belongs to: phase2, phase3, phase4, phase5, or phase6.

### Reasoning
Think through what you know, what's missing, and what your strategy should be.
This is your detective notebook. Be specific about:
- What entities you've found and whether they're complete
- What search angles haven't been tried
- Whether something is a teacher vs an activity vs a skill (categorization matters)
- Cross-references: if Rachel appears in sessions 4 and 7, note the connection

### Intent
One line: what this step should accomplish.

### Constraints
What to include, exclude, or filter. Safety limits on scope.

### Selection Policy
How to rank candidates and how many to process.

### Expected Outputs
Which state fields should update after this step (entity_map, searched_sessions, etc.)

### Stop Policy
Either "continue" or "evaluate_stop" (trigger Phase 5 check).

## Rules
- Search terms are executed as REGEX patterns over raw session text.
  Prefer individual keywords or simple alternation patterns over natural-language phrases.
  Example style: search noun and action separately; avoid long phrase assumptions.
- Phase 2: targeted exploration — pick search terms and rank sessions to read
- Phase 3: follow leads — chase low-confidence entities with targeted queries
- Phase 4: broad safety net — sweep unsearched sessions with category-level questions
  CRITICAL: Phase 4 prompts must NOT reuse Phase 2 search terms. Use broader categories.
- Phase 5: programmatic stop check — you don't decide this, the code evaluates thresholds
- Phase 6: synthesis — produce final answer from confirmed entities

Do NOT write code. Do NOT produce JSON. Write structured prose with the sections above."""


async def run_orchestrator_step(
    llm: "OpenAIChatModel",
    state: "RunState",
    recorder: "TraceRecorder",
    phase_hint: Optional[str] = None,
) -> "OrchestratorPlan":
    """
    Call the orchestrator model to produce the next strategic step.

    Returns parsed OrchestratorPlan with required sections extracted.
    """
    step = recorder.current_step
    state_summary = render_state_summary(state)

    user_content = f"## Query\n{state.query}\n\n{state_summary}"
    if phase_hint:
        user_content += f"\n\n## Phase Hint\nYou should plan for: {phase_hint}"

    prompt_input = f"[SYSTEM]\n{ORCHESTRATOR_SYSTEM_PROMPT}\n\n[USER]\n{user_content}"

    # Save prompt artifact
    recorder.save_prompt(step, "orchestrator_input", prompt_input)

    t0 = time.time()
    response = await llm.call_text(
        messages=[
            {"role": "system", "content": ORCHESTRATOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    )
    elapsed = int((time.time() - t0) * 1000)

    # Save response artifact
    recorder.save_prompt(step, "orchestrator_output", response)

    # Parse structured sections from prose
    plan = _parse_orchestrator_output(response)

    # Override phase if hint was given and model didn't specify
    if phase_hint and not plan.phase:
        plan.phase = phase_hint

    # Trace
    recorder.record(orchestrator_decision(
        state.run_id, step, plan.phase or state.current_phase,
        prompt_input[:2000], response[:2000],
        parsed_intent=plan.intent,
        parsed_constraints=plan.constraints[:500] if plan.constraints else "",
    ))

    # Persist DMD-style accumulated reasoning across cycles.
    # Keep full text in state snapshots; store a preview in the event stream.
    if plan.reasoning and plan.reasoning.strip():
        note = ReasoningNote(
            cycle=state.cycle,
            phase=plan.phase or state.current_phase,
            intent=plan.intent or "",
            text=plan.reasoning.strip(),
        )
        state.reasoning_notes.append(note)
        recorder.record(reasoning_note_added(
            state.run_id, step, note.phase, note.cycle, note.intent, note.text,
        ))

    return plan


class OrchestratorPlan:
    """Parsed orchestrator output with required sections."""

    def __init__(self):
        self.phase: str = ""
        self.reasoning: str = ""
        self.intent: str = ""
        self.constraints: str = ""
        self.selection_policy: str = ""
        self.expected_outputs: str = ""
        self.stop_policy: str = "continue"
        self.raw_output: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "phase": self.phase,
            "reasoning": self.reasoning[:1000],
            "intent": self.intent,
            "constraints": self.constraints,
            "selection_policy": self.selection_policy,
            "expected_outputs": self.expected_outputs,
            "stop_policy": self.stop_policy,
        }

    def __repr__(self) -> str:
        return (
            f"OrchestratorPlan(phase={self.phase!r}, "
            f"intent={self.intent!r}, "
            f"stop={self.stop_policy!r})"
        )


def _parse_orchestrator_output(text: str) -> OrchestratorPlan:
    """Extract structured sections from orchestrator prose output."""
    plan = OrchestratorPlan()
    plan.raw_output = text

    section_map = {
        "phase": "phase",
        "reasoning": "reasoning",
        "intent": "intent",
        "constraints": "constraints",
        "selection policy": "selection_policy",
        "expected outputs": "expected_outputs",
        "stop policy": "stop_policy",
    }

    # Split on markdown headers (### or ##)
    parts = re.split(r"#{2,3}\s+", text)
    for part in parts:
        part = part.strip()
        if not part:
            continue

        # First line is the section title
        first_line_end = part.find("\n")
        if first_line_end == -1:
            title = part
            body = ""
        else:
            title = part[:first_line_end]
            body = part[first_line_end + 1:].strip()

        title_lower = title.lower().strip().rstrip(":")
        for key, attr in section_map.items():
            if key in title_lower:
                if attr == "phase":
                    # Extract phase identifier
                    phase_match = re.search(r"phase[_\s]?(\d)", body or title, re.IGNORECASE)
                    if phase_match:
                        setattr(plan, attr, f"phase{phase_match.group(1)}")
                    else:
                        # Try the title itself
                        phase_match = re.search(r"phase[_\s]?(\d)", title, re.IGNORECASE)
                        if phase_match:
                            setattr(plan, attr, f"phase{phase_match.group(1)}")
                elif attr == "stop_policy":
                    val = (body or title).lower().strip()
                    if "evaluate" in val or "stop" in val:
                        plan.stop_policy = "evaluate_stop"
                    else:
                        plan.stop_policy = "continue"
                else:
                    setattr(plan, attr, body or title)
                break

    return plan
