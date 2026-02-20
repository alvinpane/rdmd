"""
RDMD Trace Schema — typed trace event definitions.

Every step in the RDMD pipeline emits one or more TraceEvents.
Events are append-only and form the canonical record of a run.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


def _event_id() -> str:
    return uuid.uuid4().hex[:12]


def _now() -> float:
    return time.time()


@dataclass
class TraceEvent:
    """Base trace event. All events carry these fields."""

    event_type: str
    event_id: str = field(default_factory=_event_id)
    timestamp: float = field(default_factory=_now)
    run_id: str = ""
    step: int = 0
    phase: str = ""
    data: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


# ---------------------------------------------------------------------------
# Convenience constructors for mandatory event types
# ---------------------------------------------------------------------------

def run_start(run_id: str, query: str, model_config: Dict[str, Any],
              store_meta: Dict[str, Any]) -> TraceEvent:
    return TraceEvent(
        event_type="run_start",
        run_id=run_id,
        data={
            "query": query,
            "model_config": model_config,
            "store_meta": store_meta,
        },
    )


def run_end(run_id: str, answer: str, evidence_ids: List[str],
            metrics: Dict[str, Any]) -> TraceEvent:
    return TraceEvent(
        event_type="run_end",
        run_id=run_id,
        data={
            "answer": answer,
            "evidence_ids": evidence_ids,
            "metrics": metrics,
        },
    )


def phase_start(run_id: str, step: int, phase: str,
                rationale: str = "") -> TraceEvent:
    return TraceEvent(
        event_type="phase_start",
        run_id=run_id,
        step=step,
        phase=phase,
        data={"rationale": rationale},
    )


def phase_end(run_id: str, step: int, phase: str,
              elapsed_ms: int, status: str = "ok") -> TraceEvent:
    return TraceEvent(
        event_type="phase_end",
        run_id=run_id,
        step=step,
        phase=phase,
        data={"elapsed_ms": elapsed_ms, "status": status},
    )


def orchestrator_decision(run_id: str, step: int, phase: str,
                          prompt_input: str, model_output: str,
                          parsed_intent: str = "",
                          parsed_constraints: str = "") -> TraceEvent:
    return TraceEvent(
        event_type="orchestrator_decision",
        run_id=run_id,
        step=step,
        phase=phase,
        data={
            "prompt_input": prompt_input,
            "model_output": model_output,
            "parsed_intent": parsed_intent,
            "parsed_constraints": parsed_constraints,
        },
    )


def codegen_request(run_id: str, step: int, phase: str,
                    plan_input: str) -> TraceEvent:
    return TraceEvent(
        event_type="codegen_request",
        run_id=run_id,
        step=step,
        phase=phase,
        data={"plan_input": plan_input},
    )


def codegen_result(run_id: str, step: int, phase: str,
                   generated_code: str,
                   safety_ok: bool,
                   rejection_reason: str = "") -> TraceEvent:
    return TraceEvent(
        event_type="codegen_result",
        run_id=run_id,
        step=step,
        phase=phase,
        data={
            "generated_code": generated_code,
            "safety_ok": safety_ok,
            "rejection_reason": rejection_reason,
        },
    )


def repl_exec_start(run_id: str, step: int, phase: str,
                    code_block: str) -> TraceEvent:
    return TraceEvent(
        event_type="repl_exec_start",
        run_id=run_id,
        step=step,
        phase=phase,
        data={"code_block": code_block},
    )


def repl_exec_end(run_id: str, step: int, phase: str,
                  stdout: str, stderr: str,
                  exception: Optional[str],
                  runtime_ms: int) -> TraceEvent:
    return TraceEvent(
        event_type="repl_exec_end",
        run_id=run_id,
        step=step,
        phase=phase,
        data={
            "stdout": stdout,
            "stderr": stderr,
            "exception": exception,
            "runtime_ms": runtime_ms,
        },
    )


def tool_call_start(run_id: str, step: int, phase: str,
                    tool_name: str, arguments: Dict[str, Any]) -> TraceEvent:
    return TraceEvent(
        event_type="tool_call_start",
        run_id=run_id,
        step=step,
        phase=phase,
        data={"tool_name": tool_name, "arguments": arguments},
    )


def tool_call_end(run_id: str, step: int, phase: str,
                  tool_name: str, output: Any,
                  truncated: bool = False,
                  runtime_ms: int = 0) -> TraceEvent:
    return TraceEvent(
        event_type="tool_call_end",
        run_id=run_id,
        step=step,
        phase=phase,
        data={
            "tool_name": tool_name,
            "output_preview": str(output)[:2000],
            "truncated": truncated,
            "runtime_ms": runtime_ms,
        },
    )


def subcall_start(run_id: str, step: int, phase: str,
                  call_type: str, prompt: str,
                  batch_size: int = 1) -> TraceEvent:
    return TraceEvent(
        event_type="subcall_start",
        run_id=run_id,
        step=step,
        phase=phase,
        data={
            "call_type": call_type,
            "prompt_preview": prompt[:1000],
            "batch_size": batch_size,
        },
    )


def subcall_end(run_id: str, step: int, phase: str,
                call_type: str, response_preview: str,
                token_usage: Dict[str, int],
                latency_ms: int) -> TraceEvent:
    return TraceEvent(
        event_type="subcall_end",
        run_id=run_id,
        step=step,
        phase=phase,
        data={
            "call_type": call_type,
            "response_preview": response_preview[:2000],
            "token_usage": token_usage,
            "latency_ms": latency_ms,
        },
    )


def state_delta(run_id: str, step: int, phase: str,
                delta: Dict[str, Any],
                entity_summary: Dict[str, Any]) -> TraceEvent:
    return TraceEvent(
        event_type="state_delta",
        run_id=run_id,
        step=step,
        phase=phase,
        data={
            "delta": delta,
            "entity_summary": entity_summary,
        },
    )


def reasoning_note_added(
    run_id: str,
    step: int,
    phase: str,
    cycle: int,
    intent: str,
    reasoning_text: str,
) -> TraceEvent:
    """
    Records persistent orchestrator reasoning being appended to state.

    This is the "DMD scratchpad reasoning persistence" counterpart in RDMD.
    """
    txt = (reasoning_text or "").strip()
    return TraceEvent(
        event_type="reasoning_note_added",
        run_id=run_id,
        step=step,
        phase=phase,
        data={
            "cycle": cycle,
            "intent": (intent or "")[:400],
            "reasoning_preview": txt[:1200],
            "reasoning_len": len(txt),
        },
    )


# ---------------------------------------------------------------------------
# Life credits (survival signal)
# ---------------------------------------------------------------------------


def life_spend(
    run_id: str,
    step: int,
    phase: str,
    amount: int,
    remaining: int,
    reason: str,
    meta: Dict[str, Any],
) -> TraceEvent:
    """Record a life credit spend (engine-enforced)."""
    return TraceEvent(
        event_type="life_spend",
        run_id=run_id,
        step=step,
        phase=phase,
        data={
            "amount": int(amount),
            "remaining": int(remaining),
            "reason": (reason or "")[:800],
            "meta": meta or {},
        },
    )


def life_mint(
    run_id: str,
    step: int,
    phase: str,
    amount: int,
    remaining: int,
    reason: str,
    meta: Dict[str, Any],
) -> TraceEvent:
    """Record a life credit mint/refund (engine-enforced)."""
    return TraceEvent(
        event_type="life_mint",
        run_id=run_id,
        step=step,
        phase=phase,
        data={
            "amount": int(amount),
            "remaining": int(remaining),
            "reason": (reason or "")[:800],
            "meta": meta or {},
        },
    )


def death_triggered(
    run_id: str,
    step: int,
    phase: str,
    reason: str,
    remaining: int,
    meta: Dict[str, Any],
) -> TraceEvent:
    """Record that the run has 'died' (credits exhausted or fatal constraint)."""
    return TraceEvent(
        event_type="death_triggered",
        run_id=run_id,
        step=step,
        phase=phase,
        data={
            "reason": (reason or "")[:1200],
            "remaining": int(remaining),
            "meta": meta or {},
        },
    )


def stop_check(run_id: str, step: int,
               uncertain_count: int,
               conflicted_count: int,
               coverage: float,
               search_diversity: int,
               decision: str,
               reason: str = "") -> TraceEvent:
    return TraceEvent(
        event_type="stop_check",
        run_id=run_id,
        step=step,
        phase="phase5",
        data={
            "uncertain_count": uncertain_count,
            "conflicted_count": conflicted_count,
            "coverage": coverage,
            "search_diversity": search_diversity,
            "decision": decision,
            "reason": reason,
        },
    )


def synthesis_input(run_id: str, step: int,
                    confirmed_entities: List[Dict[str, Any]],
                    prompt: str) -> TraceEvent:
    return TraceEvent(
        event_type="synthesis_input",
        run_id=run_id,
        step=step,
        phase="phase6",
        data={
            "confirmed_entities": confirmed_entities,
            "prompt": prompt,
        },
    )


def synthesis_output(run_id: str, step: int,
                     answer: str,
                     evidence_ids: List[str]) -> TraceEvent:
    return TraceEvent(
        event_type="synthesis_output",
        run_id=run_id,
        step=step,
        phase="phase6",
        data={
            "answer": answer,
            "evidence_ids": evidence_ids,
        },
    )
