"""
Life Credits — an engine-enforced survival signal for RDMD.

Models are told about life credits, but they cannot mint them directly.
Credits are spent on actions (search/read/subcalls/update) and may be refunded/minted
ONLY when the engine can verify progress deterministically (e.g., evidence matches a
canonical session line).
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from store import ArtifactStore
    from state_model import RunState
    from trace_recorder import TraceRecorder


# ---------------------------------------------------------------------------
# Credit schedule (initial)
# ---------------------------------------------------------------------------

COSTS: Dict[str, int] = {
    # Control-plane actions
    "orchestrator_step": 4,
    "codegen_step": 4,
    "repl_exec": 1,
    "synthesis": 8,
    "search": 2,
    "read": 3,
    "find": 1,
    "list": 1,
    "update_entities": 1,
    "llm_query": 8,
    # llm_batch is computed dynamically: base + per-item, capped.
    "llm_batch_base": 6,
    "llm_batch_per_prompt": 1,
    "llm_batch_per_prompt_cap": 20,
    # Structured JSON calls share the same economics as their non-JSON variants.
    "llm_query_json": 8,
    "llm_batch_json_base": 6,
    "llm_batch_json_per_prompt": 1,
    "llm_batch_json_per_prompt_cap": 20,
}

# Mint/refund caps are applied per cycle by the caller (loop/bridge).
MINT_CAPS_PER_CYCLE: Dict[str, int] = {
    "validated_evidence": 10,
    "new_confirmed_entity": 2,
    "conflict_reduced": 1,
    "coverage_jump": 2,
}

MAX_LAST_EVENTS = 50


def _now() -> float:
    return time.time()


class LifeCreditsExhausted(BaseException):
    """
    Raised when life credits are exhausted.

    NOTE: This intentionally inherits from BaseException (not Exception) so it
    can escape the REPLRuntime's broad `except Exception` handler and terminate
    execution immediately. Callers should catch it explicitly and treat it as
    certain death for the run.
    """

    def __init__(self, *, remaining: int, reason: str, meta: Optional[Dict[str, Any]] = None):
        super().__init__(f"life_credits_exhausted (remaining={int(remaining)}) reason={reason}")
        self.remaining = int(remaining)
        self.reason = reason
        self.meta = meta or {}


def _append_life_event(
    state: "RunState",
    *,
    kind: str,
    amount: int,
    reason: str,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    evt = {
        "ts": _now(),
        "kind": kind,
        "amount": int(amount),
        "reason": (reason or "")[:400],
        "meta": meta or {},
        "credits_after": int(getattr(state, "life_credits", 0)),
    }
    state.life_last_events.append(evt)
    if len(state.life_last_events) > MAX_LAST_EVENTS:
        state.life_last_events = state.life_last_events[-MAX_LAST_EVENTS:]


def spend(
    state: "RunState",
    amount: int,
    *,
    reason: str,
    meta: Optional[Dict[str, Any]] = None,
    recorder: Optional["TraceRecorder"] = None,
) -> None:
    """Spend credits (engine-enforced)."""
    amt = int(amount)
    if amt <= 0:
        return
    # If already dead, do not allow further actions.
    if int(getattr(state, "life_credits", 0)) <= 0:
        state.life_credits = 0
        raise LifeCreditsExhausted(remaining=0, reason=reason, meta=meta)

    # Clamp at 0; never go negative.
    before = int(getattr(state, "life_credits", 0))
    after = max(0, before - amt)
    state.life_credits = after
    state.life_spent += amt
    _append_life_event(state, kind="spend", amount=amt, reason=reason, meta=meta)

    # Trace emission is best-effort; schema constructors may be added later.
    if recorder is not None:
        try:
            from trace_schema import life_spend  # type: ignore

            recorder.record(
                life_spend(
                    state.run_id,
                    recorder.current_step,
                    state.current_phase,
                    amt,
                    state.life_credits,
                    reason,
                    meta or {},
                )
            )
        except Exception:
            pass

    # Hard enforcement: the moment we hit 0, the run is effectively dead.
    if after <= 0:
        raise LifeCreditsExhausted(remaining=after, reason=reason, meta=meta)


def mint(
    state: "RunState",
    amount: int,
    *,
    reason: str,
    meta: Optional[Dict[str, Any]] = None,
    recorder: Optional["TraceRecorder"] = None,
) -> None:
    """Mint credits (engine-enforced)."""
    amt = int(amount)
    if amt <= 0:
        return
    state.life_credits += amt
    state.life_earned += amt
    _append_life_event(state, kind="mint", amount=amt, reason=reason, meta=meta)

    if recorder is not None:
        try:
            from trace_schema import life_mint  # type: ignore

            recorder.record(
                life_mint(
                    state.run_id,
                    recorder.current_step,
                    state.current_phase,
                    amt,
                    state.life_credits,
                    reason,
                    meta or {},
                )
            )
        except Exception:
            pass


def compute_llm_batch_cost(prompt_count: int) -> int:
    base = int(COSTS["llm_batch_base"])
    per = int(COSTS["llm_batch_per_prompt"])
    cap = int(COSTS["llm_batch_per_prompt_cap"])
    return base + min(cap, max(0, int(prompt_count)) * per)


def compute_llm_batch_json_cost(prompt_count: int) -> int:
    base = int(COSTS["llm_batch_json_base"])
    per = int(COSTS["llm_batch_json_per_prompt"])
    cap = int(COSTS["llm_batch_json_per_prompt_cap"])
    return base + min(cap, max(0, int(prompt_count)) * per)


# ---------------------------------------------------------------------------
# Evidence validation against canonical session lines
# ---------------------------------------------------------------------------


def rendered_session_line(raw_jsonl_line: str) -> str:
    """
    Match `tools_v2.ToolExecutor._read()` formatting for a single JSONL line.

    - Parses JSONL line -> role/content
    - Truncates very long content to 2000 chars + "..."
    - Renders as: "{role}: {content}"
    """
    try:
        data = json.loads(raw_jsonl_line)
        role = data.get("role", "unknown")
        content = data.get("content", "")
        if not isinstance(role, str):
            role = "unknown"
        if not isinstance(content, str):
            content = str(content)
        if len(content) > 2000:
            content = content[:2000] + "..."
        return f"{role}: {content}"
    except Exception:
        # Fallback: treat raw as already-readable text.
        return raw_jsonl_line


def _line_prefix(line_num_1idx: int, rendered: str) -> str:
    return f"{str(int(line_num_1idx)).zfill(5)}| {rendered}"


def _quote_matches(canonical_rendered: str, quote: str, line_num_1idx: int) -> bool:
    q = (quote or "").strip()
    if not q:
        return False
    can = (canonical_rendered or "").strip()
    if not can:
        return False
    if q == can:
        return True
    if q in can:
        return True
    pref = _line_prefix(line_num_1idx, can)
    if q == pref or q in pref:
        return True
    return False


def validate_evidence_against_lines(
    raw_session_lines: List[str],
    *,
    line: int,
    quote: str,
) -> Tuple[bool, str, str]:
    """
    Validate evidence using already-loaded raw session JSONL lines.

    Returns: (ok, canonical_rendered_line, why)
    """
    if not isinstance(line, int) or line <= 0:
        return False, "", "missing_or_invalid_line"
    if not isinstance(quote, str) or not quote.strip():
        return False, "", "missing_quote"
    if not raw_session_lines:
        return False, "", "session_not_found_or_empty"
    if line > len(raw_session_lines):
        return False, "", "line_out_of_range"

    canonical = rendered_session_line(raw_session_lines[line - 1])
    if _quote_matches(canonical, quote, line):
        return True, canonical, "ok"
    return False, canonical, "quote_mismatch"


async def validate_evidence(
    store: "ArtifactStore",
    *,
    session_id: str,
    line: int,
    quote: str,
) -> Tuple[bool, str, str]:
    """
    Deterministically validate evidence quote against the canonical session line.

    Returns: (ok, canonical_rendered_line, why)
    """
    if not session_id or not isinstance(session_id, str):
        return False, "", "missing_session_id"
    if not isinstance(line, int) or line <= 0:
        return False, "", "missing_or_invalid_line"
    if not isinstance(quote, str) or not quote.strip():
        return False, "", "missing_quote"

    raw_lines = await store.read_session_lines_async(session_id)
    if not raw_lines:
        return False, "", "session_not_found_or_empty"
    if line > len(raw_lines):
        return False, "", "line_out_of_range"

    return validate_evidence_against_lines(raw_lines, line=line, quote=quote)


def evidence_key(
    *,
    session_id: str,
    line: Optional[int],
    polarity: str,
    quote: str,
) -> Optional[str]:
    """Stable dedupe key for a single evidence item."""
    if not session_id or not isinstance(session_id, str):
        return None
    if not isinstance(line, int) or line <= 0:
        return None
    pol = (polarity or "supports").strip().lower()
    q = (quote or "").strip()
    if not q:
        return None
    h = hashlib.sha256(q.encode("utf-8", errors="replace")).hexdigest()[:12]
    return f"{session_id}:{line}:{pol}:{h}"


def extract_evidence_key_set(state: "RunState") -> Set[str]:
    """Extract the set of all evidence keys present in the entity map."""
    keys: Set[str] = set()
    for ent in getattr(state, "entity_map", {}).values():
        evs = getattr(ent, "evidence", None) or []
        for ev in evs:
            k = evidence_key(
                session_id=getattr(ev, "session_id", ""),
                line=getattr(ev, "line", None),
                polarity=getattr(ev, "polarity", "supports"),
                quote=getattr(ev, "quote", ""),
            )
            if k:
                keys.add(k)
    return keys


@dataclass
class ProgressSnapshot:
    confirmed: int
    conflicted: int
    uncertain: int
    coverage: float


def snapshot_progress(state: "RunState") -> ProgressSnapshot:
    return ProgressSnapshot(
        confirmed=len(getattr(state, "confirmed_entities", []) or []),
        conflicted=len(getattr(state, "conflicted_entities", []) or []),
        uncertain=len(getattr(state, "uncertain_entities", []) or []),
        coverage=float(getattr(state, "coverage", 0.0) or 0.0),
    )


def compute_progress_bounties(before: ProgressSnapshot, after: ProgressSnapshot) -> List[Tuple[str, int, Dict[str, Any]]]:
    """
    Compute candidate bounties from progress deltas.

    Caps are enforced by the caller (typically per cycle).
    """
    out: List[Tuple[str, int, Dict[str, Any]]] = []

    newly_confirmed = max(0, after.confirmed - before.confirmed)
    if newly_confirmed:
        out.append(("new_confirmed_entity", 8 * newly_confirmed, {"delta": newly_confirmed}))

    conflict_delta = before.conflicted - after.conflicted
    if conflict_delta > 0:
        out.append(("conflict_reduced", 5, {"delta": conflict_delta}))

    # Coverage jump reward: pay per 5% jump (bounded by caller caps)
    cov_delta = after.coverage - before.coverage
    if cov_delta >= 0.05:
        jumps = int(cov_delta // 0.05)
        out.append(("coverage_jump", 2 * jumps, {"delta": round(cov_delta, 3), "jumps": jumps}))

    return out

