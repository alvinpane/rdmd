"""
RDMD Tools Bridge — safe Python-callable wrappers for REPL code.

Exposes:
  search(pattern, after=None, before=None, limit=100) -> list[dict]
  read(session_id, offset=0, limit=200) -> str
  find(pattern, limit=50) -> list[dict]
  list_sessions(limit=600) -> list[dict]
  llm_query(prompt, text) -> str           (targeted single-item extraction)
  llm_batch(prompts) -> list[str]          (parallel batch screening/extraction)
  update_entities(findings, session_id)    (entity map update wrapper)

All functions are synchronous from the caller's perspective (block on async internals).
All calls are traced via the recorder.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, List, Optional, Set, TYPE_CHECKING

from store import ArtifactStore
from tools_v2 import ToolExecutor
from llm import OpenAIChatModel
from state_model import RunState
from state_ops import update_entity_map
from life_credits import (
    COSTS,
    MINT_CAPS_PER_CYCLE,
    spend,
    mint,
    compute_llm_batch_cost,
    compute_llm_batch_json_cost,
    snapshot_progress,
    compute_progress_bounties,
    validate_evidence_against_lines,
    evidence_key,
)
from trace_schema import (
    tool_call_start, tool_call_end,
    subcall_start, subcall_end,
    state_delta as state_delta_event,
)

if TYPE_CHECKING:
    from trace_recorder import TraceRecorder


def _run_async(coro):
    """Run an async coroutine synchronously. Handles nested event loops."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()
    else:
        return asyncio.run(coro)


class ToolsBridge:
    """
    Provides safe, synchronous, traced helper functions for REPL code.

    Usage in generated code:
        results = bridge.search("music|lesson")
        text = bridge.read("lme_session_42")
        answer = bridge.llm_query("Extract activities", text)
        answers = bridge.llm_batch(["Does this mention hobbies?\\n" + s for s in texts])
    """

    def __init__(
        self,
        store: ArtifactStore,
        subcall_llm: OpenAIChatModel,
        state: RunState,
        recorder: "TraceRecorder",
    ):
        self.store = store
        self._executor = ToolExecutor(store)
        self._subcall_llm = subcall_llm
        self.state = state
        self.recorder = recorder
        self._call_count = 0
        self._batch_count = 0
        self._total_subcall_tokens = 0
        # Life credits: track per-cycle bounty caps + already-rewarded evidence.
        self._life_cycle = -1
        self._life_units_minted: Dict[str, int] = {}
        self._life_validated_evidence_keys: Set[str] = set()
        # Search cost cap: charge once per cycle (flat 2 credits), unlimited calls after.
        self._search_charged_this_cycle: bool = False

    def _life_reset_cycle_if_needed(self) -> None:
        if int(getattr(self.state, "cycle", 0) or 0) != self._life_cycle:
            self._life_cycle = int(getattr(self.state, "cycle", 0) or 0)
            self._life_units_minted = {}
            self._search_charged_this_cycle = False

    def _life_mint_units_with_cap(
        self,
        *,
        bucket: str,
        units: int,
        unit_credit_value: int,
        reason: str,
        meta: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Mint up to the remaining cap for a bucket; returns units minted."""
        self._life_reset_cycle_if_needed()
        cap = int(MINT_CAPS_PER_CYCLE.get(bucket, 0))
        already = int(self._life_units_minted.get(bucket, 0))
        remaining = max(0, cap - already)
        n = max(0, min(int(units), remaining))
        if n <= 0:
            return 0
        self._life_units_minted[bucket] = already + n
        mint(
            self.state,
            n * int(unit_credit_value),
            reason=reason,
            meta={**(meta or {}), "bucket": bucket, "units": n, "cap": cap},
            recorder=self.recorder,
        )
        return n

    # ------------------------------------------------------------------
    # Tool wrappers (search, read, find, list)
    # ------------------------------------------------------------------

    def search(self, pattern: str, after: str = None, before: str = None,
               limit: int = 100) -> List[Dict[str, Any]]:
        """Regex search across all sessions. Returns match dicts."""
        self._life_reset_cycle_if_needed()
        if not self._search_charged_this_cycle:
            spend(
                self.state,
                int(COSTS.get("search", 0)),
                reason="tool:search (cycle flat fee)",
                meta={"pattern": (pattern or "")[:200], "limit": limit},
                recorder=self.recorder,
            )
            self._search_charged_this_cycle = True
        step = self.recorder.current_step
        args = {"pattern": pattern, "limit": limit}
        if after:
            args["after"] = after
        if before:
            args["before"] = before

        self.recorder.record(tool_call_start(
            self.state.run_id, step, self.state.current_phase,
            "search", args,
        ))

        t0 = time.time()
        result = _run_async(self._executor.execute("search", args))
        elapsed = int((time.time() - t0) * 1000)

        # Track search terms
        if pattern not in self.state.search_terms_used:
            self.state.search_terms_used.append(pattern)

        matches = result.metadata.get("matches", 0)
        sessions_raw = result.metadata.get("sessions", [])
        session_count = len(sessions_raw) if isinstance(sessions_raw, list) else int(sessions_raw)

        self.recorder.record(tool_call_end(
            self.state.run_id, step, self.state.current_phase,
            "search", f"{matches} matches in {session_count} sessions",
            runtime_ms=elapsed,
        ))

        # Parse output into structured matches
        parsed = []
        lines_by_session = result.metadata.get("lines_by_session", {})
        for sid, line_nums in lines_by_session.items():
            parsed.append({
                "session_id": sid,
                "lines": line_nums,
                "match_count": len(line_nums),
            })
        # Sort by match count descending (DMD's beam ranking)
        parsed.sort(key=lambda x: x["match_count"], reverse=True)
        return parsed

    def read(self, session_id: str, offset: int = 0, limit: int = 200) -> str:
        """Read session content. Returns formatted text with line numbers."""
        spend(
            self.state,
            int(COSTS.get("read", 0)),
            reason="tool:read",
            meta={"session_id": session_id, "offset": offset, "limit": limit},
            recorder=self.recorder,
        )
        step = self.recorder.current_step
        args = {"session_id": session_id, "offset": offset, "limit": limit}

        self.recorder.record(tool_call_start(
            self.state.run_id, step, self.state.current_phase,
            "read", args,
        ))

        t0 = time.time()
        result = _run_async(self._executor.execute("read", args))
        elapsed = int((time.time() - t0) * 1000)

        self.state.searched_sessions.add(session_id)

        self.recorder.record(tool_call_end(
            self.state.run_id, step, self.state.current_phase,
            "read", f"session {session_id}, {result.metadata.get('total_lines', 0)} lines",
            runtime_ms=elapsed,
        ))
        return result.output

    def find(self, pattern: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Find sessions by ID or first message."""
        spend(
            self.state,
            int(COSTS.get("find", 0)),
            reason="tool:find",
            meta={"pattern": (pattern or "")[:200], "limit": limit},
            recorder=self.recorder,
        )
        step = self.recorder.current_step
        args = {"pattern": pattern, "limit": limit}

        self.recorder.record(tool_call_start(
            self.state.run_id, step, self.state.current_phase,
            "find", args,
        ))

        t0 = time.time()
        result = _run_async(self._executor.execute("find", args))
        elapsed = int((time.time() - t0) * 1000)

        self.recorder.record(tool_call_end(
            self.state.run_id, step, self.state.current_phase,
            "find", result.output[:500],
            runtime_ms=elapsed,
        ))

        sessions = result.metadata.get("sessions", [])
        return [{"session_id": s} for s in sessions]

    def list_sessions(self, limit: int = 600) -> List[Dict[str, Any]]:
        """List all sessions with metadata."""
        spend(
            self.state,
            int(COSTS.get("list", 0)),
            reason="tool:list",
            meta={"limit": limit},
            recorder=self.recorder,
        )
        step = self.recorder.current_step

        self.recorder.record(tool_call_start(
            self.state.run_id, step, self.state.current_phase,
            "list", {"limit": limit},
        ))

        t0 = time.time()
        result = _run_async(self._executor.execute("list", {"limit": limit}))
        elapsed = int((time.time() - t0) * 1000)

        self.recorder.record(tool_call_end(
            self.state.run_id, step, self.state.current_phase,
            "list", f"{result.metadata.get('total', 0)} sessions",
            runtime_ms=elapsed,
        ))
        return result.output

    # ------------------------------------------------------------------
    # LLM sub-calls
    # ------------------------------------------------------------------

    def llm_query(self, prompt: str, text: str = "") -> str:
        """
        Targeted single-session extraction via sub-LLM call.

        Used in Phase 2/3 for deep reading of specific sessions.
        """
        spend(
            self.state,
            int(COSTS.get("llm_query", 0)),
            reason="subcall:llm_query",
            meta={"prompt_preview": (prompt or "")[:200]},
            recorder=self.recorder,
        )
        step = self.recorder.current_step
        full_prompt = f"{prompt}\n\n{text}" if text else prompt
        self._call_count += 1

        self.recorder.record(subcall_start(
            self.state.run_id, step, self.state.current_phase,
            "llm_query", full_prompt[:1000],
        ))

        t0 = time.time()
        response = _run_async(self._subcall_llm.call_text(
            messages=[{"role": "user", "content": full_prompt}],
        ))
        elapsed = int((time.time() - t0) * 1000)

        # Save full subcall I/O as artifact
        self.recorder.save_tool_io(step, f"llm_query_{self._call_count}", {
            "prompt": full_prompt[:5000],
            "response": response[:5000],
            "latency_ms": elapsed,
        })

        self.recorder.record(subcall_end(
            self.state.run_id, step, self.state.current_phase,
            "llm_query", response[:2000],
            token_usage={},
            latency_ms=elapsed,
        ))
        return response

    def llm_batch(self, prompts: List[str], max_concurrent: int = 10) -> List[str]:
        """
        Parallel batch screening/extraction via sub-LLM calls.

        Used in Phase 4 for broad safety-net sweep.
        Enforced as truly concurrent — not degraded to sequential.
        """
        spend(
            self.state,
            compute_llm_batch_cost(len(prompts or [])),
            reason="subcall:llm_batch",
            meta={"prompt_count": len(prompts or []), "max_concurrent": max_concurrent},
            recorder=self.recorder,
        )
        step = self.recorder.current_step
        self._batch_count += 1

        self.recorder.record(subcall_start(
            self.state.run_id, step, self.state.current_phase,
            "llm_batch", f"batch of {len(prompts)} prompts",
            batch_size=len(prompts),
        ))

        t0 = time.time()

        async def _run_batch():
            import asyncio
            semaphore = asyncio.Semaphore(max_concurrent)

            async def _one(prompt: str) -> str:
                async with semaphore:
                    return await self._subcall_llm.call_text(
                        messages=[{"role": "user", "content": prompt}],
                    )

            return await asyncio.gather(*[_one(p) for p in prompts])

        results = _run_async(_run_batch())
        elapsed = int((time.time() - t0) * 1000)

        # Save full batch I/O as artifact
        self.recorder.save_tool_io(step, f"llm_batch_{self._batch_count}", {
            "prompt_count": len(prompts),
            "prompts_preview": [p[:500] for p in prompts[:5]],
            "responses": [r[:2000] for r in results],
            "latency_ms": elapsed,
        })

        self.recorder.record(subcall_end(
            self.state.run_id, step, self.state.current_phase,
            "llm_batch",
            f"{len(results)} responses, {elapsed}ms total. First: {results[0][:300] if results else 'empty'}",
            token_usage={},
            latency_ms=elapsed,
        ))
        return list(results)

    # ------------------------------------------------------------------
    # Entity update wrapper
    # ------------------------------------------------------------------

    def update_entities(self, findings: List[Dict[str, Any]],
                        session_id: str) -> Dict[str, Any]:
        """
        Update entity map from LLM extraction findings.

        Each finding: {name, type, quote, line?, polarity?, related?}
        Returns state delta dict.
        """
        spend(
            self.state,
            int(COSTS.get("update_entities", 0)),
            reason="tool:update_entities",
            meta={"session_id": session_id, "finding_count": len(findings or [])},
            recorder=self.recorder,
        )
        step = self.recorder.current_step
        event_id = f"step_{step}_{session_id}"

        # Snapshot progress before applying the update, for bounty computation.
        before_progress = snapshot_progress(self.state)

        # Sanitize + canonicalize findings to avoid schema drift.
        #
        # Generated code is allowed to pass non-canonical extraction dicts from sub-LLMs,
        # e.g. {"store_or_retailer": "Target", "product": "coffee creamer"}.
        # We convert these into the canonical finding schema expected by update_entity_map:
        # {"name","type","quote","line","polarity","related"}.
        cleaned: List[Dict[str, Any]] = []
        for f in findings or []:
            if not isinstance(f, dict):
                continue
            f2 = dict(f)

            # ---- Canonicalize name/type/quote if missing ----
            if not isinstance(f2.get("name"), str) or not f2.get("name", "").strip():
                name_val = None
                for k, inferred_type in (
                    ("store_or_retailer", "retailer"),
                    ("retailer", "retailer"),
                    ("store", "retailer"),
                    ("merchant", "retailer"),
                    ("location", "place"),
                    ("place", "place"),
                    ("venue", "place"),
                    ("product", "product"),
                    ("brand", "product"),
                    ("title", "title"),
                    ("degree", "degree"),
                    ("institution", "institution"),
                    ("school", "institution"),
                    ("company", "organization"),
                    ("coupon_redemption_or_discount", "event"),
                    ("discount", "event"),
                    ("offer", "event"),
                    ("activity", "activity"),
                    ("hobby", "activity"),
                ):
                    v = f2.get(k)
                    if isinstance(v, str) and v.strip():
                        name_val = v.strip()
                        f2.setdefault("type", inferred_type)
                        break
                if name_val is None:
                    # Fall back: pick any first non-empty string field.
                    for _, v in f2.items():
                        if isinstance(v, str) and v.strip():
                            name_val = v.strip()
                            break
                if name_val is None:
                    # Nothing usable; drop rather than creating garbage entities.
                    continue
                f2["name"] = name_val

            if not isinstance(f2.get("type"), str) or not f2.get("type", "").strip():
                f2["type"] = "unknown"

            if not isinstance(f2.get("quote"), str) or not f2.get("quote", "").strip():
                # Prefer a short structured summary if we don't have a literal quote.
                pieces = []
                for k in ("coupon_redemption_or_discount", "product", "store_or_retailer", "location", "value"):
                    v = f2.get(k)
                    if isinstance(v, str) and v.strip():
                        pieces.append(f"{k}={v.strip()}")
                if not pieces:
                    try:
                        pieces.append(json.dumps(f2, ensure_ascii=True, sort_keys=True)[:400])
                    except Exception:
                        pieces.append(str(f2)[:400])
                f2["quote"] = "; ".join(pieces)[:600]

            line = f2.get("line")
            if not isinstance(line, int):
                f2["line"] = None

            pol = f2.get("polarity")
            if not isinstance(pol, str) or not pol.strip():
                f2["polarity"] = "supports"

            rel = f2.get("related", [])
            if rel is None:
                rel = []
            if isinstance(rel, str):
                rel = [rel]
            if isinstance(rel, dict):
                rel = [rel]
            if not isinstance(rel, list):
                rel = []
            rel_out: List[str] = []
            for r in rel:
                if isinstance(r, str) and r.strip():
                    rel_out.append(r.strip())
                elif isinstance(r, dict):
                    nm = r.get("name")
                    if isinstance(nm, str) and nm.strip():
                        rel_out.append(nm.strip())
            f2["related"] = rel_out
            cleaned.append(f2)

        # Validate evidence against canonical session lines (deterministic).
        raw_lines: List[str] = []
        try:
            raw_lines = _run_async(self.store.read_session_lines_async(session_id))
        except Exception:
            raw_lines = []

        delta = update_entity_map(self.state, cleaned, session_id, event_id)

        after_progress = snapshot_progress(self.state)

        # ------------------------------------------------------------------
        # Credit minting: validated evidence + capped progress bounties
        # ------------------------------------------------------------------
        self._life_reset_cycle_if_needed()

        # Evidence bounty: +1 per *new* validated evidence (cap per cycle).
        validated_new = 0
        for f2 in cleaned:
            line = f2.get("line")
            quote = f2.get("quote", "")
            polarity = f2.get("polarity", "supports")
            if not isinstance(line, int) or line <= 0:
                continue
            if not isinstance(quote, str) or not quote.strip():
                continue
            ok, canonical, why = validate_evidence_against_lines(raw_lines, line=line, quote=quote)
            if not ok:
                continue
            k = evidence_key(session_id=session_id, line=line, polarity=polarity, quote=canonical)
            if not k:
                continue
            if k in self._life_validated_evidence_keys:
                continue
            self._life_validated_evidence_keys.add(k)
            validated_new += 1

        if validated_new:
            self._life_mint_units_with_cap(
                bucket="validated_evidence",
                units=validated_new,
                unit_credit_value=1,
                reason="bounty: validated evidence (quote+line matched session)",
                meta={"session_id": session_id},
            )

        # Progress bounties: newly confirmed entities, conflict reduced, coverage jumps.
        bounties = compute_progress_bounties(before_progress, after_progress)
        for bucket, amount, meta in bounties:
            if bucket == "new_confirmed_entity":
                units = int(meta.get("delta", 0) or 0)
                self._life_mint_units_with_cap(
                    bucket=bucket,
                    units=units,
                    unit_credit_value=8,
                    reason="bounty: new confirmed entity",
                    meta=meta,
                )
            elif bucket == "coverage_jump":
                units = int(meta.get("jumps", 0) or 0)
                self._life_mint_units_with_cap(
                    bucket=bucket,
                    units=units,
                    unit_credit_value=2,
                    reason="bounty: coverage jump",
                    meta=meta,
                )
            elif bucket == "conflict_reduced":
                # Single, capped per cycle.
                self._life_mint_units_with_cap(
                    bucket=bucket,
                    units=1,
                    unit_credit_value=5,
                    reason="bounty: conflict reduced",
                    meta=meta,
                )

        # Trace the state delta
        entity_summary = {
            "active": self.state.active_entity_count,
            "confirmed": len(self.state.confirmed_entities),
            "uncertain": len(self.state.uncertain_entities),
            "conflicted": len(self.state.conflicted_entities),
            "coverage": round(self.state.coverage, 3),
        }
        self.recorder.record(state_delta_event(
            self.state.run_id, step, self.state.current_phase,
            delta, entity_summary,
        ))
        return delta

    # ------------------------------------------------------------------
    # Structured JSON subcalls (preferred when caller can use them)
    # ------------------------------------------------------------------

    def llm_query_json(self, system: str, user: str) -> Dict[str, Any]:
        """
        Structured single LLM call using JSON mode.
        Returns dict (or empty dict on parse failure).
        """
        spend(
            self.state,
            int(COSTS.get("llm_query_json", COSTS.get("llm_query", 0))),
            reason="subcall:llm_query_json",
            meta={"user_preview": (user or "")[:200]},
            recorder=self.recorder,
        )
        step = self.recorder.current_step
        self._call_count += 1
        self.recorder.record(subcall_start(
            self.state.run_id, step, self.state.current_phase,
            "llm_query_json", user[:1000],
        ))
        t0 = time.time()
        data = _run_async(self._subcall_llm.call_json(system=system, user=user))
        elapsed = int((time.time() - t0) * 1000)
        self.recorder.save_tool_io(step, f"llm_query_json_{self._call_count}", {
            "system": system[:2000],
            "user": user[:5000],
            "response_json": data,
            "latency_ms": elapsed,
        })
        self.recorder.record(subcall_end(
            self.state.run_id, step, self.state.current_phase,
            "llm_query_json", str(data)[:2000],
            token_usage={},
            latency_ms=elapsed,
        ))
        return data if isinstance(data, dict) else {}

    def llm_batch_json(self, system: str, users: List[str], max_concurrent: int = 10) -> List[Dict[str, Any]]:
        """
        Structured batch LLM calls in JSON mode.
        Returns one dict per prompt.
        """
        spend(
            self.state,
            compute_llm_batch_json_cost(len(users or [])),
            reason="subcall:llm_batch_json",
            meta={"prompt_count": len(users or []), "max_concurrent": max_concurrent},
            recorder=self.recorder,
        )
        step = self.recorder.current_step
        self._batch_count += 1
        self.recorder.record(subcall_start(
            self.state.run_id, step, self.state.current_phase,
            "llm_batch_json", f"batch of {len(users)} prompts",
            batch_size=len(users),
        ))
        t0 = time.time()

        async def _run_batch():
            semaphore = asyncio.Semaphore(max_concurrent)

            async def _one(user_prompt: str) -> Dict[str, Any]:
                async with semaphore:
                    result = await self._subcall_llm.call_json(system=system, user=user_prompt)
                    return result if isinstance(result, dict) else {}

            return await asyncio.gather(*[_one(u) for u in users])

        results = _run_async(_run_batch())
        elapsed = int((time.time() - t0) * 1000)
        self.recorder.save_tool_io(step, f"llm_batch_json_{self._batch_count}", {
            "prompt_count": len(users),
            "users_preview": [u[:300] for u in users[:5]],
            "responses": results,
            "latency_ms": elapsed,
        })
        self.recorder.record(subcall_end(
            self.state.run_id, step, self.state.current_phase,
            "llm_batch_json", f"{len(results)} json responses",
            token_usage={},
            latency_ms=elapsed,
        ))
        return list(results)

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    @property
    def metrics(self) -> Dict[str, Any]:
        return {
            "llm_query_calls": self._call_count,
            "llm_batch_calls": self._batch_count,
        }
