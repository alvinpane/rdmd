"""
RDMD Iterative Template — the fixed phase contract and loop controller.

Current: Phase 1 (setup) + Phase 2 (targeted exploration) + Phase 3 (follow-leads)
+ Phase 6 (synthesis). Phase 4/5 remain for next milestone.

The template is the execution contract: phases run in order, the model fills
in specifics, and the loop iterates until programmatic stop criteria pass.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from typing import Any, Dict, List, Optional

from state_model import RunState
from state_ops import render_state_summary
from store import ArtifactStore
from llm import OpenAIChatModel
from rlm_tools_bridge import ToolsBridge
from rlm_runtime import REPLRuntime
from trace_recorder import TraceRecorder
from trace_schema import (
    run_start, run_end,
    phase_start, phase_end,
    stop_check as stop_check_event,
    synthesis_input, synthesis_output,
    death_triggered,
)
from strategy_orchestrator import run_orchestrator_step
from codegen_executor import run_codegen_step
from life_credits import COSTS, spend, LifeCreditsExhausted


logger = logging.getLogger(__name__)

# Max cycles before forced synthesis
MAX_CYCLES = 6
# Max code execution retries per step (if codegen produces bad code)
MAX_CODE_RETRIES = 2


def _classify_exec_error(exc: str) -> str:
    """Map common runtime failures to a concise class for targeted regeneration."""
    if not exc:
        return "unknown"
    low = exc.lower()
    if "safety rejection" in low or "blocked builtin call" in low or "blocked import" in low:
        return "sandbox_violation"
    if "entity' object has no attribute 'get'" in low:
        return "entity_object_misuse"
    if "dict' object has no attribute 'lower'" in low:
        return "related_schema_mismatch"
    if "got an unexpected keyword argument" in low:
        return "bad_call_signature"
    if "attributeerror" in low and "state." in low:
        return "state_field_mismatch"
    return "generic_exec_error"


def _regen_hint(error_class: str) -> str:
    """Produce an instruction snippet to steer codegen away from known failures."""
    if error_class == "sandbox_violation":
        return (
            "Sandbox violation: Do NOT use blocked builtins (compile/eval/exec/open) or imports. "
            "Remove the offending call and use only the provided bridge API."
        )
    if error_class == "entity_object_misuse":
        return (
            "Entity misuse: entity_map values are Entity objects, not dicts. "
            "Do NOT call ent.get(...). Access ent.name / ent.evidence / ent.related / ent.sessions."
        )
    if error_class == "related_schema_mismatch":
        return (
            "Schema mismatch: finding['related'] must be a list of strings. "
            "Before update_entities(), coerce related to list[str] and drop dict/non-string entries."
        )
    if error_class == "bad_call_signature":
        return (
            "Bad call signature: use EXACT helper signatures. "
            "Do not invent kwargs to llm_batch/search/read/update_entities."
        )
    if error_class == "state_field_mismatch":
        return (
            "State fields: use only valid fields/properties (state.total_sessions, not session_total; etc.)."
        )
    return "Fix the code to run under the provided API and schema constraints."


async def run_rdmd(
    store: ArtifactStore,
    query: str,
    orchestrator_model: Optional[str] = None,
    codegen_model: Optional[str] = None,
    subcall_model: Optional[str] = None,
    max_cycles: int = MAX_CYCLES,
    trace_base_dir: str = "data/rdmd_traces",
    life_credits: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Run a single RDMD query through the templated phase loop.

    Returns dict with answer, evidence, metrics, and trace path.
    """
    run_id = f"rdmd-{uuid.uuid4().hex[:8]}"
    start_time = time.time()

    # ---- Model selection ----
    orch_model_name = orchestrator_model or os.getenv("RDMD_ORCHESTRATOR_MODEL", "gpt-4.1")
    cgen_model_name = codegen_model or os.getenv("RDMD_CODEGEN_MODEL", orch_model_name)
    sub_model_name = subcall_model or os.getenv("RDMD_SUBCALL_MODEL", orch_model_name)

    orch_llm = OpenAIChatModel(model=orch_model_name)
    cgen_llm = OpenAIChatModel(model=cgen_model_name)
    sub_llm = OpenAIChatModel(model=sub_model_name)

    # ---- Initialize state ----
    state = RunState(run_id=run_id, query=query)
    recorder = TraceRecorder(run_id=run_id, base_dir=trace_base_dir)

    # Count total sessions
    all_sessions = await store.list_sessions_async()
    state.total_sessions = len(all_sessions)

    # ---- Initialize life credits ----
    try:
        init_credits = int(
            life_credits
            if life_credits is not None
            else os.getenv("RDMD_LIFE_CREDITS", str(getattr(state, "life_credits", 200)))
        )
    except Exception:
        init_credits = int(getattr(state, "life_credits", 200))
    state.life_credits = init_credits
    state.life_spent = 0
    state.life_earned = 0
    state.life_deaths = []
    state.life_last_events = []

    # ---- Initialize bridge and REPL ----
    bridge = ToolsBridge(store=store, subcall_llm=sub_llm, state=state, recorder=recorder)
    repl = REPLRuntime(bridge=bridge, state=state, recorder=recorder)

    # ---- Trace run start ----
    model_config = {
        "orchestrator": orch_model_name,
        "codegen": cgen_model_name,
        "subcall": sub_model_name,
    }
    recorder.record(run_start(
        run_id, query, model_config,
        {"total_sessions": state.total_sessions},
    ))

    logger.info(f"[{run_id}] Starting RDMD: {query[:60]}...")
    logger.info(f"[{run_id}] Models: orch={orch_model_name} cgen={cgen_model_name} sub={sub_model_name}")
    logger.info(f"[{run_id}] Sessions: {state.total_sessions}")

    # ==================================================================
    # PHASE 1: Setup
    # ==================================================================
    state.current_phase = "phase1"
    state.phase_history.append("phase1")
    step = recorder.next_step()
    recorder.record(phase_start(run_id, step, "phase1", "Initialize state"))
    recorder.save_state_snapshot(step, state)
    recorder.record(phase_end(run_id, step, "phase1", 0, "ok"))

    # ==================================================================
    # MAIN LOOP: Phase 2 + Phase 3 (M2)
    # ==================================================================
    answer = ""
    evidence_ids: List[str] = []
    died_reason: Optional[str] = None
    died_step: Optional[int] = None
    LOW_CREDITS_THRESHOLD = 25

    for cycle in range(max_cycles):
        state.cycle = cycle + 1
        state.life_spent_at_cycle_start = state.life_spent
        logger.info(f"[{run_id}] Cycle {state.cycle}/{max_cycles}")

        try:
            if state.life_credits <= 0:
                died_reason = "life_credits_exhausted"
                died_step = recorder.next_step()
                recorder.record(
                    death_triggered(
                        run_id,
                        died_step,
                        state.current_phase,
                        reason=died_reason,
                        remaining=state.life_credits,
                        meta={"cycle": state.cycle},
                    )
                )
                break

            # If credits are low, stop iterating and synthesize what we have.
            if state.life_credits < LOW_CREDITS_THRESHOLD and state.cycle > 1:
                logger.warning(f"[{run_id}] Low credits ({state.life_credits}); forcing synthesis.")
                break

            # Progress tracking for no-progress guard
            before_entities = state.active_entity_count
            before_searched = len(state.searched_sessions)
            before_uncertain = len(state.uncertain_entities)

            # ---- Phase 2: Targeted Exploration ----
            if cycle == 0 or state.current_phase in ("phase2", "phase3"):
                state.current_phase = "phase2"
                state.phase_history.append("phase2")
                step = recorder.next_step()
                p2_start = time.time()
                recorder.record(phase_start(run_id, step, "phase2", "Targeted exploration"))

                # Orchestrator decides search strategy
                spend(
                    state,
                    int(COSTS.get("orchestrator_step", 0)),
                    reason="orchestrator_step",
                    meta={"phase": "phase2"},
                    recorder=recorder,
                )
                plan = await run_orchestrator_step(
                    orch_llm, state, recorder, phase_hint="phase2",
                )
                logger.info(f"[{run_id}] Orchestrator plan: {plan}")

                # Codegen translates to Python
                spend(
                    state,
                    int(COSTS.get("codegen_step", 0)),
                    reason="codegen_step",
                    meta={"phase": "phase2"},
                    recorder=recorder,
                )
                code = await run_codegen_step(cgen_llm, plan, state, recorder)

                # Execute in REPL
                exec_ok = False
                for retry in range(MAX_CODE_RETRIES + 1):
                    spend(
                        state,
                        int(COSTS.get("repl_exec", 0)),
                        reason="repl_exec",
                        meta={"phase": "phase2", "retry": retry},
                        recorder=recorder,
                    )
                    result = repl.execute(code)
                    if result.success:
                        exec_ok = True
                        break
                    else:
                        err_class = _classify_exec_error(result.exception or "")
                        logger.warning(f"[{run_id}] Code exec failed (attempt {retry + 1}): {result.exception}")
                        state.errors.append(f"phase2_exec_retry_{retry}: {result.exception}")
                        if retry < MAX_CODE_RETRIES:
                            # Ask codegen to fix
                            step = recorder.next_step()
                            fix_plan = plan
                            fix_plan.constraints = (
                                f"{plan.constraints}\n\n"
                                f"PREVIOUS CODE FAILED with error:\n{result.exception}\n"
                                f"ERROR_CLASS={err_class}\n"
                                f"{_regen_hint(err_class)}\n"
                                f"Fix the code. Do not repeat the same mistake."
                            )
                            spend(
                                state,
                                int(COSTS.get("codegen_step", 0)),
                                reason="codegen_step_retry",
                                meta={"phase": "phase2", "retry": retry},
                                recorder=recorder,
                            )
                            code = await run_codegen_step(cgen_llm, fix_plan, state, recorder)

                p2_elapsed = int((time.time() - p2_start) * 1000)
                recorder.record(phase_end(
                    run_id, step, "phase2", p2_elapsed,
                    "ok" if exec_ok else "error",
                ))
                recorder.save_state_snapshot(step, state)

            # ---- Phase 3: Follow Leads / Recovery ----
            # Run Phase 3 when Phase 2 is insufficient:
            # - no entities found, or
            # - uncertain/conflicted entities remain
            needs_phase3 = (
                state.active_entity_count == 0
                or len(state.uncertain_entities) > 0
                or len(state.conflicted_entities) > 0
            )
            if needs_phase3:
                state.current_phase = "phase3"
                state.phase_history.append("phase3")
                step = recorder.next_step()
                p3_start = time.time()
                recorder.record(phase_start(run_id, step, "phase3", "Follow leads / recovery search"))

                spend(
                    state,
                    int(COSTS.get("orchestrator_step", 0)),
                    reason="orchestrator_step",
                    meta={"phase": "phase3"},
                    recorder=recorder,
                )
                plan3 = await run_orchestrator_step(
                    orch_llm, state, recorder, phase_hint="phase3",
                )
                logger.info(f"[{run_id}] Phase3 plan: {plan3}")

                spend(
                    state,
                    int(COSTS.get("codegen_step", 0)),
                    reason="codegen_step",
                    meta={"phase": "phase3"},
                    recorder=recorder,
                )
                code3 = await run_codegen_step(cgen_llm, plan3, state, recorder)

                exec3_ok = False
                for retry in range(MAX_CODE_RETRIES + 1):
                    spend(
                        state,
                        int(COSTS.get("repl_exec", 0)),
                        reason="repl_exec",
                        meta={"phase": "phase3", "retry": retry},
                        recorder=recorder,
                    )
                    result3 = repl.execute(code3)
                    if result3.success:
                        exec3_ok = True
                        break
                    err_class = _classify_exec_error(result3.exception or "")
                    logger.warning(f"[{run_id}] Phase3 code exec failed (attempt {retry + 1}): {result3.exception}")
                    state.errors.append(f"phase3_exec_retry_{retry}: {result3.exception}")
                    if retry < MAX_CODE_RETRIES:
                        step = recorder.next_step()
                        fix_plan3 = plan3
                        fix_plan3.constraints = (
                            f"{plan3.constraints}\n\n"
                            f"PREVIOUS CODE FAILED with error:\n{result3.exception}\n"
                            f"ERROR_CLASS={err_class}\n"
                            f"{_regen_hint(err_class)}\n"
                            f"Fix the code. Do not repeat the same mistake."
                        )
                        spend(
                            state,
                            int(COSTS.get("codegen_step", 0)),
                            reason="codegen_step_retry",
                            meta={"phase": "phase3", "retry": retry},
                            recorder=recorder,
                        )
                        code3 = await run_codegen_step(cgen_llm, fix_plan3, state, recorder)

                p3_elapsed = int((time.time() - p3_start) * 1000)
                recorder.record(phase_end(
                    run_id, step, "phase3", p3_elapsed,
                    "ok" if exec3_ok else "error",
                ))
                recorder.save_state_snapshot(step, state)

            # Record this cycle's total cost for next cycle's state summary.
            state.life_last_cycle_cost = state.life_spent - state.life_spent_at_cycle_start

            # ---- Stop check (simplified for M1 — no Phase 5 yet) ----
            step = recorder.next_step()
            uncertain = state.uncertain_entities
            conflicted = state.conflicted_entities
            coverage = state.coverage
            diversity = len(set(state.search_terms_used))

            should_stop = (
                state.active_entity_count > 0
                and len(uncertain) == 0
                and len(conflicted) == 0
            ) or cycle >= max_cycles - 1

            recorder.record(stop_check_event(
                run_id, step,
                uncertain_count=len(uncertain),
                conflicted_count=len(conflicted),
                coverage=coverage,
                search_diversity=diversity,
                decision="stop" if should_stop else "continue",
                reason="M2: stop when entities are stable or max cycles reached" if should_stop else "",
            ))

            if should_stop:
                break

            # No-progress gate: if nothing changed, don't spin forever.
            after_entities = state.active_entity_count
            after_searched = len(state.searched_sessions)
            after_uncertain = len(state.uncertain_entities)
            entity_delta = after_entities - before_entities
            searched_delta = after_searched - before_searched
            uncertain_delta = before_uncertain - after_uncertain
            if entity_delta == 0 and searched_delta == 0 and uncertain_delta == 0:
                # If we're making no progress, stop early and synthesize what we have.
                logger.warning(f"[{run_id}] No progress this cycle; stopping early.")
                break

            # If not stopping, let orchestrator decide next phase
            step = recorder.next_step()
            spend(
                state,
                int(COSTS.get("orchestrator_step", 0)),
                reason="orchestrator_step",
                meta={"phase": "phase_next"},
                recorder=recorder,
            )
            plan = await run_orchestrator_step(orch_llm, state, recorder)
            state.current_phase = plan.phase or "phase2"
        except LifeCreditsExhausted as e:
            # Hard death: stop immediately, no negative credit balances.
            state.life_credits = 0
            died_reason = "life_credits_exhausted"
            died_step = recorder.next_step()
            recorder.record(
                death_triggered(
                    run_id,
                    died_step,
                    state.current_phase,
                    reason=died_reason,
                    remaining=0,
                    meta={
                        "cycle": state.cycle,
                        "spend_reason": getattr(e, "reason", ""),
                        "spend_meta": getattr(e, "meta", {}),
                    },
                )
            )
            break

    # ==================================================================
    # PHASE 6: Synthesis
    # ==================================================================
    state.current_phase = "phase6"
    state.phase_history.append("phase6")
    step = recorder.next_step()
    recorder.record(phase_start(run_id, step, "phase6", "Final synthesis"))

    # If dead, skip synthesis.
    if died_reason:
        recorder.record(phase_end(run_id, step, "phase6", 0, "skipped_dead"))
    else:
        # Spend credits for synthesis call (control-plane LLM).
        spend(
            state,
            int(COSTS.get("synthesis", 0)),
            reason="synthesis",
            meta={},
            recorder=recorder,
        )

    confirmed = [
        state.entity_map[k] for k in state.confirmed_entities
    ]
    all_active = [
        e for e in state.entity_map.values() if e.status == "active"
    ]

    # Build synthesis prompt
    entity_lines = []
    for e in (confirmed or all_active):
        sessions = sorted(set(ev.session_id for ev in e.evidence))
        quotes = [ev.quote for ev in e.evidence if ev.quote][:3]
        entity_lines.append(
            f"- {e.name} ({e.entity_type}, confidence={e.confidence:.2f})\n"
            f"  Sessions: {', '.join(sessions[:5])}\n"
            f"  Evidence: {'; '.join(q[:200] for q in quotes)}"
        )

    synth_prompt = (
        f"Based on the confirmed evidence below, answer this question:\n\n"
        f"Question: {query}\n\n"
        f"Confirmed entities ({len(confirmed or all_active)}):\n"
        + "\n".join(entity_lines) + "\n\n"
        f"Rules:\n"
        f"- Only use facts from the evidence above\n"
        f"- For counts, enumerate items then give the total\n"
        f"- Be specific and cite session IDs\n"
        f"- If evidence is incomplete, say so"
    )

    if not died_reason:
        # Hard support check: if we have no evidence at all, this is fatal.
        evidence_ids = sorted(
            set(
                ev.session_id
                for e in (confirmed or all_active)
                for ev in e.evidence
                if getattr(ev, "session_id", None)
            )
        )
        if not (confirmed or all_active) or not evidence_ids:
            died_reason = "no_grounded_support_for_synthesis"
            died_step = recorder.next_step()
            recorder.record(
                death_triggered(
                    run_id,
                    died_step,
                    "phase6",
                    reason=died_reason,
                    remaining=state.life_credits,
                    meta={"active_entities": len(all_active), "evidence_ids": len(evidence_ids)},
                )
            )
            recorder.record(phase_end(run_id, step, "phase6", 0, "dead_no_support"))
        else:
            recorder.record(synthesis_input(
                run_id, step,
                [e.to_dict() for e in (confirmed or all_active)],
                synth_prompt,
            ))

            answer = await orch_llm.call_text(
                messages=[{"role": "user", "content": synth_prompt}],
            )
            answer = answer.strip()

            recorder.record(synthesis_output(run_id, step, answer, evidence_ids))
            recorder.record(phase_end(run_id, step, "phase6", 0, "ok"))

    # ==================================================================
    # FINALIZE
    # ==================================================================
    total_elapsed = int((time.time() - start_time) * 1000)

    metrics = {
        "cycles": state.cycle,
        "total_elapsed_ms": total_elapsed,
        "entities_found": state.active_entity_count,
        "confirmed": len(state.confirmed_entities),
        "uncertain": len(state.uncertain_entities),
        "conflicted": len(state.conflicted_entities),
        "coverage": round(state.coverage, 3),
        "sessions_searched": len(state.searched_sessions),
        "search_terms": len(state.search_terms_used),
        "llm_query_calls": bridge.metrics["llm_query_calls"],
        "llm_batch_calls": bridge.metrics["llm_batch_calls"],
        "repl_execs": repl.exec_count,
        "trace_events": recorder.event_count,
        "errors": state.errors,
        "models": model_config,
        "life": {
            "initial": init_credits,
            "remaining": state.life_credits,
            "spent": state.life_spent,
            "earned": state.life_earned,
            "died": bool(died_reason),
            "died_reason": died_reason or "",
            "died_step": died_step or 0,
        },
    }

    recorder.record(run_end(run_id, answer, evidence_ids, metrics))
    recorder.save_state_snapshot(step, state)
    recorder.save_summary({
        "run_id": run_id,
        "query": query,
        "answer": answer,
        "evidence_ids": evidence_ids,
        "metrics": metrics,
    })

    logger.info(f"[{run_id}] Done in {total_elapsed}ms. "
                f"Entities: {state.active_entity_count} "
                f"({len(state.confirmed_entities)} confirmed). "
                f"Answer: {answer[:80]}...")

    return {
        "run_id": run_id,
        "answer": answer,
        "evidence_ids": evidence_ids,
        "metrics": metrics,
        "trace_dir": str(recorder.run_dir),
    }
