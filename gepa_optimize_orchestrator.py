#!/usr/bin/env python3
"""
GEPA optimize_anything integration for RDMD orchestrator prompt optimization.

Uses GEPA's Generalization mode to evolve the orchestrator system prompt.
The evaluator runs RDMD on LongMemEval questions, returning pass/fail scores
and rich Actionable Side Information (ASI) from traces.

Usage:
  python gepa_optimize_orchestrator.py

Requires:
  - OPENAI_API_KEY env var
  - gepa package installed (pip install gepa)
  - LongMemEval dataset at DMD2/data/longmemeval_500.json
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import glob
import logging
from pathlib import Path
from typing import Any, Dict, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gepa.optimize_anything as oa
from gepa.optimize_anything import (
    optimize_anything,
    GEPAConfig,
    EngineConfig,
    ReflectionConfig,
)

from store import ArtifactStore
from llm import OpenAIChatModel
from iterative_template import run_rdmd
from run_benchmark_rdmd import check_answer, _parse_question_item, _ingest_haystack

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("gepa_rdmd")


# ---------------------------------------------------------------------------
# Dataset: split LongMemEval questions into train / val
# ---------------------------------------------------------------------------

def load_questions(dataset_path: str, indices: list[int]) -> list[dict]:
    with open(dataset_path) as f:
        data = json.load(f)
    questions = []
    for idx in indices:
        if 0 <= idx < len(data):
            q = _parse_question_item(data[idx], idx)
            q["_raw_item"] = data[idx]
            questions.append(q)
    return questions


# Train on these 5 "always-failing" questions we've been experimenting with
TRAIN_INDICES = [2, 39, 72, 77, 79]

# Validate on a different set of hard questions (also from the DMD2 failure set)
# These are questions RDMD hasn't been tuned against
VAL_INDICES = [8, 15, 28, 44, 61]

DATASET_PATH = "DMD2/data/longmemeval_500.json"


# ---------------------------------------------------------------------------
# The evaluator: run RDMD with the candidate orchestrator prompt, return ASI
# ---------------------------------------------------------------------------

ORCH_MODEL = "gpt-5.2-codex"
CODEGEN_MODEL = "gpt-5.2-codex"
SUB_MODEL = "gpt-5.2-codex"
MAX_CYCLES = 4
LIFE_CREDITS = 350


async def _run_one_question(
    candidate_prompt: str,
    question: dict,
) -> dict:
    """Run RDMD on a single question with the candidate orchestrator prompt."""
    import strategy_orchestrator

    original_prompt = strategy_orchestrator.ORCHESTRATOR_SYSTEM_PROMPT
    strategy_orchestrator.ORCHESTRATOR_SYSTEM_PROMPT = candidate_prompt

    try:
        idx = question["idx"]
        raw_item = question["_raw_item"]

        store = ArtifactStore(
            base_path=f"data/gepa_stores/q{idx}_{int(time.time())}"
        )
        store.clear_sessions()
        _ingest_haystack(store, question)

        trace_base = f"data/gepa_traces/q{idx}_{int(time.time())}"

        result = await run_rdmd(
            store=store,
            query=question["question"],
            orchestrator_model=ORCH_MODEL,
            codegen_model=CODEGEN_MODEL,
            subcall_model=SUB_MODEL,
            max_cycles=MAX_CYCLES,
            trace_base_dir=trace_base,
            life_credits=LIFE_CREDITS,
        )

        answer = result.get("answer", "")
        metrics = result.get("metrics", {})
        trace_dir = result.get("trace_dir", "")

        judge_llm = OpenAIChatModel(model="gpt-4.1")
        passed, judge_reason = await check_answer(
            judge_llm,
            question["question"],
            answer,
            question["expected"],
            question_type=question.get("question_type"),
        )

        # Collect orchestrator plans from traces for ASI
        orch_plans = []
        if trace_dir and os.path.isdir(trace_dir):
            prompt_dir = os.path.join(trace_dir, "prompts")
            if os.path.isdir(prompt_dir):
                for f in sorted(glob.glob(os.path.join(prompt_dir, "*orchestrator_output.txt"))):
                    try:
                        text = Path(f).read_text()[:1000]
                        orch_plans.append(text)
                    except Exception:
                        pass

        # Clean up store
        import shutil
        try:
            shutil.rmtree(store.base_path, ignore_errors=True)
        except Exception:
            pass

        life = metrics.get("life", {})

        return {
            "passed": passed,
            "answer": answer[:500],
            "expected": question["expected"][:200],
            "judge_reason": judge_reason[:300],
            "question": question["question"],
            "question_type": question.get("question_type", ""),
            "idx": idx,
            "cycles": metrics.get("cycles", 0),
            "life_spent": life.get("spent", 0),
            "life_earned": life.get("earned", 0),
            "life_remaining": life.get("remaining", 0),
            "died": life.get("died", False),
            "died_reason": life.get("died_reason", ""),
            "entities_found": metrics.get("entities_found", 0),
            "confirmed": metrics.get("confirmed", 0),
            "coverage": metrics.get("coverage", 0),
            "orchestrator_plans": orch_plans[:6],
            "errors": (metrics.get("errors") or [])[:3],
        }
    finally:
        strategy_orchestrator.ORCHESTRATOR_SYSTEM_PROMPT = original_prompt


def evaluate(candidate: str, example: dict) -> tuple[float, dict]:
    """
    GEPA evaluator: run RDMD with the candidate orchestrator prompt on one question.

    Returns (score, side_info) where:
    - score: 1.0 if passed, 0.0 if failed
    - side_info: rich ASI with traces, life stats, orchestrator plans, judge feedback
    """
    question = example

    try:
        result = asyncio.run(_run_one_question(candidate, question))
    except Exception as e:
        oa.log(f"RDMD execution error: {e}")
        return 0.0, {
            "score": 0.0,
            "error": str(e)[:500],
            "question": question["question"],
            "idx": question["idx"],
        }

    score = 1.0 if result["passed"] else 0.0

    # Log key diagnostics as ASI
    oa.log(f"Q{result['idx']}: {'PASS' if result['passed'] else 'FAIL'}")
    oa.log(f"Question: {result['question']}")
    oa.log(f"Answer: {result['answer'][:200]}")
    oa.log(f"Expected: {result['expected'][:200]}")
    oa.log(f"Judge: {result['judge_reason']}")
    oa.log(f"Cycles: {result['cycles']} | Life: spent={result['life_spent']} earned={result['life_earned']} remaining={result['life_remaining']}")
    oa.log(f"Entities: {result['entities_found']} ({result['confirmed']} confirmed) | Coverage: {result['coverage']:.1%}")

    if result.get("died"):
        oa.log(f"DIED: {result['died_reason']}")

    if result.get("errors"):
        oa.log(f"Errors: {'; '.join(result['errors'][:3])}")

    # Include orchestrator plans so GEPA can see how the prompt shaped planning
    for i, plan in enumerate(result.get("orchestrator_plans", [])[:4]):
        oa.log(f"\n--- Orchestrator Plan (step {i+1}) ---\n{plan[:600]}")

    return score, {
        "score": score,
        "scores": {"pass_rate": score},
        **result,
    }


# ---------------------------------------------------------------------------
# Extract current orchestrator prompt as seed
# ---------------------------------------------------------------------------

def get_current_orchestrator_prompt() -> str:
    from strategy_orchestrator import ORCHESTRATOR_SYSTEM_PROMPT
    return ORCHESTRATOR_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# Main: run GEPA optimization
# ---------------------------------------------------------------------------

def main():
    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY not set")
        return 1

    # Load datasets
    train_questions = load_questions(DATASET_PATH, TRAIN_INDICES)
    val_questions = load_questions(DATASET_PATH, VAL_INDICES)

    if not train_questions:
        print(f"ERROR: No training questions loaded from {DATASET_PATH}")
        return 1

    logger.info(f"Train questions: {len(train_questions)} ({TRAIN_INDICES})")
    logger.info(f"Val questions: {len(val_questions)} ({VAL_INDICES})")

    seed_prompt = get_current_orchestrator_prompt()
    logger.info(f"Seed prompt length: {len(seed_prompt)} chars")

    # Create output dirs
    os.makedirs("data/gepa_stores", exist_ok=True)
    os.makedirs("data/gepa_traces", exist_ok=True)

    result = optimize_anything(
        seed_candidate=seed_prompt,
        evaluator=evaluate,
        dataset=train_questions,
        valset=val_questions,
        objective=(
            "Optimize the orchestrator system prompt for a memory retrieval agent. "
            "The orchestrator plans search strategies over conversation session histories "
            "to answer questions. It receives a state summary with life credits (budget), "
            "search coverage, entity map, and reasoning memory. It outputs structured prose "
            "plans that a codegen model translates to Python. The goal is to maximize the "
            "pass rate on diverse question types (single-session, multi-session, temporal). "
            "Key behaviors to optimize: search term selection, evidence extraction strategy, "
            "budget-aware planning, and knowing when to synthesize vs keep searching."
        ),
        background=(
            "This is the RDMD system (Recursive Dynamic Memory Discovery). "
            "The orchestrator prompt is shown to a gpt-5.2-codex model. "
            "It sees: query, entity map, coverage, search terms used, life credits "
            "(remaining/spent/earned), last cycle cost, projected runway, and reasoning memory. "
            "It outputs: Phase, Reasoning, Intent, Constraints, Selection Policy, "
            "Expected Outputs, Stop Policy. "
            "The codegen model then writes Python to execute the plan using: "
            "search(), read(), llm_query(), llm_batch(), update_entities(). "
            "Search costs 2/cycle flat (unlimited). Read costs 3. llm_batch costs 6+N (cap 26). "
            "Life credits start at 350; hitting 0 = death. "
            "Common failure modes: (1) can't find the right session via search terms, "
            "(2) extracts entities but misses the specific answer detail, "
            "(3) repeats same search strategy across cycles without adapting. "
            "The prompt must be general — it handles ALL question types, not specific ones."
        ),
        config=GEPAConfig(
            engine=EngineConfig(
                max_metric_calls=50,
                parallel=False,
            ),
            reflection=ReflectionConfig(
                reflection_lm=oa.make_litellm_lm("openai/gpt-5.2-codex"),
            ),
        ),
    )

    # Save results
    out_dir = Path("data/gepa_results")
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / f"gepa_orch_prompt_{int(time.time())}.json"
    out_data = {
        "best_score": result.best_score if hasattr(result, "best_score") else None,
        "best_candidate": result.best_candidate if hasattr(result, "best_candidate") else str(result),
        "seed_prompt_length": len(seed_prompt),
    }
    out_path.write_text(json.dumps(out_data, indent=2, default=str))
    logger.info(f"Results saved to {out_path}")

    # Also save the best prompt as a standalone file
    best_prompt_path = out_dir / "best_orchestrator_prompt.txt"
    best = result.best_candidate if hasattr(result, "best_candidate") else str(result)
    best_prompt_path.write_text(best if isinstance(best, str) else json.dumps(best))
    logger.info(f"Best prompt saved to {best_prompt_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
