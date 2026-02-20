#!/usr/bin/env python3
"""
RDMD LongMemEval benchmark runner (S or M).

Goal: apples-to-apples comparison with DMD2's runner by:
- Using the same dataset JSON format (LongMemEval raw items)
- Using the same LLM-as-judge prompts as DMD2/run_benchmark.py
- Writing per-question traces (RDMD already writes per-run traces)

Usage examples:
  # Run first 10 questions from LongMemEval-S
  python run_benchmark_rdmd.py --mode s --questions 10

  # Run specific indices from LongMemEval-M
  python run_benchmark_rdmd.py --mode m --indices 0,3,9

Outputs:
  data/rdmd_benchmark_results/<run_id>.json
  data/rdmd_benchmark_logs/<run_id>.log
  data/rdmd_benchmark_traces/<run_id>/q<idx>/<rdmd-run-id>/*
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from store import ArtifactStore
from llm import OpenAIChatModel
from iterative_template import run_rdmd


def setup_logging(run_id: str) -> logging.Logger:
    log_dir = Path("data/rdmd_benchmark_logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / f"{run_id}.log"

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(logging.INFO)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    root_logger.handlers.clear()
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)

    return logging.getLogger("rdmd_benchmark")


def _load_dataset(dataset_path: str) -> List[Dict[str, Any]]:
    with open(dataset_path, "r") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Dataset must be a JSON array")
    return data


def _parse_question_item(item: Dict[str, Any], idx: int) -> Dict[str, Any]:
    return {
        "idx": idx,
        "question_id": item.get("question_id", f"q{idx}"),
        "question": item.get("question", ""),
        "expected": str(item.get("answer", "")),
        "question_type": item.get("question_type", "unknown"),
        "question_date": item.get("question_date"),
        "haystack_sessions": item.get("haystack_sessions", []),
        "haystack_session_ids": item.get("haystack_session_ids", []),
        "haystack_dates": item.get("haystack_dates", []),
    }


def _ingest_haystack(store: ArtifactStore, q: Dict[str, Any]) -> int:
    sessions = q.get("haystack_sessions") or []
    session_ids = q.get("haystack_session_ids") or []
    session_dates = q.get("haystack_dates") or []
    count = 0
    for i, msgs in enumerate(sessions):
        sid = session_ids[i] if i < len(session_ids) else f"session_{i}"
        date = session_dates[i] if i < len(session_dates) else None
        metadata = {"date": date} if date else {}
        store.write_session(f"lme_{sid}", msgs, metadata=metadata)
        count += 1
    return count


async def check_answer(
    judge_llm: OpenAIChatModel,
    question: str,
    answer: str,
    expected: str,
    question_type: Optional[str] = None,
) -> Tuple[bool, str]:
    """
    LLM-as-judge correctness check.

    IMPORTANT: This intentionally mirrors the prompts in DMD2/run_benchmark.py
    to keep comparisons honest.
    """
    # Category-specific prompt (copied from DMD2/run_benchmark.py)
    if question_type in ["single-session-user", "single-session-assistant", "multi-session"]:
        prompt_content = f"""Evaluate if the model response contains the correct answer to the question.

I will give you a question, a correct answer, and a response from a model.
Please set correct=true if the response contains the correct answer. Otherwise, set correct=no.
If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also set correct=true.
If the response only contains a subset of the information required by the answer, set correct=false

Question: {question}

Correct Answer: {expected}

Model Response: {answer}

Evaluation criteria:
- Set correct=true if the response contains the correct answer
- Set correct=true if the response is equivalent to the correct answer or contains intermediate steps
- Set correct=false if the response is incorrect or missing key information

Provide your evaluation as JSON with:
- reasoning: One sentence explanation
- correct: true or false"""

    elif question_type == "temporal-reasoning":
        prompt_content = f"""I will give you a question, a correct answer, and a response from a model.
Please set correct=true if the response contains the correct answer. Otherwise, set correct=false.
If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also set correct=true.
If the response only contains a subset of the information required by the answer, answer correct=false.
In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct.

Question: {question}
Gold answer: {expected}
Generated answer: {answer}

First, provide a short (one sentence) explanation of your reasoning. Short reasoning is preferred.
If it's correct, set correct=true.

Provide your evaluation as JSON with:
- reasoning: One sentence explanation
- correct: true or false"""

    elif question_type == "knowledge-update":
        prompt_content = f"""I will give you a question, a correct answer, and a response from a model.
Please set correct=true if the response contains the correct answer. Otherwise, set correct=false.
If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.

Question: {question}
Gold answer: {expected}
Generated answer: {answer}

First, provide a short (one sentence) explanation of your reasoning. Short reasoning is preferred.
If it's correct, set correct=true.

Provide your evaluation as JSON with:
- reasoning: One sentence explanation
- correct: true or false"""

    elif question_type == "single-session-preference":
        prompt_content = f"""I will give you a question, a answer for desired personalized response, and a response from a model.
Please set correct=true if the response satisfies the desired response. Otherwise, set correct=false.
The model does not need to reflect all the points in the desired response. The response is correct as long as it recalls and utilizes the user's personal information correctly.

Question: {question}
Gold answer: {expected}
Generated answer: {answer}

First, provide a short (one sentence) explanation of your reasoning. Short reasoning is preferred.
If it's correct, set correct=true.

Provide your evaluation as JSON with:
- reasoning: One sentence explanation
- correct: true or false"""

    else:
        prompt_content = f"""Your task is to label an answer to a question as 'CORRECT' or 'WRONG'. You will be given the following data:
(1) a question (posed by one user to another user),
(2) a 'gold' (ground truth) answer,
(3) a generated answer
which you will score as CORRECT/WRONG.

The point of the question is to ask about something one user should know about the other user based on their prior conversations.
The gold answer will usually be a concise and short answer that includes the referenced topic.
The generated answer might be much longer, but you should be generous with your grading - as long as it touches on the same topic as the gold answer, it should be counted as CORRECT.

For time related questions, be generous with formatting differences.
There's an edge case where the actual answer can't be found in the data and in that case the gold answer will say so (e.g. 'You did not mention this information.'); if the generated answer says that it cannot be answered or it doesn't know all the details, it should be counted as CORRECT.

Question: {question}
Gold answer: {expected}
Generated answer: {answer}

First, provide a short (one sentence) explanation of your reasoning. Short reasoning is preferred.
If it's correct, set correct=true.

Provide your evaluation as JSON with:
- reasoning: One sentence explanation
- correct: true or false"""

    try:
        response = await judge_llm.call_text([{"role": "user", "content": prompt_content}])
        response_text = (response or "").strip()
        import re

        json_match = re.search(r"\{[^}]+\}", response_text, re.DOTALL)
        if json_match:
            try:
                result = json.loads(json_match.group())
                passed = result.get("correct", False)
                if isinstance(passed, str):
                    passed = passed.lower() == "true"
                reasoning = result.get("reasoning", response_text)
                return bool(passed), str(reasoning)
            except json.JSONDecodeError:
                pass

        # fallback
        rl = response_text.lower()
        if "correct=true" in rl or '"correct": true' in rl or "'correct': true" in rl:
            return True, response_text
        if "correct=false" in rl or '"correct": false' in rl or "'correct': false" in rl:
            return False, response_text
        return False, response_text
    except Exception as e:
        return False, f"Judge error: {e}"


async def run_single_question(
    bench_run_id: str,
    dataset_path: str,
    q_index: int,
    item: Dict[str, Any],
    judge_llm: OpenAIChatModel,
    logger: logging.Logger,
    orch_model: Optional[str],
    codegen_model: Optional[str],
    sub_model: Optional[str],
    max_cycles: int,
) -> Dict[str, Any]:
    q = _parse_question_item(item, q_index)
    q_id = q["question_id"]
    q_type = q["question_type"]
    q_text = q["question"]
    q_expected = q["expected"]

    logger.info(f"[Q{q_index}] Starting: {q_text[:80]}...")
    logger.info(f"[Q{q_index}] Type: {q_type}, Expected: {q_expected[:60]}...")

    start = time.time()

    store = ArtifactStore(base_path=f"data/rdmd_benchmark_stores/{bench_run_id}/q{q_index}")
    store.clear_sessions()
    session_count = _ingest_haystack(store, q)

    trace_base = f"data/rdmd_benchmark_traces/{bench_run_id}/q{q_index}"
    try:
        result = await run_rdmd(
            store=store,
            query=q_text,
            orchestrator_model=orch_model,
            codegen_model=codegen_model,
            subcall_model=sub_model,
            max_cycles=max_cycles,
            trace_base_dir=trace_base,
        )
        answer = result.get("answer", "")
        rdmd_trace_dir = result.get("trace_dir")
        rdmd_metrics = result.get("metrics", {})
        rdmd_errors = rdmd_metrics.get("errors") or []
        engine_error = None
    except Exception as e:
        answer = f"Error: {e}"
        rdmd_trace_dir = None
        rdmd_metrics = {}
        rdmd_errors = [str(e)]
        engine_error = str(e)

    elapsed_ms = int((time.time() - start) * 1000)
    passed, judge_reason = await check_answer(
        judge_llm, q_text, answer, q_expected, question_type=q_type
    )

    # Optional: treat judge-incorrect as a "death" signal in results/metrics for analysis.
    try:
        if isinstance(rdmd_metrics, dict):
            life = rdmd_metrics.get("life")
            if isinstance(life, dict):
                life["died_by_judge"] = (not passed)
                if not passed:
                    life["judge_reason"] = str(judge_reason)[:800]
    except Exception:
        pass

    status = "✓ PASS" if passed else "✗ FAIL"
    logger.info(f"[Q{q_index}] {status} in {elapsed_ms}ms | sessions={session_count} | trace={rdmd_trace_dir}")
    logger.info(f"[Q{q_index}] Judge: {judge_reason[:120]}")

    # Clean up store (keep traces)
    try:
        shutil.rmtree(store.base_path, ignore_errors=True)
    except Exception:
        pass

    return {
        "idx": q_index,
        "question_id": q_id,
        "question_type": q_type,
        "question_date": q.get("question_date"),
        "question": q_text,
        "expected": q_expected,
        "answer": answer,
        "passed": passed,
        "judge_reason": judge_reason,
        "elapsed_ms": elapsed_ms,
        "dataset": dataset_path,
        "rdmd": {
            "trace_dir": rdmd_trace_dir,
            "trace_base_dir": trace_base,
            "metrics": rdmd_metrics,
            "errors": rdmd_errors,
            "engine_error": engine_error,
            "judge_death": (not passed),
            "judge_death_reason": str(judge_reason)[:800] if not passed else "",
            "models": {
                "orchestrator": orch_model,
                "codegen": codegen_model,
                "subcall": sub_model,
            },
        },
    }


async def run_benchmark(
    dataset_path: str,
    questions: int,
    indices: Optional[List[int]],
    bench_run_id: str,
    logger: logging.Logger,
    orch_model: Optional[str],
    codegen_model: Optional[str],
    sub_model: Optional[str],
    max_cycles: int,
    max_concurrent_questions: int = 1,
) -> Dict[str, Any]:
    data = _load_dataset(dataset_path)

    if indices:
        chosen = [(i, data[i]) for i in indices if 0 <= i < len(data)]
        logger.info(f"Running {len(chosen)} specific questions: {indices[:15]}{'...' if len(indices) > 15 else ''}")
    else:
        chosen = [(i, q) for i, q in enumerate(data[:questions])]
        logger.info(f"Running first {len(chosen)} questions")

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not set")

    judge_llm = OpenAIChatModel(model=os.getenv("RDMD_JUDGE_MODEL", "gpt-4.1"))

    results: List[Dict[str, Any]] = []
    passed_count = 0

    # Run questions concurrently (bounded), since most time is HTTP I/O.
    # NOTE: RDMD itself can fan out subcalls via llm_batch; keep this small (2-4)
    # to avoid rate limiting or overloading the API.
    max_cq = max(1, int(max_concurrent_questions or 1))
    semaphore = asyncio.Semaphore(max_cq)

    async def _one(idx: int, item: Dict[str, Any]) -> Dict[str, Any]:
        async with semaphore:
            return await run_single_question(
                bench_run_id=bench_run_id,
                dataset_path=dataset_path,
                q_index=idx,
                item=item,
                judge_llm=judge_llm,
                logger=logger,
                orch_model=orch_model,
                codegen_model=codegen_model,
                sub_model=sub_model,
                max_cycles=max_cycles,
            )

    tasks = [asyncio.create_task(_one(idx, item)) for (idx, item) in chosen]
    completed = 0

    for fut in asyncio.as_completed(tasks):
        r = await fut
        results.append(r)
        completed += 1
        if r.get("passed"):
            passed_count += 1

        if completed % 5 == 0 or completed == len(chosen):
            logger.info(
                f">>> PROGRESS: {completed}/{len(chosen)} complete, "
                f"{passed_count}/{completed} passed ({100*passed_count/completed:.1f}%)"
            )

    # Keep stable ordering in output file
    results.sort(key=lambda x: int(x.get("idx", 0)))

    return {
        "run_id": bench_run_id,
        "timestamp": datetime.now().isoformat(),
        "dataset": dataset_path,
        "num_questions": len(results),
        "passed": passed_count,
        "pass_rate": (passed_count / len(results)) if results else 0.0,
        "engine": "RDMD",
        "engine_config": {
            "orch_model": orch_model,
            "codegen_model": codegen_model,
            "sub_model": sub_model,
            "max_cycles": max_cycles,
        },
        "results": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run LongMemEval using RDMD engine")
    ap.add_argument("--mode", choices=["s", "m"], default="s", help="Dataset mode: s or m")
    ap.add_argument("--dataset", default=None, help="Dataset path override (else uses --mode default)")
    ap.add_argument("--questions", "-n", type=int, default=20, help="Number of questions to run (if no --indices)")
    ap.add_argument("--indices", type=str, default=None, help="Comma-separated question indices (overrides --questions)")
    ap.add_argument("--indices-file", type=str, default=None, help="File containing comma-separated indices")
    ap.add_argument("--orch-model", type=str, default=None, help="Orchestrator model override")
    ap.add_argument("--codegen-model", type=str, default=None, help="Codegen model override")
    ap.add_argument("--sub-model", type=str, default=None, help="Subcall model override")
    ap.add_argument("--max-cycles", type=int, default=4, help="Max RDMD cycles per question")
    ap.add_argument(
        "--max-concurrent-questions",
        type=int,
        default=1,
        help="Run up to N questions in parallel (recommended 2-4; default 1)",
    )
    args = ap.parse_args()

    dataset_path = args.dataset
    if not dataset_path:
        dataset_path = "data/longmemeval_s_cleaned.json" if args.mode == "s" else "data/longmemeval_m_cleaned.json"

    indices: Optional[List[int]] = None
    if args.indices_file:
        txt = Path(args.indices_file).read_text().strip()
        indices = [int(x.strip()) for x in txt.split(",") if x.strip()]
    elif args.indices:
        indices = [int(x.strip()) for x in args.indices.split(",") if x.strip()]

    bench_run_id = f"rdmd_{args.mode}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    logger = setup_logging(bench_run_id)

    logger.info("=" * 70)
    logger.info(f"RDMD BENCHMARK RUN: {bench_run_id}")
    logger.info("=" * 70)
    logger.info(f"Dataset: {dataset_path}")
    logger.info(f"Max cycles: {args.max_cycles}")

    results = asyncio.run(run_benchmark(
        dataset_path=dataset_path,
        questions=args.questions,
        indices=indices,
        bench_run_id=bench_run_id,
        logger=logger,
        orch_model=args.orch_model or os.getenv("RDMD_ORCHESTRATOR_MODEL"),
        codegen_model=args.codegen_model or os.getenv("RDMD_CODEGEN_MODEL"),
        sub_model=args.sub_model or os.getenv("RDMD_SUBCALL_MODEL"),
        max_cycles=args.max_cycles,
        max_concurrent_questions=args.max_concurrent_questions,
    ))

    out_dir = Path("data/rdmd_benchmark_results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{bench_run_id}.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    logger.info("=" * 70)
    logger.info("BENCHMARK COMPLETE")
    logger.info("=" * 70)
    logger.info(f"Passed: {results['passed']}/{results['num_questions']} ({100*results['pass_rate']:.1f}%)")
    logger.info(f"Results: {out_path}")
    logger.info(f"Traces: data/rdmd_benchmark_traces/{bench_run_id}/")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

