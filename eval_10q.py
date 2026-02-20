#!/usr/bin/env python3
"""
RDMD: 10-question sweep with checkpointing + live progress.

Writes:
  data/rdmd_10q_results.partial.json  (updated after every question)
  data/rdmd_10q_results.json          (final)

This is intentionally not a "benchmark grade" judge. Correctness is a simple
containment smoke check: expected substring in answer.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

from store import ArtifactStore
from iterative_template import run_rdmd
from run_marriage import load_question, ingest_sessions


def _simple_correct(expected: str, answer: str) -> bool:
    if not expected:
        return False
    return expected.lower().strip() in (answer or "").lower()


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/longmemeval_s_cleaned.json")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--max-cycles", type=int, default=3)
    ap.add_argument("--per-question-timeout-s", type=int, default=240)
    ap.add_argument("--no-resume", action="store_true", help="Ignore any existing partial file")
    ap.add_argument("--out", default="data/rdmd_10q_results.json")
    args = ap.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not set")

    out_path = Path(args.out)
    partial_path = out_path.with_suffix(".partial.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    started = time.time()

    # Resume from partial if present (best-effort).
    if (not args.no_resume) and partial_path.exists():
        try:
            partial = json.loads(partial_path.read_text(encoding="utf-8"))
            prev = partial.get("results")
            if isinstance(prev, list):
                rows = [r for r in prev if isinstance(r, dict)]
                print(f"RESUMING from {len(rows)} completed questions", flush=True)
        except Exception:
            pass

    for idx in range(len(rows), args.n):
        q = load_question(args.dataset, idx)
        store = ArtifactStore(base_path=f"data_rdmd_batch/q{idx}")
        store.clear_sessions()
        ingest_sessions(store, q)

        r: Dict[str, Any]
        m: Dict[str, Any]
        t0 = time.time()
        try:
            r = await asyncio.wait_for(
                run_rdmd(store=store, query=q["question"], max_cycles=args.max_cycles),
                timeout=float(args.per_question_timeout_s),
            )
            m = r.get("metrics", {}) or {}
        except asyncio.TimeoutError:
            r = {
                "run_id": None,
                "answer": "",
                "evidence_ids": [],
                "metrics": {},
                "trace_dir": None,
            }
            m = {"total_elapsed_ms": int((time.time() - t0) * 1000), "errors": ["timeout"]}
        except Exception as e:
            r = {
                "run_id": None,
                "answer": "",
                "evidence_ids": [],
                "metrics": {},
                "trace_dir": None,
            }
            m = {"total_elapsed_ms": int((time.time() - t0) * 1000), "errors": [f"exception: {e!r}"]}

        answer = r.get("answer", "")
        expected = q.get("expected", "")
        ok = _simple_correct(expected, answer)

        row = {
            "idx": idx,
            "question_id": q.get("question_id"),
            "question_type": q.get("question_type"),
            "question": q.get("question"),
            "expected": expected,
            "answer": answer,
            "correct_contains_expected": ok,
            "cycles": m.get("cycles"),
            "coverage": m.get("coverage"),
            "sessions_searched": m.get("sessions_searched"),
            "search_terms": m.get("search_terms"),
            "llm_batch_calls": m.get("llm_batch_calls"),
            "llm_query_calls": m.get("llm_query_calls"),
            "latency_ms": m.get("total_elapsed_ms"),
            "errors": m.get("errors"),
            "evidence_ids": r.get("evidence_ids"),
            "trace_dir": r.get("trace_dir"),
        }
        rows.append(row)

        # Checkpoint after each question
        partial_path.write_text(
            json.dumps(
                {
                    "dataset": args.dataset,
                    "n": args.n,
                    "max_cycles": args.max_cycles,
                    "elapsed_ms": int((time.time() - started) * 1000),
                    "results": rows,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        print(
            f"[{idx+1}/{args.n}] "
            f"{'PASS' if ok else 'FAIL'} | "
            f"{q.get('question_id')} | "
            f"{m.get('total_elapsed_ms')}ms | "
            f"errs={len(m.get('errors') or [])} | "
            f"cov={m.get('coverage')} | "
            f"{q.get('question')[:60]}...",
            flush=True,
        )

    out = {
        "dataset": args.dataset,
        "n": args.n,
        "max_cycles": args.max_cycles,
        "elapsed_ms": int((time.time() - started) * 1000),
        "results": rows,
    }
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"WROTE {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

