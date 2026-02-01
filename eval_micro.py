#!/usr/bin/env python3
"""
Micro evaluation harness for DMD.

Runs a small, curated question set and reports retrieval-quality metrics.
Designed for fast iteration without full LongMemEval.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Any

from evaluation import BENCHMARK_QUESTIONS, create_sample_benchmark_data
from harness import DMDAgentHarness
from store import ArtifactStore


SEARCH_TOOLS = {
    "search_sessions",
}


def _extract_evidence_ids(answer: str) -> List[str]:
    if not answer:
        return []
    session_ids = re.findall(r"\b(?:session|sess|bench|lme)_[a-z0-9_]+\b", answer, re.IGNORECASE)
    fact_ids = re.findall(r"\bfact_[a-z0-9_]+\b", answer, re.IGNORECASE)
    combined = [s for s in (session_ids + fact_ids) if s.lower() not in ("session_id", "fact_id")]
    return sorted(set(combined))


def _parse_tool_message_content(content: str) -> Dict[str, Any]:
    try:
        return json.loads(content)
    except Exception:
        return {}


def _summarize_query(harness: DMDAgentHarness, answer: str) -> Dict[str, Any]:
    state = harness.get_state()
    messages = state.get("messages", [])

    tool_messages = [m for m in messages if m.get("role") == "tool"]
    assistant_messages = [m for m in messages if m.get("role") == "assistant"]

    tool_calls_total = sum(len(m.get("tool_calls", [])) for m in assistant_messages)
    tool_messages_total = len(tool_messages)

    search_ran = False
    evidence_opened = False
    read_file_paths = []
    open_session_ids = []

    for msg in tool_messages:
        name = msg.get("name")
        if name in SEARCH_TOOLS:
            search_ran = True
        if name in {"open_session", "read_session_snippet"}:
            evidence_opened = True
            data = _parse_tool_message_content(msg.get("content", ""))
            session_id = data.get("data", {}).get("session_id") if isinstance(data, dict) else None
            if session_id:
                open_session_ids.append(session_id)
        if name == "read_file":
            data = _parse_tool_message_content(msg.get("content", ""))
            path = data.get("data", {}).get("path") if isinstance(data, dict) else None
            if not path:
                # Fallback to arguments if present
                path = data.get("path") if isinstance(data, dict) else None
            if path and "tools_index" not in path:
                evidence_opened = True
                read_file_paths.append(path)

    evidence_ids = _extract_evidence_ids(answer)
    grounded_answer = bool(evidence_ids)

    return {
        "search_ran": search_ran,
        "evidence_opened": evidence_opened,
        "grounded_answer": grounded_answer,
        "evidence_ids": evidence_ids,
        "tool_calls_total": tool_calls_total,
        "tool_messages_total": tool_messages_total,
        "open_session_ids": open_session_ids,
        "read_file_paths": read_file_paths,
        "micro_loop_iterations": getattr(harness, "_micro_loop_iterations", 0),
        "is_memory_question": harness._is_memory_question(getattr(harness, "_current_user_query", "")),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run micro evaluation for DMD.")
    parser.add_argument("--limit", type=int, default=10, help="Number of questions to run.")
    parser.add_argument("--output", type=str, default=None, help="Output report JSON path.")
    # No mock mode: real model only
    parser.add_argument("--model", type=str, default=None, help="Override DMD_OPENAI_MODEL for this run.")
    parser.add_argument("--retries", type=int, default=2, help="Retries per question on transient errors.")
    parser.add_argument("--retry-delay", type=float, default=2.0, help="Initial retry delay in seconds.")
    args = parser.parse_args()

    if args.model:
        os.environ["DMD_OPENAI_MODEL"] = args.model

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not set. eval_micro requires a real model.")

    store = ArtifactStore()

    # Ensure benchmark data exists (for known evidence references)
    has_bench_sessions = any(s.startswith("bench_") for s in store.list_sessions())
    if not has_bench_sessions:
        create_sample_benchmark_data(store)

    questions = BENCHMARK_QUESTIONS[: max(1, args.limit)]

    run_results = []
    start = time.time()

    for q in questions:
        harness = DMDAgentHarness(store=store)
        answer = ""
        error = None
        attempt = 0
        while True:
            try:
                answer = harness.query(q.question)
                break
            except Exception as exc:
                error = str(exc)
                attempt += 1
                if attempt > args.retries:
                    answer = f"ERROR: {error}"
                    break
                delay = args.retry_delay * (2 ** (attempt - 1))
                time.sleep(delay)
        metrics = _summarize_query(harness, answer)

        run_results.append({
            "id": q.id,
            "question": q.question,
            "expected_answer": q.expected_answer,
            "answer": answer,
            "error": error,
            "metrics": metrics,
        })

    elapsed_ms = (time.time() - start) * 1000

    total = len(run_results)
    evidence_rate = sum(1 for r in run_results if r["metrics"]["evidence_opened"]) / total if total else 0
    grounded_rate = sum(1 for r in run_results if r["metrics"]["grounded_answer"]) / total if total else 0
    search_ran_count = sum(1 for r in run_results if r["metrics"]["search_ran"])
    search_open_count = sum(
        1 for r in run_results
        if r["metrics"]["search_ran"] and r["metrics"]["evidence_opened"]
    )
    search_to_open = search_open_count / search_ran_count if search_ran_count else 0
    avg_tool_calls = sum(r["metrics"]["tool_calls_total"] for r in run_results) / total if total else 0
    avg_tool_msgs = sum(r["metrics"]["tool_messages_total"] for r in run_results) / total if total else 0
    micro_loop_caps = sum(1 for r in run_results if r["metrics"]["micro_loop_iterations"] >= 3)

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_questions": total,
        "elapsed_ms": elapsed_ms,
        "metrics": {
            "evidence_rate": evidence_rate,
            "grounded_answer_rate": grounded_rate,
            "search_to_open_rate": search_to_open,
            "avg_tool_calls": avg_tool_calls,
            "avg_tool_messages": avg_tool_msgs,
            "micro_loop_cap_hits": micro_loop_caps,
        },
        "results": run_results,
    }

    output_path = args.output or str(store.output_path("eval_micro_report.json"))
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)

    summary_path = output_path.replace(".json", ".txt")
    with open(summary_path, "w") as f:
        f.write("DMD Micro Evaluation Report\n")
        f.write("=" * 32 + "\n")
        f.write(f"Total questions: {total}\n")
        f.write(f"Elapsed ms: {elapsed_ms:.0f}\n")
        f.write(f"Evidence rate: {evidence_rate:.1%}\n")
        f.write(f"Grounded answer rate: {grounded_rate:.1%}\n")
        f.write(f"Search→open rate: {search_to_open:.1%}\n")
        f.write(f"Avg tool calls: {avg_tool_calls:.2f}\n")
        f.write(f"Avg tool messages: {avg_tool_msgs:.2f}\n")
        f.write(f"Micro-loop cap hits: {micro_loop_caps}\n")
        f.write(f"Report JSON: {output_path}\n")

    print(f"Wrote report: {output_path}")
    print(f"Wrote summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
