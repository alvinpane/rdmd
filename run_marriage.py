#!/usr/bin/env python3
"""
RDMD — Run a single query through the DMD+RLM marriage architecture.

Usage:
    # Single question from LongMemEval dataset
    python run_marriage.py --dataset data/longmemeval_s_cleaned.json --index 0

    # Freeform question against existing store
    python run_marriage.py --query "How many musical activities have I started?"

    # Specify models
    python run_marriage.py --dataset data/longmemeval_s_cleaned.json --index 0 \
        --orch-model gpt-4.1 --sub-model gpt-4.1-mini

Environment variables:
    OPENAI_API_KEY          Required
    RDMD_ORCHESTRATOR_MODEL Default orchestrator model
    RDMD_CODEGEN_MODEL      Default codegen model
    RDMD_SUBCALL_MODEL      Default subcall model
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from store import ArtifactStore
from iterative_template import run_rdmd


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def load_question(dataset_path: str, index: int) -> dict:
    """Load a single question from a LongMemEval dataset."""
    with open(dataset_path, "r") as f:
        data = json.load(f)

    if index >= len(data):
        print(f"Index {index} out of range. Dataset has {len(data)} questions.")
        sys.exit(1)

    item = data[index]
    return {
        "question_id": item.get("question_id", f"q_{index}"),
        "question": item.get("question", ""),
        "expected": str(item.get("answer", "")),
        "question_type": item.get("question_type", "unknown"),
        "sessions": item.get("haystack_sessions", []),
        "session_ids": item.get("haystack_session_ids", []),
        "session_dates": item.get("haystack_dates", []),
    }


def ingest_sessions(store: ArtifactStore, question: dict) -> int:
    """Ingest sessions for a question into the store."""
    count = 0
    for i, messages in enumerate(question["sessions"]):
        sid = question["session_ids"][i] if i < len(question["session_ids"]) else f"session_{i}"
        date = question["session_dates"][i] if i < len(question["session_dates"]) else None
        metadata = {"date": date} if date else {}
        store.write_session(f"lme_{sid}", messages, metadata=metadata)
        count += 1
    return count


async def main():
    parser = argparse.ArgumentParser(description="Run RDMD marriage query")
    parser.add_argument("--dataset", type=str, help="Path to LongMemEval dataset")
    parser.add_argument("--index", type=int, default=0, help="Question index (0-based)")
    parser.add_argument("--query", type=str, help="Freeform question (uses existing store)")
    parser.add_argument("--store-path", type=str, default="data_rdmd_test",
                        help="Path for session store")
    parser.add_argument("--orch-model", type=str, help="Orchestrator model override")
    parser.add_argument("--codegen-model", type=str, help="Codegen model override")
    parser.add_argument("--sub-model", type=str, help="Subcall model override")
    parser.add_argument("--max-cycles", type=int, default=4, help="Max iteration cycles")

    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not set")
        sys.exit(1)

    setup_logging()

    # Determine query and store
    if args.dataset:
        question = load_question(args.dataset, args.index)
        store = ArtifactStore(base_path=args.store_path)
        store.clear_sessions()
        count = ingest_sessions(store, question)
        query = question["question"]
        expected = question["expected"]

        print("=" * 70)
        print(f"RDMD Marriage — Milestone 1")
        print("=" * 70)
        print(f"Question [{question['question_id']}] ({question['question_type']})")
        print(f"Q: {query}")
        print(f"Expected: {expected}")
        print(f"Sessions: {count}")
        print("=" * 70)
    elif args.query:
        store = ArtifactStore(base_path=args.store_path)
        query = args.query
        expected = None

        print("=" * 70)
        print(f"RDMD Marriage — Freeform Query")
        print("=" * 70)
        print(f"Q: {query}")
        print("=" * 70)
    else:
        print("Error: provide --dataset or --query")
        sys.exit(1)

    # Run RDMD
    result = await run_rdmd(
        store=store,
        query=query,
        orchestrator_model=args.orch_model,
        codegen_model=args.codegen_model,
        subcall_model=args.sub_model,
        max_cycles=args.max_cycles,
    )

    # Print results
    print()
    print("=" * 70)
    print("RESULT")
    print("=" * 70)
    print(f"\nAnswer:\n{result['answer']}")
    if expected:
        print(f"\nExpected: {expected}")
    print(f"\nEvidence sessions: {result['evidence_ids']}")
    print(f"\n--- Metrics ---")
    for k, v in result["metrics"].items():
        if k != "errors":
            print(f"  {k}: {v}")
    if result["metrics"]["errors"]:
        print(f"  errors: {result['metrics']['errors']}")
    print(f"\nTrace: {result['trace_dir']}")


if __name__ == "__main__":
    asyncio.run(main())
