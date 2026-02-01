#!/usr/bin/env python3
"""
Compare Single-Agent vs Orchestrator architecture on LongMemEval.

Usage:
    python eval_compare.py --dataset data/longmemeval_20.json --limit 10

Runs both architectures and compares accuracy, latency, and tool usage.
"""

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime
from typing import Dict, List, Any, Tuple

# Add current dir to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from store import ArtifactStore
from llm import OpenAIChatModel
from harness import DMDAgentHarness
from agent import run_dmd_agent
from orchestrator import run_orchestrator


def load_longmemeval_questions(dataset_path: str, limit: int = 10) -> List[Dict]:
    """Load questions from LongMemEval dataset."""
    with open(dataset_path, "r") as f:
        data = json.load(f)
    
    questions = []
    for item in data[:limit]:
        questions.append({
            "id": item.get("question_id", f"q_{len(questions)}"),
            "question": item.get("question", ""),
            "expected": item.get("answer", ""),
            "question_type": item.get("question_type", "unknown"),
            "answer_session_ids": item.get("answer_session_ids", []),
            "haystack_sessions": item.get("haystack_sessions", []),
        })
    
    return questions


def ingest_sessions(store: ArtifactStore, questions: List[Dict]) -> int:
    """Ingest sessions from questions into store."""
    ingested = set()
    
    for q in questions:
        for session in q.get("haystack_sessions", []):
            session_id = session.get("session_id", "")
            if session_id and session_id not in ingested:
                messages = session.get("messages", [])
                store.write_session(f"lme_{session_id}", messages)
                ingested.add(session_id)
    
    return len(ingested)


def check_answer(expected: str, actual: str) -> bool:
    """Check if answer is correct (fuzzy matching)."""
    if not expected or not actual:
        return False
    
    actual_lower = actual.lower()
    expected_lower = expected.lower()
    
    # Direct containment
    if expected_lower in actual_lower:
        return True
    
    # Word matching
    expected_words = set(expected_lower.split())
    if expected_words and all(w in actual_lower for w in expected_words if len(w) > 2):
        return True
    
    return False


async def run_single_agent(
    store: ArtifactStore,
    llm: OpenAIChatModel,
    question: str,
    max_iterations: int = 10,
) -> Tuple[str, Dict]:
    """Run single-agent architecture."""
    start = time.time()
    
    result = await run_dmd_agent(
        store=store,
        llm=llm,
        query=question,
        max_iterations=max_iterations,
    )
    
    duration = int((time.time() - start) * 1000)
    
    return result.text, {
        "iterations": result.iterations,
        "tools_called": result.tools_called,
        "duration_ms": duration,
        "sessions_used": len(result.used_session_ids),
        "error": result.error,
    }


async def run_orchestrator_agent(
    store: ArtifactStore,
    llm: OpenAIChatModel,
    question: str,
    max_iterations: int = 10,
) -> Tuple[str, Dict]:
    """Run orchestrator architecture."""
    start = time.time()
    
    result = await run_orchestrator(
        store=store,
        llm=llm,
        query=question,
        max_iterations=max_iterations,
    )
    
    duration = int((time.time() - start) * 1000)
    
    return result.text, {
        "iterations": result.iterations,
        "tools_called": result.tools_called,
        "duration_ms": duration,
        "sessions_used": len(result.used_session_ids),
        "error": result.error,
    }


async def evaluate_question(
    store: ArtifactStore,
    llm: OpenAIChatModel,
    question: Dict,
    max_iterations: int = 10,
) -> Dict:
    """Evaluate a single question with both architectures."""
    q_text = question["question"]
    expected = question["expected"]
    
    print(f"\n  Question: {q_text[:60]}...")
    print(f"  Expected: {expected[:60]}...")
    
    # Run single-agent
    print("  Running single-agent...", end=" ", flush=True)
    try:
        single_answer, single_meta = await run_single_agent(
            store, llm, q_text, max_iterations
        )
        single_correct = check_answer(expected, single_answer)
        print(f"{'✓' if single_correct else '✗'} ({single_meta['duration_ms']}ms)")
    except Exception as e:
        single_answer = f"Error: {e}"
        single_meta = {"error": str(e), "duration_ms": 0}
        single_correct = False
        print(f"✗ (error)")
    
    # Run orchestrator
    print("  Running orchestrator...", end=" ", flush=True)
    try:
        orch_answer, orch_meta = await run_orchestrator_agent(
            store, llm, q_text, max_iterations
        )
        orch_correct = check_answer(expected, orch_answer)
        print(f"{'✓' if orch_correct else '✗'} ({orch_meta['duration_ms']}ms)")
    except Exception as e:
        orch_answer = f"Error: {e}"
        orch_meta = {"error": str(e), "duration_ms": 0}
        orch_correct = False
        print(f"✗ (error)")
    
    return {
        "question_id": question["id"],
        "question": q_text,
        "expected": expected,
        "question_type": question["question_type"],
        "single_agent": {
            "answer": single_answer[:500],
            "correct": single_correct,
            **single_meta,
        },
        "orchestrator": {
            "answer": orch_answer[:500],
            "correct": orch_correct,
            **orch_meta,
        },
    }


async def run_comparison(
    dataset_path: str,
    limit: int = 10,
    max_iterations: int = 10,
) -> Dict:
    """Run full comparison evaluation."""
    print("=" * 70)
    print("DMD2 Architecture Comparison: Single-Agent vs Orchestrator")
    print("=" * 70)
    
    # Load questions
    print(f"\nLoading questions from {dataset_path}...")
    questions = load_longmemeval_questions(dataset_path, limit)
    print(f"  Loaded {len(questions)} questions")
    
    # Set up store and ingest sessions
    store = ArtifactStore(base_path="data_eval_compare")
    store.clear_sessions()
    
    print("\nIngesting sessions...")
    session_count = ingest_sessions(store, questions)
    print(f"  Ingested {session_count} sessions")
    
    # Initialize LLM
    llm = OpenAIChatModel()
    
    # Run evaluation
    print(f"\nEvaluating {len(questions)} questions with both architectures...")
    results = []
    
    for i, q in enumerate(questions, 1):
        print(f"\n[{i}/{len(questions)}] {q['question_type']}")
        result = await evaluate_question(store, llm, q, max_iterations)
        results.append(result)
    
    # Calculate metrics
    single_correct = sum(1 for r in results if r["single_agent"]["correct"])
    orch_correct = sum(1 for r in results if r["orchestrator"]["correct"])
    
    single_duration = sum(r["single_agent"]["duration_ms"] for r in results)
    orch_duration = sum(r["orchestrator"]["duration_ms"] for r in results)
    
    single_tools = sum(r["single_agent"]["tools_called"] for r in results)
    orch_tools = sum(r["orchestrator"]["tools_called"] for r in results)
    
    total = len(results)
    
    # Print summary
    print("\n" + "=" * 70)
    print("COMPARISON RESULTS")
    print("=" * 70)
    
    print(f"\n{'Metric':<25} {'Single-Agent':<20} {'Orchestrator':<20}")
    print("-" * 65)
    print(f"{'Accuracy':<25} {single_correct}/{total} ({100*single_correct/total:.1f}%){'':<8} {orch_correct}/{total} ({100*orch_correct/total:.1f}%)")
    print(f"{'Total Duration (ms)':<25} {single_duration:<20} {orch_duration:<20}")
    print(f"{'Avg Duration (ms)':<25} {single_duration//total:<20} {orch_duration//total:<20}")
    print(f"{'Total Tool Calls':<25} {single_tools:<20} {orch_tools:<20}")
    print(f"{'Avg Tool Calls':<25} {single_tools/total:.1f}{'':<18} {orch_tools/total:.1f}")
    
    # Breakdown by question type
    print("\nBy Question Type:")
    types = {}
    for r in results:
        qtype = r["question_type"]
        if qtype not in types:
            types[qtype] = {"single": 0, "orch": 0, "total": 0}
        types[qtype]["total"] += 1
        if r["single_agent"]["correct"]:
            types[qtype]["single"] += 1
        if r["orchestrator"]["correct"]:
            types[qtype]["orch"] += 1
    
    for qtype, stats in sorted(types.items()):
        s_acc = 100 * stats["single"] / stats["total"]
        o_acc = 100 * stats["orch"] / stats["total"]
        diff = o_acc - s_acc
        diff_str = f"+{diff:.0f}%" if diff > 0 else f"{diff:.0f}%"
        print(f"  {qtype}: Single {s_acc:.0f}% vs Orch {o_acc:.0f}% ({diff_str})")
    
    # Save results
    output = {
        "timestamp": datetime.now().isoformat(),
        "dataset": dataset_path,
        "limit": limit,
        "summary": {
            "single_agent": {
                "correct": single_correct,
                "accuracy": single_correct / total,
                "total_duration_ms": single_duration,
                "total_tools": single_tools,
            },
            "orchestrator": {
                "correct": orch_correct,
                "accuracy": orch_correct / total,
                "total_duration_ms": orch_duration,
                "total_tools": orch_tools,
            },
        },
        "results": results,
    }
    
    output_path = store.output_path(f"comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to: {output_path}")
    
    # Clean up
    await llm.close()
    
    return output


def main():
    parser = argparse.ArgumentParser(description="Compare DMD2 architectures")
    parser.add_argument("--dataset", type=str, default="data/longmemeval_20.json",
                       help="Path to LongMemEval dataset")
    parser.add_argument("--limit", type=int, default=10,
                       help="Number of questions to evaluate")
    parser.add_argument("--max-iterations", type=int, default=10,
                       help="Max iterations per query")
    
    args = parser.parse_args()
    
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY environment variable not set")
        sys.exit(1)
    
    if not os.path.exists(args.dataset):
        print(f"Error: Dataset not found: {args.dataset}")
        sys.exit(1)
    
    asyncio.run(run_comparison(
        dataset_path=args.dataset,
        limit=args.limit,
        max_iterations=args.max_iterations,
    ))


if __name__ == "__main__":
    main()
