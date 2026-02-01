#!/usr/bin/env python3
"""Run all questions with orchestrator only."""

import asyncio
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_single_question import load_question, ingest_sessions, check_answer

# Import run_test locally to use v2
import asyncio
import time
from store import ArtifactStore
from llm import OpenAIChatModel
from orchestrator_v2 import run_orchestrator

async def run_test(question, question_idx=0, use_orchestrator=True, max_iterations=15, verbose=True, enable_tracing=True):
    store = ArtifactStore(base_path="data_single_test")
    store.clear_sessions()
    
    # Ingest
    count = ingest_sessions(store, question)
    if verbose:
        print(f"Ingested {count} sessions")
    
    llm = OpenAIChatModel()  # temperature=0 by default now
    start = time.time()
    
    result = await run_orchestrator(
        store=store,
        llm=llm,
        query=question["question"],
        max_iterations=max_iterations,
        subagent_iterations=8,
        enable_tracing=enable_tracing,
        trace_output_dir=f"data/traces/q{question_idx}",
    )
    
    duration = time.time() - start
    await llm.close()
    return result, duration

async def main():
    dataset_path = "data/longmemeval_20.json"
    max_iterations = 15
    
    with open(dataset_path) as f:
        data = json.load(f)
    
    print(f"Running {len(data)} questions with ORCHESTRATOR (max_iter={max_iterations})")
    print("=" * 80)
    
    results = []
    
    for idx in range(len(data)):
        question = load_question(dataset_path, idx)
        
        print(f"\n[Q{idx}] {question['question_type']}")
        print(f"    Q: {question['question'][:60]}...")
        print(f"    Expected: {question['expected'][:40]}...")
        
        try:
            result, duration = await run_test(question, question_idx=idx, use_orchestrator=True, max_iterations=max_iterations, verbose=False, enable_tracing=True)
            correct = check_answer(question["expected"], result.text)
            print(f"    Result: {'✓' if correct else '✗'} in {duration:.1f}s ({result.iterations} iter, {result.tools_called} tools)")
            print(f"    Answer: {result.text[:80]}...")
            print(f"    Trace: data/traces/q{idx}/")
        except Exception as e:
            print(f"    ERROR: {e}")
            correct, duration, result = False, 0, None
        
        results.append({
            "idx": idx,
            "type": question["question_type"],
            "correct": correct,
            "duration": duration,
            "iterations": result.iterations if result else 0,
            "tools": result.tools_called if result else 0,
        })
    
    # Summary
    print("\n" + "=" * 80)
    print("ORCHESTRATOR SUMMARY")
    print("=" * 80)
    
    correct_count = sum(1 for r in results if r["correct"])
    total_time = sum(r["duration"] for r in results)
    
    print(f"\nAccuracy: {correct_count}/{len(results)} ({100*correct_count/len(results):.0f}%)")
    print(f"Total Time: {total_time:.1f}s")
    print(f"Avg Time/Question: {total_time/len(results):.1f}s")
    
    print("\n\nPer-Question:")
    print(f"{'Q#':<4} {'Type':<28} {'Result':<8} {'Time':<8} {'Iter':<6}")
    print("-" * 60)
    for r in results:
        s = '✓' if r['correct'] else '✗'
        print(f"Q{r['idx']:<3} {r['type']:<28} {s:<8} {r['duration']:.1f}s{'':<3} {r['iterations']:<6}")


if __name__ == "__main__":
    asyncio.run(main())
