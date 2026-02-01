#!/usr/bin/env python3
"""Run all questions and compare architectures."""

import asyncio
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_single_question import load_question, ingest_sessions, run_test, check_answer

async def main():
    dataset_path = "data/longmemeval_20.json"
    max_iterations = 15
    
    with open(dataset_path) as f:
        data = json.load(f)
    
    print(f"Running {len(data)} questions with max_iter={max_iterations}")
    print("=" * 80)
    
    results = []
    
    for idx in range(len(data)):
        question = load_question(dataset_path, idx)
        
        print(f"\n[Q{idx}] {question['question_type']}")
        print(f"    Q: {question['question'][:60]}...")
        print(f"    Expected: {question['expected'][:40]}...")
        
        # Single-agent
        try:
            result1, dur1 = await run_test(question, use_orchestrator=False, max_iterations=max_iterations, verbose=False)
            correct1 = check_answer(question["expected"], result1.text)
            print(f"    Single-Agent: {'✓' if correct1 else '✗'} in {dur1:.1f}s ({result1.iterations} iter)")
        except Exception as e:
            print(f"    Single-Agent: ERROR - {e}")
            correct1, dur1, result1 = False, 0, None
        
        # Orchestrator
        try:
            result2, dur2 = await run_test(question, use_orchestrator=True, max_iterations=max_iterations, verbose=False)
            correct2 = check_answer(question["expected"], result2.text)
            print(f"    Orchestrator: {'✓' if correct2 else '✗'} in {dur2:.1f}s ({result2.iterations} iter)")
        except Exception as e:
            print(f"    Orchestrator: ERROR - {e}")
            correct2, dur2, result2 = False, 0, None
        
        results.append({
            "idx": idx,
            "type": question["question_type"],
            "question": question["question"][:50],
            "single_correct": correct1,
            "single_duration": dur1,
            "single_iterations": result1.iterations if result1 else 0,
            "orch_correct": correct2,
            "orch_duration": dur2,
            "orch_iterations": result2.iterations if result2 else 0,
        })
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    single_correct = sum(1 for r in results if r["single_correct"])
    orch_correct = sum(1 for r in results if r["orch_correct"])
    single_total_time = sum(r["single_duration"] for r in results)
    orch_total_time = sum(r["orch_duration"] for r in results)
    
    print(f"\n{'Metric':<25} {'Single-Agent':<15} {'Orchestrator':<15}")
    print("-" * 55)
    print(f"{'Accuracy':<25} {single_correct}/{len(results):<14} {orch_correct}/{len(results):<14}")
    print(f"{'Total Time':<25} {single_total_time:.1f}s{'':<10} {orch_total_time:.1f}s")
    print(f"{'Avg Time/Question':<25} {single_total_time/len(results):.1f}s{'':<10} {orch_total_time/len(results):.1f}s")
    
    print("\n\nPer-Question Results:")
    print(f"{'Q#':<4} {'Type':<25} {'Single':<10} {'Orch':<10} {'Winner':<10}")
    print("-" * 60)
    for r in results:
        s = '✓' if r['single_correct'] else '✗'
        o = '✓' if r['orch_correct'] else '✗'
        if r['single_correct'] and not r['orch_correct']:
            winner = "Single"
        elif r['orch_correct'] and not r['single_correct']:
            winner = "Orch"
        elif r['single_correct'] and r['orch_correct']:
            winner = "Tie-✓"
        else:
            winner = "Tie-✗"
        print(f"Q{r['idx']:<3} {r['type']:<25} {s:<10} {o:<10} {winner:<10}")


if __name__ == "__main__":
    asyncio.run(main())
