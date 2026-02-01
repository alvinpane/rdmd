#!/usr/bin/env python3
"""
Test dynamic planning on 10 failed multi-session questions.
Saves detailed traces for analysis.
"""

import asyncio
import json
import os
import sys
import time

# Failed multi-session question indices from bench_20260131_145327
FAILED_INDICES = [72, 77, 79, 83, 85, 86, 88, 89, 92, 94]


async def run_test():
    from llm import OpenAIChatModel
    from store import ArtifactStore
    from orchestrator_v2 import run_orchestrator
    
    # Load dataset
    with open('/home/ec2-user/DMD2/data/longmemeval_500.json') as f:
        questions = json.load(f)
    
    # Initialize LLMs
    llm = OpenAIChatModel()
    judge_llm = OpenAIChatModel(model="gpt-4.1")
    
    results = []
    run_id = f"planning_test_{int(time.time())}"
    
    print("=" * 70)
    print(f"Testing Dynamic Planning on {len(FAILED_INDICES)} Failed Multi-Session Questions")
    print(f"Run ID: {run_id}")
    print("=" * 70)
    
    for idx in FAILED_INDICES:
        q = questions[idx]
        q_text = q.get('question', '')
        q_expected = str(q.get('answer', ''))
        q_date = q.get('question_date')
        q_type = q.get('question_type', 'unknown')
        
        print(f"\n[Q{idx}] {q_text[:60]}...")
        print(f"Expected: {q_expected[:60]}...")
        
        # Setup store
        store = ArtifactStore(f"data/planning_test/{run_id}/q{idx}/store")
        store.clear_sessions()
        
        # Ingest sessions
        session_ids = q.get('haystack_session_ids', [])
        session_dates = q.get('haystack_dates', [])
        sessions = q.get('haystack_sessions', [])
        
        for i, msgs in enumerate(sessions):
            sid = f"lme_{session_ids[i]}" if i < len(session_ids) else f"lme_session_{i}"
            date = session_dates[i] if i < len(session_dates) else None
            metadata = {"date": date} if date else {}
            store.write_session(sid, msgs, metadata=metadata)
        
        # Run orchestrator with tracing
        start_time = time.time()
        trace_dir = f"data/planning_test/{run_id}/q{idx}/traces"
        
        result = await run_orchestrator(
            store=store,
            llm=llm,
            query=q_text,
            enable_tracing=True,
            trace_output_dir=trace_dir,
            question_date=q_date,
        )
        
        elapsed_ms = int((time.time() - start_time) * 1000)
        
        # Judge the answer
        from run_benchmark import check_answer
        passed, judge_reason = await check_answer(judge_llm, q_text, result.text, q_expected, question_type=q_type)
        
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {status} ({elapsed_ms}ms, {result.iterations} iters, {result.total_tokens} tokens)")
        print(f"  Answer: {result.text[:100]}...")
        if not passed:
            print(f"  Judge: {judge_reason[:80]}...")
        
        results.append({
            "idx": idx,
            "question": q_text,
            "expected": q_expected,
            "answer": result.text,
            "passed": passed,
            "judge_reason": judge_reason,
            "elapsed_ms": elapsed_ms,
            "iterations": result.iterations,
            "tokens": result.total_tokens,
            "trace_dir": trace_dir,
        })
    
    # Summary
    passed_count = sum(1 for r in results if r['passed'])
    print("\n" + "=" * 70)
    print(f"SUMMARY: {passed_count}/{len(results)} passed ({100*passed_count/len(results):.0f}%)")
    print("=" * 70)
    
    print("\nPassed:")
    for r in results:
        if r['passed']:
            print(f"  Q{r['idx']}: {r['question'][:50]}...")
    
    print("\nFailed:")
    for r in results:
        if not r['passed']:
            print(f"  Q{r['idx']}: {r['question'][:50]}...")
    
    # Save results
    results_file = f"data/planning_test/{run_id}/results.json"
    os.makedirs(os.path.dirname(results_file), exist_ok=True)
    with open(results_file, 'w') as f:
        json.dump({
            "run_id": run_id,
            "questions_tested": FAILED_INDICES,
            "passed": passed_count,
            "total": len(results),
            "results": results,
        }, f, indent=2)
    
    print(f"\nResults saved to: {results_file}")
    print(f"Traces saved to: data/planning_test/{run_id}/q*/traces/")
    
    return run_id


if __name__ == "__main__":
    run_id = asyncio.run(run_test())
    print(f"\nTo analyze traces, run:")
    print(f"  python3 analyze_traces.py {run_id}")
