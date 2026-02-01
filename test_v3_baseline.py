#!/usr/bin/env python3
"""
Test prompts_v3 (NO planning) on the same 10 failed multi-session questions.
Establishes baseline to compare against prompts_v4 (with planning).
"""

import asyncio
import json
import os
import sys
import time

# Same failed multi-session question indices
FAILED_INDICES = [72, 77, 79, 83, 85, 86, 88, 89, 92, 94]


async def run_test():
    from llm import OpenAIChatModel
    from store import ArtifactStore
    
    # IMPORTANT: Temporarily switch orchestrator to use prompts_v3
    import orchestrator_v2
    from prompts_v3 import (
        ORCHESTRATOR_PROMPT as V3_PROMPT,
        FINAL_SYNTHESIS_PROMPT as V3_SYNTHESIS,
        build_final_synthesis as v3_build_synthesis,
        format_subagent_result as v3_format_result,
    )
    
    # Monkey-patch to use v3 prompts
    import prompts_v3
    orchestrator_v2.ORCHESTRATOR_PROMPT = V3_PROMPT
    orchestrator_v2.FINAL_SYNTHESIS_PROMPT = V3_SYNTHESIS
    orchestrator_v2.build_final_synthesis = v3_build_synthesis
    orchestrator_v2.format_subagent_result = v3_format_result
    
    from orchestrator_v2 import run_orchestrator
    
    # Load dataset
    with open('/home/ec2-user/DMD2/data/longmemeval_500.json') as f:
        questions = json.load(f)
    
    # Initialize LLMs
    llm = OpenAIChatModel()
    judge_llm = OpenAIChatModel(model="gpt-4.1")
    
    results = []
    run_id = f"v3_baseline_{int(time.time())}"
    
    print("=" * 70)
    print(f"Testing PROMPTS_V3 (NO Planning) on {len(FAILED_INDICES)} Questions")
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
        store = ArtifactStore(f"data/v3_baseline/{run_id}/q{idx}/store")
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
        trace_dir = f"data/v3_baseline/{run_id}/q{idx}/traces"
        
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
    print(f"PROMPTS_V3 SUMMARY: {passed_count}/{len(results)} passed ({100*passed_count/len(results):.0f}%)")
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
    results_file = f"data/v3_baseline/{run_id}/results.json"
    os.makedirs(os.path.dirname(results_file), exist_ok=True)
    with open(results_file, 'w') as f:
        json.dump({
            "run_id": run_id,
            "prompt_version": "v3",
            "questions_tested": FAILED_INDICES,
            "passed": passed_count,
            "total": len(results),
            "results": results,
        }, f, indent=2)
    
    print(f"\nResults saved to: {results_file}")
    
    return run_id, passed_count


if __name__ == "__main__":
    run_id, passed = asyncio.run(run_test())
