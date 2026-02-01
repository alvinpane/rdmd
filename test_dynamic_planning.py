#!/usr/bin/env python3
"""
Test dynamic planning on cross-session inference questions.

Tests Q79 and Q185 which require multi-hop reasoning.
"""

import asyncio
import json
import os
import sys

async def test_questions():
    from llm import OpenAIChatModel
    from store import ArtifactStore
    from orchestrator_v2 import run_orchestrator
    
    # Load dataset
    with open('/home/ec2-user/DMD2/data/longmemeval_500.json') as f:
        questions = json.load(f)
    
    # Test questions that require cross-session inference
    test_indices = [79, 185]  # Q79: bedtime before doctor, Q185: age when Alex born
    
    llm = OpenAIChatModel()
    
    for idx in test_indices:
        q = questions[idx]
        q_text = q.get('question', '')
        q_expected = str(q.get('answer', ''))
        q_date = q.get('question_date')
        q_type = q.get('question_type', 'unknown')
        
        print("=" * 70)
        print(f"Q{idx}: {q_text}")
        print(f"Expected: {q_expected}")
        print(f"Type: {q_type}")
        print("-" * 70)
        
        # Setup store
        store = ArtifactStore(f"data/test_planning/q{idx}")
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
        
        print(f"Ingested {len(sessions)} sessions")
        
        # Run orchestrator with tracing
        result = await run_orchestrator(
            store=store,
            llm=llm,
            query=q_text,
            enable_tracing=True,
            trace_output_dir=f"data/test_planning/q{idx}/traces",
            question_date=q_date,
        )
        
        print(f"\nAnswer: {result.text}")
        print(f"Iterations: {result.iterations}")
        print(f"Tokens: {result.total_tokens}")
        if result.error:
            print(f"Error: {result.error}")
        print()
        
        # Simple keyword check
        expected_lower = q_expected.lower()
        answer_lower = result.text.lower()
        
        # Q79 expects "2 AM" 
        # Q185 expects "11"
        if idx == 79:
            passed = "2 am" in answer_lower or "2am" in answer_lower or "2:00 am" in answer_lower
        elif idx == 185:
            passed = "11" in answer_lower
        else:
            passed = any(word in answer_lower for word in expected_lower.split()[:3])
        
        status = "✓ LIKELY PASS" if passed else "✗ LIKELY FAIL"
        print(f"Status: {status}")
        print()


if __name__ == "__main__":
    asyncio.run(test_questions())
