#!/usr/bin/env python3
"""
Test the orchestrator on a single LongMemEval question.

Usage:
    python test_single_question.py                    # Use question 0
    python test_single_question.py --index 5          # Use question 5
    python test_single_question.py --both             # Compare both architectures
"""

import asyncio
import json
import os
import sys
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from store import ArtifactStore
from llm import OpenAIChatModel
from agent import run_dmd_agent
from orchestrator_v2 import run_orchestrator
from tracing import Tracer


def load_question(dataset_path: str, index: int = 0) -> dict:
    """Load a single question from the dataset."""
    with open(dataset_path, "r") as f:
        data = json.load(f)
    
    if index >= len(data):
        print(f"Index {index} out of range. Dataset has {len(data)} questions.")
        sys.exit(1)
    
    item = data[index]
    
    # haystack_sessions is a list of message lists
    # haystack_session_ids has the corresponding IDs
    # haystack_dates has the dates for each session
    sessions_data = item.get("haystack_sessions", [])
    session_ids = item.get("haystack_session_ids", [])
    session_dates = item.get("haystack_dates", [])
    
    # Pair them together with dates
    sessions = []
    for i, messages in enumerate(sessions_data):
        sid = session_ids[i] if i < len(session_ids) else f"session_{i}"
        date = session_dates[i] if i < len(session_dates) else None
        sessions.append({
            "session_id": sid, 
            "messages": messages,
            "date": date,
        })
    
    return {
        "id": item.get("question_id", f"q_{index}"),
        "question": item.get("question", ""),
        "expected": str(item.get("answer", "")),
        "question_type": item.get("question_type", "unknown"),
        "sessions": sessions,
    }


def ingest_sessions(store: ArtifactStore, question: dict) -> int:
    """Ingest sessions for this question with date metadata."""
    count = 0
    for session in question.get("sessions", []):
        session_id = session.get("session_id", "")
        if session_id:
            messages = session.get("messages", [])
            date = session.get("date")
            metadata = {"date": date} if date else {}
            store.write_session(f"lme_{session_id}", messages, metadata=metadata)
            count += 1
    return count


async def run_test(
    question: dict,
    use_orchestrator: bool = True,
    max_iterations: int = 10,
    verbose: bool = True,
    enable_tracing: bool = False,
):
    """Run test on a single question."""
    # Setup store
    store = ArtifactStore(base_path="data_single_test")
    store.clear_sessions()
    
    # Ingest sessions
    session_count = ingest_sessions(store, question)
    if verbose:
        print(f"Ingested {session_count} sessions")
    
    # Create LLM
    llm = OpenAIChatModel()
    
    # Run agent
    start = time.time()
    
    if use_orchestrator:
        if verbose:
            print("\nRunning ORCHESTRATOR architecture...")
        result = await run_orchestrator(
            store=store,
            llm=llm,
            query=question["question"],
            max_iterations=max_iterations,
            enable_tracing=enable_tracing,
            trace_output_dir="data/traces",
        )
    else:
        if verbose:
            print("\nRunning SINGLE-AGENT architecture...")
        result = await run_dmd_agent(
            store=store,
            llm=llm,
            query=question["question"],
            max_iterations=max_iterations,
        )
    
    duration = time.time() - start
    
    await llm.close()
    
    return result, duration


def check_answer(expected: str, actual: str) -> bool:
    """Use LLM as judge to evaluate if actual answer matches expected."""
    if not expected or not actual:
        return False
    
    # Use synchronous check with LLM judge via httpx
    import httpx
    import os
    
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("Warning: No API key for LLM judge, using fallback")
        return expected.lower() in actual.lower()
    
    prompt = f"""You are evaluating if an AI assistant's answer correctly addresses a question.

EXPECTED ANSWER (ground truth):
{expected}

ACTUAL ANSWER (from AI assistant):
{actual}

Does the actual answer correctly capture the key information from the expected answer?
- For factual questions: the key facts/numbers/names must match
- For preference questions: the answer must reflect the user's stated preferences, not generic advice
- For count questions: the number must be correct
- Minor wording differences are OK if the meaning is the same

Respond with only "CORRECT" or "INCORRECT" followed by a brief reason."""

    try:
        response = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "gpt-4.1",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 100,
                "temperature": 0,
            },
            timeout=30,
        )
        response.raise_for_status()
        result = response.json()["choices"][0]["message"]["content"].strip().upper()
        return result.startswith("CORRECT")
    except Exception as e:
        print(f"LLM judge error: {e}")
        # Fallback to simple check
        return expected.lower() in actual.lower() or actual.lower() in expected.lower()


async def main():
    parser = argparse.ArgumentParser(description="Test single LongMemEval question")
    parser.add_argument("--dataset", type=str, default="data/longmemeval_20.json",
                       help="Path to dataset")
    parser.add_argument("--index", type=int, default=0,
                       help="Question index (0-based)")
    parser.add_argument("--both", action="store_true",
                       help="Run both architectures")
    parser.add_argument("--single", action="store_true",
                       help="Use single-agent (default is orchestrator)")
    parser.add_argument("--max-iter", type=int, default=10,
                       help="Max iterations")
    parser.add_argument("--trace", action="store_true",
                       help="Enable detailed tracing (saves to data/traces/)")
    
    args = parser.parse_args()
    
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not set")
        sys.exit(1)
    
    # Load question
    print("=" * 70)
    print(f"Loading question {args.index} from {args.dataset}")
    print("=" * 70)
    
    question = load_question(args.dataset, args.index)
    
    print(f"\nQuestion ID: {question['id']}")
    print(f"Type: {question['question_type']}")
    print(f"\nQuestion: {question['question']}")
    print(f"\nExpected Answer: {question['expected']}")
    print(f"\nSessions in haystack: {len(question['sessions'])}")
    
    if args.both:
        # Run both architectures
        print("\n" + "=" * 70)
        print("RUNNING BOTH ARCHITECTURES")
        print("=" * 70)
        
        # Single-agent
        result1, dur1 = await run_test(question, use_orchestrator=False, max_iterations=args.max_iter)
        correct1 = check_answer(question["expected"], result1.text)
        
        print(f"\n--- SINGLE-AGENT RESULT ---")
        print(f"Answer: {result1.text[:500]}")
        print(f"Correct: {'✓' if correct1 else '✗'}")
        print(f"Duration: {dur1:.1f}s")
        print(f"Iterations: {result1.iterations}")
        print(f"Tools called: {result1.tools_called}")
        
        # Orchestrator
        result2, dur2 = await run_test(question, use_orchestrator=True, max_iterations=args.max_iter)
        correct2 = check_answer(question["expected"], result2.text)
        
        print(f"\n--- ORCHESTRATOR RESULT ---")
        print(f"Answer: {result2.text[:500]}")
        print(f"Correct: {'✓' if correct2 else '✗'}")
        print(f"Duration: {dur2:.1f}s")
        print(f"Iterations: {result2.iterations}")
        print(f"Tools called: {result2.tools_called}")
        
        print("\n" + "=" * 70)
        print("COMPARISON")
        print("=" * 70)
        print(f"{'Metric':<20} {'Single-Agent':<20} {'Orchestrator':<20}")
        print("-" * 60)
        print(f"{'Correct':<20} {'✓' if correct1 else '✗':<20} {'✓' if correct2 else '✗':<20}")
        print(f"{'Duration':<20} {dur1:.1f}s{'':<17} {dur2:.1f}s")
        print(f"{'Iterations':<20} {result1.iterations:<20} {result2.iterations:<20}")
        print(f"{'Tools':<20} {result1.tools_called:<20} {result2.tools_called:<20}")
        
    else:
        # Run single architecture
        use_orch = not args.single
        result, duration = await run_test(
            question, 
            use_orchestrator=use_orch,
            max_iterations=args.max_iter,
            enable_tracing=args.trace,
        )
        
        correct = check_answer(question["expected"], result.text)
        
        # Show trace location if enabled
        if args.trace:
            print("\n--- Trace ---")
            print("Trace saved to data/traces/ - check for detailed tool calls and search patterns")
        arch_name = "ORCHESTRATOR" if use_orch else "SINGLE-AGENT"
        
        print(f"\n{'=' * 70}")
        print(f"{arch_name} RESULT")
        print("=" * 70)
        print(f"\nAnswer:\n{result.text}")
        print(f"\n--- Metrics ---")
        print(f"Correct: {'✓ YES' if correct else '✗ NO'}")
        print(f"Duration: {duration:.1f}s")
        print(f"Iterations: {result.iterations}")
        print(f"Tools called: {result.tools_called}")
        print(f"Sessions used: {result.used_session_ids}")
        
        if result.error:
            print(f"Error: {result.error}")
        
        # Show tool trace
        if result.tool_trace:
            print(f"\n--- Tool Trace ---")
            for tc in result.tool_trace[:10]:
                print(f"  [{tc.iteration}] {tc.tool}: {tc.duration_ms}ms")


if __name__ == "__main__":
    asyncio.run(main())
