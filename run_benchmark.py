#!/usr/bin/env python3
"""
Dockerized benchmark runner for DMD2.

Runs N questions from LongMemEval with full tracing and detailed logging.
Results are saved to data/benchmark_results/ with timestamps.

Usage:
    python run_benchmark.py [--questions N] [--dataset PATH]
"""

import asyncio
import argparse
import json
import logging
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

# Setup logging to both file and stdout
def setup_logging(run_id: str):
    log_dir = Path("data/benchmark_logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    
    log_file = log_dir / f"{run_id}.log"
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s | %(levelname)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # File handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG)
    
    # Console handler (for docker logs)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(logging.INFO)
    
    # Root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)
    
    return logging.getLogger("benchmark")


async def check_answer(judge_llm, question: str, answer: str, expected: str, question_type: str = None) -> tuple[bool, str]:
    """
    Use LLM-as-judge to check answer correctness with category-specific prompts.
    
    Uses EXACT prompts from official LongMemEval evaluation (benchmark_runner.py).
    Returns JSON with {correct: bool, reasoning: str}.
    """
    # Build category-specific prompt (EXACT from official LongMemEval)
    if question_type in ["single-session-user", "single-session-assistant", "multi-session"]:
        prompt_content = f"""Evaluate if the model response contains the correct answer to the question.
                        
I will give you a question, a correct answer, and a response from a model. 
Please set correct=true if the response contains the correct answer. Otherwise, set correct=no. 
If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also set correct=true. 
If the response only contains a subset of the information required by the answer, set correct=false

Question: {question}

Correct Answer: {expected}

Model Response: {answer}

Evaluation criteria:
- Set correct=true if the response contains the correct answer
- Set correct=true if the response is equivalent to the correct answer or contains intermediate steps
- Set correct=false if the response is incorrect or missing key information

Provide your evaluation as JSON with:
- reasoning: One sentence explanation
- correct: true or false"""

    elif question_type == "temporal-reasoning":
        prompt_content = f"""I will give you a question, a correct answer, and a response from a model. 
Please set correct=true if the response contains the correct answer. Otherwise, set correct=false. 
If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also set correct=true. 
If the response only contains a subset of the information required by the answer, answer correct=false. 
In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct.

Question: {question}
Gold answer: {expected}
Generated answer: {answer}

First, provide a short (one sentence) explanation of your reasoning. Short reasoning is preferred.
If it's correct, set correct=true.

Provide your evaluation as JSON with:
- reasoning: One sentence explanation
- correct: true or false"""

    elif question_type == "knowledge-update":
        prompt_content = f"""I will give you a question, a correct answer, and a response from a model. 
Please set correct=true if the response contains the correct answer. Otherwise, set correct=false. 
If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.

Question: {question}
Gold answer: {expected}
Generated answer: {answer}

First, provide a short (one sentence) explanation of your reasoning. Short reasoning is preferred.
If it's correct, set correct=true.

Provide your evaluation as JSON with:
- reasoning: One sentence explanation
- correct: true or false"""

    elif question_type == "single-session-preference":
        prompt_content = f"""I will give you a question, a answer for desired personalized response, and a response from a model. 
Please set correct=true if the response satisfies the desired response. Otherwise, set correct=false. 
The model does not need to reflect all the points in the desired response. The response is correct as long as it recalls and utilizes the user's personal information correctly.

Question: {question}
Gold answer: {expected}
Generated answer: {answer}

First, provide a short (one sentence) explanation of your reasoning. Short reasoning is preferred.
If it's correct, set correct=true.

Provide your evaluation as JSON with:
- reasoning: One sentence explanation
- correct: true or false"""

    else:
        # Default LoComo-style evaluation (EXACT from official)
        prompt_content = f"""Your task is to label an answer to a question as 'CORRECT' or 'WRONG'. You will be given the following data:
(1) a question (posed by one user to another user),
(2) a 'gold' (ground truth) answer,
(3) a generated answer
which you will score as CORRECT/WRONG.

The point of the question is to ask about something one user should know about the other user based on their prior conversations.
The gold answer will usually be a concise and short answer that includes the referenced topic, for example:
Question: Do you remember what I got the last time I went to Hawaii?
Gold answer: A shell necklace
The generated answer might be much longer, but you should be generous with your grading - as long as it touches on the same topic as the gold answer, it should be counted as CORRECT.

For time related questions, the gold answer will be a specific date, month, year, etc. The generated answer might be much longer or use relative time references (like "last Tuesday" or "next month"), but you should be generous with your grading - as long as it refers to the same date or time period as the gold answer, it should be counted as CORRECT. Even if the format differs (e.g., "May 7th" vs "7 May"), consider it CORRECT if it's the same date.
There's an edge case where the actual answer can't be found in the data and in that case the gold answer will say so (e.g. 'You did not mention this information.'); if the generated answer says that it cannot be answered or it doesn't know all the details, it should be counted as CORRECT.

Question: {question}
Gold answer: {expected}
Generated answer: {answer}

First, provide a short (one sentence) explanation of your reasoning. Short reasoning is preferred.
If it's correct, set correct=true.

Provide your evaluation as JSON with:
- reasoning: One sentence explanation
- correct: true or false"""
    
    try:
        response = await judge_llm.call_text([{"role": "user", "content": prompt_content}])
        
        # Parse JSON response
        import re
        response_text = response.strip()
        
        # Try to extract JSON from response
        json_match = re.search(r'\{[^}]+\}', response_text, re.DOTALL)
        if json_match:
            try:
                result = json.loads(json_match.group())
                passed = result.get("correct", False)
                if isinstance(passed, str):
                    passed = passed.lower() == "true"
                reasoning = result.get("reasoning", response_text)
                return passed, reasoning
            except json.JSONDecodeError:
                pass
        
        # Fallback: check for true/false or correct/wrong in response
        response_lower = response_text.lower()
        if "correct=true" in response_lower or '"correct": true' in response_lower or "'correct': true" in response_lower:
            passed = True
        elif "correct=false" in response_lower or '"correct": false' in response_lower or "'correct': false" in response_lower:
            passed = False
        elif "correct" in response_lower and "wrong" not in response_lower:
            passed = True
        else:
            passed = False
        
        return passed, response_text
    except Exception as e:
        return False, f"Judge error: {e}"


async def run_single_question(
    idx: int,
    question: dict,
    llm,
    judge_llm,
    run_id: str,
    logger: logging.Logger,
    subagent_llm=None,
) -> dict:
    """Run a single question and return results."""
    from store import ArtifactStore
    from orchestrator_v2 import run_orchestrator
    
    q_id = question.get('question_id', f'q{idx}')
    q_type = question.get('question_type', 'unknown')
    q_text = question.get('question', '')
    q_expected = str(question.get('answer', ''))  # Convert to string for display
    q_date = question.get('question_date')
    
    logger.info(f"[Q{idx}] Starting: {q_text[:60]}...")
    logger.info(f"[Q{idx}] Type: {q_type}, Expected: {q_expected[:50]}...")
    
    start_time = time.time()
    
    # Setup store for this question
    store = ArtifactStore(f"data/benchmark_stores/{run_id}/q{idx}")
    store.clear_sessions()
    
    # Ingest sessions
    session_ids = question.get('haystack_session_ids', [])
    session_dates = question.get('haystack_dates', [])
    sessions = question.get('haystack_sessions', [])
    
    for i, msgs in enumerate(sessions):
        sid = f"lme_{session_ids[i]}" if i < len(session_ids) else f"lme_session_{i}"
        date = session_dates[i] if i < len(session_dates) else None
        metadata = {"date": date} if date else {}
        store.write_session(sid, msgs, metadata=metadata)
    
    logger.debug(f"[Q{idx}] Ingested {len(sessions)} sessions")
    
    # Run orchestrator with tracing (with retry for transient API errors)
    max_retries = 3
    answer = None
    error = None
    iterations = 0
    total_tokens = 0
    prompt_tokens = 0
    completion_tokens = 0
    agent_latency_ms = 0
    
    for attempt in range(max_retries):
        try:
            result = await run_orchestrator(
                store=store,
                llm=llm,
                query=q_text,
                enable_tracing=True,
                trace_output_dir=f"data/benchmark_traces/{run_id}/q{idx}",
                question_date=q_date,
                subagent_llm=subagent_llm,
            )
            
            # Extract values from result
            answer = result.text
            iterations = result.iterations
            total_tokens = getattr(result, 'total_tokens', 0) or 0
            prompt_tokens = getattr(result, 'prompt_tokens', 0) or 0
            completion_tokens = getattr(result, 'completion_tokens', 0) or 0
            agent_latency_ms = getattr(result, 'latency_ms', 0) or 0
            
            # Check if orchestrator returned an error (it catches internally)
            # Also check for answers that look like errors or have 0 tokens (timeout signature)
            has_error = bool(result.error)
            looks_like_timeout = (total_tokens == 0 and iterations <= 1)
            answer_is_error = answer and answer.startswith("Error:")
            
            if has_error or looks_like_timeout or answer_is_error:
                error_str = result.error or answer or "unknown error (0 tokens, possible timeout)"
                
                # Determine if this is a transient/retryable error
                error_lower = error_str.lower()
                is_transient = (
                    looks_like_timeout or  # 0 tokens = likely timeout
                    not error_str.strip() or  # Empty error = likely timeout
                    error_str.strip() == "Error:" or  # Empty error after "Error:" prefix
                    (answer_is_error and len(error_str) < 20) or  # Short "Error: X" = likely transient
                    'readtimeout' in error_lower or  # httpx.ReadTimeout (no space)
                    'llmtimeouterror' in error_lower or  # Our custom timeout error
                    'llmtransienterror' in error_lower or  # Our custom transient error
                    any(x in error_lower for x in [
                        '500', '502', '503', '504', 'rate limit', 'timeout', 
                        'connection', 'server error', 'overloaded', 'timed out',
                        'read timeout', 'connect timeout', 'httpx', 'exhausted'
                    ])
                )
                
                if is_transient and attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 10  # 10s, 20s backoff (longer for timeouts)
                    logger.warning(f"[Q{idx}] Transient error (attempt {attempt + 1}/{max_retries}): {error_str[:80]}... Retrying in {wait_time}s")
                    await asyncio.sleep(wait_time)
                    # Clear trace dir for retry
                    trace_dir = f"data/benchmark_traces/{run_id}/q{idx}"
                    if os.path.exists(trace_dir):
                        shutil.rmtree(trace_dir, ignore_errors=True)
                    continue
                else:
                    error = error_str
                    break
            
            # Success - no error
            error = None
            break
            
        except Exception as e:
            error_str = str(e)
            error_type = type(e).__name__
            
            # Determine if this is a transient/retryable error
            error_lower = error_str.lower()
            type_lower = error_type.lower()
            is_transient = (
                not error_str.strip() or  # Empty error = likely timeout
                'timeout' in type_lower or  # Any timeout exception type
                'transient' in type_lower or  # LLMTransientError
                'readtimeout' in error_lower or  # httpx.ReadTimeout
                any(x in error_lower for x in [
                    '500', '502', '503', '504', 'rate limit', 'timeout', 
                    'connection', 'server error', 'overloaded', 'timed out',
                    'read timeout', 'connect timeout', 'httpx', 'exhausted'
                ])
            )
            
            if is_transient and attempt < max_retries - 1:
                wait_time = (attempt + 1) * 10  # 10s, 20s backoff
                logger.warning(f"[Q{idx}] Exception (attempt {attempt + 1}/{max_retries}): {error_str[:80]}... Retrying in {wait_time}s")
                await asyncio.sleep(wait_time)
                # Clear trace dir for retry
                trace_dir = f"data/benchmark_traces/{run_id}/q{idx}"
                if os.path.exists(trace_dir):
                    shutil.rmtree(trace_dir, ignore_errors=True)
                continue
            else:
                logger.error(f"[Q{idx}] Orchestrator error (non-retryable): {e}")
                answer = f"Error: {e}"
                error = error_str
                iterations = 0
                total_tokens = 0
                prompt_tokens = 0
                completion_tokens = 0
                agent_latency_ms = 0
                break
    
    elapsed_ms = int((time.time() - start_time) * 1000)
    
    # Check answer with category-specific judge prompt
    passed, judge_reason = await check_answer(judge_llm, q_text, answer, q_expected, question_type=q_type)
    
    status = "✓ PASS" if passed else "✗ FAIL"
    logger.info(f"[Q{idx}] {status} in {elapsed_ms}ms ({iterations} iters, {total_tokens} tokens)")
    logger.info(f"[Q{idx}] Answer: {answer[:100]}...")
    logger.info(f"[Q{idx}] Judge: {judge_reason[:100]}")
    
    return {
        "idx": idx,
        "question_id": q_id,
        "question_type": q_type,
        "question": q_text,
        "expected": q_expected,
        "answer": answer,
        "passed": passed,
        "judge_reason": judge_reason,
        "elapsed_ms": elapsed_ms,
        "iterations": iterations,
        "error": error,
        # Token and latency tracking
        "total_tokens": total_tokens,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "agent_latency_ms": agent_latency_ms,
    }


async def run_benchmark(
    dataset_path: str,
    num_questions: int,
    run_id: str,
    logger: logging.Logger,
    question_indices: list = None,
):
    """Run the full benchmark."""
    from llm import OpenAIChatModel
    
    logger.info("="*60)
    logger.info(f"DMD2 BENCHMARK RUN: {run_id}")
    logger.info("="*60)
    logger.info(f"Dataset: {dataset_path}")
    
    # Load dataset
    with open(dataset_path) as f:
        all_questions = json.load(f)
    
    # Select questions by indices or limit
    if question_indices:
        questions = [(idx, all_questions[idx]) for idx in question_indices if idx < len(all_questions)]
        logger.info(f"Running {len(questions)} specific questions: {question_indices[:10]}{'...' if len(question_indices) > 10 else ''}")
    else:
        questions = [(idx, q) for idx, q in enumerate(all_questions[:num_questions])]
        logger.info(f"Running first {num_questions} questions")
    logger.info("")
    logger.info(f"Loaded {len(questions)} questions")
    
    # Initialize LLMs
    llm = OpenAIChatModel()
    judge_llm = OpenAIChatModel(model="gpt-4.1")
    
    # Optional separate model for sub-agents (env var DMD_SUBAGENT_MODEL)
    subagent_model = os.getenv("DMD_SUBAGENT_MODEL")
    subagent_llm = OpenAIChatModel(model=subagent_model) if subagent_model else None
    if subagent_llm:
        logger.info(f"Using separate sub-agent model: {subagent_model}")
    
    # Run questions
    results = []
    passed_count = 0
    
    for i, (idx, q) in enumerate(questions):
        result = await run_single_question(
            idx=idx,
            question=q,
            llm=llm,
            judge_llm=judge_llm,
            run_id=run_id,
            logger=logger,
            subagent_llm=subagent_llm,
        )
        results.append(result)
        
        if result["passed"]:
            passed_count += 1
            # NOTE: Preserving ALL traces for reproducibility and validation
            # (Previously deleted passing traces to save space)
        
        # Always clean up stores after each question to save disk space
        store_dir = f"data/benchmark_stores/{run_id}/q{idx}"
        if os.path.exists(store_dir):
            shutil.rmtree(store_dir, ignore_errors=True)
        
        # Progress update every 5 questions
        if (i + 1) % 5 == 0:
            logger.info(f"\n>>> PROGRESS: {i + 1}/{len(questions)} complete, {passed_count}/{i + 1} passed ({100*passed_count/(i+1):.1f}%)\n")
    
    # Final summary
    logger.info("")
    logger.info("="*60)
    logger.info("BENCHMARK COMPLETE")
    logger.info("="*60)
    logger.info(f"Total: {passed_count}/{len(results)} passed ({100*passed_count/len(results):.1f}%)")
    
    # Aggregate token/latency stats (safe - never crash on missing fields)
    total_tokens = sum(r.get("total_tokens", 0) or 0 for r in results)
    total_prompt_tokens = sum(r.get("prompt_tokens", 0) or 0 for r in results)
    total_completion_tokens = sum(r.get("completion_tokens", 0) or 0 for r in results)
    total_latency_ms = sum(r.get("agent_latency_ms", 0) or 0 for r in results)
    total_elapsed_ms = sum(r.get("elapsed_ms", 0) or 0 for r in results)
    avg_tokens = total_tokens / len(results) if results else 0
    avg_latency = total_latency_ms / len(results) if results else 0
    
    logger.info(f"\nToken/Latency Summary:")
    logger.info(f"  Total tokens: {total_tokens:,} (prompt: {total_prompt_tokens:,}, completion: {total_completion_tokens:,})")
    logger.info(f"  Avg tokens/question: {avg_tokens:,.0f}")
    logger.info(f"  Avg agent latency: {avg_latency:,.0f}ms")
    logger.info(f"  Total elapsed time: {total_elapsed_ms/1000:.1f}s")
    
    # By type
    by_type = {}
    for r in results:
        qtype = r["question_type"]
        if qtype not in by_type:
            by_type[qtype] = {"passed": 0, "total": 0, "tokens": 0, "latency_ms": 0}
        by_type[qtype]["total"] += 1
        by_type[qtype]["tokens"] += r.get("total_tokens", 0) or 0
        by_type[qtype]["latency_ms"] += r.get("agent_latency_ms", 0) or 0
        if r["passed"]:
            by_type[qtype]["passed"] += 1
    
    logger.info("\nBy question type:")
    for qtype, stats in sorted(by_type.items()):
        pct = 100 * stats["passed"] / stats["total"] if stats["total"] > 0 else 0
        avg_tok = stats["tokens"] / stats["total"] if stats["total"] > 0 else 0
        logger.info(f"  {qtype}: {stats['passed']}/{stats['total']} ({pct:.1f}%), avg {avg_tok:.0f} tokens")
    
    # Failed questions
    failed = [r for r in results if not r["passed"]]
    if failed:
        logger.info(f"\nFailed questions ({len(failed)}):")
        for r in failed:
            logger.info(f"  Q{r['idx']} ({r['question_type']}): {r['question'][:50]}...")
    
    # Save results
    results_dir = Path("data/benchmark_results")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    results_file = results_dir / f"{run_id}.json"
    with open(results_file, "w") as f:
        json.dump({
            "run_id": run_id,
            "timestamp": datetime.now().isoformat(),
            "dataset": dataset_path,
            "num_questions": len(results),
            "passed": passed_count,
            "pass_rate": passed_count / len(results),
            "by_type": by_type,
            # Aggregate token/latency metrics
            "total_tokens": total_tokens,
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "avg_tokens_per_question": round(avg_tokens, 1),
            "avg_latency_ms": round(avg_latency, 1),
            "total_elapsed_ms": total_elapsed_ms,
            "results": results,
        }, f, indent=2)
    
    logger.info(f"\nResults saved to {results_file}")
    
    return passed_count, len(results)


def main():
    parser = argparse.ArgumentParser(description="Run DMD2 benchmark")
    parser.add_argument("--questions", "-n", type=int, default=50, help="Number of questions to run")
    parser.add_argument("--dataset", "-d", type=str, default="data/longmemeval_50.json", help="Path to dataset")
    parser.add_argument("--indices", "-i", type=str, default=None, help="Comma-separated question indices to run (e.g., '72,77,79')")
    parser.add_argument("--indices-file", type=str, default=None, help="Path to file containing comma-separated indices")
    args = parser.parse_args()
    
    # Parse indices if provided (file takes precedence)
    question_indices = None
    if args.indices_file:
        with open(args.indices_file) as f:
            question_indices = [int(i.strip()) for i in f.read().strip().split(",")]
    elif args.indices:
        question_indices = [int(i.strip()) for i in args.indices.split(",")]
    
    # Generate run ID
    run_id = f"bench_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # Setup logging
    logger = setup_logging(run_id)
    
    # Run benchmark
    try:
        passed, total = asyncio.run(run_benchmark(
            dataset_path=args.dataset,
            num_questions=args.questions,
            run_id=run_id,
            logger=logger,
            question_indices=question_indices,
        ))
        sys.exit(0 if passed > total * 0.5 else 1)
    except KeyboardInterrupt:
        logger.info("\nBenchmark interrupted by user")
        sys.exit(130)
    except Exception as e:
        logger.error(f"Benchmark failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
