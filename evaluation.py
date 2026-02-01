"""
DMD Evaluation Harness

Benchmark DMD on real LongMemEval datasets or synthetic test data.
Supports:
- Loading exact LongMemEval datasets via --dataset flag
- Step-level logging of all model decisions
- Failure pattern analysis

Logs per-question traces to outputs/trace_steps.jsonl.
"""

import json
import os
import argparse
import time
from datetime import datetime
from typing import List, Dict, Any, Optional, Callable, Tuple
from dataclasses import dataclass, asdict
import re

from store import ArtifactStore
from ingestion import ingest_session
from discovery import DMDDiscovery
from harness import DMDAgentHarness, create_harness
from llm import OpenAIChatModel
from step_logger import StepLogger, analyze_failures, print_failure_analysis


# ============================================================
# Benchmark Data Structures
# ============================================================

@dataclass
class BenchmarkQuestion:
    """A single benchmark question"""
    id: str
    question: str
    expected_answer: str
    question_type: str  # "single_fact" | "update" | "count" | "temporal" | "multi_hop"
    required_evidence: List[str]  # Session IDs or fact patterns
    metadata: Dict[str, Any] = None
    
    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class BenchmarkResult:
    """Result for a single question"""
    question_id: str
    question: str
    expected: str
    actual: str
    correct: bool
    evidence_found: bool
    evidence_ids: List[str]
    latency_ms: float
    tool_calls: List[str]
    judge_correct: Optional[bool] = None
    judge_rationale: Optional[str] = None
    error: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class BenchmarkRun:
    """Complete benchmark run"""
    run_id: str
    timestamp: str
    total_questions: int
    correct: int
    accuracy: float
    results: List[BenchmarkResult]
    metadata: Dict[str, Any] = None
    
    def to_dict(self) -> Dict:
        d = asdict(self)
        d["results"] = [r.to_dict() for r in self.results]
        return d


# ============================================================
# Sample Benchmark Data (LongMemEval-style)
# ============================================================

def create_sample_benchmark_data(store: ArtifactStore):
    """Create sample sessions for benchmark testing"""
    
    # Session 1: Personal info
    ingest_session([
        {"role": "user", "content": "Hi, I'm Alex. I work at TechCorp as a software engineer."},
        {"role": "assistant", "content": "Nice to meet you Alex! Software engineering at TechCorp sounds great."},
        {"role": "user", "content": "My commute is 35 minutes by train."},
        {"role": "assistant", "content": "A 35 minute train commute is quite reasonable!"}
    ], session_id="bench_personal_01", store=store)
    
    # Session 2: Update to commute (should supersede)
    ingest_session([
        {"role": "user", "content": "I moved recently. My commute is now 50 minutes."},
        {"role": "assistant", "content": "That's a longer commute! The move must have been worth it though."}
    ], session_id="bench_update_01", store=store)
    
    # Session 3: Preferences
    ingest_session([
        {"role": "user", "content": "I prefer Python over JavaScript for backend work."},
        {"role": "assistant", "content": "Python is great for backend development!"},
        {"role": "user", "content": "I also like working with PostgreSQL."},
        {"role": "assistant", "content": "PostgreSQL is an excellent choice for databases."}
    ], session_id="bench_prefs_01", store=store)
    
    # Session 4: Pet info
    ingest_session([
        {"role": "user", "content": "I have a cat named Luna and a dog named Max."},
        {"role": "assistant", "content": "How lovely! Luna the cat and Max the dog must keep you busy."},
        {"role": "user", "content": "Luna is 3 years old and Max is 5 years old."},
        {"role": "assistant", "content": "So Luna is 3 and Max is 5. They're both in their prime!"}
    ], session_id="bench_pets_01", store=store)
    
    # Session 5: Hobbies
    ingest_session([
        {"role": "user", "content": "I enjoy hiking, photography, and reading sci-fi novels."},
        {"role": "assistant", "content": "Great hobbies! Any favorite sci-fi authors?"},
        {"role": "user", "content": "I love Isaac Asimov and Philip K. Dick."},
        {"role": "assistant", "content": "Classics! Asimov's Foundation series is amazing."}
    ], session_id="bench_hobbies_01", store=store)

    # Session 6: Location
    ingest_session([
        {"role": "user", "content": "I live in Seattle."},
        {"role": "assistant", "content": "Seattle is a great city."}
    ], session_id="bench_location_01", store=store)

    # Session 7: Favorite color
    ingest_session([
        {"role": "user", "content": "My favorite color is blue."},
        {"role": "assistant", "content": "Blue is a calming choice."}
    ], session_id="bench_color_01", store=store)

    # Session 8: Food preferences
    ingest_session([
        {"role": "user", "content": "I like sushi and tacos."},
        {"role": "assistant", "content": "Sushi and tacos are both delicious."}
    ], session_id="bench_food_01", store=store)

    # Session 9: Tools
    ingest_session([
        {"role": "user", "content": "I use VS Code and Git for work."},
        {"role": "assistant", "content": "VS Code and Git are great tools."}
    ], session_id="bench_tools_01", store=store)

    # Session 10: Family
    ingest_session([
        {"role": "user", "content": "My sister's name is Priya."},
        {"role": "assistant", "content": "Priya sounds like a lovely name."}
    ], session_id="bench_family_01", store=store)

    # Session 11: Travel
    ingest_session([
        {"role": "user", "content": "I traveled to Japan in 2022."},
        {"role": "assistant", "content": "Japan in 2022 sounds amazing."}
    ], session_id="bench_travel_01", store=store)

    # Session 12: Pet update
    ingest_session([
        {"role": "user", "content": "Max is now 6 years old."},
        {"role": "assistant", "content": "Max is growing up fast."}
    ], session_id="bench_pet_update_01", store=store)

    # Session 13: Hobby update
    ingest_session([
        {"role": "user", "content": "I also enjoy cooking."},
        {"role": "assistant", "content": "Cooking is a wonderful hobby."}
    ], session_id="bench_hobby_02", store=store)

    # Session 14: Additional author
    ingest_session([
        {"role": "user", "content": "I like Ursula K. Le Guin."},
        {"role": "assistant", "content": "Le Guin is a fantastic author."}
    ], session_id="bench_author_02", store=store)
    
    print(f"Created benchmark data: 14 sessions")


BENCHMARK_QUESTIONS: List[BenchmarkQuestion] = [
    # Single fact retrieval
    BenchmarkQuestion(
        id="q1",
        question="Where does Alex work?",
        expected_answer="TechCorp",
        question_type="single_fact",
        required_evidence=["bench_personal_01"]
    ),
    BenchmarkQuestion(
        id="q2",
        question="What programming language does the user prefer for backend work?",
        expected_answer="Python",
        question_type="single_fact",
        required_evidence=["bench_prefs_01"]
    ),
    
    # Update resolution (newer value should be retrieved)
    BenchmarkQuestion(
        id="q3",
        question="How long is the user's current commute?",
        expected_answer="50 minutes",
        question_type="update",
        required_evidence=["bench_update_01"]
    ),
    
    # Count questions
    BenchmarkQuestion(
        id="q4",
        question="How many pets does the user have?",
        expected_answer="2",
        question_type="count",
        required_evidence=["bench_pets_01"]
    ),
    BenchmarkQuestion(
        id="q5",
        question="How many hobbies did the user mention?",
        expected_answer="3",
        question_type="count",
        required_evidence=["bench_hobbies_01"]
    ),
    
    # Temporal
    BenchmarkQuestion(
        id="q6",
        question="What was the user's original commute time before moving?",
        expected_answer="35 minutes",
        question_type="temporal",
        required_evidence=["bench_personal_01"]
    ),
    
    # Multi-hop
    BenchmarkQuestion(
        id="q7",
        question="What is the name and age of the user's cat?",
        expected_answer="Luna, 3 years old",
        question_type="multi_hop",
        required_evidence=["bench_pets_01"]
    ),
    BenchmarkQuestion(
        id="q8",
        question="What is the name of the user's dog and how old is it?",
        expected_answer="Max, 5 years old",
        question_type="multi_hop",
        required_evidence=["bench_pets_01"]
    ),
    
    # Preference
    BenchmarkQuestion(
        id="q9",
        question="What database does the user like?",
        expected_answer="PostgreSQL",
        question_type="single_fact",
        required_evidence=["bench_prefs_01"]
    ),
    
    # Literary preference
    BenchmarkQuestion(
        id="q10",
        question="Name one sci-fi author the user likes.",
        expected_answer="Isaac Asimov or Philip K. Dick",
        question_type="single_fact",
        required_evidence=["bench_hobbies_01"]
    ),
    # Additional questions (11-20)
    BenchmarkQuestion(
        id="q11",
        question="Where does the user live?",
        expected_answer="Seattle",
        question_type="single_fact",
        required_evidence=["bench_location_01"]
    ),
    BenchmarkQuestion(
        id="q12",
        question="What is the user's favorite color?",
        expected_answer="Blue",
        question_type="single_fact",
        required_evidence=["bench_color_01"]
    ),
    BenchmarkQuestion(
        id="q13",
        question="How many foods did the user mention liking?",
        expected_answer="2",
        question_type="count",
        required_evidence=["bench_food_01"]
    ),
    BenchmarkQuestion(
        id="q14",
        question="How many tools does the user use for work?",
        expected_answer="2",
        question_type="count",
        required_evidence=["bench_tools_01"]
    ),
    BenchmarkQuestion(
        id="q15",
        question="What is the user's sister's name?",
        expected_answer="Priya",
        question_type="single_fact",
        required_evidence=["bench_family_01"]
    ),
    BenchmarkQuestion(
        id="q16",
        question="Where did the user travel in 2022?",
        expected_answer="Japan",
        question_type="temporal",
        required_evidence=["bench_travel_01"]
    ),
    BenchmarkQuestion(
        id="q17",
        question="How old is the user's dog now?",
        expected_answer="6 years old",
        question_type="update",
        required_evidence=["bench_pet_update_01"]
    ),
    BenchmarkQuestion(
        id="q18",
        question="How many hobbies does the user have now?",
        expected_answer="4",
        question_type="count",
        required_evidence=["bench_hobbies_01", "bench_hobby_02"]
    ),
    BenchmarkQuestion(
        id="q19",
        question="Name another sci-fi author the user likes.",
        expected_answer="Ursula K. Le Guin",
        question_type="single_fact",
        required_evidence=["bench_author_02"]
    ),
    BenchmarkQuestion(
        id="q20",
        question="What tools does the user use for work?",
        expected_answer="VS Code and Git",
        question_type="multi_hop",
        required_evidence=["bench_tools_01"]
    ),
]


# ============================================================
# Evaluation Logic
# ============================================================

class Evaluator:
    """
    Runs benchmark evaluation.
    
    IMPORTANT: Benchmarks must use real OpenAI models, not mock models.
    The model_fn parameter is deprecated and should not be used for benchmarks.
    """
    
    def __init__(self, 
                 store: ArtifactStore = None, 
                 model_fn: Callable = None,
                 step_logger: StepLogger = None,
                 use_longmemeval: bool = False):
        # Enforce real OpenAI model for benchmarks
        if model_fn is not None:
            import warnings
            warnings.warn(
                "model_fn is deprecated for Evaluator. Benchmarks must use real OpenAI models.",
                DeprecationWarning,
                stacklevel=2
            )
        
        self.store = store or ArtifactStore()
        self.model_fn = model_fn  # Will be None for proper benchmark usage
        self.discovery = DMDDiscovery(self.store)
        self.trace_file = self.store.output_path("trace.jsonl")
        self.step_logger = step_logger
        self.use_longmemeval = use_longmemeval
        self.judge_model = None
        if os.getenv("OPENAI_API_KEY"):
            self.judge_model = OpenAIChatModel(model=os.getenv("DMD_JUDGE_MODEL", "gpt-4.1"))
        
        # LongMemEval adapter (set when loading dataset)
        self.longmemeval_adapter = None
        self.longmemeval_questions = []
    
    def setup_benchmark(self, force_recreate: bool = False):
        """Set up benchmark data (only for synthetic benchmarks)"""
        if self.use_longmemeval:
            print("Using LongMemEval dataset - skipping synthetic data setup")
            return
        
        # Check if benchmark data exists
        sessions = self.store.list_sessions()
        has_benchmark = any(s.startswith("bench_") for s in sessions)
        
        if not has_benchmark or force_recreate:
            print("Setting up benchmark data...")
            create_sample_benchmark_data(self.store)
        else:
            print(f"Using existing benchmark data ({len([s for s in sessions if s.startswith('bench_')])} sessions)")
    
    def load_longmemeval_dataset(self, 
                                 dataset_path: str, 
                                 limit: int = 20,
                                 clear_store: bool = True) -> int:
        """
        Load a LongMemEval dataset for evaluation.
        
        Args:
            dataset_path: Path to LongMemEval JSON file
            limit: Maximum number of questions to load
            clear_store: Whether to clear existing data
        
        Returns:
            Number of questions loaded
        """
        from longmemeval_adapter import LongMemEvalAdapter, LongMemEvalQuestion
        
        self.use_longmemeval = True
        self.longmemeval_adapter = LongMemEvalAdapter(dataset_path, self.store)
        
        if clear_store:
            self.longmemeval_adapter.clear_store()
        
        # Load dataset
        self.longmemeval_adapter.load(limit=limit)
        self.longmemeval_questions = self.longmemeval_adapter.get_questions(limit=limit)
        
        # Ingest all sessions for these questions
        question_ids = [q.question_id for q in self.longmemeval_questions]
        self.longmemeval_adapter.ingest_sessions(question_ids=question_ids)
        
        print(f"\nLoaded {len(self.longmemeval_questions)} LongMemEval questions")
        return len(self.longmemeval_questions)
    
    def _convert_longmemeval_to_benchmark(self, lme_question) -> BenchmarkQuestion:
        """Convert a LongMemEvalQuestion to BenchmarkQuestion"""
        return BenchmarkQuestion(
            id=lme_question.question_id,
            question=lme_question.question,  # Use exact question text
            expected_answer=lme_question.expected_answer,  # Use exact expected answer
            question_type=lme_question.question_type,
            required_evidence=[f"lme_{sid}" for sid in lme_question.answer_session_ids],
            metadata={
                'question_date': lme_question.question_date,
                'haystack_session_count': len(lme_question.haystack_session_ids),
                'source': 'longmemeval'
            }
        )
    
    def evaluate_question(self, question: BenchmarkQuestion) -> BenchmarkResult:
        """Evaluate a single benchmark question with step-level logging"""
        
        start_time = time.time()
        tool_calls = []
        evidence_ids = []
        actual_answer = ""
        error = None
        
        # Start step logging if available
        if self.step_logger:
            self.step_logger.start_question(
                question_id=question.id,
                question=question.question,
                expected_answer=question.expected_answer,
                question_type=question.question_type
            )
        
        try:
            # Create instrumented harness for this question
            harness = self._create_instrumented_harness()
            
            # Run query
            actual_answer = harness.query(question.question)
            
            # Extract tool calls from state
            state = harness.get_state()
            for msg in state["messages"]:
                if msg.get("tool_calls"):
                    for tc in msg["tool_calls"]:
                        tool_calls.append(tc.get("function", {}).get("name", "unknown"))
            
            # Extract evidence IDs from answer
            evidence_ids = self._extract_evidence(actual_answer)
            
            # Log final answer
            if self.step_logger:
                self.step_logger.log_final_answer(actual_answer, evidence_ids)
            
        except Exception as e:
            error = str(e)
            actual_answer = f"ERROR: {e}"
            if self.step_logger:
                self.step_logger.log_error(str(e))
        
        latency_ms = (time.time() - start_time) * 1000
        
        # Check correctness (LLM judge if available)
        judge_correct, judge_rationale = self._judge_answer(question, actual_answer)
        correct = judge_correct if judge_correct is not None else self._check_answer(
            question.expected_answer, actual_answer
        )
        evidence_found = self._check_evidence(question.required_evidence, evidence_ids, actual_answer)
        
        # End step logging
        if self.step_logger:
            self.step_logger.end_question(
                correct=correct,
                judge_correct=judge_correct,
                judge_rationale=judge_rationale or ""
            )
        
        result = BenchmarkResult(
            question_id=question.id,
            question=question.question,
            expected=question.expected_answer,
            actual=actual_answer[:500],  # Truncate
            correct=correct,
            evidence_found=evidence_found,
            evidence_ids=evidence_ids,
            latency_ms=latency_ms,
            tool_calls=tool_calls,
            judge_correct=judge_correct,
            judge_rationale=judge_rationale,
            error=error
        )
        
        # Log trace
        self._log_trace(question, result)
        
        return result
    
    def _create_instrumented_harness(self):
        """Create a harness with step logging instrumentation"""
        from step_logger import InstrumentedHarness
        
        harness = create_harness(model_fn=self.model_fn)
        
        if self.step_logger:
            return InstrumentedHarness(harness, self.step_logger)
        
        return harness
    
    def _check_answer(self, expected: str, actual: str) -> bool:
        """Check if answer is correct (fuzzy matching)"""
        actual_lower = actual.lower()
        
        # Handle "or" in expected (multiple valid answers)
        if " or " in expected.lower():
            options = [opt.strip().lower() for opt in expected.lower().split(" or ")]
            return any(opt in actual_lower for opt in options)
        
        # Direct containment
        expected_lower = expected.lower()
        if expected_lower in actual_lower:
            return True
        
        # Number matching
        expected_nums = re.findall(r'\d+', expected)
        actual_nums = re.findall(r'\d+', actual)
        if expected_nums and expected_nums[0] in actual_nums:
            return True
        
        # Word matching (all expected words present)
        expected_words = set(expected_lower.split())
        if expected_words and all(w in actual_lower for w in expected_words):
            return True
        
        return False

    def _judge_answer(self, question: BenchmarkQuestion, actual: str) -> (Optional[bool], Optional[str]):
        """Use an LLM judge to score correctness."""
        if not self.judge_model:
            return None, None

        system = (
            "You are a strict evaluator. Decide if the model answer is correct for the question "
            "given the expected answer. If the expected answer is provided and the model says "
            "it cannot find evidence, lacks access, or refuses, that is incorrect. Return JSON "
            "with keys: correct (boolean), rationale (string)."
        )
        user = (
            f"Question: {question.question}\n"
            f"Expected Answer: {question.expected_answer}\n"
            f"Model Answer: {actual}\n"
            "Judge correctness. Extra words are fine if the core answer is correct."
        )
        import asyncio
        result = asyncio.run(self.judge_model.call_json(system=system, user=user))
        if isinstance(result, dict) and "correct" in result:
            return bool(result.get("correct")), str(result.get("rationale", ""))
        return None, None
    
    def _check_evidence(self, required: List[str], found: List[str], answer: str) -> bool:
        """Check if required evidence was cited"""
        # Check explicit evidence IDs
        if any(req in found for req in required):
            return True

        
        # Check if session ID mentioned in answer
        answer_lower = answer.lower()
        if any(req.lower() in answer_lower for req in required):
            return True
        
        # Check if any evidence pattern found
        if "fact_id" in answer_lower or "session" in answer_lower or "evidence" in answer_lower:
            return True
        
        return False
    
    def _extract_evidence(self, answer: str) -> List[str]:
        """Extract evidence IDs from answer"""
        evidence = []
        
        # Extract fact_ids
        fact_ids = re.findall(r'fact_[a-z0-9]+', answer, re.IGNORECASE)
        evidence.extend(fact_ids)
        
        # Extract session IDs
        session_ids = re.findall(r'sess_[a-z0-9_]+', answer, re.IGNORECASE)
        evidence.extend(session_ids)
        
        # Extract bench_ session IDs
        bench_ids = re.findall(r'bench_[a-z0-9_]+', answer, re.IGNORECASE)
        evidence.extend(bench_ids)
        
        return list(set(evidence))
    
    def _log_trace(self, question: BenchmarkQuestion, result: BenchmarkResult):
        """Log trace to JSONL file"""
        trace = {
            "timestamp": datetime.now().isoformat(),
            "question": question.to_dict(),
            "result": result.to_dict()
        }
        
        with open(self.trace_file, "a") as f:
            f.write(json.dumps(trace) + "\n")
    
    def run_benchmark(self, questions: List[BenchmarkQuestion] = None) -> BenchmarkRun:
        """Run full benchmark"""
        # Determine which questions to use
        if questions is None:
            if self.use_longmemeval and self.longmemeval_questions:
                # Convert LongMemEval questions to BenchmarkQuestion format
                questions = [
                    self._convert_longmemeval_to_benchmark(q) 
                    for q in self.longmemeval_questions
                ]
                print(f"\nUsing {len(questions)} LongMemEval questions (exact dataset)")
            else:
                questions = BENCHMARK_QUESTIONS
                print(f"\nUsing {len(questions)} synthetic benchmark questions")
        
        # Initialize step logger if not already set
        if self.step_logger is None:
            run_id = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            self.step_logger = StepLogger(
                run_id=run_id,
                output_dir=str(self.store.output_path("").parent / "outputs")
            )
            self.step_logger.clear_trace_file()
        
        # Clear trace file
        with open(self.trace_file, "w") as f:
            pass
        
        print(f"\nRunning benchmark with {len(questions)} questions...")
        print("-" * 60)
        
        results = []
        correct_count = 0
        
        for i, question in enumerate(questions, 1):
            print(f"\n[{i}/{len(questions)}] {question.question[:50]}...")
            result = self.evaluate_question(question)
            results.append(result)
            
            status = "✓" if result.correct else "✗"
            evidence_status = "📎" if result.evidence_found else "❌"
            print(f"  {status} Expected: {question.expected_answer}")
            print(f"  {evidence_status} Answer: {result.actual[:100]}...")
            print(f"  Tools: {result.tool_calls}")
            print(f"  Latency: {result.latency_ms:.0f}ms")
            
            if result.correct:
                correct_count += 1
        
        accuracy = correct_count / len(questions) if questions else 0
        
        run_id = self.step_logger.run_id if self.step_logger else f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        run = BenchmarkRun(
            run_id=run_id,
            timestamp=datetime.now().isoformat(),
            total_questions=len(questions),
            correct=correct_count,
            accuracy=accuracy,
            results=results,
            metadata={
                "trace_file": str(self.trace_file),
                "step_trace_file": str(self.step_logger.trace_file) if self.step_logger else None,
                "dataset_type": "longmemeval" if self.use_longmemeval else "synthetic"
            }
        )
        
        # Save results
        results_file = self.store.output_path(f"benchmark_{run.run_id}.json")
        with open(results_file, "w") as f:
            json.dump(run.to_dict(), f, indent=2)
        
        # Save step logger summary
        if self.step_logger:
            summary_file = self.step_logger.save_summary()
            run.metadata["summary_file"] = summary_file
        
        return run
    
    def print_summary(self, run: BenchmarkRun, show_failures: bool = True):
        """Print benchmark summary with optional failure analysis"""
        print()
        print("=" * 70)
        print("BENCHMARK RESULTS")
        print("=" * 70)
        print(f"Run ID: {run.run_id}")
        print(f"Dataset: {run.metadata.get('dataset_type', 'synthetic')}")
        print(f"Questions: {run.total_questions}")
        print(f"Correct: {run.correct}")
        print(f"Accuracy: {run.accuracy:.1%}")
        print()
        
        # Get questions for type breakdown
        if self.use_longmemeval and self.longmemeval_questions:
            all_questions = [
                self._convert_longmemeval_to_benchmark(q) 
                for q in self.longmemeval_questions
            ]
        else:
            all_questions = BENCHMARK_QUESTIONS
        
        # Breakdown by question type
        type_results = {}
        for result in run.results:
            q = next((q for q in all_questions if q.id == result.question_id), None)
            if q:
                qtype = q.question_type
                if qtype not in type_results:
                    type_results[qtype] = {"total": 0, "correct": 0, "failures": []}
                type_results[qtype]["total"] += 1
                if result.correct:
                    type_results[qtype]["correct"] += 1
                else:
                    type_results[qtype]["failures"].append(result.question_id)
        
        print("By Question Type:")
        for qtype, stats in sorted(type_results.items()):
            acc = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
            print(f"  {qtype}: {stats['correct']}/{stats['total']} ({acc:.1%})")
        
        print()
        print(f"Trace file: {run.metadata.get('trace_file', 'N/A')}")
        print(f"Step trace file: {run.metadata.get('step_trace_file', 'N/A')}")
        
        # Show failures list
        if show_failures:
            failures = [r for r in run.results if not r.correct]
            if failures:
                print()
                print("=" * 70)
                print("FAILURES")
                print("=" * 70)
                for i, f in enumerate(failures, 1):
                    q = next((q for q in all_questions if q.id == f.question_id), None)
                    qtype = q.question_type if q else "unknown"
                    print(f"\n{i}. [{f.question_id}] ({qtype})")
                    print(f"   Q: {f.question[:70]}...")
                    print(f"   Expected: {str(f.expected)[:50]}")
                    print(f"   Got: {str(f.actual)[:80]}...")
                    if f.judge_rationale:
                        print(f"   Judge: {f.judge_rationale[:60]}...")
    
    def analyze_failures(self) -> List:
        """Analyze failure patterns from step log"""
        if not self.step_logger:
            print("No step logger available for analysis")
            return []
        
        trace_file = str(self.step_logger.trace_file)
        if not os.path.exists(trace_file):
            print(f"Trace file not found: {trace_file}")
            return []
        
        patterns = analyze_failures(trace_file)
        print_failure_analysis(patterns)
        return patterns


# ============================================================
# Convenience Functions
# ============================================================

def run_evaluation(model_fn: Callable = None, 
                  questions: List[BenchmarkQuestion] = None,
                  dataset_path: str = None,
                  limit: int = 20) -> BenchmarkRun:
    """
    Run evaluation and return results.
    
    Args:
        model_fn: NOT ALLOWED - benchmarks must use real OpenAI model
        questions: Custom questions (uses synthetic if not provided)
        dataset_path: Path to LongMemEval dataset (overrides questions)
        limit: Maximum number of questions to evaluate
    
    Returns:
        BenchmarkRun with results
    """
    # Block mock models for ALL benchmarks (not just LongMemEval)
    if model_fn is not None:
        raise RuntimeError("Benchmarks must use real OpenAI model; mock model not allowed.")
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY required for benchmark.")
    try:
        OpenAIChatModel()
    except Exception as exc:
        raise RuntimeError("OpenAI client initialization failed for benchmark.") from exc
    
    evaluator = Evaluator(model_fn=None)  # Always use real OpenAI
    
    if dataset_path:
        # Load LongMemEval dataset
        evaluator.load_longmemeval_dataset(dataset_path, limit=limit)
    else:
        evaluator.setup_benchmark()
    
    run = evaluator.run_benchmark(questions)
    evaluator.print_summary(run)
    
    # Run failure analysis
    evaluator.analyze_failures()
    
    return run


def run_longmemeval(dataset_path: str,
                   limit: int = 20,
                   model_fn: Callable = None) -> Tuple[BenchmarkRun, List]:
    """
    Run evaluation using exact LongMemEval dataset.
    
    This is the preferred entry point for LongMemEval benchmarks.
    
    Args:
        dataset_path: Path to LongMemEval JSON file
        limit: Maximum number of questions
        model_fn: Custom model function (uses OpenAI if not provided)
    
    Returns:
        (BenchmarkRun, failure_patterns) tuple
    """
    print("=" * 70)
    print("LongMemEval Benchmark Run")
    print("=" * 70)
    print(f"Dataset: {dataset_path}")
    print(f"Limit: {limit} questions")
    print()
    
    if model_fn is not None:
        raise RuntimeError("Benchmarks must use real OpenAI model; mock model is not allowed.")
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY required for benchmark.")
    try:
        OpenAIChatModel()
    except Exception as exc:
        raise RuntimeError("OpenAI client initialization failed for benchmark.") from exc
    
    # Create evaluator with step logging
    store = ArtifactStore()
    run_id = f"lme_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    step_logger = StepLogger(run_id=run_id)
    step_logger.clear_trace_file()
    
    evaluator = Evaluator(
        store=store,
        model_fn=model_fn,
        step_logger=step_logger,
        use_longmemeval=True
    )
    
    # Load dataset
    evaluator.load_longmemeval_dataset(dataset_path, limit=limit)
    
    # Run benchmark
    run = evaluator.run_benchmark()
    
    # Print summary
    evaluator.print_summary(run)
    
    # Analyze failures
    patterns = evaluator.analyze_failures()
    
    print()
    print("=" * 70)
    print("OUTPUT FILES")
    print("=" * 70)
    print(f"Run ID: {run.run_id}")
    print(f"Results: {store.output_path(f'benchmark_{run.run_id}.json')}")
    print(f"Step trace: {step_logger.trace_file}")
    print(f"Summary: {run.metadata.get('summary_file', 'N/A')}")
    
    return run, patterns


# ============================================================
# CLI Entry Point
# ============================================================

def main():
    """CLI entry point for evaluation"""
    parser = argparse.ArgumentParser(
        description="DMD Evaluation Harness",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with synthetic benchmark data
  python evaluation.py
  
  # Run with LongMemEval dataset
  python evaluation.py --dataset /path/to/longmemeval.json --limit 20
  
  # Analyze existing trace file
  python evaluation.py --analyze outputs/trace_steps.jsonl
"""
    )
    
    parser.add_argument(
        "--dataset", 
        type=str, 
        help="Path to LongMemEval dataset JSON file"
    )
    parser.add_argument(
        "--limit", 
        type=int, 
        default=20, 
        help="Maximum number of questions to evaluate (default: 20)"
    )
    parser.add_argument(
        "--analyze", 
        type=str, 
        help="Analyze failures from existing trace file"
    )
    parser.add_argument(
        "--synthetic", 
        action="store_true", 
        help="Force use of synthetic benchmark data"
    )
    parser.add_argument(
        "--clear-store", 
        action="store_true",
        default=True,
        help="Clear artifact store before ingestion (default: True)"
    )
    
    args = parser.parse_args()
    
    # Just analyze existing trace
    if args.analyze:
        print(f"Analyzing trace file: {args.analyze}")
        patterns = analyze_failures(args.analyze)
        print_failure_analysis(patterns)
        return
    
    # Run benchmark
    if args.dataset and not args.synthetic:
        # Use LongMemEval dataset
        run, patterns = run_longmemeval(
            dataset_path=args.dataset,
            limit=args.limit
        )
    else:
        # Use synthetic data
        run = run_evaluation(limit=args.limit)
    
    print(f"\nBenchmark complete. Accuracy: {run.accuracy:.1%}")


if __name__ == "__main__":
    main()
