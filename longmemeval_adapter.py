"""
LongMemEval Data Adapter

Loads real LongMemEval datasets and converts them for DMD evaluation.
This adapter ensures we use the exact LongMemEval data without any edits.
"""

import json
import os
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict

from store import ArtifactStore
from ingestion import ingest_session


@dataclass
class LongMemEvalQuestion:
    """A question from the LongMemEval dataset"""
    question_id: str
    question: str
    expected_answer: str
    question_type: str
    question_date: str
    answer_session_ids: List[str]
    haystack_session_ids: List[str]
    haystack_dates: List[str]
    
    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class LongMemEvalDataset:
    """Container for loaded LongMemEval data"""
    questions: List[LongMemEvalQuestion]
    sessions: Dict[str, List[Dict]]  # session_id -> messages
    metadata: Dict[str, Any]
    
    def get_question_count(self) -> int:
        return len(self.questions)
    
    def get_session_count(self) -> int:
        return len(self.sessions)


class LongMemEvalAdapter:
    """
    Adapter for loading and ingesting LongMemEval datasets into DMD.
    
    The adapter:
    1. Loads the exact LongMemEval JSON file
    2. Extracts sessions and questions without modification
    3. Ingests sessions into the DMD store
    4. Provides questions for evaluation
    """
    
    def __init__(self, dataset_path: str, store: ArtifactStore = None):
        """
        Args:
            dataset_path: Path to the LongMemEval JSON file
            store: ArtifactStore instance (creates new if not provided)
        """
        self.dataset_path = dataset_path
        self.store = store or ArtifactStore()
        self.dataset: Optional[LongMemEvalDataset] = None
        self._ingested_sessions: set = set()
    
    def load(self, limit: int = None) -> LongMemEvalDataset:
        """
        Load the LongMemEval dataset from file.
        
        Args:
            limit: Optional limit on number of questions to load
        
        Returns:
            LongMemEvalDataset containing questions and sessions
        """
        print(f"Loading LongMemEval dataset from: {self.dataset_path}")
        
        with open(self.dataset_path, 'r') as f:
            raw_data = json.load(f)
        
        if not isinstance(raw_data, list):
            raise ValueError("LongMemEval dataset must be a JSON array")
        
        # Apply limit if specified
        if limit:
            raw_data = raw_data[:limit]
        
        questions = []
        sessions = {}
        
        for item in raw_data:
            # Extract question
            question = LongMemEvalQuestion(
                question_id=item.get('question_id', ''),
                question=item.get('question', ''),
                expected_answer=item.get('answer', ''),
                question_type=item.get('question_type', 'unknown'),
                question_date=item.get('question_date', ''),
                answer_session_ids=item.get('answer_session_ids', []),
                haystack_session_ids=item.get('haystack_session_ids', []),
                haystack_dates=item.get('haystack_dates', [])
            )
            questions.append(question)
            
            # Extract sessions (haystack_sessions contains the actual conversation data)
            haystack_sessions = item.get('haystack_sessions', [])
            haystack_session_ids = item.get('haystack_session_ids', [])
            
            for i, session_messages in enumerate(haystack_sessions):
                if i < len(haystack_session_ids):
                    session_id = haystack_session_ids[i]
                    if session_id not in sessions:
                        sessions[session_id] = session_messages
        
        self.dataset = LongMemEvalDataset(
            questions=questions,
            sessions=sessions,
            metadata={
                'source_file': self.dataset_path,
                'loaded_at': datetime.now().isoformat(),
                'total_questions': len(questions),
                'total_sessions': len(sessions)
            }
        )
        
        print(f"Loaded {len(questions)} questions and {len(sessions)} unique sessions")
        return self.dataset
    
    def ingest_sessions(self, question_ids: List[str] = None) -> int:
        """
        Ingest sessions required for specified questions into DMD store.
        
        Args:
            question_ids: Optional list of question IDs to ingest sessions for.
                         If None, ingests all sessions.
        
        Returns:
            Number of sessions ingested
        """
        if self.dataset is None:
            raise RuntimeError("Dataset not loaded. Call load() first.")
        
        sessions_to_ingest = set()
        
        if question_ids is None:
            # Ingest all sessions
            sessions_to_ingest = set(self.dataset.sessions.keys())
        else:
            # Ingest sessions for specific questions
            for q in self.dataset.questions:
                if q.question_id in question_ids:
                    sessions_to_ingest.update(q.haystack_session_ids)
        
        # Filter out already ingested sessions
        sessions_to_ingest -= self._ingested_sessions
        
        ingested_count = 0
        total = len(sessions_to_ingest)
        
        print(f"Ingesting {total} sessions...")
        
        for i, session_id in enumerate(sessions_to_ingest, 1):
            if session_id in self.dataset.sessions:
                messages = self.dataset.sessions[session_id]
                
                if messages:  # Only ingest non-empty sessions
                    # Use the exact session_id from LongMemEval
                    # Skip LLM during ingestion for efficiency (use pattern-based extraction)
                    self._ingest_session_fast(
                        messages=messages,
                        session_id=f"lme_{session_id}"
                    )
                    self._ingested_sessions.add(session_id)
                    ingested_count += 1
                    
                    if i % 50 == 0 or i == total:
                        print(f"  Ingested {i}/{total} sessions")
        
        print(f"Completed ingestion: {ingested_count} sessions")
        return ingested_count
    
    def _ingest_session_fast(self, messages: List[Dict], session_id: str):
        """
        Fast session ingestion without LLM calls.
        Writes JSONL into the indexed store layout.
        """
        ingest_session(messages, session_id, store=self.store)
    
    def ingest_for_question(self, question_id: str) -> int:
        """
        Ingest only the sessions needed for a specific question.
        
        Args:
            question_id: The question ID to ingest sessions for
        
        Returns:
            Number of sessions ingested
        """
        return self.ingest_sessions(question_ids=[question_id])
    
    def get_questions(self, limit: int = None) -> List[LongMemEvalQuestion]:
        """
        Get questions from the loaded dataset.
        
        Args:
            limit: Optional limit on number of questions
        
        Returns:
            List of LongMemEvalQuestion objects
        """
        if self.dataset is None:
            raise RuntimeError("Dataset not loaded. Call load() first.")
        
        questions = self.dataset.questions
        if limit:
            questions = questions[:limit]
        
        return questions
    
    def get_question_by_id(self, question_id: str) -> Optional[LongMemEvalQuestion]:
        """Get a specific question by ID"""
        if self.dataset is None:
            raise RuntimeError("Dataset not loaded. Call load() first.")
        
        for q in self.dataset.questions:
            if q.question_id == question_id:
                return q
        return None
    
    def clear_store(self):
        """Clear the artifact store for fresh ingestion"""
        self.store.clear_sessions()
        self._ingested_sessions.clear()
        print("Cleared DMD store for fresh ingestion")


def load_longmemeval_dataset(
    dataset_path: str,
    store: ArtifactStore = None,
    limit: int = None,
    clear_store: bool = True
) -> Tuple[LongMemEvalAdapter, List[LongMemEvalQuestion]]:
    """
    Convenience function to load and prepare a LongMemEval dataset.
    
    Args:
        dataset_path: Path to LongMemEval JSON file
        store: Optional ArtifactStore
        limit: Optional limit on questions
        clear_store: Whether to clear existing data
    
    Returns:
        (adapter, questions) tuple
    """
    adapter = LongMemEvalAdapter(dataset_path, store)
    
    if clear_store:
        adapter.clear_store()
    
    adapter.load(limit=limit)
    
    # Get questions
    questions = adapter.get_questions(limit=limit)
    
    return adapter, questions


def create_subset_file(
    source_path: str,
    output_path: str,
    count: int = 20,
    question_types: List[str] = None
) -> str:
    """
    Create a subset of a LongMemEval dataset for testing.
    
    Args:
        source_path: Path to source LongMemEval JSON
        output_path: Path for output subset JSON
        count: Number of questions to include
        question_types: Optional list of question types to filter by
    
    Returns:
        Path to created subset file
    """
    print(f"Creating subset from: {source_path}")
    
    with open(source_path, 'r') as f:
        data = json.load(f)
    
    if question_types:
        # Filter by question type
        filtered = [q for q in data if q.get('question_type') in question_types]
        print(f"Filtered to {len(filtered)} questions with types: {question_types}")
    else:
        filtered = data
    
    # Take subset
    subset = filtered[:count]
    
    # Write subset
    with open(output_path, 'w') as f:
        json.dump(subset, f, indent=2)
    
    print(f"Created subset with {len(subset)} questions at: {output_path}")
    return output_path


# ============================================================
# CLI Support
# ============================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="LongMemEval data adapter for DMD")
    parser.add_argument("--dataset", required=True, help="Path to LongMemEval JSON file")
    parser.add_argument("--limit", type=int, default=20, help="Limit questions to load")
    parser.add_argument("--create-subset", type=str, help="Create a subset file at this path")
    parser.add_argument("--subset-size", type=int, default=20, help="Size of subset to create")
    parser.add_argument("--info", action="store_true", help="Print dataset info only")
    
    args = parser.parse_args()
    
    if args.create_subset:
        create_subset_file(args.dataset, args.create_subset, args.subset_size)
    elif args.info:
        adapter = LongMemEvalAdapter(args.dataset)
        dataset = adapter.load(limit=args.limit)
        print(f"\nDataset Info:")
        print(f"  Questions: {dataset.get_question_count()}")
        print(f"  Sessions: {dataset.get_session_count()}")
        print(f"\nQuestion types:")
        types = {}
        for q in dataset.questions:
            types[q.question_type] = types.get(q.question_type, 0) + 1
        for qtype, count in sorted(types.items()):
            print(f"  {qtype}: {count}")
    else:
        adapter, questions = load_longmemeval_dataset(
            args.dataset,
            limit=args.limit
        )
        print(f"\nLoaded {len(questions)} questions ready for evaluation")
