"""
One-time setup: Pre-ingest sessions for demo questions.
Run this once, then the server will use pre-stored data.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from store import ArtifactStore

DEMO_QUESTIONS = [126, 127, 128, 131, 133]
DATASET_PATH = Path(__file__).parent.parent / "data" / "longmemeval_m_cleaned.json"
DEMO_DATA_DIR = Path(__file__).parent / "demo_data"


def setup():
    print("Loading dataset...")
    with open(DATASET_PATH) as f:
        dataset = json.load(f)
    print(f"Loaded {len(dataset)} questions")
    
    # Create demo data directory
    DEMO_DATA_DIR.mkdir(exist_ok=True)
    
    # Save question metadata (small file)
    questions_meta = []
    
    for qid in DEMO_QUESTIONS:
        q = dataset[qid]
        print(f"\n=== Setting up Q{qid}: {q['question'][:50]}... ===")
        
        # Save metadata
        questions_meta.append({
            "id": qid,
            "question": q["question"],
            "answer": q["answer"],
            "question_type": q["question_type"],
            "question_date": q.get("question_date"),
            "session_count": len(q.get("haystack_sessions", [])),
            "session_ids": q.get("haystack_session_ids", []),
        })
        
        # Pre-ingest sessions into a store for this question
        store_path = DEMO_DATA_DIR / f"q{qid}_store"
        print(f"  Creating store at {store_path}")
        
        store = ArtifactStore(str(store_path))
        store.clear_sessions()
        
        sessions = q.get("haystack_sessions", [])
        session_ids = q.get("haystack_session_ids", [])
        session_dates = q.get("haystack_dates", [])
        
        for i, msgs in enumerate(sessions):
            sid = f"lme_{session_ids[i]}" if i < len(session_ids) else f"lme_session_{i}"
            date = session_dates[i] if i < len(session_dates) else None
            metadata = {"date": date} if date else {}
            store.write_session(sid, msgs, metadata=metadata)
            
            if (i + 1) % 100 == 0:
                print(f"    Ingested {i+1}/{len(sessions)} sessions...")
        
        print(f"  Done: {len(sessions)} sessions ingested")
    
    # Save questions metadata
    meta_path = DEMO_DATA_DIR / "questions.json"
    with open(meta_path, 'w') as f:
        json.dump(questions_meta, f, indent=2)
    print(f"\nSaved questions metadata to {meta_path}")
    
    print("\n✓ Setup complete! Server will now start instantly.")


if __name__ == "__main__":
    setup()
