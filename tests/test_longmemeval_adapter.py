import json
from pathlib import Path

from longmemeval_adapter import LongMemEvalAdapter
from store import ArtifactStore


def test_longmemeval_ingests_sessions(tmp_path):
    # Minimal LongMemEval-like dataset
    dataset = [
        {
            "question_id": "q1",
            "question": "What is my time?",
            "answer": "40:00",
            "question_type": "single_fact",
            "question_date": "2024-01-01",
            "answer_session_ids": ["s1"],
            "haystack_session_ids": ["s1"],
            "haystack_sessions": [
                [
                    {"role": "user", "content": "My best time is 40:00."}
                ]
            ],
            "haystack_dates": ["2024-01-01"],
        }
    ]

    dataset_path = tmp_path / "lme.json"
    dataset_path.write_text(json.dumps(dataset))

    store = ArtifactStore(str(tmp_path / "store"))
    adapter = LongMemEvalAdapter(str(dataset_path), store=store)
    adapter.clear_store()
    adapter.load()
    adapter.ingest_sessions()

    # Session should be written with lme_ prefix
    session_ids = store.list_sessions()
    assert "lme_s1" in session_ids
    session_path = store.get_session_path("lme_s1")
    assert session_path.exists()
