"""
Minimal ingestion utilities for DMD2.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

from store import ArtifactStore


def ingest_session(messages: List[Dict], session_id: str, store: ArtifactStore) -> None:
    store.write_session(session_id=session_id, messages=messages, metadata={})


class IngestionPipeline:
    def __init__(self, store: ArtifactStore, llm=None):
        self.store = store
        self.llm = llm

    def ingest_session(self, messages: List[Dict], session_id: str) -> None:
        ingest_session(messages, session_id, self.store)
