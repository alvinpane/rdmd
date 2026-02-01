"""
Minimal discovery helpers for DMD2.
"""

from __future__ import annotations

from typing import List, Dict, Any

from store import ArtifactStore
from tools import ToolExecutor


class DMDDiscovery:
    def __init__(self, store: ArtifactStore):
        self.store = store
        self.executor = ToolExecutor(store)

    def list_sessions(self, limit: int = 100) -> List[str]:
        result = self.executor.list_sessions(limit=limit).to_dict()
        return result.get("data", {}).get("sessions", [])

    def search_sessions(self, pattern: str, limit: int = 50) -> Dict[str, Any]:
        return self.executor.search_sessions(pattern, limit=limit).to_dict()


def get_tool_index_path() -> str:
    # Placeholder for compatibility with earlier tests; not used in DMD2.
    return str((ArtifactStore().base_path / "tools_index.json").resolve())
