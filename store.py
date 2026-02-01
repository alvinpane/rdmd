"""
Artifact store for DMD2 - manages session files and manifest.

Provides both sync and async methods for file operations.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import aiofiles
    HAS_AIOFILES = True
except ImportError:
    HAS_AIOFILES = False


@dataclass
class SessionRecord:
    """Metadata record for a session."""
    session_id: str
    path: str
    line_count: int
    metadata: Dict[str, Any]


class ArtifactStore:
    """
    Manages session JSONL files and manifest.
    
    Layout:
        data/sessions/  - JSONL session files
        data/manifest.json - index of sessions
        data/outputs/ - evaluation outputs
    """
    
    def __init__(self, base_path: str = "data"):
        self.base_path = Path(base_path)
        self.sessions_dir = self.base_path / "sessions"
        self.outputs_dir = self.base_path / "outputs"
        self.manifest_path = self.base_path / "manifest.json"
        self._ensure_layout()
    
    def _ensure_layout(self) -> None:
        """Create directory structure if needed."""
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        if not self.manifest_path.exists():
            self._write_manifest({"sessions": {}})
    
    # =========================================================================
    # Synchronous Methods (for backward compatibility)
    # =========================================================================
    
    def _read_manifest(self) -> Dict[str, Any]:
        """Read manifest.json synchronously."""
        if not self.manifest_path.exists():
            return {"sessions": {}}
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))
    
    def _write_manifest(self, data: Dict[str, Any]) -> None:
        """Write manifest.json synchronously."""
        self.manifest_path.write_text(
            json.dumps(data, indent=2, default=str),
            encoding="utf-8"
        )
    
    def list_sessions(self) -> List[str]:
        """List all session IDs from manifest."""
        manifest = self._read_manifest()
        sessions = manifest.get("sessions", {})
        
        # Handle both dict and list formats for backward compatibility
        if isinstance(sessions, list):
            return [s.get("session_id", "") for s in sessions if isinstance(s, dict)]
        return list(sessions.keys())
    
    def get_session_record(self, session_id: str) -> Optional[SessionRecord]:
        """Get session metadata by ID."""
        manifest = self._read_manifest()
        sessions = manifest.get("sessions", {})
        
        # Handle both dict and list formats
        if isinstance(sessions, list):
            for s in sessions:
                if isinstance(s, dict) and s.get("session_id") == session_id:
                    return SessionRecord(
                        session_id=session_id,
                        path=s.get("path", ""),
                        line_count=s.get("line_count", 0),
                        metadata=s.get("metadata", {}),
                    )
            return None
        
        if session_id not in sessions:
            return None
        info = sessions[session_id]
        return SessionRecord(
            session_id=session_id,
            path=info.get("path", ""),
            line_count=info.get("line_count", 0),
            metadata=info.get("metadata", {}),
        )
    
    def get_session_path(self, session_id: str) -> Path:
        """Get file path for a session."""
        return self.sessions_dir / f"{session_id}.jsonl"
    
    def write_session(
        self,
        session_id: str,
        messages: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Write session messages to JSONL file synchronously."""
        path = self.get_session_path(session_id)
        with open(path, "w", encoding="utf-8") as f:
            for msg in messages:
                f.write(json.dumps(msg, default=str) + "\n")
        
        # Update manifest
        self._upsert_manifest(session_id, str(path), len(messages), metadata or {})
        return path
    
    def read_session_lines(self, session_id: str) -> List[str]:
        """Read all lines from a session file synchronously."""
        path = self.get_session_path(session_id)
        if not path.exists():
            return []
        return path.read_text(encoding="utf-8").strip().split("\n")
    
    def _upsert_manifest(
        self,
        session_id: str,
        path: str,
        line_count: int,
        metadata: Dict[str, Any],
    ) -> None:
        """Update or insert session in manifest."""
        manifest = self._read_manifest()
        if "sessions" not in manifest:
            manifest["sessions"] = {}
        manifest["sessions"][session_id] = {
            "path": path,
            "line_count": line_count,
            "metadata": metadata,
        }
        self._write_manifest(manifest)
    
    def output_path(self, filename: str) -> Path:
        """Get path for an output file."""
        return self.outputs_dir / filename
    
    def clear_sessions(self) -> None:
        """Delete all session files and reset manifest."""
        for path in self.sessions_dir.glob("*.jsonl"):
            path.unlink()
        self._write_manifest({"sessions": {}})
    
    # =========================================================================
    # Async Methods (for new agent loop)
    # =========================================================================
    
    async def read_manifest_async(self) -> Dict[str, Any]:
        """Read manifest.json asynchronously."""
        if not HAS_AIOFILES:
            return self._read_manifest()
        
        if not self.manifest_path.exists():
            return {"sessions": {}}
        
        async with aiofiles.open(self.manifest_path, "r", encoding="utf-8") as f:
            content = await f.read()
            return json.loads(content)
    
    async def write_manifest_async(self, data: Dict[str, Any]) -> None:
        """Write manifest.json asynchronously."""
        if not HAS_AIOFILES:
            self._write_manifest(data)
            return
        
        async with aiofiles.open(self.manifest_path, "w", encoding="utf-8") as f:
            await f.write(json.dumps(data, indent=2, default=str))
    
    async def list_sessions_async(self) -> List[str]:
        """List all session IDs from manifest asynchronously."""
        manifest = await self.read_manifest_async()
        sessions = manifest.get("sessions", {})
        
        # Handle both dict and list formats for backward compatibility
        if isinstance(sessions, list):
            return [s.get("session_id", "") for s in sessions if isinstance(s, dict)]
        return list(sessions.keys())
    
    async def get_session_metadata_async(self, session_id: str) -> Dict[str, Any]:
        """Get metadata for a session asynchronously."""
        manifest = await self.read_manifest_async()
        sessions = manifest.get("sessions", {})
        if session_id in sessions:
            return sessions[session_id].get("metadata", {})
        return {}
    
    async def get_all_sessions_with_metadata_async(self) -> List[Dict[str, Any]]:
        """Get all sessions with their metadata."""
        manifest = await self.read_manifest_async()
        sessions = manifest.get("sessions", {})
        result = []
        for sid, info in sessions.items():
            result.append({
                "session_id": sid,
                "line_count": info.get("line_count", 0),
                "metadata": info.get("metadata", {}),
            })
        return result
    
    async def read_session_lines_async(self, session_id: str) -> List[str]:
        """Read all lines from a session file asynchronously."""
        if not HAS_AIOFILES:
            return self.read_session_lines(session_id)
        
        path = self.get_session_path(session_id)
        if not path.exists():
            return []
        
        async with aiofiles.open(path, "r", encoding="utf-8") as f:
            content = await f.read()
            return content.strip().split("\n")
    
    async def write_session_async(
        self,
        session_id: str,
        messages: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Write session messages to JSONL file asynchronously."""
        if not HAS_AIOFILES:
            return self.write_session(session_id, messages, metadata)
        
        path = self.get_session_path(session_id)
        async with aiofiles.open(path, "w", encoding="utf-8") as f:
            for msg in messages:
                await f.write(json.dumps(msg, default=str) + "\n")
        
        # Update manifest
        manifest = await self.read_manifest_async()
        if "sessions" not in manifest:
            manifest["sessions"] = {}
        manifest["sessions"][session_id] = {
            "path": str(path),
            "line_count": len(messages),
            "metadata": metadata or {},
        }
        await self.write_manifest_async(manifest)
        return path
