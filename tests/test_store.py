import json
from pathlib import Path

from store import ArtifactStore


def test_store_writes_manifest(tmp_path):
    store = ArtifactStore(str(tmp_path))
    store.write_session("sess_1", [{"role": "user", "content": "hello"}], metadata={"topic": "greeting"})

    assert store.get_session_path("sess_1").exists()
    assert "sess_1" in store.list_sessions()

    manifest = json.loads((store.base_path / "manifest.json").read_text())
    assert len(manifest["sessions"]) == 1
    assert manifest["sessions"][0]["session_id"] == "sess_1"


def test_store_read_lines(tmp_path):
    store = ArtifactStore(str(tmp_path))
    store.write_session("sess_2", [{"role": "user", "content": "line1"}, {"role": "assistant", "content": "line2"}])

    lines = store.read_session_lines("sess_2")
    assert len(lines) == 2
