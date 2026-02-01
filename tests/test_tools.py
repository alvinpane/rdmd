from tools import ToolExecutor
from store import ArtifactStore


def test_search_and_snippet(tmp_path):
    store = ArtifactStore(str(tmp_path))
    store.write_session("sess_a", [
        {"role": "user", "content": "I ran a race in 45:30 yesterday."},
        {"role": "assistant", "content": "Nice time!"}
    ])
    executor = ToolExecutor(store)

    search = executor.search_sessions(r"45:30", limit=10).to_dict()
    matches = search["data"]["matches"]
    assert matches
    match = matches[0]
    assert match["session_id"] == "sess_a"

    snippet = executor.read_session_snippet("sess_a", match["line_num"], radius=1).to_dict()
    snippet_lines = snippet["data"]["snippet"]
    assert any("45:30" in line["text"] for line in snippet_lines)


def test_open_session(tmp_path):
    store = ArtifactStore(str(tmp_path))
    store.write_session("sess_b", [{"role": "user", "content": "My best time is 39:45."}])
    executor = ToolExecutor(store)

    opened = executor.open_session("sess_b").to_dict()
    assert opened["data"]["session_id"] == "sess_b"
    assert any("39:45" in line for line in opened["data"]["content"])
