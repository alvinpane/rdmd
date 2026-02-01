from harness import DMDAgentHarness
from store import ArtifactStore


def test_harness_finds_time_with_tool_calls(tmp_path):
    store = ArtifactStore(str(tmp_path))
    store.write_session("sess_race_1", [
        {"role": "user", "content": "My best race time is 42:15 in the 10k."},
        {"role": "assistant", "content": "Great job!"}
    ])

    # Model chooses search → snippet → answer
    call_count = {"n": 0}

    def mock_model(messages, tools):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return {
                "content": "",
                "tool_calls": [{
                    "id": "call_search",
                    "type": "function",
                    "function": {"name": "search_sessions", "arguments": '{"pattern": "42:15", "limit": 5}'},
                }],
            }
        if call_count["n"] == 2:
            return {
                "content": "",
                "tool_calls": [{
                    "id": "call_snip",
                    "type": "function",
                    "function": {"name": "read_session_snippet", "arguments": '{"session_id": "sess_race_1", "line_num": 1, "radius": 2}'},
                }],
            }
        return {"content": "Based on sess_race_1, the best race time is 42:15.", "tool_calls": []}

    harness = DMDAgentHarness(store=store, model_fn=mock_model, max_iterations=2)
    answer = harness.query("What is the user's best race time?")
    assert "42:15" in answer
    assert "sess_race_1" in answer


def test_harness_loops_and_fails_cleanly(tmp_path):
    store = ArtifactStore(str(tmp_path))
    store.write_session("sess_misc", [{"role": "user", "content": "No timing data here."}])

    def mock_model(messages, tools):
        # Never returns tool calls or an answer
        return {"content": "", "tool_calls": []}

    harness = DMDAgentHarness(store=store, model_fn=mock_model, max_iterations=2)
    answer = harness.query("What is the user's best race time?")
    assert "couldn't find" in answer.lower()
