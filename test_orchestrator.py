#!/usr/bin/env python3
"""
Quick test script for the orchestrator architecture.

Run with: python test_orchestrator.py

Requires OPENAI_API_KEY to be set.
"""

import asyncio
import json
import sys
import os

# Add current dir to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


async def test_basic_imports():
    """Test that all modules import correctly."""
    print("Testing imports...")
    
    try:
        from models import DMDAgentResult, ToolCall, LLMCall
        print("  ✓ models.py")
    except Exception as e:
        print(f"  ✗ models.py: {e}")
        return False
    
    try:
        from store import ArtifactStore
        print("  ✓ store.py")
    except Exception as e:
        print(f"  ✗ store.py: {e}")
        return False
    
    try:
        from llm import OpenAIChatModel
        print("  ✓ llm.py")
    except Exception as e:
        print(f"  ✗ llm.py: {e}")
        return False
    
    try:
        from subagent import SubAgentType, SubAgentResult, run_subagent
        print("  ✓ subagent.py")
    except Exception as e:
        print(f"  ✗ subagent.py: {e}")
        return False
    
    try:
        from task_tool import get_orchestrator_tools, TOOL_TASK
        print("  ✓ task_tool.py")
    except Exception as e:
        print(f"  ✗ task_tool.py: {e}")
        return False
    
    try:
        from doom_loop import DoomLoopDetector, TaskLoopDetector
        print("  ✓ doom_loop.py")
    except Exception as e:
        print(f"  ✗ doom_loop.py: {e}")
        return False
    
    try:
        from prompts_v2 import build_orchestrator_prompt, ORCHESTRATOR_PROMPT
        print("  ✓ prompts_v2.py")
    except Exception as e:
        print(f"  ✗ prompts_v2.py: {e}")
        return False
    
    try:
        from orchestrator import run_orchestrator
        print("  ✓ orchestrator.py")
    except Exception as e:
        print(f"  ✗ orchestrator.py: {e}")
        return False
    
    try:
        from harness import DMDAgentHarness, create_orchestrator_harness
        print("  ✓ harness.py")
    except Exception as e:
        print(f"  ✗ harness.py: {e}")
        return False
    
    print("\nAll imports successful!")
    return True


async def test_doom_loop_detector():
    """Test doom loop detection."""
    print("\nTesting doom loop detector...")
    
    from doom_loop import DoomLoopDetector, TaskLoopDetector
    
    # Test basic doom loop detection
    detector = DoomLoopDetector(threshold=3)
    
    assert not detector.check("search", {"pattern": "test1"})
    assert not detector.check("search", {"pattern": "test2"})
    assert not detector.check("search", {"pattern": "test1"})  # Different from last
    
    # Now repeat the same call 3 times
    detector.reset()
    assert not detector.check("search", {"pattern": "same"})
    assert not detector.check("search", {"pattern": "same"})
    assert detector.check("search", {"pattern": "same"})  # Should trigger
    
    print("  ✓ DoomLoopDetector works")
    
    # Test task loop detector
    task_detector = TaskLoopDetector(threshold=2)
    
    # First call - not a repeat yet
    assert not task_detector.check_task("explore", "find pets")
    # Different task
    assert not task_detector.check_task("explore", "find hobbies")
    # Second call of "find pets" - still not triggering (threshold=2 means 2 previous)
    assert not task_detector.check_task("explore", "find pets")
    # Third call of "find pets" - NOW it should trigger
    assert task_detector.check_task("explore", "find pets")
    
    print("  ✓ TaskLoopDetector works")
    
    return True


async def test_subagent_tools():
    """Test sub-agent tool definitions."""
    print("\nTesting sub-agent tools...")
    
    from subagent import get_subagent_tools, SubAgentType
    
    explore_tools = get_subagent_tools(SubAgentType.EXPLORE)
    search_tools = get_subagent_tools(SubAgentType.SEARCH)
    verify_tools = get_subagent_tools(SubAgentType.VERIFY)
    
    # Check expected tools
    explore_names = {t["name"] for t in explore_tools}
    search_names = {t["name"] for t in search_tools}
    verify_names = {t["name"] for t in verify_tools}
    
    assert "list_sessions" in explore_names
    assert "search_sessions" in explore_names
    assert "done" in explore_names
    print("  ✓ Explore agent has correct tools")
    
    assert "open_session" in search_names
    assert "read_session_snippet" in search_names
    assert "done" in search_names
    print("  ✓ Search agent has correct tools")
    
    assert "search_sessions" in verify_names
    assert "open_session" in verify_names
    assert "done" in verify_names
    print("  ✓ Verify agent has correct tools")
    
    return True


async def test_orchestrator_tools():
    """Test orchestrator tool definitions."""
    print("\nTesting orchestrator tools...")
    
    from task_tool import get_orchestrator_tools, TOOL_TASK, TOOL_ORCHESTRATOR_DONE
    
    tools = get_orchestrator_tools()
    tool_names = {t["name"] for t in tools}
    
    assert "task" in tool_names
    assert "done" in tool_names
    print("  ✓ Orchestrator has task and done tools")
    
    # Check task tool has required parameters
    task_params = TOOL_TASK["parameters"]["properties"]
    assert "agent_type" in task_params
    assert "prompt" in task_params
    assert "thoroughness" in task_params
    print("  ✓ Task tool has correct parameters")
    
    return True


async def test_harness_feature_flag():
    """Test harness feature flag."""
    print("\nTesting harness feature flag...")
    
    from harness import DMDAgentHarness, create_harness, create_orchestrator_harness
    
    # Default should be single-agent (USE_ORCHESTRATOR=false by default)
    harness1 = create_harness()
    assert not harness1._use_orchestrator
    print("  ✓ Default harness uses single-agent mode")
    
    # Explicit orchestrator
    harness2 = create_orchestrator_harness()
    assert harness2._use_orchestrator
    print("  ✓ create_orchestrator_harness uses orchestrator mode")
    
    # Override in constructor
    harness3 = DMDAgentHarness(use_orchestrator=True)
    assert harness3._use_orchestrator
    print("  ✓ Constructor override works")
    
    return True


async def test_with_sample_data():
    """Test with sample session data (requires API key)."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("\nSkipping API test (OPENAI_API_KEY not set)")
        return True
    
    print("\nTesting with sample data (requires API)...")
    
    from store import ArtifactStore
    from harness import create_orchestrator_harness
    
    # Create test data
    store = ArtifactStore(base_path="data_test_orch")
    
    # Write some test sessions
    store.write_session("test_sess_1", [
        {"role": "user", "content": "Hi, my name is Alice and I love hiking."},
        {"role": "assistant", "content": "Nice to meet you Alice! Hiking is wonderful."},
        {"role": "user", "content": "Yes, I also enjoy photography."},
    ])
    
    store.write_session("test_sess_2", [
        {"role": "user", "content": "I went to Japan last summer."},
        {"role": "assistant", "content": "That sounds amazing! What did you see?"},
        {"role": "user", "content": "I visited Tokyo, Kyoto, and Osaka."},
    ])
    
    print("  ✓ Created test sessions")
    
    # Test orchestrator
    harness = create_orchestrator_harness(max_iterations=5)
    harness.store = store
    
    try:
        answer = harness.query("What are Alice's hobbies?")
        print(f"  ✓ Got answer: {answer[:100]}...")
        
        state = harness.get_state()
        assert state["use_orchestrator"] == True
        print("  ✓ State shows orchestrator mode")
        
    except Exception as e:
        print(f"  ✗ Query failed: {e}")
        return False
    
    finally:
        # Clean up
        import shutil
        if os.path.exists("data_test_orch"):
            shutil.rmtree("data_test_orch")
    
    return True


async def main():
    """Run all tests."""
    print("=" * 60)
    print("DMD2 Orchestrator Test Suite")
    print("=" * 60)
    
    results = []
    
    results.append(("Imports", await test_basic_imports()))
    results.append(("Doom Loop", await test_doom_loop_detector()))
    results.append(("Sub-Agent Tools", await test_subagent_tools()))
    results.append(("Orchestrator Tools", await test_orchestrator_tools()))
    results.append(("Feature Flag", await test_harness_feature_flag()))
    results.append(("API Test", await test_with_sample_data()))
    
    print("\n" + "=" * 60)
    print("Results:")
    print("=" * 60)
    
    all_passed = True
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {status}: {name}")
        if not passed:
            all_passed = False
    
    print()
    return 0 if all_passed else 1


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)
