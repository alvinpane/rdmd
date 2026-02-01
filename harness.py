"""
DMD2 Agent Harness - Thin wrapper around the agent loop.

Provides a simple interface for running queries and accessing state.
Supports both the original single-agent loop and the new orchestrator architecture.
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Dict, List, Optional

from agent import run_dmd_agent, DEFAULT_MAX_ITERATIONS
from models import DMDAgentResult
from store import ArtifactStore
from llm import OpenAIChatModel


# Feature flag for orchestrator mode
# Set USE_ORCHESTRATOR=true to use the new sub-agent architecture
USE_ORCHESTRATOR = os.getenv("USE_ORCHESTRATOR", "false").lower() in ("true", "1", "yes")


class DMDAgentHarness:
    """
    Wrapper around the DMD agent loop.
    
    Provides:
    - Simple query() interface
    - State access for debugging/logging
    - Compatibility with evaluation harness
    - Support for both old and new architecture via USE_ORCHESTRATOR flag
    """
    
    def __init__(
        self,
        store: Optional[ArtifactStore] = None,
        model_fn: Optional[Any] = None,  # Deprecated, ignored
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        use_orchestrator: Optional[bool] = None,
    ):
        """
        Initialize the harness.
        
        Args:
            store: ArtifactStore instance (created if not provided)
            model_fn: Deprecated, ignored
            max_iterations: Maximum iterations for agent loop
            use_orchestrator: Override USE_ORCHESTRATOR env var
        """
        self.store = store or ArtifactStore()
        self.max_iterations = max_iterations
        self._llm: Optional[OpenAIChatModel] = None
        self._last_result: Optional[DMDAgentResult] = None
        self._messages: List[Dict[str, Any]] = []
        
        # Determine which architecture to use
        if use_orchestrator is not None:
            self._use_orchestrator = use_orchestrator
        else:
            self._use_orchestrator = USE_ORCHESTRATOR
    
    def _ensure_llm(self) -> OpenAIChatModel:
        """Lazily create LLM client."""
        if self._llm is None:
            self._llm = OpenAIChatModel()
        return self._llm
    
    async def query_async(self, question: str) -> str:
        """
        Answer a question using the agent loop (async).
        
        Uses either the original single-agent loop or the new orchestrator
        based on the use_orchestrator setting.
        
        Args:
            question: The question to answer
            
        Returns:
            Answer text
        """
        llm = self._ensure_llm()
        
        if self._use_orchestrator:
            # Use new orchestrator architecture
            from orchestrator import run_orchestrator
            
            result = await run_orchestrator(
                store=self.store,
                llm=llm,
                query=question,
                max_iterations=self.max_iterations,
            )
        else:
            # Use original single-agent architecture
            result = await run_dmd_agent(
                store=self.store,
                llm=llm,
                query=question,
                max_iterations=self.max_iterations,
            )
        
        self._last_result = result
        
        # Build message history from tool trace for compatibility
        self._messages = [
            {"role": "system", "content": "DMD2 Agent" + (" (Orchestrator)" if self._use_orchestrator else "")},
            {"role": "user", "content": question},
        ]
        for tc in result.tool_trace:
            self._messages.append({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": f"call_{tc.iteration}_{tc.tool}",
                    "type": "function",
                    "function": {
                        "name": tc.tool,
                        "arguments": json.dumps(tc.input),
                    },
                }],
            })
            self._messages.append({
                "role": "tool",
                "tool_call_id": f"call_{tc.iteration}_{tc.tool}",
                "content": json.dumps(tc.output),
            })
        self._messages.append({
            "role": "assistant",
            "content": result.text,
        })
        
        return result.text
    
    def query(self, question: str) -> str:
        """
        Answer a question using the agent loop (sync wrapper).
        
        Args:
            question: The question to answer
            
        Returns:
            Answer text
        """
        return asyncio.run(self.query_async(question))
    
    def get_state(self) -> Dict[str, Any]:
        """
        Get current state for debugging/logging.
        
        Returns:
            Dict with messages and metadata
        """
        return {
            "messages": self._messages,
            "last_result": self._last_result.to_dict() if self._last_result else None,
            "use_orchestrator": self._use_orchestrator,
        }
    
    def _is_memory_question(self, question: str) -> bool:
        """Check if question is a memory-related question."""
        if not question or not question.strip():
            return False
        lowered = question.lower()
        cues = ["my", "remember", "did i", "what was", "when did", "where did", "how many"]
        return any(cue in lowered for cue in cues)
    
    async def close(self) -> None:
        """Close the LLM client."""
        if self._llm:
            await self._llm.close()
            self._llm = None


def create_harness(
    model_fn: Optional[Any] = None,  # Deprecated, ignored
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    use_orchestrator: Optional[bool] = None,
) -> DMDAgentHarness:
    """
    Create a new agent harness.
    
    Args:
        model_fn: Deprecated, ignored
        max_iterations: Maximum iterations for agent loop
        use_orchestrator: Override USE_ORCHESTRATOR env var
        
    Returns:
        DMDAgentHarness instance
    """
    return DMDAgentHarness(
        max_iterations=max_iterations,
        use_orchestrator=use_orchestrator,
    )


def create_orchestrator_harness(
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> DMDAgentHarness:
    """
    Create a harness that uses the new orchestrator architecture.
    
    Convenience function that creates a harness with use_orchestrator=True.
    
    Args:
        max_iterations: Maximum iterations for orchestrator loop
        
    Returns:
        DMDAgentHarness configured to use orchestrator
    """
    return DMDAgentHarness(
        max_iterations=max_iterations,
        use_orchestrator=True,
    )
