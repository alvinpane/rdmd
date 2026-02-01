"""
Doom Loop Detection for DMD2.

Based on OpenCode's doom loop detection pattern - detects when the agent
is stuck repeating the same actions and breaks the loop.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Tuple


class DoomLoopDetector:
    """
    Detect when agent is stuck repeating same actions.
    
    Tracks recent tool calls and detects when the same call
    (tool name + arguments) is repeated N times in a row.
    """
    
    def __init__(self, threshold: int = 3):
        """
        Initialize detector.
        
        Args:
            threshold: Number of identical consecutive calls to trigger detection
        """
        self.threshold = threshold
        self.recent_calls: List[Tuple[str, str]] = []  # (tool_name, args_hash)
    
    def _hash_args(self, args: Dict[str, Any]) -> str:
        """Create a stable hash of tool arguments."""
        try:
            # Sort keys for stability
            args_str = json.dumps(args, sort_keys=True, default=str)
            return hashlib.md5(args_str.encode()).hexdigest()[:16]
        except Exception:
            return "unhashable"
    
    def check(self, tool_name: str, args: Dict[str, Any]) -> bool:
        """
        Check if this call creates a doom loop.
        
        Args:
            tool_name: Name of the tool being called
            args: Arguments to the tool
        
        Returns:
            True if doom loop detected (same call repeated threshold times)
        """
        args_hash = self._hash_args(args)
        call = (tool_name, args_hash)
        self.recent_calls.append(call)
        
        # Keep only recent calls (2x threshold for safety)
        max_history = self.threshold * 2
        if len(self.recent_calls) > max_history:
            self.recent_calls = self.recent_calls[-max_history:]
        
        # Check if last N calls are identical
        if len(self.recent_calls) >= self.threshold:
            last_n = self.recent_calls[-self.threshold:]
            if all(c == last_n[0] for c in last_n):
                return True
        
        return False
    
    def check_batch(self, calls: List[Tuple[str, Dict[str, Any]]]) -> bool:
        """
        Check if a batch of calls would create a doom loop.
        
        Useful for checking parallel tool calls before execution.
        
        Args:
            calls: List of (tool_name, args) tuples
        
        Returns:
            True if executing these calls would create a doom loop
        """
        # Check if all calls in batch are identical
        if not calls:
            return False
        
        first_hash = (calls[0][0], self._hash_args(calls[0][1]))
        all_same = all(
            (name, self._hash_args(args)) == first_hash
            for name, args in calls
        )
        
        if all_same and len(calls) >= self.threshold:
            return True
        
        # Check against recent history
        for name, args in calls:
            if self.check(name, args):
                return True
        
        return False
    
    def reset(self):
        """Reset the detector state."""
        self.recent_calls = []
    
    def get_last_repeated_call(self) -> Tuple[str, str]:
        """Get the tool name and args hash that was repeated."""
        if self.recent_calls:
            return self.recent_calls[-1]
        return ("", "")


class TaskLoopDetector:
    """
    Specialized detector for task tool calls.
    
    Detects when the orchestrator is spawning the same sub-agent
    with the same prompt repeatedly.
    """
    
    def __init__(self, threshold: int = 2):
        """
        Initialize detector.
        
        Args:
            threshold: Number of identical task calls to trigger detection
        """
        self.threshold = threshold
        self.recent_tasks: List[Tuple[str, str]] = []  # (agent_type, prompt_hash)
    
    def _hash_prompt(self, prompt: str) -> str:
        """Hash a prompt for comparison."""
        # Normalize whitespace
        normalized = " ".join(prompt.lower().split())
        return hashlib.md5(normalized.encode()).hexdigest()[:16]
    
    def check_task(self, agent_type: str, prompt: str) -> bool:
        """
        Check if this task call is a repeat.
        
        Args:
            agent_type: Type of sub-agent
            prompt: Task prompt
        
        Returns:
            True if this is a repeated task call
        """
        prompt_hash = self._hash_prompt(prompt)
        task = (agent_type, prompt_hash)
        
        # Check if this exact task was recently called
        count = sum(1 for t in self.recent_tasks if t == task)
        
        self.recent_tasks.append(task)
        
        # Keep history bounded
        if len(self.recent_tasks) > self.threshold * 3:
            self.recent_tasks = self.recent_tasks[-(self.threshold * 3):]
        
        return count >= self.threshold
    
    def suggest_alternative(self, agent_type: str, prompt: str) -> str:
        """
        Suggest trying a different approach.
        
        Args:
            agent_type: Type of sub-agent being repeated
            prompt: Original prompt
        
        Returns:
            Suggestion message
        """
        if agent_type == "explore":
            return (
                "You've searched with similar queries multiple times. "
                "Try different search terms, synonyms, or broader/narrower patterns. "
                "Or use 'search' agent to read specific sessions you found."
            )
        elif agent_type == "search":
            return (
                "You've read the same sessions multiple times. "
                "Either the information isn't there, or try 'verify' agent "
                "to check for gaps in different sessions."
            )
        elif agent_type == "verify":
            return (
                "You've verified multiple times. "
                "It's time to provide your answer with the evidence you have."
            )
        return "Try a different approach or provide your answer."
    
    def reset(self):
        """Reset the detector state."""
        self.recent_tasks = []
