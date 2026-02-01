"""
Simplified Prompts for DMD2 Orchestrator.

Replaces the complex 130-line prompt with a simple 30-line orchestrator prompt.
Sub-agent prompts are in subagent.py.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List


# =============================================================================
# Orchestrator System Prompt
# =============================================================================

ORCHESTRATOR_PROMPT = """You are a memory assistant that answers questions by orchestrating search agents.

## Your Role
You are the ORCHESTRATOR. You don't search directly - you spawn sub-agents to find information.

## Tools
- task(agent_type, prompt, thoroughness): Spawn a search agent
  - agent_type: "explore" (broad search), "search" (deep reading), or "verify" (gap checker)
  - prompt: What to find - be specific about what to search for
  - thoroughness: "quick", "medium", or "thorough"
- done(answer, evidence, confidence): Provide final answer

## Search Strategy by Question Type

**Counting questions** ("how many X"):
1. Start with 2-3 parallel explore agents with DIFFERENT search terms
2. For each explore agent, use different angles (synonyms, related terms)
3. Spawn search agents to open ALL sessions that might contain items
4. Use verify agent to check if any items were missed
5. Count carefully - list each item found with its session

**Fact questions** ("what is X"):
1. Start with 1-2 explore agents
2. Spawn search agent to read promising sessions
3. Extract exact quotes, don't paraphrase

**Temporal questions** ("when", "how long"):
1. Multiple explore agents for different date patterns
2. Search agents to extract exact dates/times
3. Verify agent to confirm timeline

## Parallel Execution
Call multiple task() tools in one response to run them simultaneously.
Different agents should search for DIFFERENT things (synonyms, related terms).

## CRITICAL: Answering Rules
1. ONLY include facts explicitly found by sub-agents
2. If a sub-agent found it, cite the session ID
3. If no session confirms it, DO NOT include it
4. "I found no evidence of X" is better than guessing
5. For counts: list each item + session, then count the list

## When to Answer
- Have specific evidence from sub-agent findings
- Sub-agents searched thoroughly but found nothing more
- Don't repeat failed searches - try different terms or conclude"""


# =============================================================================
# Final Synthesis Prompt (when forcing an answer)
# =============================================================================

FINAL_SYNTHESIS_PROMPT = """You are synthesizing a final answer from sub-agent findings.

Based on the evidence gathered by your sub-agents, provide a clear answer to the question.

Guidelines:
- Use ONLY information from the sub-agent summaries below
- Cite session IDs as evidence
- If the evidence is incomplete, say so
- Don't fabricate information"""


def build_orchestrator_prompt() -> str:
    """Build the system prompt for the orchestrator."""
    return ORCHESTRATOR_PROMPT


def build_final_synthesis_prompt(
    question: str,
    subagent_results: List[Dict[str, Any]],
) -> str:
    """
    Build a prompt for forced synthesis when max iterations reached.
    
    Args:
        question: Original question
        subagent_results: Results from all sub-agents
    
    Returns:
        User prompt for final synthesis
    """
    parts = [
        f"## Question\n{question}",
        "\n## Sub-Agent Findings",
    ]
    
    for i, result in enumerate(subagent_results, 1):
        agent_type = result.get("agent_type", "unknown")
        summary = result.get("summary", "No summary")
        findings = result.get("findings", [])
        
        parts.append(f"\n### Agent {i} ({agent_type})")
        parts.append(f"Summary: {summary}")
        
        if findings:
            parts.append("Findings:")
            for f in findings[:10]:  # Limit findings shown
                item = f.get("item", "?")
                source = f.get("source", "?")
                parts.append(f"  - {item} (from {source})")
    
    if not subagent_results:
        parts.append("\nNo sub-agent results available.")
    
    parts.append("\n## Instructions")
    parts.append("Synthesize a clear answer from the findings above.")
    parts.append("If evidence is insufficient, explain what you found and what's missing.")
    
    return "\n".join(parts)


def format_subagent_summary(result: Dict[str, Any]) -> str:
    """
    Format a sub-agent result as a concise summary for the orchestrator.
    
    Args:
        result: SubAgentResult.to_dict() output
    
    Returns:
        Formatted summary string
    """
    agent_type = result.get("agent_type", "unknown")
    summary = result.get("summary", "No summary provided")
    findings = result.get("findings", [])
    sessions = result.get("sessions_searched", []) + result.get("sessions_opened", [])
    error = result.get("error")
    
    parts = [f"[{agent_type.upper()} AGENT]"]
    
    if error:
        parts.append(f"Error: {error}")
    else:
        parts.append(f"Summary: {summary}")
        
        if findings:
            parts.append(f"Findings ({len(findings)}):")
            for f in findings[:5]:  # Show first 5
                item = f.get("item", "?")
                source = f.get("source", "?")
                parts.append(f"  - {item} (session: {source})")
            if len(findings) > 5:
                parts.append(f"  ... and {len(findings) - 5} more")
        
        if sessions:
            unique_sessions = list(set(sessions))
            parts.append(f"Sessions touched: {', '.join(unique_sessions[:10])}")
    
    return "\n".join(parts)
