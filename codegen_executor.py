"""
RDMD Codegen Executor — translates orchestrator plans into executable Python.

Receives:
  - OrchestratorPlan (structured prose with reasoning, intent, constraints)
  - State summary (current entity map, coverage, search history)

Produces:
  - A single executable Python block that uses the whitelisted bridge API
  - Declared helpers used and expected state mutations

The codegen model writes Python, not prose. It has access to:
  search(pattern), read(session_id), find(pattern), list_sessions()
  llm_query(prompt, text), llm_batch(prompts)
  update_entities(findings, session_id)
  entity_map, searched_sessions, search_terms_used, state
  re, json, math, collections
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, Optional, TYPE_CHECKING

from trace_schema import codegen_request, codegen_result

if TYPE_CHECKING:
    from llm import OpenAIChatModel
    from state_model import RunState
    from strategy_orchestrator import OrchestratorPlan
    from trace_recorder import TraceRecorder
    from state_ops import render_state_summary


CODEGEN_SYSTEM_PROMPT = """You are a Python code generator for a memory retrieval system.

You receive a strategic plan (in structured prose) and a state summary.
Your job is to write ONE executable Python block that implements the plan.

## Life Credits
This run has an engine-enforced life budget. If credits hit zero, the run dies immediately.
The orchestrator manages the budget. Your job is to execute the plan efficiently.

## Available API (already in scope — do NOT import)

### Search tools
- search(pattern, after=None, before=None, limit=100) -> list[dict]
    Returns: [{"session_id": "lme_42", "lines": [5, 12], "match_count": 2}, ...]
- read(session_id, offset=0, limit=200) -> str
    Returns: formatted session text with line numbers
- find(pattern, limit=50) -> list[dict]
    Returns: [{"session_id": "lme_42"}, ...]
- list_sessions(limit=600) -> str
    Returns: formatted session listing

### LLM sub-calls
- llm_query(prompt, text="") -> str
    Targeted extraction for ONE session/item. Use for deep reading.
- llm_batch(prompts) -> list[str]
    Parallel batch processing. Use for broad screening across many items.
    Each prompt must INCLUDE the text to analyze (the sub-LLM has no other context).
    For Phase 4 broad sweeps, use llm_batch, not sequential llm_query loops.

### State updates
- update_entities(findings, session_id) -> dict
    Update entity map. Each finding: {"name": str, "type": str, "quote": str, "line": int|None, "polarity": "supports"|"contradicts", "related": list[str]}

### Persistent state (read/write)
- entity_map: dict[str, Entity]    — discovered entities
- searched_sessions: set[str]      — session IDs already read
- search_terms_used: list[str]     — patterns already searched
- state: RunState                  — full state object
  Exact state fields/properties:
  - state.query
  - state.total_sessions
  - state.coverage   (READ-ONLY computed property; do NOT assign to it)
  - state.current_phase
  - state.cycle
  - state.errors
  - state.uncertain_entities
  - state.conflicted_entities
  - state.confirmed_entities

### Safe stdlib (already imported)
- re, json, math, collections

## Rules
1. Write ONE code block. No markdown fences. No explanation text. Just Python.
2. Do NOT import anything. Everything you need is already in scope.
3. Do NOT use open(), os, subprocess, or any file/network operations.
4. Use print() for diagnostic output that will appear in the trace.
5. Be practical: if search returns no matches, don't force extraction.

## Orchestrator plan compliance
The orchestrator specifies the GOAL and SCOPE (which sessions, how many, what to look for).
Your job is to achieve that goal using the full standard workflow:
  search → read → extract (llm_batch or llm_query) → update_entities
Always complete the full chain. Do not stop at "search only" unless the plan
explicitly says "search only, do not read yet." When in doubt, extract and update.

## Search Strategy (from the orchestrator plan, apply generically)
- search() uses regex. Decompose questions into COMPONENT keywords.
- Run 2-4 searches with DIFFERENT patterns — synonyms, related terms, alternate phrasings.
- Search for key nouns SEPARATELY from actions/verbs.
- Information is often mentioned INCIDENTALLY in unrelated conversations — search broadly.
- If initial terms return nothing, try alternate vocabulary before giving up.

## Extraction Strategy
- When prompting llm_query/llm_batch, ask the sub-LLM to return a JSON array of findings.
  Each finding should include BOTH:
  - "line": integer line number from the provided session text (1-indexed, as shown in "00012| ...")
  - "quote": the EXACT rendered line text WITHOUT the "00012| " prefix (e.g., "user: ...", "assistant: ...")
  This enables deterministic evidence validation (and earns life credits).
  If nothing found, sub-LLM should respond with [].
- Each prompt to llm_query/llm_batch must include the session text (the sub-LLM has no other context).
- Parse responses: try json.loads() first, then regex fallback to find JSON fragments.
- Be generous in parsing — accept ANY dict from the JSON array. Do NOT drop items.
  If dicts are non-canonical (e.g., {"store_or_retailer": "Target"}), still pass them to update_entities().
  The bridge will canonicalize into the required {"name","type","quote",...} schema.
- Do NOT filter findings by keyword matching on entity names. The entity map handles dedup downstream.
- Call update_entities(findings, session_id) with every batch of parsed findings.

## Compatibility Requirements (strict)
- Use exact function signatures listed in this prompt.
- Do NOT invent kwargs for bridge functions.
- Do NOT invent state field names. Use only listed fields/properties.
- Do NOT assign to state.coverage (read-only). If you want to print coverage, compute:
    coverage = len(searched_sessions) / state.total_sessions
- Add diagnostic prints per major step: search count, selected sessions, parsed findings count.

## Minimal valid pattern (adapt to the plan)
patterns = ["term_a", "term_b", "term_c"]
candidate_ids = []
seen = set()
for p in patterns:
    hits = search(p, limit=20)
    for h in hits:
        sid = h["session_id"]
        if sid not in seen:
            seen.add(sid)
            candidate_ids.append(sid)
selected = candidate_ids[:5]
texts = []
for sid in selected:
    texts.append(read(sid, offset=0, limit=200))
    searched_sessions.add(sid)
users = [f"Return JSON array of findings. If none: []\\n\\nText:\\n{t}" for t in texts]
responses = llm_batch(users) if users else []
for sid, resp in zip(selected, responses):
    findings = []
    try:
        obj = json.loads(resp)
        if isinstance(obj, list):
            findings = [x for x in obj if isinstance(x, dict)]
        elif isinstance(obj, dict):
            findings = [obj]
    except Exception:
        for frag in re.findall(r"\\{[^\\{\\}]*\\}", resp):
            try:
                x = json.loads(frag)
                if isinstance(x, dict):
                    findings.append(x)
            except Exception:
                pass
    if findings:
        update_entities(findings, sid)
print("searched_sessions", len(searched_sessions), "of", state.total_sessions)"""


async def run_codegen_step(
    llm: "OpenAIChatModel",
    plan: "OrchestratorPlan",
    state: "RunState",
    recorder: "TraceRecorder",
) -> str:
    """
    Generate executable Python code from an orchestrator plan.

    Returns the code string (already safety-checked by the caller/runtime).
    """
    from state_ops import render_state_summary

    step = recorder.current_step
    state_summary = render_state_summary(state)

    # Build the plan section for the codegen prompt
    plan_text = _format_plan_for_codegen(plan)

    user_content = f"{plan_text}\n\n{state_summary}"

    # Trace request
    recorder.record(codegen_request(
        state.run_id, step, plan.phase, plan_text[:2000],
    ))

    # Save prompt artifact
    full_prompt = f"[SYSTEM]\n{CODEGEN_SYSTEM_PROMPT}\n\n[USER]\n{user_content}"
    recorder.save_prompt(step, "codegen_input", full_prompt)

    t0 = time.time()
    response = await llm.call_text(
        messages=[
            {"role": "system", "content": CODEGEN_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    )
    elapsed = int((time.time() - t0) * 1000)

    # Save response
    recorder.save_prompt(step, "codegen_output", response)

    # Extract code from response (strip markdown fences if present)
    code = _extract_code(response)

    # Trace result
    safety_ok = True
    rejection = ""
    # Safety check is done by the REPL runtime, but we log intent here
    recorder.record(codegen_result(
        state.run_id, step, plan.phase,
        code[:3000], safety_ok, rejection,
    ))

    return code


def _format_plan_for_codegen(plan: "OrchestratorPlan") -> str:
    """Format orchestrator plan as input for codegen model."""
    parts = [f"## Orchestrator Plan"]

    if plan.phase:
        parts.append(f"\n### Phase: {plan.phase}")

    if plan.reasoning:
        parts.append(f"\n### Reasoning\n{plan.reasoning}")

    if plan.intent:
        parts.append(f"\n### Intent\n{plan.intent}")

    if plan.constraints:
        parts.append(f"\n### Constraints\n{plan.constraints}")

    if plan.selection_policy:
        parts.append(f"\n### Selection Policy\n{plan.selection_policy}")

    if plan.expected_outputs:
        parts.append(f"\n### Expected Outputs\n{plan.expected_outputs}")

    return "\n".join(parts)


def _extract_code(response: str) -> str:
    """Extract Python code from codegen response, stripping markdown fences."""
    text = response.strip()

    # Try to extract from ```python ... ``` blocks
    fence_match = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()

    # Try to extract from ``` ... ``` blocks
    fence_match = re.search(r"```\s*\n(.*?)```", text, re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()

    # If no fences, assume the whole response is code
    # Strip any leading prose lines (lines not starting with valid Python)
    lines = text.split("\n")
    code_lines = []
    started = False
    for line in lines:
        if not started:
            # Skip leading prose
            stripped = line.strip()
            if (stripped.startswith(("#", "import", "from", "def ", "class ",
                                     "for ", "if ", "while ", "try:", "with ",
                                     "result", "matches", "search_terms",
                                     "remaining", "prompts", "findings"))
                    or stripped == ""
                    or "=" in stripped
                    or stripped.startswith("[")):
                started = True
                code_lines.append(line)
        else:
            code_lines.append(line)

    return "\n".join(code_lines).strip()
