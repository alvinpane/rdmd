# DMD2 Whitepaper Writing Instructions

## Purpose
You are tasked with writing a comprehensive technical whitepaper explaining Dynamic Memory Discovery v2 (DMD2). The audience is technical readers who have never seen this system before. Leave NO detail unexplained. Be thorough, precise, and pedagogical.

---

## Part 1: Codebase Navigation Guide

### Core Files to Read (in order)

1. **`/home/ec2-user/DMD2/models.py`** - Data structures and result types
2. **`/home/ec2-user/DMD2/store.py`** - Session storage abstraction
3. **`/home/ec2-user/DMD2/llm.py`** - LLM API wrapper
4. **`/home/ec2-user/DMD2/prompts_v3.py`** - All prompts (orchestrator, sub-agents, synthesis)
5. **`/home/ec2-user/DMD2/orchestrator_v2.py`** - Main orchestrator agent loop
6. **`/home/ec2-user/DMD2/subagent_v2.py`** - Sub-agent implementation
7. **`/home/ec2-user/DMD2/tracing.py`** - Execution tracing system
8. **`/home/ec2-user/DMD2/doom_loop.py`** - Repetition/loop detection

### Benchmark & Evaluation Files

9. **`/home/ec2-user/DMD2/run_benchmark.py`** - Full benchmark runner
10. **`/home/ec2-user/DMD2/longmemeval_adapter.py`** - LongMemEval dataset adapter
11. **`/home/ec2-user/DMD2/evaluation.py`** - Answer evaluation utilities

### Supporting Files

12. **`/home/ec2-user/DMD2/ingestion.py`** - Session ingestion utilities
13. **`/home/ec2-user/DMD2/task_tool.py`** - Legacy task tool (for reference)

---

## Part 2: Whitepaper Structure

Write the whitepaper with EXACTLY these sections:

### Section 1: Executive Summary
- What problem does DMD2 solve?
- What is the core innovation?
- Key benchmark results (accuracy, latency, token efficiency)

### Section 2: Problem Statement
- The challenge of long-term memory in LLM applications
- Why raw context stuffing fails at scale
- Why traditional RAG is insufficient for conversational memory
- The need for agentic, multi-step retrieval

### Section 3: System Architecture Overview

Create a diagram (ASCII or describe for diagram tool) showing:
```
┌─────────────────────────────────────────────────────────────┐
│                        USER QUERY                           │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                     ORCHESTRATOR AGENT                       │
│  ┌─────────────────────────────────────────────────────┐    │
│  │              PLANNING SCRATCHPAD                     │    │
│  │  - Tasks (pending/done)                              │    │
│  │  - Raw Findings                                      │    │
│  │  - Entity Map (deduplication)                        │    │
│  │  - Ambiguities                                       │    │
│  │  - Confidence Assessment                             │    │
│  └─────────────────────────────────────────────────────┘    │
│                                                              │
│  Tools: task(), update_plan(), done()                       │
└─────────────────────────────────────────────────────────────┘
                              │
            ┌─────────────────┼─────────────────┐
            ▼                 ▼                 ▼
    ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
    │   EXPLORE    │  │   SEARCH     │  │   VERIFY     │
    │  Sub-Agent   │  │  Sub-Agent   │  │  Sub-Agent   │
    └──────────────┘  └──────────────┘  └──────────────┘
            │                 │                 │
            ▼                 ▼                 ▼
┌─────────────────────────────────────────────────────────────┐
│                    ARTIFACT STORE                            │
│         (Session JSONs with conversation history)            │
└─────────────────────────────────────────────────────────────┘
```

### Section 4: The Orchestrator Agent

Document in extreme detail:

#### 4.1 Initialization
- Read `orchestrator_v2.py` lines 1-50
- How the orchestrator is initialized
- What parameters it accepts (store, llm, query, enable_tracing, etc.)
- The plan file initialization (`_initialize_plan`)

#### 4.2 The Main Loop
- Read `orchestrator_v2.py` the `run_orchestrator` function
- Document the iteration structure:
  1. Build system prompt with current plan injected
  2. Call LLM with tools
  3. Parse tool calls
  4. Handle `update_plan` calls first
  5. Handle `task` calls (spawn sub-agents)
  6. Handle `done` call (terminate with answer)
- Maximum iterations and early termination conditions
- Doom loop detection (`doom_loop.py`)

#### 4.3 Tool Definitions
Document each tool from `orchestrator_v2.py`:

**`task` tool:**
- Parameters: `agent_type`, `goal`, `session_ids` (optional)
- Agent types: `explore`, `search`, `verify`
- How tasks are batched and run in parallel

**`update_plan` tool:**
- Parameter: `plan` (markdown string)
- Required sections in the plan
- When the orchestrator MUST call this (after every sub-agent batch)

**`done` tool:**
- Parameter: `answer` (final response string)
- When to call this
- What happens after (final synthesis)

#### 4.4 The Planning Scratchpad
- Read the plan template in `prompts_v3.py` (`ORCHESTRATOR_PROMPT`)
- Document each section:
  - `## Tasks` - Pending and completed work items
  - `## Raw Findings` - Verbatim quotes from sessions
  - `## Entity Map` - Deduplicated entities/events with evidence
  - `## Ambiguities to Investigate` - Unresolved questions
  - `## Confidence Assessment` - Current confidence level

#### 4.5 Message Construction
- How conversation history is maintained
- How the plan is injected into the system prompt
- Token management considerations

### Section 5: Sub-Agents

#### 5.1 Sub-Agent Architecture
- Read `subagent_v2.py`
- The `run_subagent` function
- How sub-agents are different from the orchestrator
- Their limited tool set

#### 5.2 EXPLORE Agent
- Purpose: Discover which sessions might contain relevant information
- Tools available: `list_sessions`, `get_session_metadata`, `read_session_chunk`
- Prompt from `prompts_v3.py` (`EXPLORE_PROMPT`)
- Output format: List of relevant session IDs with relevance reasoning

#### 5.3 SEARCH Agent
- Purpose: Extract specific information from identified sessions
- Tools available: `read_session`, `read_session_chunk`
- Prompt from `prompts_v3.py` (`SEARCH_PROMPT`)
- **Critical**: Must return RAW QUOTES (up to 800 chars) with full context
- Output format: Findings with verbatim evidence

#### 5.4 VERIFY Agent
- Purpose: Confirm or refute specific claims
- Tools available: Same as SEARCH
- Prompt from `prompts_v3.py` (`VERIFY_PROMPT`)
- Output format: Verification result with evidence

#### 5.5 Parallel Execution
- Read `run_subagents_parallel` in `orchestrator_v2.py`
- How multiple sub-agents run concurrently
- Result aggregation
- Error handling

### Section 6: The Artifact Store

#### 6.1 Storage Model
- Read `store.py`
- How sessions are stored (JSON files)
- Directory structure
- Metadata handling

#### 6.2 Session Format
```json
{
  "messages": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ],
  "metadata": {
    "date": "2023/05/20 (Sat) 02:21",
    "session_id": "..."
  }
}
```

#### 6.3 Session Access Tools
Document each tool available to sub-agents:
- `list_sessions()` - Get all session IDs
- `get_session_metadata(session_id)` - Get date and message count
- `read_session(session_id)` - Read full session content
- `read_session_chunk(session_id, start, end)` - Read specific message range

### Section 7: Prompt Engineering

#### 7.1 The Orchestrator Prompt
- Read `ORCHESTRATOR_PROMPT` in `prompts_v3.py`
- Document each section:
  - Role definition
  - Planning protocol
  - Entity tracking instructions
  - Workflow steps
  - Search strategy
  - Output requirements

#### 7.2 Sub-Agent Prompts
Document each:
- `EXPLORE_PROMPT` - Discovery-focused instructions
- `SEARCH_PROMPT` - Extraction-focused instructions (emphasize 800-char quotes)
- `VERIFY_PROMPT` - Confirmation-focused instructions

#### 7.3 Final Synthesis
- Read `build_final_synthesis` in `prompts_v3.py`
- How findings are formatted for the orchestrator's final answer
- The synthesis prompt structure

### Section 8: Entity Tracking and Deduplication

This is a CRITICAL innovation. Document thoroughly:

#### 8.1 The Problem
- Same entity mentioned in multiple sessions
- Different phrasings ("Emily's wedding" vs "cousin's wedding in June")
- Risk of overcounting or undercounting

#### 8.2 The Solution: Entity Map
```markdown
## Entity Map

### [Entity Category]
1. **[Entity Name]**: [Description]
   - Evidence: "[quote]" (session_id)
   - Evidence: "[quote]" (session_id)
```

#### 8.3 Cross-Reference Protocol
- How to identify if two mentions refer to the same entity
- Using dates, names, locations as anchors
- Flagging ambiguities for investigation

### Section 9: The LLM Interface

#### 9.1 API Wrapper
- Read `llm.py`
- The `OpenAIChatModel` class
- Tool calling format
- Response parsing

#### 9.2 Model Selection
- Orchestrator: GPT-5.2 (default)
- Sub-agents: Can use different model (e.g., GPT-4.1 for cost optimization)
- Judge: GPT-4.1

#### 9.3 Error Handling
- Retry logic for transient errors
- Timeout handling
- Rate limit management

### Section 10: Tracing and Debugging

#### 10.1 The Tracing System
- Read `tracing.py`
- Event types captured
- Trace file format (JSON)

#### 10.2 Trace Structure
```json
{
  "orchestrator_id": "orch-12345",
  "query": "...",
  "events": [
    {"type": "iteration_start", "timestamp": "...", "iteration": 1},
    {"type": "llm_call", "duration_ms": 2500, "tokens": {...}},
    {"type": "tool_call", "tool": "task", "args": {...}},
    {"type": "subagent_start", "agent_id": "sub-explore-67890"},
    {"type": "subagent_end", "findings": [...], "duration_ms": 15000},
    ...
  ]
}
```

#### 10.3 Doom Loop Detection
- Read `doom_loop.py`
- How repetitive patterns are detected
- The `TaskLoopDetector` class
- Similarity thresholds

### Section 11: Benchmark Evaluation

#### 11.1 LongMemEval Dataset
- Read `longmemeval_adapter.py`
- Dataset structure
- Question types:
  - `single-session-user` - User-stated facts
  - `single-session-assistant` - Assistant-stated facts
  - `multi-session` - Cross-session reasoning
  - `temporal-reasoning` - Time-based questions
  - `knowledge-update` - Updated information
  - `single-session-preference` - User preferences

#### 11.2 The Benchmark Runner
- Read `run_benchmark.py`
- Question iteration
- Store setup per question
- Result collection

#### 11.3 LLM-as-Judge Evaluation
- Read `check_answer` in `run_benchmark.py`
- Category-specific judge prompts
- Leniency rules (equivalent answers, off-by-one for dates)
- JSON parsing of judge responses

#### 11.4 Metrics Tracked
- Pass/fail per question
- Latency (ms)
- Token usage (prompt, completion, total)
- Iterations
- By question type breakdown

### Section 12: Performance Characteristics

#### 12.1 Accuracy
- Overall pass rate
- By question type breakdown
- Comparison to baselines (raw context, simple RAG)

#### 12.2 Latency
- Per-question latency distribution
- Breakdown: orchestrator LLM calls vs sub-agent execution
- Parallelization benefits

#### 12.3 Token Efficiency
- Average tokens per question
- Comparison to context-stuffing approach
- Cost implications

### Section 13: Key Innovations Summary

List and explain each innovation:

1. **Orchestrator-SubAgent Architecture** - Separation of planning and execution
2. **Planning Scratchpad** - Persistent working memory across iterations
3. **Entity Tracking** - Structured deduplication of cross-session entities
4. **Raw Quote Extraction** - 800-char verbatim evidence for cross-referencing
5. **Parallel Sub-Agent Execution** - Concurrent session exploration
6. **Doom Loop Detection** - Preventing infinite repetition
7. **Category-Specific Evaluation** - Tailored judging for question types

### Section 14: Limitations and Future Work

Document known limitations:
- Maximum iteration cap
- Token limits on plan size
- Single-hop sub-agent architecture
- No persistent learning across queries

---

## Part 3: Writing Guidelines

### Tone and Style
- Technical but accessible
- Use concrete examples from the code
- Include code snippets where helpful
- Use diagrams for architecture
- Define all acronyms on first use

### Code Citation Format
When referencing code, use:
```
From `filename.py` (lines X-Y):
```python
# actual code snippet
```
```

### Length Expectations
- Executive Summary: 1 page
- Each major section: 2-4 pages
- Total: 30-50 pages

### Required Diagrams
1. System architecture overview
2. Orchestrator loop flowchart
3. Sub-agent interaction diagram
4. Entity tracking example
5. Benchmark evaluation pipeline

---

## Part 4: Validation Checklist

Before finalizing, ensure the whitepaper answers:

- [ ] What is DMD2 and why does it exist?
- [ ] How does the orchestrator decide what to do?
- [ ] What are the three sub-agent types and when is each used?
- [ ] How does entity tracking prevent overcounting?
- [ ] What is the planning scratchpad and why is it critical?
- [ ] How are sessions stored and accessed?
- [ ] How is the benchmark evaluation performed?
- [ ] What are the key metrics and how are they measured?
- [ ] How does DMD2 compare to alternatives?
- [ ] What are the limitations?

---

## Part 5: File Reading Order for Agent

Execute these reads to gather all necessary context:

```
1. Read /home/ec2-user/DMD2/models.py (full)
2. Read /home/ec2-user/DMD2/store.py (full)
3. Read /home/ec2-user/DMD2/llm.py (full)
4. Read /home/ec2-user/DMD2/prompts_v3.py (full - this is critical)
5. Read /home/ec2-user/DMD2/orchestrator_v2.py (full - this is the core)
6. Read /home/ec2-user/DMD2/subagent_v2.py (full)
7. Read /home/ec2-user/DMD2/tracing.py (full)
8. Read /home/ec2-user/DMD2/doom_loop.py (full)
9. Read /home/ec2-user/DMD2/run_benchmark.py (full)
10. Read /home/ec2-user/DMD2/longmemeval_adapter.py (full)
11. Read /home/ec2-user/DMD2/evaluation.py (full)
```

After reading each file, take notes on:
- Purpose of the file
- Key classes/functions
- How it connects to other components
- Important implementation details

---

## Part 6: Example Trace Walkthrough

Include a detailed walkthrough of a real execution trace. Use a trace from:
`/home/ec2-user/DMD2/data/benchmark_traces/`

Walk through:
1. Initial query
2. First orchestrator decision
3. EXPLORE agent execution
4. Plan update with findings
5. SEARCH agent execution
6. Entity map construction
7. Final answer synthesis

This makes the system concrete and understandable.

---

## Final Note

The goal is a whitepaper that someone could read and fully understand:
1. WHAT DMD2 does
2. WHY each component exists
3. HOW everything works together
4. HOW WELL it performs

Be exhaustive. When in doubt, include more detail, not less.
