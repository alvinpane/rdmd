# Dynamic Memory Discovery v2 (DMD2): An Orchestrator-SubAgent Architecture for Long-Term Conversational Memory Retrieval

---

## 1. Executive Summary

Dynamic Memory Discovery v2 (DMD2) is an agentic retrieval system that answers questions over large archives of past conversations. Rather than stuffing all conversation history into a single LLM context window or relying on embedding-based retrieval-augmented generation (RAG), DMD2 stores memory as **files** (one JSONL file per session) and uses **agentic file search and reading** to discover answers. A planning orchestrator spawns specialized sub-agents that search, read, and verify information across sessions, then synthesizes a final answer from structured evidence.

**Core innovations:**

- **File-based dynamic context discovery** -- memory is stored as session files and retrieved via agentic search/read tools, eliminating the need for vector indexes or complex retrieval infrastructure.
- **Orchestrator-SubAgent separation** -- the orchestrator plans and delegates; sub-agents execute search/read/verify operations against a session store.
- **Plan file with Entity Map** -- a persistent markdown plan file tracks findings, deduplicates entities across sessions, and provides working memory across loop iterations.
- **Three specialized sub-agent types** -- EXPLORE (fast regex search), SEARCH (deep full-session reading), and VERIFY (gap-checking with alternative patterns).
- **Doom loop detection** -- prevents the orchestrator from repeating identical sub-agent calls.

DMD2 is evaluated on LongMemEval, a benchmark of six question types spanning single-session recall, multi-session reasoning, temporal calculations, and knowledge updates. The system uses LLM-as-Judge evaluation with category-specific prompts drawn from the official LongMemEval evaluation protocol.

---

## 2. Problem Statement

### 2.1 The Long-Term Memory Challenge

LLM-powered assistants that interact with users over weeks or months accumulate conversation histories that far exceed any model's context window. A user who has had 50+ sessions may ask "How many times have I mentioned going camping?" or "What is my current address?" -- questions that require scanning across many sessions and reasoning about temporal ordering.

### 2.2 Why Context Stuffing Fails

Concatenating all sessions into a single prompt is infeasible at scale. Even with 128K+ context windows, the token cost is prohibitive, latency increases linearly, and models struggle with "needle-in-a-haystack" retrieval in very long contexts.

### 2.3 Why Traditional RAG Is Insufficient

Embedding-based RAG retrieves chunks by semantic similarity, but conversational memory questions often require:

- **Cross-session reasoning** -- connecting information mentioned in different sessions.
- **Temporal ordering** -- knowing that a May 27 statement supersedes a May 24 statement.
- **Exhaustive enumeration** -- counting all mentions of a topic, not just the top-K most similar.
- **Deduplication** -- recognizing that "cousin's wedding" and "Emily's wedding in June" refer to the same event.

These requirements demand an agentic, iterative approach that can search and read across files, not just retrieve top-K similar chunks.

DMD2 leans into this by representing each session as a JSONL file and empowering agents to search and read those files directly. This makes retrieval explicit and debuggable, while avoiding the overhead and failure modes of vector indexing.

---

## 3. System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        USER QUERY                           │
└────────────────────────────┬────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────┐
│                    ORCHESTRATOR AGENT                        │
│                                                             │
│  ┌───────────────────────────────────────────────────────┐  │
│  │                 PLAN FILE (MARKDOWN)                   │  │
│  │  - Items to Find (checklist)                          │  │
│  │  - Raw Findings (verbatim quotes by session)          │  │
│  │  - Entity Map (deduplicated entities with evidence)   │  │
│  │  - Ambiguities to Investigate                         │  │
│  │  - Confidence Assessment                              │  │
│  └───────────────────────────────────────────────────────┘  │
│                                                             │
│  Tools: task()  |  update_plan()  |  done()                 │
│  Loop: up to 12 iterations                                  │
└───────────┬──────────────────┬──────────────────┬───────────┘
            │                  │                  │
            ▼                  ▼                  ▼
     ┌────────────┐    ┌────────────┐    ┌────────────┐
     │  EXPLORE   │    │  SEARCH    │    │  VERIFY    │
     │  Agent     │    │  Agent     │    │  Agent     │
     │            │    │            │    │            │
     │ search()   │    │ read()     │    │ search()   │
     │ find()     │    │ search()   │    │ read()     │
     │ list()     │    │ done()     │    │ find()     │
     │ done()     │    │            │    │ done()     │
     └─────┬──────┘    └─────┬──────┘    └─────┬──────┘
           │                 │                 │
           └─────────────────┼─────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────┐
│                     ARTIFACT STORE                           │
│         (JSONL session files + manifest.json)                │
└─────────────────────────────────────────────────────────────┘
```

The system has four layers:

1. **Orchestrator** -- an LLM agent that plans, delegates, and synthesizes.
2. **Sub-agents** -- specialized LLM agents that execute retrieval tasks.
3. **Tool layer** -- functions (search, read, find, list) that operate on session files.
4. **Artifact store** -- the persistent session data in JSONL format (one file per session).

---

## 4. The Orchestrator Agent

The orchestrator is implemented in `orchestrator_v2.py` and is the central control loop. It receives a user query, iteratively spawns sub-agents to gather evidence, maintains a plan file, and produces a final answer.

### 4.1 Initialization

```python
async def run_orchestrator(
    store: ArtifactStore,
    llm: OpenAIChatModel,
    query: str,
    max_iterations: int = 12,
    subagent_iterations: int = 8,
    enable_tracing: bool = False,
    trace_output_dir: Optional[str] = None,
    question_date: Optional[str] = None,
    subagent_llm: Optional[OpenAIChatModel] = None,
) -> DMDAgentResult:
```

Key parameters:

| Parameter | Purpose |
|-----------|---------|
| `store` | Session data source |
| `llm` | LLM for orchestrator decisions |
| `subagent_llm` | Optional separate (cheaper/faster) LLM for sub-agents |
| `max_iterations` | Hard cap on orchestrator loop iterations (default: 12) |
| `subagent_iterations` | Max iterations per sub-agent (default: 8) |
| `question_date` | Injected as "today's date" for temporal reasoning |

On startup, the orchestrator initializes a plan file on disk with an empty template containing sections for Items to Find, Raw Findings, Entity Map, Ambiguities, and Confidence Assessment. The plan file is stored alongside trace outputs (or in `data/traces` by default).

### 4.2 The Main Loop

Each iteration follows this sequence:

1. **Build system prompt** -- the base orchestrator prompt (from `prompts_v3.py`) is appended with the current plan file contents, giving the LLM persistent working memory.
2. **Call LLM with tools** -- the orchestrator LLM receives the full conversation history plus tool definitions for `task()`, `update_plan()`, and `done()`.
3. **Parse tool calls** -- the response may contain any combination of these tools.
4. **Handle `update_plan()` first** -- plan updates are written to disk immediately.
5. **Check for `done()`** -- if present, the orchestrator returns the final answer.
6. **Check doom loop detector** -- if the same sub-agent task is being repeated, inject an error message suggesting alternatives.
7. **Run sub-agents in parallel** -- all `task()` calls from a single LLM response are executed concurrently via `asyncio.gather`.
8. **Format results** -- sub-agent findings are formatted and added to the conversation as tool results.
9. **Loop** -- the orchestrator sees the sub-agent results on the next iteration and decides what to do next.

If the maximum iteration count is reached without a `done()` call, the orchestrator performs a **forced synthesis**: it passes all accumulated sub-agent findings to a synthesis LLM call that produces a best-effort answer.

### 4.3 Tool Definitions

**`task(agent_type, prompt, context?)`** -- Spawns a sub-agent. The `agent_type` is one of `"explore"`, `"search"`, or `"verify"`. Multiple task calls in a single response run in parallel. The optional `context` parameter passes structured data (e.g., specific session IDs to read).

**`update_plan(plan)`** -- Writes a markdown document to disk. The plan must contain the five required sections (Items to Find, Raw Findings, Entity Map, Ambiguities, Confidence Assessment). The orchestrator is instructed to call this after every sub-agent batch.

**`done(answer, evidence?)`** -- Returns the final answer with optional session ID citations. The orchestrator is instructed to only call this after `update_plan()` confirms all items are accounted for.

### 4.4 The Plan File ("Planning Scratchpad")

The plan file is the orchestrator's working memory. It persists across iterations via system prompt injection and on disk for crash recovery. Its structure:

```markdown
# Search Plan

## Items to Find
- [x] Item 1 → FOUND (session_1)
- [ ] Item 2 → still searching
- [-] Item 3 → NOT FOUND

## Raw Findings
### Session: session_xxx (2023/05/20)
- "verbatim quote from session..."

## Entity Map
| Entity | AKA | Details | Sessions |
|--------|-----|---------|----------|
| Person: Alice | "friend", "coworker" | works at TechCorp | s1, s2 |

## Ambiguities to Investigate
- Is "friend Alice" the same as "coworker Alice"?

## Confidence Assessment
- Confirmed: 3 items
- Uncertain: 1 item
```

The Entity Map is particularly important for counting questions: the orchestrator's final count must equal the number of rows in the Entity Map, preventing both overcounting (duplicate entities) and undercounting (missed items).

### 4.5 Message Construction

The orchestrator maintains a conversation history list that accumulates tool calls and results across iterations. Each iteration, the full message array is constructed as:

```
[system prompt + current plan] + [user query] + [conversation history]
```

This means the LLM sees its own prior tool calls, all sub-agent results, and the updated plan on every iteration.

---

## 5. Sub-Agents

Sub-agents are implemented in `subagent_v2.py`. Each is an independent LLM agent loop with access to session-interaction tools.

### 5.1 Architecture

A sub-agent receives a system prompt specific to its type, a task prompt from the orchestrator, and optional context. It runs its own tool-calling loop for up to `max_iterations` (default 8) turns. On the second-to-last iteration, a nudge message is injected telling it to call `done()` immediately.

```python
async def run_subagent(
    agent_type: SubAgentType,
    prompt: str,
    store: ArtifactStore,
    llm: OpenAIChatModel,
    max_iterations: int = 8,
    context: Optional[Dict] = None,
    tracer: Optional[Tracer] = None,
) -> SubAgentResult:
```

Each sub-agent returns a `SubAgentResult` containing: a summary, a list of findings (each with item description, source session ID, and raw quote), sessions touched, and iteration count.

### 5.2 EXPLORE Agent

**Purpose:** Fast discovery of which sessions contain relevant information.

**Tools:** `search(pattern)`, `find(pattern)`, `list()`, `done()`

**Behavior:** The EXPLORE agent runs 2-4 regex searches with different patterns (synonyms, related terms) across all sessions. The `search()` tool returns ~100 characters of context around each match, grouped by session and sorted by date. The agent identifies relevant sessions and flags them for full reading, but does not extract complete answers -- snippets are too short for that.

**Output:** Session IDs with relevance notes and snippet quotes.

### 5.3 SEARCH Agent

**Purpose:** Deep reading of specific sessions to extract exact facts.

**Tools:** `read(session_id, offset?, limit?)`, `search(pattern)`, `done()`

**Behavior:** The SEARCH agent reads full session content using the `read()` tool, which returns messages with line numbers and a session date header. It extracts specific values (names, dates, numbers) and returns them with long raw quotes (up to 400 characters) that provide enough context for the orchestrator to verify interpretation.

**Output:** Specific facts with session dates and verbatim evidence quotes.

The SEARCH agent is distinct from EXPLORE because EXPLORE's `search()` tool only returns snippets. The orchestrator prompt repeatedly emphasizes: "If you need to READ a session, you MUST use agent_type='search'. EXPLORE agents cannot read sessions!"

### 5.4 VERIFY Agent

**Purpose:** Gap-checking to find items missed by prior searches.

**Tools:** `search(pattern)`, `read(session_id)`, `find(pattern)`, `done()`

**Behavior:** Given the existing findings, the VERIFY agent tries different search patterns not previously attempted -- synonyms, abbreviations, indirect references. It only reports genuinely new findings not already in the existing list.

**Output:** Only new items not previously found.

### 5.5 Parallel Execution

When the orchestrator emits multiple `task()` calls in a single response, they execute concurrently:

```python
async def run_subagents_parallel(tasks, store, llm, max_iterations, tracer):
    results = await asyncio.gather(
        *[run_one(t) for t in tasks],
        return_exceptions=True
    )
```

Exceptions are caught per-agent, so a single failing sub-agent doesn't block others. Failed agents return an error result rather than crashing the orchestrator.

---

## 6. The Artifact Store

### 6.1 Storage Model

The `ArtifactStore` class (`store.py`) manages session data on disk with this layout. The system treats these session files as the primary memory representation and searches/reads them directly.

```
data/
├── sessions/
│   ├── lme_session_1.jsonl
│   ├── lme_session_2.jsonl
│   └── ...
├── manifest.json
└── outputs/
```

Each session is a JSONL file (one JSON object per line), where each line represents a single message:

```jsonl
{"role": "user", "content": "Hello, I went camping last weekend"}
{"role": "assistant", "content": "That sounds fun! Where did you go?"}
```

The `manifest.json` file indexes all sessions with their file paths, line counts, and metadata (primarily the session date).

### 6.2 Session Access Tools

Sub-agents interact with the store through four tools defined in `tools_v2.py`:

| Tool | Function | Output |
|------|----------|--------|
| `search(pattern)` | Regex search across all sessions | Matches with ~100 char context, grouped by session, sorted by date |
| `read(session_id, offset?, limit?)` | Read full session content | Line-numbered messages with session date header |
| `find(pattern)` | Find sessions by ID or first message | Session IDs with message counts and previews |
| `list(limit?)` | List all sessions | Session IDs, dates, and message counts sorted by date |

The `ToolExecutor` class caches session lines in memory to avoid redundant disk reads when the same session is accessed by multiple tool calls.

---

## 7. Prompt Engineering

### 7.1 Orchestrator Prompt

The orchestrator prompt (`ORCHESTRATOR_PROMPT` in `prompts_v3.py`) is structured around several key principles:

**Search -> Read -> Synthesize:** The prompt explicitly warns against the pattern of running multiple EXPLORE searches without ever reading sessions in full. It emphasizes that EXPLORE snippets only show ~100 characters and that the actual answer often lies elsewhere in the same session.

**Question-type-specific strategies:** The prompt contains detailed instructions for five question categories:

- **Recommendation/Preference questions** -- search for user preferences first ("I prefer|I like|I use").
- **Temporal questions** -- note session dates, show calculation math explicitly.
- **Knowledge-update questions** -- always use the value from the most recent session.
- **Count questions** -- enumerate first then count; use the Entity Map as the authoritative count source.
- **"Not found" vs "Zero"** -- if no evidence is found, say "no mentions found" rather than asserting a count of zero.

**Strongly encouraged `update_plan()` after every sub-agent batch:** This keeps the plan file current and makes the orchestrator's reasoning explicit and auditable.

### 7.2 Sub-Agent Prompts

Each sub-agent type has a focused prompt:

- **EXPLORE_PROMPT** -- instructs the agent to run 2-4 searches with different patterns, report sessions with dates, and flag sessions that need full reading. Emphasizes diminishing returns: if 3+ searches find nothing, stop.
- **SEARCH_PROMPT** -- instructs deep reading with exact fact extraction. Emphasizes including session dates in findings (critical for knowledge-update questions) and providing long raw quotes with enough context for cross-referencing.
- **VERIFY_PROMPT** -- instructs the agent to think of patterns not previously tried and only report genuinely new findings.

### 7.3 Final Synthesis

When the orchestrator reaches max iterations without calling `done()`, a forced synthesis is triggered. The `build_final_synthesis()` function formats all sub-agent findings into a structured prompt, including raw quotes (up to 800 characters each) for cross-referencing. A synthesis LLM call then produces the best answer from available evidence.

---

## 8. Entity Tracking and Deduplication

### 8.1 The Problem

A user might mention the same event, person, or fact across multiple sessions using different wording. For counting questions ("How many recipes have I shared?"), failing to deduplicate leads to overcounting. Missing a mention due to different phrasing leads to undercounting.

### 8.2 The Solution: Entity Map

The Entity Map in the plan file is a structured table:

```markdown
## Entity Map
| # | Entity | AKA | Details | Sessions | Status |
|---|--------|-----|---------|----------|--------|
| 1 | Person: Alice | "friend", "coworker" | works at TechCorp | s1, s2 | confirmed |
| 2 | Event: graduation | "ceremony", "commencement" | June 15 | s3 | confirmed |
```

The orchestrator builds this table incrementally as sub-agents return findings. When two findings might refer to the same entity (matching dates, names, or locations), the orchestrator merges them into a single row and records the ambiguity for investigation.

### 8.3 Cross-Reference Protocol

Raw quotes from SEARCH agents (up to 400 characters) provide enough context for the orchestrator to determine whether two mentions refer to the same entity. The orchestrator uses dates, names, and locations as anchors. Unresolvable ambiguities are recorded in the Ambiguities section and may trigger VERIFY agents.

---

## 9. The LLM Interface

### 9.1 API Wrapper

The `OpenAIChatModel` class (`llm.py`) wraps the OpenAI Responses API using `httpx.AsyncClient`. It creates a fresh HTTP client per request to avoid event loop issues in async contexts.

Key methods:

| Method | Purpose |
|--------|---------|
| `call_with_tools(messages, tools, tool_choice)` | Primary method for orchestrator/sub-agent tool calling |
| `call_text(messages)` | Text-only response (used for forced synthesis and judging) |
| `call_json(system, user)` | JSON-mode response |

The class handles the conversion between standard chat message format (role/content/tool_calls) and the Responses API format (function_call/function_call_output types) via `_normalize_messages_for_responses()`.

### 9.2 Model Selection

The system supports different models for different roles:

| Role | Default Model | Rationale |
|------|---------------|-----------|
| Orchestrator | gpt-5.2 | Complex planning and synthesis |
| Sub-agents | Configurable (e.g., gpt-5-mini) | Faster/cheaper for retrieval tasks |
| Judge | gpt-4.1 | Evaluation accuracy |

Token usage is tracked safely -- extraction failures never crash the system (returns `None` on error).

---

## 10. Tracing and Debugging

### 10.1 The Tracing System

The `Tracer` class (`tracing.py`) provides fine-grained visibility into execution. When `enable_tracing=True`, every orchestrator iteration, sub-agent spawn, tool call, and result is recorded with timestamps and durations.

### 10.2 Trace Structure

```json
{
  "trace_id": "orch-12345",
  "query": "How many times did I go hiking?",
  "total_duration_ms": 15420,
  "summary": {
    "orchestrator_iterations": 4,
    "subagents_spawned": 6,
    "total_tool_calls": 18,
    "unique_sessions_touched": ["lme_s1", "lme_s3", "lme_s7"],
    "search_patterns_tried": ["hiking", "hike|trail", "outdoor|camping"]
  },
  "subagent_traces": [
    {
      "agent_type": "explore",
      "prompt": "Search for mentions of hiking...",
      "duration_ms": 3200,
      "iterations": 3,
      "tool_calls": [
        {"tool": "search", "arguments": {"pattern": "hiking"}, "duration_ms": 45},
        {"tool": "search", "arguments": {"pattern": "hike|trail"}, "duration_ms": 38}
      ],
      "findings_count": 3,
      "sessions_touched": ["lme_s1", "lme_s3"]
    }
  ],
  "events": [...]
}
```

### 10.3 Doom Loop Detection

The `TaskLoopDetector` class (`doom_loop.py`) prevents the orchestrator from entering infinite loops by tracking recent task calls. It normalizes prompts (lowercase, collapsed whitespace) and computes MD5 hashes for comparison.

**Detection:** If the same (agent_type, prompt_hash) pair appears more than `threshold` times (default: 2), the detector flags it.

**Response:** Instead of executing the repeated task, the orchestrator receives an error message with a suggestion:

- For repeated EXPLORE: "Try different search terms, synonyms, or broader/narrower patterns."
- For repeated SEARCH: "Either the information isn't there, or try verify agent."
- For repeated VERIFY: "It's time to provide your answer with the evidence you have."

The general-purpose `DoomLoopDetector` operates at the tool level (tool_name + args_hash), detecting exact duplicate calls with a threshold of 3.

---

## 11. Benchmark Evaluation

### 11.1 LongMemEval Dataset

DMD2 is evaluated on LongMemEval, which provides questions over synthetic multi-session conversation histories. Each question comes with:

- The question text and expected answer
- A question type (one of six categories)
- A "haystack" of session conversations (the search space)
- An optional question date (for temporal reasoning)

### 11.2 Question Types

| Type | Description |
|------|-------------|
| `single-session-user` | Facts stated by the user in one session |
| `single-session-assistant` | Facts stated by the assistant in one session |
| `multi-session` | Information spanning multiple sessions |
| `temporal-reasoning` | Time-based calculations (days between events, etc.) |
| `knowledge-update` | Facts that changed across sessions (use most recent) |
| `single-session-preference` | User preferences and personalization |

### 11.3 The Benchmark Runner

`run_benchmark.py` executes the evaluation pipeline:

1. **Per-question setup** -- creates a fresh `ArtifactStore` and ingests only that question's haystack sessions.
2. **Orchestrator execution** -- calls `run_orchestrator()` with tracing enabled.
3. **Retry logic** -- transient API errors (timeouts, 5xx, rate limits) trigger up to 3 retries with exponential backoff (10s, 20s).
4. **LLM-as-Judge evaluation** -- the answer is evaluated against the expected answer.
5. **Cleanup** -- the per-question store is deleted to save disk; traces for passing questions may be deleted to save space, while failure traces are retained.

### 11.4 LLM-as-Judge Evaluation

The `check_answer()` function uses category-specific judge prompts that match the official LongMemEval evaluation protocol:

- **Standard (single-session, multi-session):** Generous grading -- correct if the response contains the answer or equivalent.
- **Temporal reasoning:** Off-by-one tolerance for day counts.
- **Knowledge update:** Correct if the updated (most recent) answer is present, even alongside older values.
- **Preference:** Lenient -- correct as long as the response uses the user's personal information.
- **Default fallback:** LoComo-style evaluation with generous matching (same topic = correct, same date in different format = correct).

The judge response is parsed as JSON (`{correct: bool, reasoning: str}`), with fallback regex matching for non-JSON responses.

### 11.5 Metrics

The benchmark tracks per-question and aggregate metrics:

- **Accuracy:** Pass/fail per question, with breakdown by question type.
- **Tokens:** Prompt tokens, completion tokens, and total per question.
- **Latency:** Agent execution time (ms) per question.
- **Iterations:** Orchestrator loop count and sub-agent count.

Results are saved to `data/benchmark_results/{run_id}.json`.

---

## 12. Execution Flow Walkthrough

A typical execution for the query "How many camping trips have I mentioned?" proceeds as follows:

**Iteration 1 -- Explore:**
The orchestrator spawns 2-3 EXPLORE agents in parallel with different patterns:
- EXPLORE 1: `search("camping|camp")`
- EXPLORE 2: `search("tent|outdoor|wilderness")`
- EXPLORE 3: `search("hike|trail|backpack")`

Each returns snippets and session IDs. The orchestrator calls `update_plan()` to record found sessions.

**Iteration 2 -- Read:**
The orchestrator spawns SEARCH agents to read each relevant session in full:
- SEARCH 1: "Read session lme_s3 and extract camping trip details"
- SEARCH 2: "Read session lme_s7 and extract camping trip details"

SEARCH agents return exact quotes with dates.

**Iteration 3 -- Deduplicate and Verify:**
The orchestrator calls `update_plan()` to build the Entity Map, checking whether any two mentions refer to the same trip (same dates, same location). It may spawn a VERIFY agent to try alternative patterns like "campfire|s'more|national park".

**Iteration 4 -- Synthesize:**
After `update_plan()` confirms the Entity Map is complete and no ambiguities remain, the orchestrator calls `done()` with the count derived from the Entity Map rows.

---

## 13. Key Innovations

1. **File-Based Dynamic Context Discovery** -- Memory is stored as session files and retrieved via agentic search and reading, eliminating the need for vector databases or pre-built indexes while remaining transparent and debuggable.

2. **Orchestrator-SubAgent Architecture** -- Separates planning (what to search for) from execution (how to search), allowing the orchestrator to make high-level strategic decisions while sub-agents handle low-level retrieval.

3. **Plan File with Entity Tracking** -- Provides persistent structured working memory that survives across iterations. The plan file is written to disk, enabling recovery if the orchestrator times out. The Entity Map section specifically addresses the deduplication problem.

4. **Three-Agent Specialization** -- Each sub-agent type has a focused role with an appropriate toolset. EXPLORE casts a wide net; SEARCH reads deeply; VERIFY catches gaps. This mirrors how a human researcher would work.

5. **Raw Quote Extraction** -- Sub-agents return long verbatim quotes (up to 400-800 characters) rather than just summaries. This allows the orchestrator to verify interpretation and cross-reference across sessions without needing to re-read them.

6. **Parallel Sub-Agent Execution** -- Multiple sub-agents run concurrently via `asyncio.gather`, reducing wall-clock latency proportional to the number of parallel tasks.

7. **Doom Loop Detection** -- Normalized prompt hashing detects when the orchestrator is stuck repeating the same searches, with type-specific suggestions for breaking out of the loop.

8. **Category-Specific Evaluation** -- Different question types have different evaluation criteria (off-by-one tolerance for temporal, lenient for preferences, strict for factual), matching the official LongMemEval protocol.

---

## 14. Limitations and Future Work

**Current limitations:**

- **Fixed iteration caps** -- the orchestrator has a hard limit of 12 iterations and sub-agents have 8. Complex queries requiring many rounds of search may hit these limits and receive a forced synthesis.
- **No persistent learning** -- each query starts from scratch. The system does not remember successful search strategies from prior queries.
- **Single-hop sub-agents** -- sub-agents execute independently and cannot spawn their own sub-agents. Multi-hop reasoning chains must be coordinated by the orchestrator.
- **Token growth** -- the conversation history grows with each iteration, potentially hitting context limits on long searches. There is no summarization or pruning of intermediate results.
- **Sequential questions** -- each benchmark question runs independently with its own store setup. Batch optimization is not implemented.

**Future directions:**

- Adaptive iteration limits based on query complexity.
- Sub-agent result summarization to manage context growth.
- Embedding-based pre-filtering to reduce the search space before agentic retrieval.
- Cross-query learning to cache and reuse session relevance information.
- Multi-hop sub-agents that can delegate to their own specialized children.

---

## Appendix A: File Reference

| File | Purpose |
|------|---------|
| `models.py` | Data structures: `ToolCall`, `LLMToolCall`, `DMDAgentResult`, `OrchestratorMetrics` |
| `store.py` | `ArtifactStore` -- JSONL session management with sync/async methods |
| `llm.py` | `OpenAIChatModel` -- async OpenAI Responses API wrapper |
| `prompts_v3.py` | All system prompts + `build_final_synthesis()` + `format_subagent_result()` |
| `orchestrator_v2.py` | `run_orchestrator()` -- main agent loop |
| `subagent_v2.py` | `run_subagent()`, `run_subagents_parallel()` |
| `tools_v2.py` | `ToolExecutor` + tool definitions (search, read, find, list, done) |
| `tracing.py` | `Tracer`, `SubAgentTrace`, `ToolTrace` -- execution tracing |
| `doom_loop.py` | `DoomLoopDetector`, `TaskLoopDetector` -- loop prevention |
| `run_benchmark.py` | Benchmark runner with LLM-as-Judge evaluation |
| `longmemeval_adapter.py` | LongMemEval dataset loading and session ingestion |
| `evaluation.py` | Older evaluation harness (backward compatibility) |

## Appendix B: Tool Summary

### Orchestrator Tools

| Tool | Parameters | Purpose |
|------|-----------|---------|
| `task` | `agent_type`, `prompt`, `context?` | Spawn a sub-agent |
| `update_plan` | `plan` (markdown) | Update plan file (planning scratchpad) |
| `done` | `answer`, `evidence?` | Return final answer |

### Sub-Agent Tools

| Tool | Parameters | Available To | Purpose |
|------|-----------|-------------|---------|
| `search` | `pattern`, `limit?` | EXPLORE, SEARCH, VERIFY | Regex search across all sessions |
| `read` | `session_id`, `offset?`, `limit?` | SEARCH, VERIFY | Read full session content |
| `find` | `pattern`, `limit?` | EXPLORE, VERIFY | Find sessions by ID/content |
| `list` | `limit?` | EXPLORE, VERIFY | List all sessions with metadata |
| `done` | `summary`, `findings?`, `confidence?` | All | Return results to orchestrator |
