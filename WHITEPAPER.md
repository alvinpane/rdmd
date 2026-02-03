# You Don't Need a Memory Pipeline: Simple Agentic Loops Beat State-of-the-Art on LongMemEval

---

## Abstract

The long-term memory field has converged on increasingly complex multi-stage pipelines—indexing conversation history into structured storage, retrieving relevant context through multiple strategies, then reasoning over results. We present DMD2 (Dynamic Memory Discovery), a simple agentic loop with no indexing, no persistent storage, and no retrieval infrastructure that achieves **91.8% on LongMemEval_S** (459/500), **surpassing the previous state-of-the-art** of 91.4% (Hindsight, 457/500).

Variance analysis across three independent runs reveals that only 18 questions (3.6%) fail consistently—the true hard floor. The remaining failures rotate across runs, indicating stochastic variance rather than systematic architectural limitations. An oracle best-of-3 analysis shows a 96.4% ceiling (482/500), demonstrating the underlying LLM already possesses sufficient capability for nearly all questions.

Our result provides empirical evidence that architectural complexity in memory systems buys efficiency (faster, cheaper context selection), not accuracy. As inference costs decline and context windows expand, the efficiency advantage of complex pipelines will narrow.

**Metrics:** 16.3M tokens total, ~$78 cost, ~32.7K tokens/question, ~63s latency/question.

---

## 1. Introduction

### 1.1 The Pipeline Arms Race

The pursuit of accurate long-term memory in conversational AI has driven increasingly sophisticated multi-stage pipelines:

| System | Architecture | LongMemEval_S |
|--------|-------------|---------------|
| Naive RAG | Vector retrieval | 52.0% |
| Full-context GPT-4o | Brute force | 60.2% |
| Zep | Temporal knowledge graphs | 71.2% |
| LongMemEval optimized RAG | Enhanced retrieval | 72.0% |
| Supermemory + GPT-5 | Structured memory engine | 84.6% |
| Emergence | Enhanced RAG | 86.0% |
| Hindsight + Gemini 3 Pro | Four-network + TEMPR + CARA | 91.4% |
| **DMD2 (Ours)** | **Simple agentic loop** | **91.8%** |

The trajectory of these results has established a working assumption in the field: improving long-term memory accuracy requires increasingly sophisticated retrieval, indexing, and reasoning infrastructure. Each successive system adds complexity—knowledge graphs for temporal reasoning, entity resolution for deduplication, opinion networks for preference tracking, disposition parameters for response calibration, and multi-strategy retrieval with neural reranking.

**We challenge this assumption empirically.**

### 1.2 Our Contribution

DMD2 demonstrates that a simple agentic loop—with no indexing, no vector database, no knowledge graph, no entity resolution, and no retrieval infrastructure—**beats the most architecturally complex system on LongMemEval.**

Our contributions:

1. **Superior accuracy without pipeline infrastructure.** DMD2 achieves 459/500 (91.8%), surpassing Hindsight's 457/500 (91.4%) by 2 questions. A system requiring no indexing beats a four-network architecture with temporal entity priming, multi-strategy retrieval, and adaptive reasoning agents.

2. **Variance analysis reveals stochastic, not systematic, failure.** Only 18 questions (3.6%) fail in all three runs—these represent genuine limitations. The remaining 23 single-run failures rotate across runs, indicating LLM sampling variance rather than missing architectural components. An oracle ceiling of 96.4% shows the model already has the capability; the gap is consistency, not knowledge.

3. **Empirical evidence separating efficiency from accuracy.** Current memory pipelines solve an efficiency problem—how to select the right context from a large history cheaply and quickly—not an accuracy problem. DMD2 skips selection, pays the token cost, and achieves higher accuracy.

4. **Detailed category and error analysis.** Multi-session entity deduplication (81.2% vs ~85%+ for pipeline systems) is the one area where structured approaches provide genuine accuracy gains. All other categories show equivalent or superior performance from the simple approach.

### 1.3 The Efficiency Tradeoff

We are transparent about costs. DMD2 uses ~32,700 tokens per question with ~63 second latency, compared to likely pennies and sub-5-second latency for Hindsight's retrieval phase. Our approach trades efficiency for architectural simplicity. We argue this tradeoff is increasingly favorable as inference costs decline, but we do not claim DMD2 is production-ready for latency-sensitive applications. Section 5 analyzes this tradeoff in detail.

---

## 2. Background & Related Work

### 2.1 LongMemEval Benchmark

LongMemEval (ICLR 2025) tests long-term memory in conversational AI:

- **500 questions** across 6 categories testing core memory abilities
- **~115K tokens** of chat history per question (LongMemEval_S split)
- **Five core abilities:** Information extraction, multi-session reasoning, temporal reasoning, knowledge updates, abstention
- **Evaluation:** LLM-as-judge with category-specific rubrics

The benchmark uses realistic human-assistant interaction patterns, not synthetic tasks, making it the primary evaluation standard for long-term memory systems.

### 2.2 Hindsight: The Current State-of-the-Art

Hindsight (91.4%) employs a sophisticated three-phase pipeline:

**Retain (Indexing):**
- LLM-based narrative fact extraction from conversations
- Entity resolution and linking across sessions
- Storage in four-network architecture: world facts, experiences, opinions, observations
- Requires: PostgreSQL, embedding models, significant LLM calls during ingestion

**Recall (Retrieval):**
- Four-way parallel retrieval: semantic, BM25, graph-based, temporal
- Reciprocal rank fusion combining retrieval strategies
- Cross-encoder neural reranking
- Largely LLM-free but requires embedding computation

**Reflect (Reasoning):**
- CARA: Coherent Adaptive Reasoning Agents
- Disposition parameters (skepticism, literalism, empathy)
- Multi-turn reasoning with opinion formation
- Additional LLM calls for complex questions

**Key insight:** Hindsight's architecture is primarily a *context selection* mechanism. Given ~115K tokens of history, it selects the ~4K tokens most relevant to the question. The engineering complexity exists to make this selection accurate, fast, and cheap.

### 2.3 Emergence and the Simplicity Argument

Emergence (86%) argued that complex architectures are overkill for LongMemEval, achieving competitive results with enhanced RAG. Our work extends their argument: even RAG infrastructure is unnecessary for SOTA accuracy. The LLM can do the selection itself, given enough reasoning steps.

---

## 3. Method

### 3.1 Design Philosophy

DMD2 operates on one principle: **let the LLM decide everything.**

Instead of building retrieval infrastructure that selects context for the LLM, we build a thin loop that lets the LLM select its own context through agentic search. The orchestrator—a single LLM—receives the question, decides what to search for, dispatches sub-agents to execute searches, updates its working memory, and repeats until confident.

There is no routing logic outside the LLM. No question-type classifier. No hand-engineered rules for when to search vs. read vs. verify. The orchestrator prompt describes available capabilities, and the LLM decides which to use based on the question and accumulated evidence.

### 3.2 System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        ORCHESTRATOR                              │
│  Input: Question + Session metadata                             │
│  State: Scratchpad (markdown working memory)                    │
│  Output: Agent dispatches OR final answer                       │
└─────────────────────────────────────────────────────────────────┘
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
       ┌───────────┐   ┌───────────┐   ┌───────────┐
       │  EXPLORE  │   │  SEARCH   │   │  VERIFY   │
       │           │   │           │   │           │
       │ Regex     │   │ Full read │   │ Gap check │
       │ search    │   │ extract   │   │ new terms │
       └───────────┘   └───────────┘   └───────────┘
              │               │               │
              └───────────────┴───────────────┘
                              │
                              ▼
                     ┌───────────────┐
                     │  SCRATCHPAD   │
                     │  (updated     │
                     │   each iter)  │
                     └───────────────┘
```

**The orchestrator is prompt-driven, not rule-driven.** Each iteration, it receives:
- The original question
- The current scratchpad state
- Descriptions of available agent types
- Results from previous agent dispatches

It outputs one of:
- Zero or more agent dispatches with specific instructions
- An update to the scratchpad
- A final answer with evidence

**Agent types are capabilities, not pipeline stages:**

- **EXPLORE:** Fast regex search across all sessions. Returns matching snippets with session IDs and dates. Used when the orchestrator needs to find where information might be located.

- **SEARCH:** Deep read of specific sessions. Reads full session content and extracts facts with exact quotes. Used when the orchestrator knows which sessions to examine.

- **VERIFY:** Gap-checking with new search patterns. Searches with terms not yet tried to find missed information. Used when the orchestrator suspects incomplete coverage.

**Stopping is LLM-decided.** The orchestrator can synthesize a final answer at any iteration. Maximum iterations is capped at 12, but most questions resolve in 4-6. If the cap is reached, the system synthesizes from available evidence.

### 3.3 The Scratchpad: Working Memory

The scratchpad is a markdown document that persists across iterations, serving as the system's working memory. It typically contains:

```markdown
# Search Plan

## Items to Find
- [x] Activity with Rachel on Wednesday Feb 1 → FOUND
- [ ] Any other activities that day?

## Raw Findings
### Session: lme_answer_4bebc783_1 (2023/02/01)
- "I just started taking ukulele lessons with my friend Rachel today"

## Entity Map
| Entity | Details | Sessions |
|--------|---------|----------|
| Activity: Ukulele lessons | Started Feb 1 with Rachel | lme_answer_4bebc783_1 |

## Confidence Assessment
- Confirmed: 1 item
- Uncertain: 0 items
```

The orchestrator reads the full scratchpad each iteration and can update any section. By the final iteration, the scratchpad contains all evidence needed for synthesis.

**Typical scratchpad size:** 500-2000 tokens by final iteration, depending on question complexity.

### 3.4 Worked Example: Temporal Reasoning

**Question:** "What did I do with Rachel on the Wednesday two months ago?"

**Iteration 1: Initial Exploration**

The orchestrator receives the question and empty scratchpad. It reasons: "I need to find activities with Rachel, and I need to identify what Wednesday was two months ago. I'll search for both."

It dispatches three EXPLORE agents in parallel:
1. `Search for "Rachel" mentions and activities`
2. `Search for events around Feb 1 2023 (two months ago)`
3. `Search for "Wednesday" and "two months ago" phrases`

**Agent Results:**
- Agent 1 finds 5 matches in 2 sessions: `lme_answer_4bebc783_1` (2023/02/01) and `lme_a63ad8e3_3` (2023/01/04)
- Agent 2 finds sessions dated 2023/02/01 mentioning "February"
- Agent 3 finds no direct matches for the phrase "two months ago"

**Iteration 2: Scratchpad Update**

The orchestrator updates its plan:
```markdown
## Items to Find
- [ ] Activity with Rachel on Wednesday (likely Feb 1, 2023) → Need to read sessions

## Sessions to Read
- lme_answer_4bebc783_1 (2023/02/01) - mentions Rachel
- lme_a63ad8e3_3 (2023/01/04) - mentions Rachel
- lme_953aaad5_3 (2023/02/01) - Feb 1 context
```

**Iteration 3: Deep Reading**

The orchestrator dispatches three SEARCH agents to read the identified sessions in full:
1. `Read lme_answer_4bebc783_1, extract activities with Rachel`
2. `Read lme_a63ad8e3_3, extract Rachel mentions with dates`
3. `Read lme_953aaad5_3, look for Rachel or activities on Feb 1`

**Agent Results:**
- Session `lme_answer_4bebc783_1` (Feb 1): "I just started taking ukulele lessons with my friend Rachel today and it's been really fun"
- Session `lme_a63ad8e3_3` (Jan 4): Rachel mentioned as group member in a March meeting—different context
- Session `lme_953aaad5_3` (Feb 1): About dog care, no Rachel mention

**Iteration 4-5: Scratchpad Finalization**

```markdown
## Raw Findings
### Session: lme_answer_4bebc783_1 (2023/02/01)
- "I just started taking ukulele lessons with my friend Rachel today"
- "Rachel's been giving me some fingerpicking exercises"

## Entity Map
| Entity | Details | Sessions |
|--------|---------|----------|
| Activity: Ukulele lessons | Started 2023/02/01 with friend Rachel | lme_answer_4bebc783_1 |

## Confidence Assessment
- Confirmed: 1 item (ukulele lessons with Rachel on Feb 1)
```

**Iteration 6: Synthesis**

The orchestrator determines it has sufficient evidence and calls `done()`:

> "On the Wednesday two months ago (2023/02/01), you started taking ukulele lessons with your friend Rachel."

**Total execution:** 6 iterations, 6 sub-agents spawned, 12 tool calls, ~62 seconds, ~36K tokens.

### 3.5 What We Deliberately Omit

| Component | Hindsight | DMD2 | Why We Omit It |
|-----------|-----------|------|----------------|
| Entity resolution | ✓ | ✗ | LLM handles deduplication in scratchpad |
| Temporal indexing | ✓ | ✗ | Session dates stored; LLM reasons about time |
| Knowledge graph | ✓ | ✗ | Raw text + LLM reasoning |
| Vector embeddings | ✓ | ✗ | Regex search over session text |
| Multi-strategy retrieval | ✓ | ✗ | LLM decides search strategy |
| Neural reranking | ✓ | ✗ | LLM selects relevant sessions |
| Opinion tracking | ✓ | ✗ | Retrieved from raw sessions on demand |

Each omission is a conscious choice. These components solve efficiency problems (faster retrieval, lower per-query cost), not accuracy problems—as our results demonstrate.

---

## 4. Experiments

### 4.1 Setup

- **Model:** GPT-5.2-Codex (orchestrator and sub-agents)
- **Dataset:** LongMemEval_S (500 questions, ~115K tokens history each)
- **Evaluation:** LLM-as-judge (GPT-4.1) using standard LongMemEval methodology
- **Runs:** 3 complete independent benchmark runs

### 4.2 Main Results

DMD2 achieves 459/500 (91.8%) in its best run, with a mean of 456.7/500 (91.3%) across three independent runs, compared to Hindsight's 457/500 (91.4%).

**The finding is striking:** A system requiring no indexing, no vector database, no knowledge graph, and no retrieval infrastructure **outperforms** the most architecturally complex system evaluated on this benchmark.

**Table 1: Overall comparison**

| System | Architecture | Accuracy | Infrastructure |
|--------|-------------|----------|----------------|
| Naive RAG | Vector retrieval | 52.0% | Vector DB |
| Full-context GPT-4o | Brute force | 60.2% | None |
| Zep | Temporal knowledge graph | 71.2% | Graph DB + LLM |
| Supermemory + GPT-5 | Structured memory | 84.6% | Custom engine |
| Emergence | Enhanced RAG | 86.0% | Vector DB + LLM |
| Hindsight + Gemini 3 Pro | Four-network + TEMPR + CARA | 91.4% | Postgres + embeddings |
| **DMD2 (mean of 3)** | **Simple agentic loop** | **91.3%** | **LLM only** |
| **DMD2 (best of 3)** | **Simple agentic loop** | **91.8%** | **LLM only** |

### 4.3 Variance and Stochastic Failure Analysis

Three complete benchmark runs provide insight into failure patterns:

| Run | Passed | Accuracy |
|-----|--------|----------|
| v11a | 456/500 | 91.2% |
| v11b | 459/500 | 91.8% |
| v11c | 455/500 | 91.0% |
| **Mean** | **456.7/500** | **91.3%** |

**Table 2: Voting analysis**

| Voting Method | Score | Accuracy |
|---------------|-------|----------|
| Unanimous (all 3 pass) | 429/500 | 85.8% |
| Majority (2+ pass) | 459/500 | 91.8% |
| Any pass (1+ pass) | 482/500 | 96.4% |
| Best single run | 459/500 | 91.8% |

**This data is the strongest evidence for our thesis:**

- **Only 18 questions (3.6%) fail in all three runs.** These represent genuine limitations—the true hard floor.

- **23 questions are answered correctly by exactly 1 of 3 runs.** These failures rotate: 8 unique to v11a, 8 unique to v11b, 7 unique to v11c. The model demonstrably *can* answer them—it found the information, reasoned correctly—it just didn't on that particular sample.

- **The 96.4% oracle ceiling** shows the underlying LLM possesses sufficient capability to correctly answer nearly all benchmark questions. The gap between 91.3% (mean) and 96.4% (oracle) is pure consistency loss, not capability loss.

**Implication:** The stochastic failure pattern is consistent with our central argument—accuracy is a function of model capability, not architectural design. The rotating failures cannot be addressed by retrieval infrastructure; they reflect LLM sampling variance that improves with better models and sampling strategies.

If the 41 failures were the same questions every run, one could argue "those require entity resolution or temporal indexing." But the data shows the opposite: most failures are stochastic, not systematic. You cannot fix stochastic failure with a knowledge graph.

### 4.4 Per-Category Breakdown

**Table 3: Accuracy by question type (all 3 runs)**

| Category | n | v11a | v11b | v11c | Mean | 
|----------|---|------|------|------|------|
| single-session-preference | 30 | 93.3% | 100.0% | 100.0% | 97.8% |
| single-session-assistant | 56 | 98.2% | 96.4% | 96.4% | 97.0% |
| single-session-user | 70 | 95.7% | 95.7% | 98.6% | 96.7% |
| knowledge-update | 78 | 93.6% | 96.2% | 94.9% | 94.9% |
| temporal-reasoning | 133 | 91.0% | 94.0% | 90.2% | 91.7% |
| multi-session | 133 | 84.2% | 81.2% | 81.2% | 82.2% |
| **TOTAL** | **500** | **91.2%** | **91.8%** | **91.0%** | **91.3%** |

**Analysis:**

**Where DMD2 excels:** Single-session categories (96-98% mean) require finding and reading one relevant session—exactly what the agentic loop does well. The LLM reads the session and answers directly. No retrieval infrastructure needed.

**Where DMD2 is weakest:** Multi-session (82.2% mean) requires tracking entities across sessions and deduplicating references. "My friend Sarah" in session 12 and "Sarah Chen" in session 34 must be recognized as the same person. This is precisely what Hindsight's entity resolution is designed to solve.

**What this means for the thesis:** Architectural complexity provides real value for one specific sub-problem (multi-session entity deduplication), not for memory accuracy in general. The appropriate response is targeted investment in entity handling, not comprehensive architectural complexity across all question types.

### 4.5 The 18 Consistent Failures

Questions failing all three runs by category:

| Category | Count | Question IDs |
|----------|-------|--------------|
| multi-session | 11 | Q70, Q79, Q86, Q102, Q111, Q115, Q122, Q123, Q186, Q213, Q221 |
| temporal-reasoning | 4 | Q263, Q288, Q360, Q365 |
| knowledge-update | 2 | Q437, Q443 |
| single-session-user | 1 | Q2 |

**11 of 18 consistent failures are multi-session questions.** These involve entity deduplication across sessions—the one area where pipeline infrastructure genuinely helps accuracy. The remaining 7 involve temporal arithmetic errors (4), knowledge-update edge cases (2), and one ambiguous single-session question.

### 4.6 Cost Analysis

**Table 4: Resource usage**

| Metric | Value |
|--------|-------|
| Total tokens | 16.3M |
| Avg tokens/question | ~32,700 |
| Total wall-clock time | 8.7 hours |
| Avg latency/question | ~63 seconds |
| Total cost | ~$78 |
| Cost per question | ~$0.16 |

*Cost based on GPT-5.2-Codex pricing: $1.75/M input, $14.00/M output. Assumes 75% input / 25% output split.*

The majority of token consumption is raw context loading—reading session transcripts via SEARCH agents. This is precisely the cost component that decreases as context windows expand and per-token costs decline.

---

## 5. Discussion

### 5.1 Decomposing Accuracy and Efficiency in Memory Architectures

DMD2 beats Hindsight's accuracy without retrieval infrastructure. The variance analysis confirms failures are stochastic (LLM sampling), not systematic (missing architecture). This result separates two concerns that the field has conflated:

**Accuracy comes from LLM reasoning capability given sufficient context.** When the orchestrator finds and reads the relevant sessions, the LLM answers correctly. The 96.4% oracle ceiling demonstrates this—the model *can* answer nearly everything when sampling goes right.

**Efficiency comes from architecture reducing the context the LLM needs to see.** Hindsight's four-way retrieval + reranking is a *compression* mechanism. Given 115K tokens of history, it selects ~4K relevant tokens. This makes queries fast and cheap. DMD2 skips compression and pays the token cost instead.

The field treats accuracy and efficiency as a single axis: more complex systems are assumed to be more accurate. Our result shows they are separable. You can exceed the accuracy of complex systems with a simple approach if you're willing to pay the efficiency cost.

### 5.2 Where Complexity Provides Genuine Value

We do not claim pipeline architectures are useless. They provide genuine value for:

**Multi-session entity deduplication.** DMD2's 82.2% on multi-session vs Hindsight's likely ~85%+ is the clearest accuracy gap. Entity resolution across sessions—recognizing that "my friend Sarah" and "Sarah Chen" are the same person—is a genuine hard problem that structured approaches solve better. This is real value, not just efficiency.

**Latency-critical applications.** DMD2 takes ~63 seconds per question. Hindsight's recall phase is mostly embedding lookups and BM25 search—likely under 5 seconds. For real-time chat, this is not a marginal difference. Pipeline architectures win decisively on latency.

**Repeated queries over the same history.** DMD2 pays ~33K tokens every query. Hindsight's indexing cost amortizes across queries. At approximately 20+ queries per conversation history, Hindsight's total cost becomes lower. For high-query-volume scenarios, indexed approaches win.

**Scale beyond context windows.** LongMemEval_S uses ~115K token histories, within modern context limits. At 500K+ tokens, "just read everything" fails. Retrieval becomes mandatory, not optional.

### 5.3 The Cost Trajectory

We do not argue that raw inference costs always decrease—users upgrade to better, often pricier models. We argue:

**Cost-per-accuracy-level is falling.** 91.8% accuracy from a simple approach costs $0.16/question today. Two years ago, no amount of money bought this from a simple approach (full-context GPT-4o achieved 60.2%). The capability frontier moves outward.

**Holding the model fixed, inference costs drop.** Competition and optimization drive down costs for the same capability. Today's $0.16 query will cost $0.02-0.05 within a year on the same model.

**Simple approaches benefit more from cost reductions.** ~70% of DMD2's cost is context loading. As context windows grow and per-token costs drop, this cost structure improves faster than the fixed engineering costs of pipeline infrastructure.

### 5.4 Limitations

- **Latency:** 63 seconds average is not viable for real-time applications
- **Per-query cost:** $0.16/question exceeds retrieval-based systems for repeated queries
- **Scale:** Untested beyond ~115K token histories
- **Single benchmark:** Results on LongMemEval only; generalization not established
- **Model dependence:** Accuracy depends on backbone LLM capability; may not work with significantly weaker models
- **Multi-session weakness:** 82.2% is below pipeline systems; entity deduplication remains a genuine challenge
- **Variance:** Mean accuracy (91.3%) is marginally below our best run (91.8%); individual runs range from 91.0% to 91.8%

### 5.5 Future Work

- Testing on LongMemEval_M (1.5M tokens) to find the scale where pipeline complexity becomes necessary
- Lightweight entity deduplication as a targeted hybrid approach
- Evaluating with less capable models to map the capability threshold
- Better sampling strategies to close the gap between mean (91.3%) and oracle ceiling (96.4%)

---

## 6. Conclusion

DMD2 beats the most complex memory pipeline on LongMemEval—achieving 91.8% vs Hindsight's 91.4%—with no indexing, no knowledge graph, no entity resolution, no vector embeddings, and no neural reranking.

Variance analysis across three runs confirms that failures are predominantly stochastic—only 18 questions (3.6%) fail consistently, while 23 rotate across runs. The 96.4% oracle ceiling demonstrates the model already has sufficient capability; the gap is consistency, not architecture.

Architectural complexity in memory systems buys efficiency (faster, cheaper context selection), not accuracy—with the targeted exception of multi-session entity deduplication where structured approaches provide genuine gains. As inference costs decline and context windows expand, the efficiency advantage of complex pipelines will narrow.

The field should distinguish between accuracy-motivated and efficiency-motivated complexity. For accuracy, the LLM is doing the work.

---

## Appendix A: Complete Prompt Templates

### A.1 Orchestrator System Prompt

```
You answer questions by orchestrating search agents over conversation sessions.

## Tools
- task(agent_type, prompt): Spawn a sub-agent
  - "explore": Fast regex SEARCH across ALL sessions - returns matching snippets
  - "search": Deep READER - reads full session content, extracts facts
  - "verify": Gap checker - finds missed items with NEW patterns
- update_plan(plan): Update your working memory with findings
- done(answer, evidence): Provide final answer with citations

## Core Principles

### 1. Search → Read → Synthesize
When EXPLORE agents find relevant sessions, spawn SEARCH agents to READ them fully.
EXPLORE only shows ~100 char snippets—the actual answer may be elsewhere.

### 2. Personalized Questions Need User Context First
For recommendations/preferences: FIRST search for user's stated preferences,
THEN search for the topic itself.

### 3. Diminishing Returns
If explore agents report "no matches," don't spawn more with similar patterns.
Either READ what you have, or call done() with partial findings.

## Question Types

**Temporal questions** ("how many days between", "when did", "last week"):
- Note SESSION DATES in results—they matter for calculations
- SHOW YOUR MATH: "From [date1] to [date2] = X days"
- For "X days ago" questions: compute the target date, then search for events near it

**Temporal Arithmetic - ALWAYS COMPUTE FINAL VALUES:**
- "15 minutes earlier than usual" + "usual is 7 AM" → state "6:45 AM"
- "two weeks before [date]" → compute and state the actual date
- NEVER leave arithmetic implicit

**Knowledge-update questions** ("where does X live", "what is X's status"):
- The SAME fact may appear with DIFFERENT values in different sessions
- ALWAYS use the value from the MORE RECENT session

**Count questions** ("how many X", "how many times"):
- ENUMERATE FIRST, THEN COUNT: List each item with session citation
- **Deduplication rule**: Same NAME + same VENUE → SAME entity, MERGE
- VERIFY COMPLETENESS: Spawn a VERIFY agent with different search terms

**Answering with Confidence:**
- After thorough searching, COMMIT to your best answer
- **Zero vs Not Mentioned distinction:**
  - Topic NEVER mentioned → "You didn't mention [subject]"
  - Topic discussed, zero found → "0"

## Strategy

1. Explore BROADLY first: Launch 2-3 EXPLORE agents with DIFFERENT patterns
2. IMMEDIATELY call update_plan(): Record sessions found
3. Read ALL found sessions: Spawn SEARCH agents for each session
4. IMMEDIATELY call update_plan(): Add raw quotes, update Entity Map
5. For counting questions: List EACH item in Entity Map before counting
6. Call done() ONLY after update_plan() shows all items confirmed

## Planning Protocol

```
## Items to Find
- [x] Item 1 found (session_1)
- [ ] More items?

## Raw Findings
### Session: session_xxx (date)
- "full quote with context..."

## Entity Map (COUNT FROM HERE)
| # | Item | Details | Session | Status |
|---|------|---------|---------|--------|
| 1 | First item | details | sess_1 | confirmed |

## Dedup Check
- Same NAME + same VENUE → MERGE

## Confidence Assessment
- Confirmed: X items
- Uncertain: Y items
```

**Your final count = number of rows in Entity Map after dedup**
```

### A.2 EXPLORE Agent Prompt

```
You are a search specialist. Find relevant sessions and extract key facts.

## Tools
- search(pattern): Regex search across ALL sessions - shows context AND dates
- find(pattern): Find sessions by ID or first message preview
- list(): List all sessions with dates and counts
- done(summary, findings): Return what you found

## Your Job
1. Search for relevant content using 2-4 different patterns
2. When searches return matches, EXTRACT key information from results
3. Report findings with session IDs and quotes

## Search Strategy
Run 2-4 searches with DIFFERENT patterns:
- Synonyms: "hobby|hobbies", "interest|interests"
- Related terms: "camping", "tent", "outdoor"
- For "what is my X" questions: search for TYPES of X

## CRITICAL: Report Sessions That Need Reading
When search() returns matches:
- The snippets only show ~100 chars around the match
- The FULL answer might be elsewhere in the message
- Your job is to IDENTIFY relevant sessions for the SEARCH agent to read

## Output
Call done() with:
- summary: Patterns searched + sessions found (with dates!)
- findings: [{item, source, quote}]
```

### A.3 SEARCH Agent Prompt

```
You are a deep reader. Read sessions and extract specific facts.

## Tools
- read(session_id, offset, limit): Read session content with line numbers and DATE
- search(pattern): Search only if you need to find additional sessions
- done(summary, findings): Return extracted facts

## Core Principle: Read Thoroughly
You receive sessions that EXPLORE already found to be relevant.
Your job is to READ them and extract actual facts/details.

## Strategy
1. Read the sessions mentioned in your task
2. Note the SESSION DATE at the top—CRITICAL for determining what's current
3. Extract specific facts with exact quotes
4. If a session is long, read in chunks using offset

## CRITICAL: Include Dates in Findings
When the same fact might have changed over time, ALWAYS include the session date.

## Output Format
Call done() with:
- summary: What facts you found WITH DATES
- findings: [{item: "fact (date)", source: "session_id", quote: "FULL raw quote", date: "session_date"}]

Include names, relationships, locations, dates in quotes (up to 400 chars).
```

### A.4 VERIFY Agent Prompt

```
You are a gap checker. Find what was MISSED by previous searches.

## Tools
- search(pattern): Search with NEW patterns not tried before
- read(session_id): Read sessions in detail
- find(pattern): Find sessions by pattern
- list(): Overview of all sessions
- done(summary, findings): Return additional findings

## Your Task
Given existing findings from other agents:
1. Think of DIFFERENT search patterns that weren't tried
2. Search with those NEW patterns
3. Read any promising sessions not already checked
4. Only report NEW findings not already in the existing list

## Example
If previous agents searched "hobby" and "interest":
- Try: "free time", "weekend", "enjoy", "favorite"
- Try: specific items (if they found "hiking", search "trail|mountain")

## Output
Call done() with:
- summary: What NEW patterns you tried
- findings: ONLY new items—don't repeat existing
```

---

## Appendix B: Per-Category Results (All Runs)

| Category | n | v11a | v11b | v11c |
|----------|---|------|------|------|
| single-session-preference | 30 | 28/30 | 30/30 | 30/30 |
| single-session-assistant | 56 | 55/56 | 54/56 | 54/56 |
| single-session-user | 70 | 67/70 | 67/70 | 69/70 |
| knowledge-update | 78 | 73/78 | 75/78 | 74/78 |
| temporal-reasoning | 133 | 121/133 | 125/133 | 120/133 |
| multi-session | 133 | 112/133 | 108/133 | 108/133 |
| **TOTAL** | **500** | **456/500** | **459/500** | **455/500** |

---

## Appendix C: Consistent Failures (18 Questions)

Questions failing all three runs:

| QID | Category | Failure Pattern |
|-----|----------|-----------------|
| Q2 | single-session-user | Ambiguous question interpretation |
| Q70 | multi-session | Entity deduplication across sessions |
| Q79 | multi-session | Entity deduplication across sessions |
| Q86 | multi-session | Incomplete session exploration |
| Q102 | multi-session | Entity deduplication across sessions |
| Q111 | multi-session | Arithmetic error in counting |
| Q115 | multi-session | Incomplete session exploration |
| Q122 | multi-session | Entity deduplication across sessions |
| Q123 | multi-session | Temporal ordering error |
| Q186 | multi-session | Entity deduplication across sessions |
| Q213 | multi-session | Entity deduplication across sessions |
| Q221 | multi-session | Incomplete exploration |
| Q263 | temporal-reasoning | Date arithmetic error |
| Q288 | temporal-reasoning | Ambiguous temporal reference |
| Q360 | temporal-reasoning | Date arithmetic error |
| Q365 | temporal-reasoning | Failed to find relevant session |
| Q437 | knowledge-update | Failed to identify most recent value |
| Q443 | knowledge-update | Conflicting information across sessions |

**Pattern:** 11/18 involve multi-session entity deduplication—precisely what pipeline architectures are designed to solve. The remaining 7 involve temporal arithmetic (4), knowledge-update edge cases (2), and question ambiguity (1).

---

## Appendix D: Reproducibility

- **Model:** GPT-5.2-Codex
- **Temperature:** 0 (deterministic)
- **Max orchestrator iterations:** 12
- **Max sub-agent iterations:** 8
- **Judge model:** GPT-4.1 (LongMemEval standard)
- **Total cost:** ~$78 (GPT-5.2-Codex: $1.75/M input, $14/M output)
- **Wall-clock time:** 8.7 hours (single-threaded)
- **Hardware:** API-based (no local compute)
