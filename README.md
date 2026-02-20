# RDMD — Recursive Dynamic Memory Discovery

A hybrid architecture that marries **DMD's iterative strategic reasoning** with **RLM's code-based execution**, adding an engine-enforced **life-credits survival signal** to drive efficient, grounded information retrieval.

## Architecture

RDMD uses a **dual-model control plane**:

- **Orchestrator** (prose): reads the current state, reasons about what's missing, outputs a strategic plan. Sees a cost table, last cycle's burn rate, and projected runway to make budget-aware decisions.
- **Codegen** (Python): translates the orchestrator's plan into executable Python that runs in a sandboxed REPL with access to search, read, LLM extraction, and entity management tools.

The execution follows a **fixed 6-phase template**:
1. **Phase 1** — Setup (initialize state)
2. **Phase 2** — Targeted exploration (search + read + extract)
3. **Phase 3** — Follow leads / recovery (chase uncertain entities)
4. **Phase 4** — Broad safety net (sweep unsearched sessions) *[planned]*
5. **Phase 5** — Programmatic stop check *[planned]*
6. **Phase 6** — Synthesis (final answer from confirmed evidence)

### Life Credits (Survival Signal)

Every action costs credits. Credits are only earned back through **engine-verified progress** (validated evidence with exact line numbers matching canonical session text). If credits hit zero, the run dies immediately. Wrong or unsupported final answers are also fatal.

The orchestrator sees:
- A **cost table** (search=2/cycle flat, read=3, llm_query=8, llm_batch=6+N, etc.)
- **Last cycle's total spend**
- **Projected runway** (remaining credits / last cycle burn rate)

This produces measurable behavioral changes: the orchestrator explicitly reasons about which actions to take based on remaining budget.

## Key Files

### Core RDMD (the marriage)
| File | Purpose |
|------|---------|
| `iterative_template.py` | Main loop controller — phase contract, cycle management, life credit enforcement |
| `strategy_orchestrator.py` | Orchestrator model — strategic planning with cost awareness |
| `codegen_executor.py` | Codegen model — translates plans to executable Python |
| `rlm_runtime.py` | Sandboxed REPL — executes generated code with safety checks |
| `rlm_tools_bridge.py` | Tool wrappers — search, read, LLM calls, entity updates with credit charging |
| `state_model.py` | Data model — Entity, Evidence, RunState with life credit fields |
| `state_ops.py` | State operations — entity map updates, state summary rendering |
| `life_credits.py` | Credit economy — spend/mint/validate with hard budget enforcement |
| `trace_schema.py` | Trace events — structured JSONL logging for all operations |
| `trace_recorder.py` | Trace recorder — writes events, prompts, code artifacts, state snapshots |

### Original DMD (inherited)
| File | Purpose |
|------|---------|
| `orchestrator_v2.py` | Original DMD orchestrator (prose-based dispatch) |
| `subagent_v2.py` | Original DMD sub-agent (single-session extraction) |
| `tools_v2.py` | Original DMD tools (search, read, find, list) |
| `store.py` | Artifact store — session JSONL management |
| `llm.py` | OpenAI API wrapper with retry logic |
| `prompts_v3.py` | Original DMD prompts |

### Benchmarking
| File | Purpose |
|------|---------|
| `run_benchmark_rdmd.py` | RDMD benchmark runner — parallel questions, LLM-as-judge |
| `run_benchmark.py` | Original DMD benchmark runner |
| `evaluation.py` | LongMemEval evaluation harness |

## Setup

```bash
# Python 3.11 required
pip install openai httpx

# Set your API key
export OPENAI_API_KEY=sk-...

# Data: place LongMemEval dataset at data/longmemeval_500.json
# Sessions: place ingested session JSONL files in data/sessions/
```

## Running a Benchmark

```bash
# Run RDMD on specific question indices
RDMD_LIFE_CREDITS=350 python3.11 run_benchmark_rdmd.py \
  --dataset data/longmemeval_500.json \
  --indices 2,39,72,77,79 \
  --max-cycles 4 \
  --max-concurrent-questions 2 \
  --orch-model gpt-5.2-codex \
  --codegen-model gpt-5.2-codex \
  --sub-model gpt-5.2-codex

# Run on full dataset (S-mode)
RDMD_LIFE_CREDITS=600 python3.11 run_benchmark_rdmd.py \
  --dataset data/longmemeval_s_cleaned.json \
  --max-cycles 4 \
  --max-concurrent-questions 4
```

### Key Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `RDMD_LIFE_CREDITS` | Starting life credits (env var) | 200 |
| `--max-cycles` | Maximum iteration cycles per question | 6 |
| `--max-concurrent-questions` | Parallel question execution | 1 |
| `--indices` | Comma-separated question indices to run | all |
| `--orch-model` | Orchestrator model name | gpt-4.1 |
| `--codegen-model` | Codegen model name | gpt-4.1 |
| `--sub-model` | Sub-call extraction model name | gpt-4.1-mini |

### Output

- **Results JSON**: `data/rdmd_benchmark_results/rdmd_s_YYYYMMDD_HHMMSS.json`
- **Traces**: `data/rdmd_benchmark_traces/rdmd_s_YYYYMMDD_HHMMSS/qN/rdmd-XXXX/`
  - `trace_events.jsonl` — full event log
  - `prompts/` — orchestrator and codegen inputs/outputs per step
  - `code/` — generated Python per step
  - `state_snapshots/` — RunState at each checkpoint
  - `summary.json` — run metrics

## Experiment Results (Life Credits Ablation)

All on 5 "always-failing" questions, 5 trials each (25 answers per condition):

| Condition | Overall | Notes |
|-----------|---------|-------|
| 600cr, no cost awareness | 36% | Baseline with generous budget |
| 350cr, no cost awareness | 20% | Tighter budget hurts without adaptation |
| 350cr, cost-aware orchestrator | 28% | Cost table + runway in prompts; model explicitly reasons about budget |

Key finding: giving the orchestrator actionable cost information (what things cost, last cycle burn, projected runway) produces measurable behavioral changes — it references costs in planning, prefers cheap actions when low on credits, and constrains scope based on remaining runway.

## Trace Analysis

Every run produces detailed traces. To inspect:

```bash
# View orchestrator reasoning for a specific step
cat data/rdmd_benchmark_traces/.../prompts/step_7_orchestrator_output.txt

# Search for cost-aware behavior across traces
rg -i 'credit|runway|conserve|cheap' data/rdmd_benchmark_traces/.../prompts/*orchestrator_output.txt

# Check life credit stats in results
python3.11 -c "
import json
d = json.load(open('data/rdmd_benchmark_results/rdmd_s_YYYYMMDD_HHMMSS.json'))
for r in d['results']:
    life = r['rdmd']['metrics']['life']
    print(f'Q{r[\"idx\"]}: spent={life[\"spent\"]} earned={life[\"earned\"]} remaining={life[\"remaining\"]} died={life[\"died\"]}')"
```
