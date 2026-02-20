# CLAUDE.md — RDMD Project Context

## What This Is

RDMD (Recursive Dynamic Memory Discovery) is a hybrid architecture that combines:
- **DMD** (Dynamic Memory Discovery): iterative reasoning, entity tracking, strategic orchestration
- **RLM** (Recursive Language Models): code-based execution in a sandboxed Python REPL

The system answers questions about long conversation histories by iteratively searching, reading, extracting entities, and synthesizing answers — with an engine-enforced **life credits** budget that drives efficient behavior.

## Architecture Overview

**Dual-model control plane:**
- `strategy_orchestrator.py` — the "detective" that reasons in prose about what to search, read, and verify next. It sees a cost table, remaining credits, and projected runway.
- `codegen_executor.py` — translates the orchestrator's plan into Python code. Does NOT make strategic decisions. Just executes the plan efficiently.

**Main loop** (`iterative_template.py`):
- Cycles through Phase 2 (targeted search) and Phase 3 (follow leads) until entities are confirmed or credits run out
- Each cycle: render state → orchestrator plans → codegen writes Python → REPL executes → update entities → check stop criteria
- Phase 6 synthesizes a final answer from confirmed evidence

**Life credits** (`life_credits.py`):
- Every action costs credits (search=2/cycle flat, read=3, llm_query=8, llm_batch=6+N)
- Credits earned back only for engine-validated evidence (exact quote + line number matching canonical session text)
- Credits hitting 0 raises `LifeCreditsExhausted` which immediately terminates the run
- `RDMD_LIFE_CREDITS` env var sets starting budget (default 200)

## Key Design Decisions

1. **Orchestrator owns cost reasoning, codegen does not.** The orchestrator sees the cost table and runway and makes budget-aware plans. Codegen just executes. Giving codegen cost info caused it to second-guess the orchestrator and avoid necessary extraction steps.

2. **Search is flat-rate per cycle (2 credits, unlimited calls).** This encourages broad exploration without penalizing parallel search patterns. The expensive actions are read (3), llm_query (8), and llm_batch (6+N).

3. **Hard budget enforcement.** `life_credits.spend()` clamps at 0 and raises `LifeCreditsExhausted` (inherits from `BaseException` to escape the REPL's `except Exception` handler). No negative balances.

4. **Codegen follows the orchestrator's goal, not a whitelist.** The codegen prompt says "achieve the goal using the full workflow: search → read → extract → update_entities." It does NOT treat the orchestrator's constraints as a list of allowed tools.

5. **Traces are comprehensive.** Every orchestrator plan, codegen output, REPL execution, and state snapshot is saved. Trace analysis is the primary debugging tool.

## Common Tasks

### Run a benchmark
```bash
RDMD_LIFE_CREDITS=350 python3.11 run_benchmark_rdmd.py \
  --dataset data/longmemeval_500.json \
  --indices 2,39,72,77,79 \
  --max-cycles 4 \
  --orch-model gpt-5.2-codex \
  --codegen-model gpt-5.2-codex \
  --sub-model gpt-5.2-codex
```

### Analyze results
```bash
python3.11 -c "
import json; d=json.load(open('data/rdmd_benchmark_results/FILENAME.json'))
for r in d['results']:
    print(f'Q{r[\"idx\"]}: {\"PASS\" if r[\"passed\"] else \"FAIL\"} — {r[\"answer\"][:80]}')
"
```

### Check orchestrator behavior
```bash
rg -i 'credit|runway|conserve' data/rdmd_benchmark_traces/.../prompts/*orchestrator_output.txt
```

## Files You'll Edit Most

- `strategy_orchestrator.py` — orchestrator system prompt and cost table
- `codegen_executor.py` — codegen system prompt and API reference
- `iterative_template.py` — main loop, cycle management, life credit enforcement
- `life_credits.py` — credit costs, minting rules, evidence validation
- `state_ops.py` — state summary rendering (what the orchestrator sees)
- `rlm_tools_bridge.py` — tool wrappers with credit charging

## Known Issues

- **Q2 ("Where did I redeem a $5 coupon on coffee creamer?")** fails 0/5 across all conditions. This is a retrieval framing gap, not a budget issue.
- **Import statements in generated code**: `gpt-5.2-codex` sometimes generates `import` statements despite being told not to. The REPL's static validator catches and rejects these, wasting a retry.
- **Per-cycle cost tracking** resets at the start of each cycle in `iterative_template.py`. The first cycle shows "first cycle (no burn rate yet)" in the state summary.

## Environment

- Python 3.11
- Requires `OPENAI_API_KEY` environment variable
- CPU-only (no GPU needed)
- Dataset files are gitignored (large); place them in `data/` manually
