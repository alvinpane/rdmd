# DMD2

Minimal agent harness with a search→open→expand loop over indexed session files.

## Layout
- `data/sessions/` JSONL sessions (one per file)
- `data/manifest.json` index of sessions
- `data/outputs/` evaluation outputs

## Quick run/verify
- `pytest -q` (unit tests for store, tools, loop, adapter)
- `python eval_micro.py --limit 5 --allow-mock` (micro eval without OpenAI key)
- `python evaluation.py --dataset data/longmemeval_20.json --limit 5` (requires `OPENAI_API_KEY`)

## Notes
- The harness uses simple heuristics to derive search patterns and extract evidence.
- Answers always cite the session id when evidence is found.
