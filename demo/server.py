"""
DMD2 Demo Server - Real-time event streaming via orchestrator callbacks.
"""

import asyncio
import json
import sys
import uuid
import shutil
from pathlib import Path
from typing import Dict
import time

from fastapi import FastAPI, WebSocket, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

sys.path.insert(0, str(Path(__file__).parent.parent))

app = FastAPI(title="DMD2 Demo API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DEMO_DATA_DIR = Path(__file__).parent / "demo_data"
active_runs: Dict[str, dict] = {}
questions_meta = None


def load_questions():
    global questions_meta
    if questions_meta is None:
        meta_path = DEMO_DATA_DIR / "questions.json"
        if not meta_path.exists():
            raise RuntimeError("Run: python demo/setup_demo.py first")
        with open(meta_path) as f:
            questions_meta = json.load(f)
    return questions_meta


@app.get("/api/questions")
async def list_questions():
    return load_questions()


@app.get("/api/questions/{question_id}")
async def get_question(question_id: int):
    questions = load_questions()
    for q in questions:
        if q["id"] == question_id:
            return q
    raise HTTPException(status_code=404)


@app.post("/api/run/{question_id}")
async def start_run(question_id: int):
    questions = load_questions()
    q = next((q for q in questions if q["id"] == question_id), None)
    if not q:
        raise HTTPException(status_code=404)
    
    run_id = str(uuid.uuid4())[:8]
    active_runs[run_id] = {
        "run_id": run_id,
        "question_id": question_id,
        "question": q["question"],
        "expected_answer": q["answer"],
        "question_date": q.get("question_date"),
        "session_count": q["session_count"],
        "status": "pending",
    }
    return {"run_id": run_id}


@app.websocket("/ws/{run_id}")
async def websocket_endpoint(websocket: WebSocket, run_id: str):
    await websocket.accept()
    
    if run_id not in active_runs:
        await websocket.send_json({"error": "Run not found"})
        await websocket.close()
        return
    
    run = active_runs[run_id]
    
    await websocket.send_json({
        "type": "init",
        "total_sessions": run["session_count"],
    })
    
    if run["status"] == "pending":
        run["status"] = "running"
        await run_agent(run_id, websocket)
    
    await asyncio.sleep(1)


async def send(ws: WebSocket, msg: dict):
    try:
        await ws.send_json(msg)
    except:
        pass


async def run_agent(run_id: str, ws: WebSocket):
    """Run agent with real-time event streaming."""
    from store import ArtifactStore
    from llm import OpenAIChatModel
    from orchestrator_v2 import run_orchestrator
    
    run = active_runs[run_id]
    qid = run["question_id"]
    store_path = DEMO_DATA_DIR / f"q{qid}_store"
    trace_dir = f"/tmp/demo_traces/{run_id}"
    Path(trace_dir).mkdir(parents=True, exist_ok=True)
    
    # Event callback - sends orchestrator events to WebSocket
    async def on_event(event_type: str, data: dict):
        await send(ws, {"type": event_type, **data})
    
    try:
        store = ArtifactStore(str(store_path))
        llm = OpenAIChatModel()
        
        # Sub-agent LLM: set USE_CEREBRAS=1 for fast inference, or leave unset for default
        import os
        subagent_llm = None
        use_cerebras = os.getenv("USE_CEREBRAS", "0") == "1"
        
        if use_cerebras and os.getenv("CEREBRAS_API_KEY"):
            try:
                from llm import CerebrasLLM
                subagent_llm = CerebrasLLM(model="qwen-3-235b-a22b-instruct-2507")
                await send(ws, {"type": "system", "message": "Using Cerebras for sub-agents (10x faster)"})
            except Exception as e:
                await send(ws, {"type": "system", "message": f"Cerebras unavailable: {e}"})
        else:
            await send(ws, {"type": "system", "message": "Using default LLM for sub-agents"})
        
        start_time = time.time()
        result = await run_orchestrator(
            store=store,
            llm=llm,
            query=run["question"],
            enable_tracing=True,
            trace_output_dir=trace_dir,
            question_date=run.get("question_date"),
            event_callback=on_event,
            subagent_llm=subagent_llm,
        )
        duration = time.time() - start_time
        
        # Get results
        sessions_touched = []
        trace_files = list(Path(trace_dir).glob("orch-*.json"))
        if trace_files:
            with open(trace_files[0]) as f:
                trace = json.load(f)
            sessions_touched = trace.get("summary", {}).get("unique_sessions_touched", [])
        
        plan = ""
        plan_files = list(Path(trace_dir).glob("*_plan.md"))
        if plan_files:
            plan = plan_files[0].read_text()
        
        expected = run["expected_answer"].lower()
        actual = result.text.lower() if result.text else ""
        correct = expected in actual or any(
            word in actual for word in expected.split() if len(word) > 3
        )
        
        run["status"] = "complete"
        
        await send(ws, {
            "type": "complete",
            "answer": result.text,
            "expected": run["expected_answer"],
            "correct": correct,
            "iterations": result.iterations,
            "total_tokens": getattr(result, 'total_tokens', 0),
            "sessions_touched": sessions_touched,
            "duration_seconds": round(duration, 1),
            "plan": plan,
        })
        
    except Exception as e:
        run["status"] = "error"
        await send(ws, {"type": "error", "error": str(e)})
        import traceback
        traceback.print_exc()
    finally:
        shutil.rmtree(trace_dir, ignore_errors=True)


@app.get("/")
async def serve_frontend():
    return FileResponse(Path(__file__).parent / "index.html")


@app.get("/health")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    load_questions()
    uvicorn.run(app, host="0.0.0.0", port=8000)
