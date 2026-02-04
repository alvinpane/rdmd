# DMD2 Demo Frontend

Interactive demo for showcasing DMD2's memory retrieval capabilities on LongMemEval benchmarks.

## Quick Start

```bash
# From DMD2 directory
cd /home/ec2-user/DMD2

# Load environment variables
export $(cat .env | xargs)

# Start the server
python3 demo/server.py
```

Server runs on `http://localhost:8000`

## Access

### Local (on EC2)
```
http://localhost:8000
```

### Remote (via SSH tunnel)
```bash
# From your local machine
ssh -i /path/to/your-key.pem -L 8000:localhost:8000 ec2-user@<EC2_IP>

# Then open in browser
http://localhost:8000
```

## Presentation Flow

1. **Logo** - OutRival branding
2. **Stats** - 96.4% LongMemEval-S, 84.0% LongMemEval-M
3. **LongMemEval** - Benchmark explanation (500 sessions, 1.5M tokens ≈ 50 years of texts)
4. **DMD2** - How it works (agentic loop, no indexing)
5. **Question Selection** - Pick a demo question
6. **Live Demo** - Watch the agent work in real-time

## Demo Questions

Pre-loaded questions from LongMemEval-M benchmark:

| ID | Type | Question | Difficulty |
|----|------|----------|------------|
| Q60 | single-session | "What is the name of the playlist I created on Spotify?" | Easy (~40s) |
| Q126-133 | multi-session | Various multi-step questions | Medium (~45s) |

## Setup (One-time)

The demo data is pre-ingested. To add new questions:

```bash
python3 demo/setup_demo.py
```

## Files

- `server.py` - FastAPI backend with WebSocket streaming
- `index.html` - Self-contained frontend (HTML/CSS/JS)
- `demo_data/` - Pre-ingested session stores for demo questions
- `start.sh` - Convenience script to start server

## Architecture

```
Browser (index.html)
    │
    ├── HTTP GET /api/questions - List available questions
    ├── WebSocket /ws/run/{qid} - Stream agent execution
    │       │
    │       ├── trace events (iterations, tool calls)
    │       ├── plan updates (scratchpad)
    │       └── final result
    │
Server (server.py)
    │
    └── orchestrator_v2.py - DMD2 agent with event callbacks
```
