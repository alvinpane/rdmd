#!/bin/bash
# DMD2 Dockerized Benchmark Runner
#
# Usage:
#   ./run_docker_benchmark.sh           # Run 50 questions (default)
#   ./run_docker_benchmark.sh 20        # Run 20 questions
#   ./run_docker_benchmark.sh 50 logs   # Run and follow logs
#
# Monitor progress:
#   docker logs -f dmd2-benchmark
#
# Results will be in:
#   data/benchmark_logs/      - Log files
#   data/benchmark_traces/    - Detailed traces per question
#   data/benchmark_results/   - JSON results summary

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Load API key from .env
if [ -f .env ]; then
    export $(cat .env | xargs)
fi

if [ -z "$OPENAI_API_KEY" ]; then
    echo "Error: OPENAI_API_KEY not set"
    echo "Create a .env file with: OPENAI_API_KEY=sk-..."
    exit 1
fi

NUM_QUESTIONS=${1:-50}
FOLLOW_LOGS=${2:-""}

echo "=================================="
echo "DMD2 Benchmark Runner"
echo "=================================="
echo "Questions: $NUM_QUESTIONS"
echo ""

# Create output directories
mkdir -p data/benchmark_logs data/benchmark_traces data/benchmark_results data/benchmark_stores

# Build image
echo "Building Docker image..."
docker build -t dmd2-benchmark . --quiet

# Remove existing container if any
docker rm -f dmd2-benchmark 2>/dev/null || true

# Run benchmark
echo "Starting benchmark..."
echo ""

docker run -d \
    --name dmd2-benchmark \
    -e OPENAI_API_KEY="$OPENAI_API_KEY" \
    -v "$SCRIPT_DIR/data/benchmark_logs:/app/data/benchmark_logs" \
    -v "$SCRIPT_DIR/data/benchmark_traces:/app/data/benchmark_traces" \
    -v "$SCRIPT_DIR/data/benchmark_results:/app/data/benchmark_results" \
    -v "$SCRIPT_DIR/data/benchmark_stores:/app/data/benchmark_stores" \
    -v "$SCRIPT_DIR/data/longmemeval_50.json:/app/data/longmemeval_50.json:ro" \
    dmd2-benchmark \
    --questions "$NUM_QUESTIONS" --dataset data/longmemeval_50.json

echo "Container started: dmd2-benchmark"
echo ""
echo "To follow logs:"
echo "  docker logs -f dmd2-benchmark"
echo ""
echo "To check progress:"
echo "  docker logs dmd2-benchmark | tail -50"
echo ""
echo "Results will be in:"
echo "  data/benchmark_logs/"
echo "  data/benchmark_results/"
echo ""

if [ "$FOLLOW_LOGS" = "logs" ]; then
    echo "Following logs (Ctrl+C to stop)..."
    docker logs -f dmd2-benchmark
fi
