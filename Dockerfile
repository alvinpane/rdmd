# DMD2 Benchmark Runner
FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY *.py ./
COPY data/longmemeval_50.json ./data/
COPY data/longmemeval_100.json ./data/
COPY data/longmemeval_500.json ./data/

# Create directories for outputs
RUN mkdir -p data/benchmark_logs data/benchmark_traces data/benchmark_results data/benchmark_stores

# Default command
ENTRYPOINT ["python", "run_benchmark.py"]
CMD ["--questions", "50"]
