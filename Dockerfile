# DMD2 Benchmark Runner - SOTA Run
FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY *.py ./

# Copy dataset (500 questions)
COPY data/longmemeval_500.json ./data/

# Create directories for outputs
RUN mkdir -p data/benchmark_logs data/benchmark_traces data/benchmark_results data/benchmark_stores

# Default: run full 500 questions
ENTRYPOINT ["python", "-u", "run_benchmark.py"]
CMD ["--dataset", "data/longmemeval_500.json", "--questions", "500"]
