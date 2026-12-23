# Automated Server Incident Root-Cause Analysis & Self-Healing Diagnostics

Ten-stage pipeline combining unsupervised Drain3 log parsing, Isolation Forest / PCA anomaly detection, surprise-based context compression, FAISS RAG retrieval, structured Ollama LLM diagnosis, and a policy-gated Docker self-healing executor.

## 1. Environment Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:7b-instruct
```

## 2. Datasets & Knowledge Base

```bash
# Download Loghub 2k benchmark samples (HDFS_2k & BGL_2k)
.venv/bin/python -m ingest.download_2k

# Build FAISS vector index over the 35-record runbook KB
.venv/bin/python -m retrieval.build_index
```

For full Loghub runs (`HDFS_v1`, `BGL`), place the full logs and `anomaly_label.csv` in `data/raw/` and parse them into `data/processed/hdfs_parsed.parquet` and `data/processed/bgl_parsed.parquet`.

## 3. Run Benchmarks, Tests & Interactive Demo

```bash
# Unit & API tests
.venv/bin/python -m pytest -v

# E1: Drain3 parsing accuracy -> reports/parsing.csv
.venv/bin/python -m parsing.eval_parsing

# E2: Unsupervised detection (IsolationForest & PCA) -> reports/detection.csv
.venv/bin/python -m detection.eval_detection

# Generate synthetic sandbox test fixtures (offline demo/testing)
.venv/bin/python -m sandbox.seed_demo_runs

# E3–E6 & Adversarial Safety Gate (add --live-llm when Ollama is running)
.venv/bin/python -m evaluation.run_experiments --exp E3 E4 E5 E6 --seeds 42 43 44
.venv/bin/python -m evaluation.make_tables

# Launch Interactive Progress Dashboard & Live Analyzer at http://127.0.0.1:8000
.venv/bin/uvicorn pipeline.api:app --host 127.0.0.1 --port 8000
```
