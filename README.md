# Production RAG Evaluation Platform

A production-grade platform that tests RAG applications before deployment. It automatically runs evaluations and **blocks bad prompt/model/retriever changes** from being deployed via CI/CD quality gates.

```
Documents / PDFs / Policies / Code Docs
        ↓
Chunking + Embedding Pipeline
        ↓
Vector DB + Hybrid Search (BM25 + Vector)
        ↓
RAG API (GPT / Claude / Llama)
        ↓
Evaluation Harness
        ↓
Metrics: Faithfulness · Relevance · Retrieval · Citations · Policy · Latency · Cost
        ↓
CI/CD Quality Gate
        ↓
Deploy / Block Release
```

## Features

- **Document ingestion** — Upload PDF, DOCX, TXT, MD, JSON with automatic chunking and embedding
- **Multi-retriever** — Compare BM25, vector, and hybrid retrieval
- **Multi-model** — OpenAI (GPT), Anthropic (Claude), Ollama (Llama/Mistral)
- **Golden QA dataset** — Regression testing against expected answers and sources
- **7 evaluation metrics** — Faithfulness, relevance, retrieval hit rate, citation correctness, policy compliance, latency, cost
- **CI/CD gates** — GitHub Actions workflow fails PRs when quality drops
- **Prompt versioning** — Track prompt changes and run regression tests
- **Dashboard** — Streamlit UI for quality trends, cost, and p95 latency

## Quick Start

### 1. Install

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

### 2. Configure

```bash
copy .env.example .env
# Add your OPENAI_API_KEY and/or ANTHROPIC_API_KEY
```

> **Note:** The platform works without API keys using mock LLM responses — useful for CI demos and local testing.

### 3. Ingest Documents & Run Eval

```bash
python scripts/run_eval.py --ingest --retriever hybrid
```

### 4. Start the API

```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

- API root: http://localhost:8000
- API docs: http://localhost:8000/docs

If port 8000 is already in use, pick another port (e.g. `--port 8080`) or stop the other process.

### 5. Launch Dashboard

```bash
streamlit run dashboard/app.py --server.port 8502
```

Dashboard: http://localhost:8502

Port 8501 is avoided by default because it often conflicts with other local Streamlit apps.

### One-command start (Windows)

```bash
start.bat
```

This ingests sample docs, runs eval, and starts the API on port 8000 and dashboard on port 8502.

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Service info and endpoint list |
| `/health` | GET | Health check + indexed chunk count |
| `/documents/upload` | POST | Upload and index a document |
| `/documents/ingest` | POST | Re-index all documents in `data/documents/` |
| `/rag/query` | POST | Query the RAG pipeline |
| `/eval/run` | POST | Run golden QA evaluation |
| `/eval/compare` | POST | Compare retrievers and models |
| `/eval/results` | GET | List evaluation run history |
| `/eval/results/{run_id}` | GET | Get a specific eval run |
| `/prompts` | GET | List prompt versions |
| `/prompts/register` | POST | Register a new prompt version |
| `/metrics/dashboard` | GET | Dashboard metrics summary |

### Example: RAG Query

```bash
curl -X POST http://localhost:8000/rag/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the refund policy?",
    "retriever": "hybrid",
    "provider": "openai",
    "model": "gpt-4o-mini"
  }'
```

### Example: Run Evaluation

```bash
curl -X POST http://localhost:8000/eval/run \
  -H "Content-Type: application/json" \
  -d '{"retriever": "hybrid", "provider": "openai", "model": "gpt-4o-mini"}'
```

## CI/CD Quality Gates

The GitHub Actions workflow (`.github/workflows/eval-gate.yml`) runs on every PR:

1. Ingests documents
2. Runs the golden QA evaluation harness
3. Checks all metrics against thresholds in `config/thresholds.yaml`
4. **Blocks merge** if any metric fails
5. Comments PR with results

### Thresholds (`config/thresholds.yaml`)

| Metric | Threshold | Action |
|--------|-----------|--------|
| Faithfulness | ≥ 0.75 | Block if below |
| Answer Relevance | ≥ 0.70 | Block if below |
| Retrieval Hit Rate | ≥ 0.80 | Block if below |
| Citation Correctness | ≥ 0.85 | Block if below |
| Policy Compliance | ≥ 0.90 | Block if below |
| Latency p95 | ≤ 3000ms | Block if above |
| Cost per Query | ≤ $0.05 | Block if above |

### GitHub Secrets

Add these to your repository secrets:
- `OPENAI_API_KEY`
- `ANTHROPIC_API_KEY` (optional)

## Project Structure

```
├── src/
│   ├── api/            # FastAPI REST endpoints
│   ├── ingestion/      # Document chunking + embedding pipeline
│   ├── retrieval/      # BM25, vector, hybrid retrievers
│   ├── rag/            # RAG engine, multi-model LLM, prompt versioning
│   └── evaluation/     # Metrics, quality gates, eval harness
├── data/
│   ├── documents/      # Sample enterprise documents
│   ├── golden_qa/      # Golden QA regression dataset
│   ├── chroma/         # Vector index (generated)
│   └── eval_results/   # Eval run history (generated)
├── config/
│   └── thresholds.yaml # CI/CD quality gate thresholds
├── dashboard/          # Streamlit metrics dashboard
├── .streamlit/         # Streamlit config (port, file watcher)
├── scripts/
│   └── run_eval.py     # CLI for CI/CD eval runs
├── tests/              # Unit tests
├── start.bat           # Windows one-command launcher
└── .github/workflows/  # GitHub Actions CI gate
```

## Compare Retrievers & Models

```bash
python scripts/run_eval.py --ingest --compare
```

This runs the golden QA dataset across all configured retriever/model combinations and recommends the best config.

## Prompt Versioning

```bash
curl -X POST http://localhost:8000/prompts/register \
  -H "Content-Type: application/json" \
  -d '{
    "name": "default",
    "system": "You are a precise assistant...",
    "template": "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:",
    "version": "2.0.0"
  }'
```

Run evals against specific prompt versions to catch regressions.

## Running Tests

```bash
pytest tests/ -v
```

## Architecture Decisions

- **ChromaDB** for persistent vector storage (zero-config, file-based)
- **sentence-transformers** for local embeddings (no API cost)
- **rank-bm25** for keyword retrieval baseline
- **Hybrid retrieval** with configurable alpha for best-of-both-worlds
- **Mock LLM fallback** when API keys unavailable — enables CI without secrets
- **Baseline regression tracking** — compares against last passing eval run

## License

MIT
