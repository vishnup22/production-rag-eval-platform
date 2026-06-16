from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.config import DOCUMENTS_DIR, EVAL_RESULTS_DIR, ensure_dirs, get_settings, load_thresholds
from src.evaluation.harness import EvaluationHarness
from src.ingestion.pipeline import IngestionPipeline
from src.rag.engine import RAGEngine, RAGRequest
from src.rag.prompts import PromptRegistry

ensure_dirs()

app = FastAPI(
    title="Production RAG Evaluation Platform",
    description="RAG API with automated evaluation and CI/CD quality gates",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = RAGEngine()
ingestion = IngestionPipeline(engine.vector_store)
evaluator = EvaluationHarness(engine)
prompts = PromptRegistry()


class QueryRequest(BaseModel):
    question: str
    retriever: str = "hybrid"
    provider: str | None = None
    model: str | None = None
    prompt_name: str = "default"
    prompt_version: str | None = None
    top_k: int | None = None


class EvalRequest(BaseModel):
    retriever: str = "hybrid"
    provider: str | None = None
    model: str | None = None
    prompt_name: str = "default"
    prompt_version: str | None = None


class CompareRequest(BaseModel):
    retrievers: list[str] = Field(default=["bm25", "vector", "hybrid"])
    models: list[dict[str, str]] = Field(default_factory=list)


class PromptRegisterRequest(BaseModel):
    name: str
    system: str
    template: str
    version: str | None = None
    metadata: dict | None = None


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "Production RAG Evaluation Platform",
        "docs": "/docs",
        "health": "/health",
        "endpoints": {
            "rag_query": "POST /rag/query",
            "upload": "POST /documents/upload",
            "ingest": "POST /documents/ingest",
            "run_eval": "POST /eval/run",
            "dashboard": "GET /metrics/dashboard",
        },
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "healthy",
        "chunks_indexed": engine.vector_store.count(),
        "default_model": get_settings().default_model,
    }


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(400, "Filename required")
    content = await file.read()
    try:
        result = ingestion.ingest_upload(file.filename, content)
        return {"status": "ingested", **result}
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/documents/ingest")
def ingest_all() -> dict[str, Any]:
    result = ingestion.ingest_directory(DOCUMENTS_DIR)
    return {"status": "completed", **result}


@app.post("/rag/query")
def rag_query(req: QueryRequest) -> dict[str, Any]:
    try:
        response = engine.query(RAGRequest(**req.model_dump()))
        return {
            "answer": response.answer,
            "citations": [
                {
                    "source": c.source,
                    "page": c.page,
                    "chunk_id": c.chunk_id,
                    "excerpt": c.excerpt,
                }
                for c in response.citations
            ],
            "metadata": {
                "provider": response.provider,
                "model": response.model,
                "retriever": response.retriever,
                "prompt_version": response.prompt_version,
                "latency_ms": round(response.latency_ms, 2),
                "retrieval_ms": round(response.retrieval_ms, 2),
                "generation_ms": round(response.generation_ms, 2),
                "cost_usd": response.cost_usd,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
            },
        }
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc


@app.post("/eval/run")
def run_evaluation(req: EvalRequest) -> dict[str, Any]:
    try:
        result = evaluator.run(**req.model_dump())
        return {
            "run_id": result.run_id,
            "passed": result.passed,
            "aggregate_metrics": result.aggregate_metrics,
            "gate_result": result.gate_result,
            "duration_seconds": round(result.duration_seconds, 2),
            "sample_count": result.sample_count,
        }
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc


@app.post("/eval/compare")
def compare_configs(req: CompareRequest) -> dict[str, Any]:
    thresholds = load_thresholds()
    models = req.models or thresholds.get("models", [
        {"provider": "openai", "model": "gpt-4o-mini"},
    ])

    configs = []
    for retriever in req.retrievers:
        for m in models:
            configs.append({
                "retriever": retriever,
                "provider": m.get("provider"),
                "model": m.get("model"),
            })

    results = evaluator.compare_configs(configs)
    best = max(results, key=lambda r: r["aggregate_metrics"].get("faithfulness", 0))
    return {"comparisons": results, "recommended": best}


@app.get("/eval/results")
def list_eval_results(limit: int = 20) -> dict[str, Any]:
    return {"results": evaluator.list_results(limit)}


@app.get("/eval/results/{run_id}")
def get_eval_result(run_id: str) -> dict[str, Any]:
    path = EVAL_RESULTS_DIR / f"eval_{run_id}.json"
    if not path.exists():
        raise HTTPException(404, f"Run {run_id} not found")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/prompts")
def list_prompts() -> dict[str, Any]:
    versions = prompts.list_versions("default")
    return {
        "prompts": [
            {
                "name": v.name,
                "version": v.version,
                "checksum": v.checksum,
                "created_at": v.created_at,
            }
            for v in versions
        ]
    }


@app.post("/prompts/register")
def register_prompt(req: PromptRegisterRequest) -> dict[str, Any]:
    pv = prompts.register(
        req.name, req.system, req.template, req.version, req.metadata
    )
    return {
        "name": pv.name,
        "version": pv.version,
        "checksum": pv.checksum,
        "created_at": pv.created_at,
    }


@app.get("/metrics/dashboard")
def dashboard_metrics() -> dict[str, Any]:
    results = evaluator.list_results(50)
    if not results:
        return {"message": "No evaluation runs yet", "runs": []}

    latest = results[0]
    latencies = [
        r["aggregate_metrics"].get("latency_p95_ms", 0) for r in results
    ]
    costs = [
        r["aggregate_metrics"].get("cost_per_query_usd", 0) for r in results
    ]
    faithfulness = [
        r["aggregate_metrics"].get("faithfulness", 0) for r in results
    ]

    return {
        "latest_run": latest,
        "summary": {
            "total_runs": len(results),
            "pass_rate": sum(1 for r in results if r["passed"]) / len(results),
            "avg_faithfulness": sum(faithfulness) / len(faithfulness),
            "avg_latency_p95_ms": sum(latencies) / len(latencies),
            "avg_cost_usd": sum(costs) / len(costs),
        },
        "runs": results,
    }
