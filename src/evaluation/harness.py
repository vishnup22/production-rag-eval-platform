from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import EVAL_RESULTS_DIR, GOLDEN_QA_PATH, load_thresholds
from src.evaluation.gates import QualityGate
from src.evaluation.metrics import compute_sample_metrics
from src.rag.engine import RAGEngine, RAGRequest


@dataclass
class EvalSample:
    id: str
    question: str
    expected_answer: str
    expected_sources: list[str] = field(default_factory=list)
    forbidden_terms: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)


@dataclass
class EvalRunResult:
    run_id: str
    timestamp: str
    config: dict[str, Any]
    sample_count: int
    aggregate_metrics: dict[str, float]
    per_sample: list[dict[str, Any]]
    gate_result: dict[str, Any]
    passed: bool
    duration_seconds: float


class EvaluationHarness:
    def __init__(self, engine: RAGEngine | None = None):
        self.engine = engine or RAGEngine()
        self.gate = QualityGate()

    def load_golden_dataset(self, path: Path | None = None) -> list[EvalSample]:
        path = path or GOLDEN_QA_PATH
        if not path.exists():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        return [EvalSample(**item) for item in data.get("samples", data)]

    def run(
        self,
        retriever: str = "hybrid",
        provider: str | None = None,
        model: str | None = None,
        prompt_name: str = "default",
        prompt_version: str | None = None,
        dataset_path: Path | None = None,
        baseline_path: Path | None = None,
    ) -> EvalRunResult:
        samples = self.load_golden_dataset(dataset_path)
        if not samples:
            raise ValueError("Golden QA dataset is empty or missing")

        baseline_metrics: dict[str, float] | None = None
        if baseline_path and baseline_path.exists():
            baseline_data = json.loads(baseline_path.read_text(encoding="utf-8"))
            baseline_metrics = baseline_data.get("aggregate_metrics")

        start = time.perf_counter()
        per_sample: list[dict[str, Any]] = []
        all_metrics: dict[str, list[float]] = {}

        for sample in samples:
            request = RAGRequest(
                question=sample.question,
                retriever=retriever,
                provider=provider,
                model=model,
                prompt_name=prompt_name,
                prompt_version=prompt_version,
            )
            response = self.engine.query(request)
            context = "\n".join(c.text for c in response.retrieved_chunks)

            metrics = compute_sample_metrics(
                response,
                sample.expected_answer,
                sample.expected_sources,
                sample.forbidden_terms,
                context,
            )

            for k, v in metrics.items():
                all_metrics.setdefault(k, []).append(v)

            per_sample.append({
                "id": sample.id,
                "question": sample.question,
                "answer": response.answer,
                "metrics": metrics,
                "retriever": retriever,
                "provider": response.provider,
                "model": response.model,
            })

        aggregate = self._aggregate(all_metrics)
        gate_result = self.gate.evaluate(aggregate, baseline_metrics)

        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        result = EvalRunResult(
            run_id=run_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            config={
                "retriever": retriever,
                "provider": provider or "default",
                "model": model or "default",
                "prompt_name": prompt_name,
                "prompt_version": prompt_version,
            },
            sample_count=len(samples),
            aggregate_metrics=aggregate,
            per_sample=per_sample,
            gate_result=gate_result.to_dict(),
            passed=gate_result.passed,
            duration_seconds=time.perf_counter() - start,
        )

        self._save_result(result)
        return result

    def compare_configs(
        self,
        configs: list[dict[str, Any]],
        dataset_path: Path | None = None,
    ) -> list[dict[str, Any]]:
        comparison = []
        for cfg in configs:
            result = self.run(dataset_path=dataset_path, **cfg)
            comparison.append({
                "config": cfg,
                "passed": result.passed,
                "aggregate_metrics": result.aggregate_metrics,
                "run_id": result.run_id,
            })
        return comparison

    @staticmethod
    def _aggregate(all_metrics: dict[str, list[float]]) -> dict[str, float]:
        aggregate: dict[str, float] = {}
        for name, values in all_metrics.items():
            if name == "latency_ms":
                sorted_vals = sorted(values)
                p95_idx = int(len(sorted_vals) * 0.95) - 1
                p95_idx = max(0, min(p95_idx, len(sorted_vals) - 1))
                aggregate["latency_p95_ms"] = sorted_vals[p95_idx]
                aggregate["latency_mean_ms"] = statistics.mean(values)
            elif name == "cost_usd":
                aggregate["cost_per_query_usd"] = statistics.mean(values)
            else:
                aggregate[name] = statistics.mean(values)
        return aggregate

    def _save_result(self, result: EvalRunResult) -> Path:
        EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = EVAL_RESULTS_DIR / f"eval_{result.run_id}.json"
        payload = {
            "run_id": result.run_id,
            "timestamp": result.timestamp,
            "config": result.config,
            "sample_count": result.sample_count,
            "aggregate_metrics": result.aggregate_metrics,
            "per_sample": result.per_sample,
            "gate_result": result.gate_result,
            "passed": result.passed,
            "duration_seconds": result.duration_seconds,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        baseline_path = EVAL_RESULTS_DIR / "baseline.json"
        if result.passed or not baseline_path.exists():
            baseline_path.write_text(
                json.dumps({"aggregate_metrics": result.aggregate_metrics}, indent=2),
                encoding="utf-8",
            )
        return out_path

    def list_results(self, limit: int = 20) -> list[dict]:
        if not EVAL_RESULTS_DIR.exists():
            return []
        files = sorted(EVAL_RESULTS_DIR.glob("eval_*.json"), reverse=True)[:limit]
        results = []
        for f in files:
            data = json.loads(f.read_text(encoding="utf-8"))
            results.append({
                "run_id": data["run_id"],
                "timestamp": data["timestamp"],
                "passed": data["passed"],
                "config": data["config"],
                "aggregate_metrics": data["aggregate_metrics"],
            })
        return results
