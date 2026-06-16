from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import DOCUMENTS_DIR, ensure_dirs, load_thresholds
from src.evaluation.harness import EvaluationHarness
from src.ingestion.pipeline import IngestionPipeline
from src.rag.engine import RAGEngine


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RAG evaluation quality gates")
    parser.add_argument("--retriever", default="hybrid", choices=["bm25", "vector", "hybrid"])
    parser.add_argument("--provider", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--ingest", action="store_true")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--output", default=None)
    parser.add_argument("--fail-on-regression", action="store_true", default=True)
    args = parser.parse_args()

    ensure_dirs()
    engine = RAGEngine()
    harness = EvaluationHarness(engine)

    if args.ingest:
        pipeline = IngestionPipeline(engine.vector_store)
        result = pipeline.ingest_directory(DOCUMENTS_DIR)
        print(f"Ingested {result['chunks_created']} chunks from {result['files_ingested']} files")

    if args.compare:
        thresholds = load_thresholds()
        configs = []
        for retriever in thresholds.get("retrievers", ["hybrid"]):
            for m in thresholds.get("models", [{"provider": "openai", "model": "gpt-4o-mini"}]):
                configs.append({
                    "retriever": retriever,
                    "provider": m["provider"],
                    "model": m["model"],
                })
        comparison = harness.compare_configs(configs)
        print(json.dumps(comparison, indent=2))
        return 0

    result = harness.run(
        retriever=args.retriever,
        provider=args.provider,
        model=args.model,
    )

    output = {
        "run_id": result.run_id,
        "passed": result.passed,
        "aggregate_metrics": result.aggregate_metrics,
        "gate_result": result.gate_result,
    }
    print(json.dumps(output, indent=2))

    if args.output:
        Path(args.output).write_text(json.dumps(output, indent=2), encoding="utf-8")

    if not result.passed:
        print("\n[FAIL] QUALITY GATE FAILED - deployment blocked", file=sys.stderr)
        for failure in result.gate_result.get("failures", []):
            print(f"  - {failure}", file=sys.stderr)
        return 1

    print("\n[PASS] QUALITY GATE PASSED - safe to deploy")
    return 0


if __name__ == "__main__":
    sys.exit(main())
