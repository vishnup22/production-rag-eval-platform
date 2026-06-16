from __future__ import annotations

from src.config import get_settings
from src.retrieval.bm25 import RetrievalResult
from src.retrieval.vector_store import VectorStore


def _normalize_scores(results: list[RetrievalResult]) -> dict[str, float]:
    if not results:
        return {}
    scores = [r.score for r in results]
    min_s, max_s = min(scores), max(scores)
    span = max_s - min_s or 1.0
    return {r.chunk_id: (r.score - min_s) / span for r in results}


class HybridRetriever:
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self.settings = get_settings()

    def search(
        self,
        query: str,
        top_k: int | None = None,
        alpha: float | None = None,
    ) -> list[RetrievalResult]:
        top_k = top_k or self.settings.top_k
        alpha = alpha if alpha is not None else self.settings.hybrid_alpha

        vector_results = self.vector_store.vector_search(query, top_k=top_k * 2)
        bm25_results = self.vector_store.bm25_search(query, top_k=top_k * 2)

        vec_norm = _normalize_scores(vector_results)
        bm25_norm = _normalize_scores(bm25_results)

        chunk_map = {r.chunk_id: r for r in vector_results + bm25_results}
        combined: dict[str, float] = {}

        for cid, score in vec_norm.items():
            combined[cid] = combined.get(cid, 0.0) + alpha * score
        for cid, score in bm25_norm.items():
            combined[cid] = combined.get(cid, 0.0) + (1 - alpha) * score

        ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)[:top_k]
        output: list[RetrievalResult] = []
        for cid, score in ranked:
            base = chunk_map[cid]
            output.append(
                RetrievalResult(
                    chunk_id=base.chunk_id,
                    text=base.text,
                    source=base.source,
                    score=score,
                    page=base.page,
                    metadata=base.metadata,
                )
            )
        return output


class RetrieverFactory:
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self.hybrid = HybridRetriever(vector_store)

    def get(self, retriever_type: str):
        retriever_type = retriever_type.lower()
        if retriever_type == "bm25":
            return lambda q, top_k=None: self.vector_store.bm25_search(
                q, top_k or get_settings().top_k
            )
        if retriever_type == "vector":
            return lambda q, top_k=None: self.vector_store.vector_search(
                q, top_k or get_settings().top_k
            )
        if retriever_type == "hybrid":
            return lambda q, top_k=None: self.hybrid.search(q, top_k=top_k)
        raise ValueError(f"Unknown retriever: {retriever_type}")
