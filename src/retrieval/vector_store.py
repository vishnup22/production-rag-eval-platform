from __future__ import annotations

import json
from pathlib import Path

import chromadb

from src.config import CHROMA_DIR, get_settings
from src.ingestion.chunker import Chunk
from src.ingestion.embeddings import EmbeddingModel
from src.retrieval.bm25 import BM25Retriever, RetrievalResult


class VectorStore:
    COLLECTION = "rag_documents"

    def __init__(self, embedder: EmbeddingModel | None = None):
        self.settings = get_settings()
        self.embedder = embedder or EmbeddingModel(self.settings.embedding_model)
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        self.bm25 = BM25Retriever()
        self._chunk_cache_path = CHROMA_DIR / "chunk_cache.json"
        self._load_chunk_cache()

    def _load_chunk_cache(self) -> None:
        self._chunks: list[Chunk] = []
        if self._chunk_cache_path.exists():
            data = json.loads(self._chunk_cache_path.read_text(encoding="utf-8"))
            self._chunks = [Chunk(**item) for item in data]
            self.bm25.index(self._chunks)

    def _save_chunk_cache(self) -> None:
        payload = [
            {
                "text": c.text,
                "chunk_id": c.chunk_id,
                "source": c.source,
                "page": c.page,
                "metadata": c.metadata,
            }
            for c in self._chunks
        ]
        self._chunk_cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def add_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return

        existing_ids = set(self._chunks_map().keys())
        new_chunks = [c for c in chunks if c.chunk_id not in existing_ids]
        if not new_chunks:
            return

        embeddings = self.embedder.embed([c.text for c in new_chunks])
        self.collection.add(
            ids=[c.chunk_id for c in new_chunks],
            documents=[c.text for c in new_chunks],
            embeddings=embeddings.tolist(),
            metadatas=[
                {
                    "source": c.source,
                    "page": c.page or -1,
                    "chunk_index": (c.metadata or {}).get("chunk_index", -1),
                }
                for c in new_chunks
            ],
        )
        self._chunks.extend(new_chunks)
        self._save_chunk_cache()

    def rebuild_bm25(self, chunks: list[Chunk] | None = None) -> None:
        if chunks:
            self._chunks = list({c.chunk_id: c for c in self._chunks + chunks}.values())
            self._save_chunk_cache()
        self.bm25.index(self._chunks)

    def _chunks_map(self) -> dict[str, Chunk]:
        return {c.chunk_id: c for c in self._chunks}

    def vector_search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        if self.collection.count() == 0:
            return []

        query_emb = self.embedder.embed_query(query)
        results = self.collection.query(
            query_embeddings=[query_emb.tolist()],
            n_results=top_k,
        )

        chunk_map = self._chunks_map()
        output: list[RetrievalResult] = []
        for i, doc_id in enumerate(results["ids"][0]):
            chunk = chunk_map.get(doc_id)
            distance = results["distances"][0][i] if results.get("distances") else 0.0
            score = 1.0 - distance
            output.append(
                RetrievalResult(
                    chunk_id=doc_id,
                    text=results["documents"][0][i],
                    source=chunk.source if chunk else "unknown",
                    score=score,
                    page=chunk.page if chunk else None,
                    metadata=chunk.metadata if chunk else None,
                )
            )
        return output

    def bm25_search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        return self.bm25.search(query, top_k)

    def count(self) -> int:
        return self.collection.count()
