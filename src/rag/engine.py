from __future__ import annotations

import time
from dataclasses import dataclass

from src.config import get_settings
from src.rag.models import LLMClient
from src.rag.prompts import PromptRegistry
from src.retrieval.bm25 import RetrievalResult
from src.retrieval.hybrid import RetrieverFactory
from src.retrieval.vector_store import VectorStore


@dataclass
class Citation:
    source: str
    page: int | None
    chunk_id: str
    excerpt: str


@dataclass
class RAGResponse:
    answer: str
    question: str
    citations: list[Citation]
    retrieved_chunks: list[RetrievalResult]
    provider: str
    model: str
    retriever: str
    prompt_version: str
    latency_ms: float
    retrieval_ms: float
    generation_ms: float
    cost_usd: float
    input_tokens: int
    output_tokens: int


@dataclass
class RAGRequest:
    question: str
    retriever: str = "hybrid"
    provider: str | None = None
    model: str | None = None
    prompt_name: str = "default"
    prompt_version: str | None = None
    top_k: int | None = None


class RAGEngine:
    def __init__(
        self,
        vector_store: VectorStore | None = None,
        llm: LLMClient | None = None,
        prompts: PromptRegistry | None = None,
    ):
        self.settings = get_settings()
        self.vector_store = vector_store or VectorStore()
        self.retrievers = RetrieverFactory(self.vector_store)
        self.llm = llm or LLMClient()
        self.prompts = prompts or PromptRegistry()

    def query(self, request: RAGRequest) -> RAGResponse:
        start = time.perf_counter()

        retrieve_fn = self.retrievers.get(request.retriever)
        t0 = time.perf_counter()
        chunks = retrieve_fn(request.question, top_k=request.top_k)
        retrieval_ms = (time.perf_counter() - t0) * 1000

        context = "\n\n".join(
            f"[{c.source}{f':p{c.page}' if c.page else ''}] {c.text}"
            for c in chunks
        )
        system, user_prompt = self.prompts.render(
            request.prompt_name,
            request.question,
            context,
            version=request.prompt_version,
        )

        t1 = time.perf_counter()
        llm_resp = self.llm.generate(
            user_prompt,
            system=system,
            provider=request.provider,
            model=request.model,
        )
        generation_ms = (time.perf_counter() - t1) * 1000
        total_ms = (time.perf_counter() - start) * 1000

        pv = self.prompts.get(request.prompt_name, request.prompt_version)

        citations = [
            Citation(
                source=c.source,
                page=c.page,
                chunk_id=c.chunk_id,
                excerpt=c.text[:200],
            )
            for c in chunks
        ]

        return RAGResponse(
            answer=llm_resp.text,
            question=request.question,
            citations=citations,
            retrieved_chunks=chunks,
            provider=llm_resp.provider,
            model=llm_resp.model,
            retriever=request.retriever,
            prompt_version=pv.version,
            latency_ms=total_ms,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            cost_usd=llm_resp.cost_usd,
            input_tokens=llm_resp.input_tokens,
            output_tokens=llm_resp.output_tokens,
        )
