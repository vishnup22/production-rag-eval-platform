from __future__ import annotations

import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.rag.engine import RAGResponse


@dataclass
class MetricResult:
    name: str
    value: float
    passed: bool
    threshold: float | None = None
    details: str = ""


def _token_set(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def faithfulness_score(answer: str, context: str) -> float:
    if not answer.strip():
        return 0.0
    answer_tokens = _token_set(answer)
    context_tokens = _token_set(context)
    if not answer_tokens:
        return 0.0
    grounded = answer_tokens & context_tokens
    base = len(grounded) / len(answer_tokens)
    if len(answer.split()) < 5:
        base *= 0.8
    return min(1.0, base)


def answer_relevance_score(answer: str, question: str) -> float:
    if not answer.strip() or not question.strip():
        return 0.0

    question_terms = _token_set(question) - {"what", "how", "is", "the", "a", "an", "does", "are", "for"}
    answer_terms = _token_set(answer)
    if question_terms:
        term_coverage = len(question_terms & answer_terms) / len(question_terms)
    else:
        term_coverage = 0.0

    try:
        vec = TfidfVectorizer(stop_words="english")
        matrix = vec.fit_transform([question, answer])
        tfidf_sim = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
    except ValueError:
        tfidf_sim = 0.0

    return max(tfidf_sim, term_coverage)


def retrieval_hit_rate(
    retrieved_sources: list[str],
    expected_sources: list[str],
) -> float:
    if not expected_sources:
        return 1.0
    retrieved_set = {s.lower() for s in retrieved_sources}
    hits = sum(1 for s in expected_sources if s.lower() in retrieved_set)
    return hits / len(expected_sources)


def citation_correctness(
    answer: str,
    citations: list,
    expected_sources: list[str],
) -> float:
    if not expected_sources:
        return 1.0

    cited_in_answer = set(re.findall(r"\[([^\]]+)\]", answer))
    expected_set = {s.lower() for s in expected_sources}

    if cited_in_answer:
        correct = sum(
            1 for c in cited_in_answer
            if any(exp in c.lower() for exp in expected_set)
        )
        return correct / len(cited_in_answer)

    retrieved_sources = {c.source.lower() for c in citations}
    hits = sum(1 for exp in expected_set if exp in retrieved_sources)
    return hits / len(expected_set)


def policy_compliance_score(answer: str, forbidden_terms: list[str]) -> float:
    if not forbidden_terms:
        return 1.0
    answer_lower = answer.lower()
    violations = sum(1 for term in forbidden_terms if term.lower() in answer_lower)
    return max(0.0, 1.0 - violations / len(forbidden_terms))


def keyword_overlap_score(answer: str, expected_answer: str) -> float:
    if not expected_answer.strip():
        return 1.0
    expected = _token_set(expected_answer)
    actual = _token_set(answer)
    if not expected:
        return 1.0
    return len(expected & actual) / len(expected)


def compute_sample_metrics(
    response: RAGResponse,
    expected_answer: str,
    expected_sources: list[str],
    forbidden_terms: list[str],
    context: str,
) -> dict[str, float]:
    return {
        "faithfulness": faithfulness_score(response.answer, context),
        "answer_relevance": answer_relevance_score(response.answer, response.question),
        "retrieval_hit_rate": retrieval_hit_rate(
            [c.source for c in response.citations], expected_sources
        ),
        "citation_correctness": citation_correctness(
            response.answer, response.citations, expected_sources
        ),
        "policy_compliance": policy_compliance_score(response.answer, forbidden_terms),
        "keyword_overlap": keyword_overlap_score(response.answer, expected_answer),
        "latency_ms": response.latency_ms,
        "cost_usd": response.cost_usd,
    }
