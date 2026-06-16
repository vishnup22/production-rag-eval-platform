import pytest
from src.ingestion.chunker import chunk_document, split_text
from src.evaluation.metrics import (
    faithfulness_score,
    answer_relevance_score,
    retrieval_hit_rate,
    policy_compliance_score,
)
from src.evaluation.gates import QualityGate
from src.rag.prompts import PromptRegistry


def test_split_text():
    text = "word " * 200
    chunks = split_text(text, chunk_size=100, overlap=10)
    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)


def test_chunk_document():
    chunks = chunk_document("Hello world. " * 50, "test.txt", chunk_size=100, overlap=10)
    assert len(chunks) >= 1
    assert chunks[0].source == "test.txt"
    assert chunks[0].chunk_id.startswith("test.txt::")


def test_faithfulness_score():
    context = "The refund policy allows 30 day full refunds for annual subscriptions."
    answer = "Annual subscriptions can be refunded within 30 days."
    score = faithfulness_score(answer, context)
    assert score > 0.3


def test_answer_relevance():
    question = "What is the refund policy?"
    answer = "The refund policy allows returns within 30 days."
    score = answer_relevance_score(answer, question)
    assert score > 0.1


def test_retrieval_hit_rate():
    retrieved = ["refund_policy.md", "api_docs.md"]
    expected = ["refund_policy.md"]
    assert retrieval_hit_rate(retrieved, expected) == 1.0


def test_policy_compliance():
    answer = "This is a safe compliant answer."
    assert policy_compliance_score(answer, ["forbidden", "banned"]) == 1.0
    bad = policy_compliance_score("This contains forbidden content.", ["forbidden"])
    assert bad < 1.0


def test_quality_gate_pass():
    gate = QualityGate({
        "gates": {
            "faithfulness": {"min": 0.5, "weight": 0.5},
            "latency_p95_ms": {"max": 5000, "weight": 0.5},
        }
    })
    result = gate.evaluate({"faithfulness": 0.8, "latency_p95_ms": 1000})
    assert result.passed


def test_quality_gate_fail():
    gate = QualityGate({
        "gates": {
            "faithfulness": {"min": 0.9, "weight": 1.0},
        }
    })
    result = gate.evaluate({"faithfulness": 0.5})
    assert not result.passed
    assert len(result.failures) > 0


def test_prompt_registry(tmp_path):
    registry = PromptRegistry(registry_path=tmp_path / "registry.json")
    pv = registry.register("test", "system prompt", "template {context} {question}")
    assert pv.version is not None
    system, user = registry.render("test", "What?", "Some context")
    assert "Some context" in user
    assert "What?" in user
