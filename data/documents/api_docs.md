# RAG API Documentation

## Overview

The Production RAG Evaluation Platform provides a REST API for document ingestion, retrieval-augmented generation, and automated quality evaluation.

## Endpoints

- `POST /documents/upload` — Upload and index a document
- `POST /documents/ingest` — Re-index all documents in the data directory
- `POST /rag/query` — Query the RAG pipeline
- `POST /eval/run` — Run the golden QA evaluation harness
- `POST /eval/compare` — Compare retrievers and models
- `GET /metrics/dashboard` — Dashboard metrics summary

## Rate Limits

The RAG API rate limit is **100 requests per minute** per API key for standard tier. Enterprise tier allows **1000 requests per minute**.

## Retriever Types

The platform supports three retriever types:

1. **BM25** — Keyword-based sparse retrieval
2. **Vector** — Semantic dense retrieval using sentence embeddings
3. **Hybrid** — Combined BM25 + vector with configurable alpha weighting

## Evaluation Metrics

The evaluation harness tracks:

- Faithfulness (answer grounded in context)
- Answer relevance (question-answer alignment)
- Retrieval hit rate (expected sources found)
- Citation correctness (source attribution accuracy)
- Policy compliance (forbidden term detection)
- Latency (p95 end-to-end)
- Cost (per-query USD estimate)

## Supported Models

- OpenAI: GPT-4o, GPT-4o-mini
- Anthropic: Claude 3.5 Haiku, Claude 3.5 Sonnet
- Ollama (local): Llama 3.2, Mistral
