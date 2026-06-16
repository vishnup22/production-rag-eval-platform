from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import DOCUMENTS_DIR, EVAL_RESULTS_DIR, ensure_dirs, load_thresholds

ensure_dirs()

st.set_page_config(
    page_title="RAG Eval Dashboard",
    layout="wide",
)

st.title("Production RAG Evaluation Dashboard")
st.caption("Model quality, cost, latency, and CI gate status")


def list_eval_results(limit: int = 30) -> list[dict]:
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


@st.cache_resource
def get_rag_stack():
    from src.evaluation.harness import EvaluationHarness
    from src.ingestion.pipeline import IngestionPipeline
    from src.rag.engine import RAGEngine

    engine = RAGEngine()
    return engine, EvaluationHarness(engine), IngestionPipeline(engine.vector_store)


tab_overview, tab_query, tab_eval, tab_compare = st.tabs(
    ["Overview", "Query", "Run Eval", "Compare"]
)

with tab_overview:
    results = list_eval_results(30)
    if not results:
        st.info("No evaluation runs yet. Ingest documents and run an eval.")
    else:
        df = pd.DataFrame([
            {
                "run_id": r["run_id"],
                "timestamp": r["timestamp"],
                "passed": r["passed"],
                "faithfulness": r["aggregate_metrics"].get("faithfulness", 0),
                "relevance": r["aggregate_metrics"].get("answer_relevance", 0),
                "retrieval_hit_rate": r["aggregate_metrics"].get("retrieval_hit_rate", 0),
                "latency_p95_ms": r["aggregate_metrics"].get("latency_p95_ms", 0),
                "cost_usd": r["aggregate_metrics"].get("cost_per_query_usd", 0),
                "retriever": r["config"].get("retriever", ""),
                "model": r["config"].get("model", ""),
            }
            for r in results
        ])

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Runs", len(df))
        col2.metric("Pass Rate", f"{df['passed'].mean():.0%}")
        col3.metric("Avg Faithfulness", f"{df['faithfulness'].mean():.2f}")
        col4.metric("P95 Latency", f"{df['latency_p95_ms'].mean():.0f} ms")

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df["timestamp"], y=df["faithfulness"],
            name="Faithfulness", mode="lines+markers",
        ))
        fig.add_trace(go.Scatter(
            x=df["timestamp"], y=df["relevance"],
            name="Relevance", mode="lines+markers",
        ))
        fig.update_layout(title="Quality Metrics Over Time", height=350)
        st.plotly_chart(fig, width="stretch")

        col_a, col_b = st.columns(2)
        with col_a:
            fig_lat = px.bar(df.head(10), x="run_id", y="latency_p95_ms", title="P95 Latency by Run")
            st.plotly_chart(fig_lat, width="stretch")
        with col_b:
            fig_cost = px.bar(df.head(10), x="run_id", y="cost_usd", title="Cost per Query")
            st.plotly_chart(fig_cost, width="stretch")

        st.dataframe(df, width="stretch")

with tab_query:
    st.subheader("Test RAG Query")
    question = st.text_input("Question", "What is the refund policy?")
    retriever = st.selectbox("Retriever", ["hybrid", "vector", "bm25"])
    provider = st.selectbox("Provider", ["openai", "anthropic", "ollama"])
    model = st.text_input("Model", "gpt-4o-mini")

    if st.button("Query"):
        from src.rag.engine import RAGRequest

        engine, _, _ = get_rag_stack()
        with st.spinner("Running RAG pipeline..."):
            resp = engine.query(RAGRequest(
                question=question,
                retriever=retriever,
                provider=provider,
                model=model,
            ))
        st.markdown("**Answer:**")
        st.write(resp.answer)
        st.markdown(f"**Latency:** {resp.latency_ms:.0f} ms | **Cost:** ${resp.cost_usd:.4f}")
        st.markdown("**Citations:**")
        for c in resp.citations:
            st.write(f"- `{c.source}` p.{c.page}: {c.excerpt[:120]}...")

with tab_eval:
    st.subheader("Run Evaluation Harness")

    if st.button("Ingest Sample Documents"):
        engine, _, pipeline = get_rag_stack()
        result = pipeline.ingest_directory(DOCUMENTS_DIR)
        st.success(f"Ingested {result['chunks_created']} chunks from {result['files_ingested']} files")

    engine, harness, _ = get_rag_stack()
    st.write(f"Indexed chunks: **{engine.vector_store.count()}**")

    ev_retriever = st.selectbox("Eval Retriever", ["hybrid", "vector", "bm25"], key="ev_ret")
    ev_provider = st.selectbox("Eval Provider", ["openai", "anthropic", "ollama"], key="ev_prov")
    ev_model = st.text_input("Eval Model", "gpt-4o-mini", key="ev_model")

    if st.button("Run Evaluation"):
        with st.spinner("Running golden QA evaluation..."):
            result = harness.run(
                retriever=ev_retriever,
                provider=ev_provider,
                model=ev_model,
            )
        if result.passed:
            st.success(f"PASSED - Run {result.run_id}")
        else:
            st.error(f"FAILED - Run {result.run_id}")

        st.json(result.aggregate_metrics)
        st.json(result.gate_result)

with tab_compare:
    st.subheader("Compare Retrievers and Models")
    if st.button("Run Comparison"):
        _, harness, _ = get_rag_stack()
        thresholds = load_thresholds()
        configs = []
        for retriever in thresholds.get("retrievers", ["bm25", "vector", "hybrid"]):
            for m in thresholds.get("models", [{"provider": "openai", "model": "gpt-4o-mini"}]):
                configs.append({
                    "retriever": retriever,
                    "provider": m["provider"],
                    "model": m["model"],
                })

        comparison = harness.compare_configs(configs)
        comp_df = pd.DataFrame([
            {
                "retriever": c["config"]["retriever"],
                "provider": c["config"]["provider"],
                "model": c["config"]["model"],
                "passed": c["passed"],
                **c["aggregate_metrics"],
            }
            for c in comparison
        ])
        st.dataframe(comp_df, width="stretch")

        best = max(comparison, key=lambda x: x["aggregate_metrics"].get("faithfulness", 0))
        st.success(
            f"Recommended: {best['config']['retriever']} + "
            f"{best['config']['provider']}/{best['config']['model']}"
        )
