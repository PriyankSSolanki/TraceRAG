from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tracerag.citations import format_citation  # noqa: E402
from tracerag.retrieval.bm25 import BM25Retriever  # noqa: E402
from tracerag.retrieval.dense import DenseRetriever  # noqa: E402
from tracerag.retrieval.hybrid import HybridRetriever  # noqa: E402
from tracerag.storage import load_chunks  # noqa: E402


@st.cache_resource
def load_app_state():
    config = __import__("yaml").safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
    chunks_file = ROOT / "data/processed/chunks.jsonl"
    if not chunks_file.exists():
        return config, None, None, None
    chunks = load_chunks(chunks_file)
    bm25 = BM25Retriever(chunks, config["retrieval"]["bm25_k1"], config["retrieval"]["bm25_b"])
    dense = DenseRetriever(chunks, **config["embedding"])
    return config, bm25, dense, HybridRetriever(bm25, dense, config["retrieval"]["rrf_k"])


st.set_page_config(page_title="TraceRAG", page_icon="🔎", layout="wide")
st.title("TraceRAG")
st.caption("Regulatory retrieval with page-level source tracing")
config, bm25, dense, hybrid = load_app_state()
if bm25 is None:
    st.info("No processed corpus found. Run `tracerag fetch-sources` and `tracerag ingest` first.")
    st.stop()

question = st.text_input("Regulatory question")
strategy = st.selectbox("Retrieval strategy", ["BM25", "Dense", "Hybrid", "Compare all"])
top_k = st.slider("Results", 1, 20, config["retrieval"]["top_k"])
if st.button("Search", type="primary", disabled=not question.strip()):
    selected = {"BM25": {"BM25": bm25}, "Dense": {"Dense": dense},
                "Hybrid": {"Hybrid": hybrid},
                "Compare all": {"BM25": bm25, "Dense": dense, "Hybrid": hybrid}}[strategy]
    columns = st.columns(len(selected))
    for column, (name, retriever) in zip(columns, selected.items()):
        with column:
            st.subheader(name)
            for item in retriever.search(question, top_k):
                with st.container(border=True):
                    st.markdown(f"**#{item.rank} · score {item.score:.5f}**")
                    st.markdown(format_citation(item))
                    if item.component_ranks:
                        st.caption("Ranks: " + json.dumps(item.component_ranks))
                    st.write(item.chunk.text)

st.divider()
st.subheader("Latest evaluation")
report_files = sorted((ROOT / "reports").glob("run-*.json"), reverse=True)
if report_files:
    latest = json.loads(report_files[0].read_text(encoding="utf-8"))
    metrics = {name: values["aggregate"] for name, values in latest["strategies"].items()}
    st.dataframe(metrics, use_container_width=True)
    chart_rows = {name: {key: value for key, value in values.items()
                         if key.startswith("recall@") or key == "mrr"}
                  for name, values in metrics.items()}
    st.bar_chart(chart_rows)
else:
    st.caption("No evaluation report yet. Add manually verified labels and run `tracerag evaluate`.")

st.divider()
st.caption("Answer generation is optional and is not enabled in this no-key setup.")
