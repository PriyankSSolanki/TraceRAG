import sys
import types

import numpy as np

from tracerag.models import Chunk, SearchResult
from tracerag.retrieval.bm25 import BM25Retriever
from tracerag.retrieval.hybrid import reciprocal_rank_fusion


def chunk(cid, text):
    return Chunk(cid, "doc", "Regulation", 1, text)


def test_bm25_returns_relevant_text_first():
    retriever = BM25Retriever([chunk("a", "licence registration fee"), chunk("b", "milk standards")])
    results = retriever.search("licence fee", 2)
    assert results[0].chunk.chunk_id == "a"
    assert results[0].strategy == "bm25"


def test_rrf_combines_ranks_and_deduplicates():
    a, b = chunk("a", "a"), chunk("b", "b")
    rankings = {
        "bm25": [SearchResult(a, 4, 1, "bm25"), SearchResult(b, 2, 2, "bm25")],
        "dense": [SearchResult(b, .9, 1, "dense"), SearchResult(a, .7, 2, "dense")],
    }
    result = reciprocal_rank_fusion(rankings, rrf_k=1, top_k=5)
    assert {item.chunk.chunk_id for item in result} == {"a", "b"}
    assert result[0].chunk.chunk_id == "a"
    assert result[0].component_ranks == {"bm25": 1, "dense": 2}


def test_dense_faiss_search_with_isolated_model(monkeypatch):
    class FakeModel:
        def __init__(self, name):
            pass
        def encode(self, texts, **kwargs):
            return np.array([[1., 0.] if "licence" in text else [0., 1.] for text in texts],
                            dtype=np.float32)

    class FakeIndex:
        def __init__(self, dimension):
            self.values = np.empty((0, dimension), dtype=np.float32)
        def add(self, values):
            self.values = values.copy()
        def search(self, query, count):
            scores = query @ self.values.T
            indexes = np.argsort(-scores[0])[:count]
            return scores[:, indexes], indexes.reshape(1, -1)

    fake_faiss = types.SimpleNamespace(IndexFlatIP=FakeIndex, normalize_L2=lambda x: None)
    fake_sentence = types.ModuleType("sentence_transformers")
    fake_sentence.SentenceTransformer = FakeModel
    monkeypatch.setitem(sys.modules, "faiss", fake_faiss)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_sentence)
    from tracerag.retrieval.dense import DenseRetriever
    retriever = DenseRetriever([chunk("a", "licence requirements"), chunk("b", "milk rules")], "fake")
    assert retriever.search("licence", 1)[0].chunk.chunk_id == "a"


