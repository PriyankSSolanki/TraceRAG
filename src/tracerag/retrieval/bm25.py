from __future__ import annotations

from rank_bm25 import BM25Okapi

from tracerag.models import Chunk, SearchResult
from tracerag.preprocessing.normalize import tokenize


class BM25Retriever:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        if not chunks:
            raise ValueError("BM25 needs at least one chunk")
        self.chunks = chunks
        self.index = BM25Okapi([tokenize(chunk.text) for chunk in chunks], k1=k1, b=b)

    def search(self, query: str, top_k: int = 10) -> list[SearchResult]:
        scores = self.index.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))[:top_k]
        return [SearchResult(self.chunks[i], float(scores[i]), rank, "bm25")
                for rank, i in enumerate(order, 1)]

