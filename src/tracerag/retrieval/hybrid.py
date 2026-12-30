from __future__ import annotations

from tracerag.models import SearchResult


def reciprocal_rank_fusion(
    rankings: dict[str, list[SearchResult]], *, rrf_k: int = 60, top_k: int = 10,
) -> list[SearchResult]:
    if rrf_k < 0:
        raise ValueError("rrf_k must be non-negative")
    chunks = {}
    scores: dict[str, float] = {}
    raw_scores: dict[str, dict[str, float]] = {}
    ranks: dict[str, dict[str, int]] = {}
    for strategy, results in rankings.items():
        for result in results:
            cid = result.chunk.chunk_id
            chunks[cid] = result.chunk
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + result.rank)
            raw_scores.setdefault(cid, {})[strategy] = result.score
            ranks.setdefault(cid, {})[strategy] = result.rank
    ordered = sorted(chunks, key=lambda cid: (-scores[cid], cid))[:top_k]
    return [SearchResult(chunks[cid], scores[cid], rank, "hybrid",
                         raw_scores[cid], ranks[cid])
            for rank, cid in enumerate(ordered, 1)]


class HybridRetriever:
    def __init__(self, bm25, dense, rrf_k: int = 60):
        self.bm25, self.dense, self.rrf_k = bm25, dense, rrf_k

    def search(self, query: str, top_k: int = 10) -> list[SearchResult]:
        candidate_k = max(top_k, min(len(self.bm25.chunks), top_k * 3))
        return reciprocal_rank_fusion({
            "bm25": self.bm25.search(query, candidate_k),
            "dense": self.dense.search(query, candidate_k),
        }, rrf_k=self.rrf_k, top_k=top_k)

