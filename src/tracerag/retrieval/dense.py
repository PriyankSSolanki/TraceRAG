from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tracerag.models import Chunk, SearchResult


class DenseRetriever:
    def __init__(self, chunks: list[Chunk], model_name: str, normalize: bool = True):
        if not chunks:
            raise ValueError("Dense retrieval needs at least one chunk")
        import faiss
        from sentence_transformers import SentenceTransformer

        self.chunks = chunks
        self.model_name = model_name
        self.normalize = normalize
        self.model = SentenceTransformer(model_name)
        vectors = self._encode([chunk.text for chunk in chunks])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        vectors = np.asarray(vectors, dtype=np.float32)
        if self.normalize:
            import faiss
            faiss.normalize_L2(vectors)
        return vectors

    def search(self, query: str, top_k: int = 10) -> list[SearchResult]:
        query_vector = self._encode([query])
        scores, ids = self.index.search(query_vector, min(top_k, len(self.chunks)))
        results = []
        for rank, (score, index_id) in enumerate(zip(scores[0], ids[0]), 1):
            if index_id >= 0:
                results.append(SearchResult(self.chunks[int(index_id)], float(score), rank, "dense"))
        return results

    def save(self, directory: str | Path) -> None:
        import faiss
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path / "dense.faiss"))
        (path / "dense.json").write_text(json.dumps({
            "model_name": self.model_name, "normalize": self.normalize,
            "chunks": [chunk.to_dict() for chunk in self.chunks],
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> "DenseRetriever":
        import faiss
        from sentence_transformers import SentenceTransformer

        path = Path(directory)
        metadata = json.loads((path / "dense.json").read_text(encoding="utf-8"))
        instance = cls.__new__(cls)
        instance.chunks = [Chunk.from_dict(value) for value in metadata["chunks"]]
        instance.model_name = metadata["model_name"]
        instance.normalize = metadata["normalize"]
        instance.model = SentenceTransformer(instance.model_name)
        instance.index = faiss.read_index(str(path / "dense.faiss"))
        return instance
