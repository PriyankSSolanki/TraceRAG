from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Page:
    document_id: str
    document_name: str
    page_number: int
    text: str
    source_url: str | None = None
    version: str | None = None
    publication_date: str | None = None
    section_heading: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    text: str
    source_url: str | None = None
    version: str | None = None
    publication_date: str | None = None
    section_heading: str | None = None
    token_start: int = 0
    token_end: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Chunk:
        allowed = cls.__dataclass_fields__.keys()
        return cls(**{key: value[key] for key in allowed if key in value})


@dataclass(slots=True)
class SearchResult:
    chunk: Chunk
    score: float
    rank: int
    strategy: str
    component_scores: dict[str, float] = field(default_factory=dict)
    component_ranks: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk": self.chunk.to_dict(), "score": self.score, "rank": self.rank,
            "strategy": self.strategy, "component_scores": self.component_scores,
            "component_ranks": self.component_ranks,
        }


@dataclass(slots=True)
class EvaluationQuestion:
    question_id: str
    question: str
    relevant_document_ids: list[str] = field(default_factory=list)
    relevant_page_numbers: list[int] = field(default_factory=list)
    relevant_chunk_ids: list[str] = field(default_factory=list)
    expected_answer: str | None = None
    answerable: bool | None = None
    review_status: str = "needs_review"
    reviewer: str | None = None
    notes: str | None = None

