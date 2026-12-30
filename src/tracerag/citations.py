from __future__ import annotations

from tracerag.models import SearchResult


def format_citation(result: SearchResult) -> str:
    location = f"p. {result.chunk.page_number}"
    if result.chunk.section_heading:
        location += f", {result.chunk.section_heading}"
    label = f"{result.chunk.document_name}, {location}"
    return f"[{label}]({result.chunk.source_url}#page={result.chunk.page_number})" \
        if result.chunk.source_url else f"[{label}]"


def evidence_context(results: list[SearchResult]) -> str:
    return "\n\n".join(
        f"SOURCE {i}: {result.chunk.document_name} | page {result.chunk.page_number}"
        + (f" | {result.chunk.section_heading}" if result.chunk.section_heading else "")
        + f"\n{result.chunk.text}"
        for i, result in enumerate(results, 1)
    )

