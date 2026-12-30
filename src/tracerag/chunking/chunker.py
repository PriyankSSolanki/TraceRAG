from __future__ import annotations

import hashlib
import re

from tracerag.models import Chunk, Page

HEADING = re.compile(
    r"^\s*(?:(?:chapter|part|schedule)\s+[\w.-]+|\d+(?:\.\d+)*[.)]?\s+[^\n]{2,120})\s*$",
    re.IGNORECASE,
)


def _blocks(page: Page) -> list[tuple[str | None, str]]:
    heading = page.section_heading
    blocks: list[tuple[str | None, str]] = []
    current: list[str] = []
    for line in page.text.splitlines():
        line = line.strip()
        if not line:
            if current:
                blocks.append((heading, " ".join(current)))
                current = []
            continue
        if HEADING.match(line) and len(line) < 140:
            if current:
                blocks.append((heading, " ".join(current)))
                current = []
            heading = line
            continue
        current.append(line)
    if current:
        blocks.append((heading, " ".join(current)))
    return blocks


def chunk_pages(
    pages: list[Page], target_tokens: int = 450, overlap_tokens: int = 60,
    min_tokens: int = 40,
) -> list[Chunk]:
    if target_tokens < 1 or overlap_tokens < 0 or overlap_tokens >= target_tokens:
        raise ValueError("Require target_tokens > overlap_tokens >= 0")
    chunks: list[Chunk] = []
    for page in pages:
        sections: list[tuple[str | None, list[str]]] = []
        for heading, text in _blocks(page):
            if sections and sections[-1][0] == heading:
                sections[-1][1].append(text)
            else:
                sections.append((heading, [text]))
        for heading, paragraphs in sections:
            text = " ".join(paragraphs)
            words = text.split()
            if not words:
                continue
            start = 0
            while start < len(words):
                end = min(start + target_tokens, len(words))
                piece = words[start:end]
                raw_id = f"{page.document_id}:{page.page_number}:{start}:{end}:{' '.join(piece)}"
                chunk_id = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:16]
                chunks.append(Chunk(
                    chunk_id=chunk_id, document_id=page.document_id,
                    document_name=page.document_name, page_number=page.page_number,
                    text=" ".join(piece), source_url=page.source_url, version=page.version,
                    publication_date=page.publication_date, section_heading=heading,
                    token_start=start, token_end=end,
                ))
                if end == len(words):
                    break
                start = end - overlap_tokens
    return chunks

