from __future__ import annotations

import re
from pathlib import Path

from tracerag.models import Page

HEADING = re.compile(
    r"^\s*(?:CHAPTER\s+[\w.-]+|\d+(?:\.\d+)*[.)]?\s+[^\n]{2,120})\s*$",
    re.IGNORECASE,
)


def extract_pdf(
    path: str | Path, *, document_id: str, document_name: str,
    source_url: str | None = None, version: str | None = None,
    publication_date: str | None = None,
) -> tuple[list[Page], list[int]]:
    """Extract one-based page text. Returns pages plus page numbers needing OCR."""
    import pymupdf

    pages: list[Page] = []
    ocr_needed: list[int] = []
    with pymupdf.open(path) as document:
        current_heading: str | None = None
        for index, pdf_page in enumerate(document, start=1):
            text = pdf_page.get_text("text") or ""
            if len(re.sub(r"\s", "", text)) < 30:
                ocr_needed.append(index)
            for line in text.splitlines():
                if HEADING.match(line.strip()):
                    current_heading = line.strip()
            pages.append(Page(
                document_id=document_id, document_name=document_name, page_number=index,
                text=text, source_url=source_url, version=version,
                publication_date=publication_date, section_heading=current_heading,
            ))
    return pages, ocr_needed


def extract_text_file(
    path: str | Path, *, document_id: str, document_name: str,
    source_url: str | None = None, version: str | None = None,
    publication_date: str | None = None,
) -> list[Page]:
    text = Path(path).read_text(encoding="utf-8")
    return [Page(document_id, document_name, 1, text, source_url, version, publication_date)]

