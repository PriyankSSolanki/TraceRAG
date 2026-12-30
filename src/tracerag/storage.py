from __future__ import annotations

import json
from pathlib import Path

from tracerag.models import Chunk, Page


def save_jsonl(path: str | Path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            value = row.to_dict() if hasattr(row, "to_dict") else row
            handle.write(json.dumps(value, ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def load_chunks(path: str | Path) -> list[Chunk]:
    return [Chunk.from_dict(row) for row in load_jsonl(path)]


def load_pages(path: str | Path) -> list[Page]:
    return [Page(**row) for row in load_jsonl(path)]

