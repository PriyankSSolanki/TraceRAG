from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from tracerag.models import EvaluationQuestion


def load_questions(path: str | Path, require_verified: bool = False) -> list[EvaluationQuestion]:
    questions = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        question = EvaluationQuestion(**json.loads(line))
        if require_verified and question.review_status != "verified":
            continue
        questions.append(question)
    return questions


def save_questions(path: str | Path, questions: list[EvaluationQuestion]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(json.dumps(asdict(question), ensure_ascii=False)
                                  for question in questions) + "\n", encoding="utf-8")

