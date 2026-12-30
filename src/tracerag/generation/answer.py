from __future__ import annotations

import os

from tracerag.citations import evidence_context, format_citation
from tracerag.models import SearchResult

INSUFFICIENT = "Insufficient evidence in the indexed documents to answer this question."


class AnswerProvider:
    def answer(self, question: str, evidence: str) -> str:
        raise NotImplementedError


class OpenAICompatibleProvider(AnswerProvider):
    """Optional chat-completions provider; credentials are read from environment."""

    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1"):
        self.model, self.base_url = model, base_url.rstrip("/")

    def answer(self, question: str, evidence: str) -> str:
        import requests
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("Set OPENAI_API_KEY to enable answer generation")
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": self.model, "temperature": 0,
                  "messages": [{"role": "system", "content":
                    "Answer only from supplied evidence. If evidence does not support an answer, "
                    "say the evidence is insufficient. Cite source names and page numbers."},
                    {"role": "user", "content": f"Question: {question}\n\nEvidence:\n{evidence}"}]},
            timeout=90,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()


def answer_question(question: str, results: list[SearchResult],
                    provider: AnswerProvider | None = None) -> dict:
    if not results or not any(result.chunk.text.strip() for result in results):
        return {"answer": INSUFFICIENT, "citations": []}
    if provider is None:
        return {"answer": "Answer generation is disabled. Review the retrieved evidence below.",
                "citations": [format_citation(result) for result in results]}
    answer = provider.answer(question, evidence_context(results))
    return {"answer": answer, "citations": [format_citation(result) for result in results]}

