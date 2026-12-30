import pytest

from tracerag.citations import format_citation
from tracerag.evaluation.metrics import query_metrics
from tracerag.generation.answer import INSUFFICIENT, answer_question
from tracerag.models import Chunk, EvaluationQuestion, SearchResult


def result(cid="c1", page=3):
    return SearchResult(Chunk(cid, "doc", "Food Safety Rules", page, "evidence text",
                              "https://fssai.gov.in/rule.pdf"), 2.0, 1, "bm25")


def test_recall_and_mrr_use_relevance_labels():
    question = EvaluationQuestion("q1", "question", ["doc"], [3], [], review_status="verified")
    metrics = query_metrics([result()], question, (1, 3))
    assert metrics["recall@1"] == 1.0 and metrics["mrr"] == 1.0


def test_recall_is_fraction_of_labelled_relevant_pages():
    question = EvaluationQuestion("q1", "question", ["doc"], [3, 4], [], review_status="verified")
    metrics = query_metrics([result(page=3)], question, (1,))
    assert metrics["recall@1"] == 0.5


def test_metrics_require_manual_review():
    with pytest.raises(ValueError):
        query_metrics([result()], EvaluationQuestion("q1", "question", ["doc"]))


def test_citation_points_to_source_page():
    assert "page=3" in format_citation(result())
    assert "Food Safety Rules" in format_citation(result())


def test_no_evidence_returns_insufficient():
    assert answer_question("unknown", [])["answer"] == INSUFFICIENT

