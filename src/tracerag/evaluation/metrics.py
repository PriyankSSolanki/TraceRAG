from __future__ import annotations

import time
from collections import defaultdict

from tracerag.models import EvaluationQuestion, SearchResult


def is_relevant(result: SearchResult, question: EvaluationQuestion) -> bool:
    chunk = result.chunk
    if question.relevant_chunk_ids:
        return chunk.chunk_id in question.relevant_chunk_ids
    return (chunk.document_id in question.relevant_document_ids
            and (not question.relevant_page_numbers
                 or chunk.page_number in question.relevant_page_numbers))


def query_metrics(results: list[SearchResult], question: EvaluationQuestion,
                  ks: tuple[int, ...] = (1, 3, 5, 10)) -> dict[str, float | int | str | None]:
    if question.review_status != "verified":
        raise ValueError(f"Question {question.question_id} is not manually verified")
    if not question.relevant_chunk_ids and not question.relevant_document_ids:
        return {"question_id": question.question_id, **{f"recall@{k}": None for k in ks}, "mrr": None}
    found_rank = next((result.rank for result in results if is_relevant(result, question)), None)
    row: dict[str, float | int | str | None] = {"question_id": question.question_id}
    if question.relevant_chunk_ids:
        relevant_total = len(set(question.relevant_chunk_ids))
        retrieved_relevant = lambda subset: len({r.chunk.chunk_id for r in subset
                                                  if r.chunk.chunk_id in question.relevant_chunk_ids})
    elif question.relevant_document_ids and question.relevant_page_numbers:
        relevant_pairs = {(doc_id, page) for doc_id in question.relevant_document_ids
                          for page in question.relevant_page_numbers}
        relevant_total = len(relevant_pairs)
        retrieved_relevant = lambda subset: len({(r.chunk.document_id, r.chunk.page_number)
                                                  for r in subset
                                                  if (r.chunk.document_id, r.chunk.page_number)
                                                  in relevant_pairs})
    else:
        relevant_total = len(set(question.relevant_document_ids))
        retrieved_relevant = lambda subset: len({r.chunk.document_id for r in subset
                                                  if r.chunk.document_id
                                                  in question.relevant_document_ids})
    for k in ks:
        row[f"recall@{k}"] = retrieved_relevant(results[:k]) / relevant_total
    row["mrr"] = 0.0 if found_rank is None else 1.0 / found_rank
    return row


def timed_search(retriever, query: str, top_k: int) -> tuple[list[SearchResult], float]:
    start = time.perf_counter()
    results = retriever.search(query, top_k)
    return results, (time.perf_counter() - start) * 1000


def evaluate_retriever(retriever, questions: list[EvaluationQuestion], top_k: int = 10,
                       ks: tuple[int, ...] = (1, 3, 5, 10)) -> tuple[dict, list[dict]]:
    per_query = []
    metric_keys = [f"recall@{k}" for k in ks] + ["mrr"]
    aggregate: dict[str, float | int | None] = {}
    latencies = []
    if questions:
        # Exclude one-time model/kernel setup from measured per-query retrieval latency.
        retriever.search(questions[0].question, top_k)
    for question in questions:
        results, latency = timed_search(retriever, question.question, top_k)
        row = query_metrics(results, question, ks)
        row["latency_ms"] = latency
        row["retrieved_chunk_ids"] = [result.chunk.chunk_id for result in results]
        per_query.append(row)
        if row["mrr"] is not None:
            latencies.append(latency)
    for key in metric_keys:
        values = [row[key] for row in per_query if row[key] is not None]
        aggregate[key] = sum(values) / len(values) if values else None
    aggregate["mean_latency_ms"] = sum(latencies) / len(latencies) if latencies else None
    aggregate["labelled_query_count"] = len(latencies)
    aggregate["unanswerable_query_count"] = len(per_query) - len(latencies)
    return aggregate, per_query


def compare_failure_modes(results_by_strategy: dict[str, list[dict]]) -> list[dict]:
    by_question: dict[str, dict[str, float]] = defaultdict(dict)
    for strategy, rows in results_by_strategy.items():
        for row in rows:
            if row.get("mrr") is not None:
                by_question[row["question_id"]][strategy] = float(row["mrr"])
    output = []
    for question_id, values in by_question.items():
        if len(values) < 2:
            continue
        best = max(values, key=values.get)
        output.append({"question_id": question_id, "best_strategy": best,
                       "mrr_by_strategy": values,
                       "no_relevant_result": all(value == 0 for value in values.values())})
    return output

