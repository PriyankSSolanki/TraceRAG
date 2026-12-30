from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

from tracerag.chunking.chunker import chunk_pages
from tracerag.evaluation.dataset import load_questions
from tracerag.evaluation.metrics import compare_failure_modes, evaluate_retriever
from tracerag.ingestion.pdf import extract_pdf, extract_text_file
from tracerag.ingestion.sources import download_sources
from tracerag.models import Page
from tracerag.retrieval.bm25 import BM25Retriever
from tracerag.retrieval.dense import DenseRetriever
from tracerag.retrieval.hybrid import HybridRetriever
from tracerag.storage import load_chunks, save_jsonl


def _config(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _read_pages(raw_dir: Path, manifest_path: Path | None) -> list[Page]:
    pages = []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path and manifest_path.exists() else []
    by_file = {row["local_path"]: row for row in manifest if row.get("local_path")}
    for path in sorted(raw_dir.rglob("*")):
        if path.suffix.casefold() not in {".pdf", ".txt"}:
            continue
        row = by_file.get(path.name, {})
        doc_id = row.get("document_id", path.stem)
        name = row.get("name", path.stem.replace("_", " "))
        metadata = {"document_id": doc_id, "document_name": name,
                    "source_url": row.get("download_url") or row.get("source_url"),
                    "version": row.get("version"), "publication_date": row.get("publication_date")}
        if path.suffix.casefold() == ".pdf":
            extracted, ocr_pages = extract_pdf(path, **metadata)
            pages.extend(extracted)
            if ocr_pages:
                print(f"OCR_NEEDED {path.name}: pages {ocr_pages}")
        else:
            pages.extend(extract_text_file(path, **metadata))
    return pages


def main() -> None:
    parser = argparse.ArgumentParser(prog="tracerag")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch-sources", help="Download catalogued official FSSAI PDFs")
    fetch.add_argument("--catalog", default="data/sources.json")
    fetch.add_argument("--raw-dir", default="data/raw")
    ingest = commands.add_parser("ingest", help="Extract page text and chunk local source files")
    ingest.add_argument("--raw-dir", default="data/raw")
    ingest.add_argument("--manifest", default="data/raw/manifest.json")
    ingest.add_argument("--config", default="configs/default.yaml")
    ingest.add_argument("--pages", default="data/processed/pages.jsonl")
    ingest.add_argument("--chunks", default="data/processed/chunks.jsonl")
    build = commands.add_parser("build-index", help="Build a persistent FAISS dense index")
    build.add_argument("--chunks", default="data/processed/chunks.jsonl")
    build.add_argument("--config", default="configs/default.yaml")
    build.add_argument("--index-dir", default="indexes")
    evaluate = commands.add_parser("evaluate", help="Compare BM25, dense, and hybrid retrieval")
    evaluate.add_argument("--chunks", default="data/processed/chunks.jsonl")
    evaluate.add_argument("--questions", default="data/evaluation/questions.jsonl")
    evaluate.add_argument("--config", default="configs/default.yaml")
    evaluate.add_argument("--reports-dir", default="reports")
    args = parser.parse_args()

    if args.command == "fetch-sources":
        downloaded = download_sources(args.catalog, args.raw_dir)
        print(json.dumps(downloaded, indent=2, ensure_ascii=False))
    elif args.command == "ingest":
        cfg = _config(args.config)
        pages = _read_pages(Path(args.raw_dir), Path(args.manifest))
        chunks = chunk_pages(pages, **cfg["chunking"])
        save_jsonl(args.pages, pages)
        save_jsonl(args.chunks, chunks)
        print(f"Extracted {len(pages)} pages into {len(chunks)} chunks.")
    elif args.command == "build-index":
        cfg = _config(args.config)
        retriever = DenseRetriever(load_chunks(args.chunks), **cfg["embedding"])
        retriever.save(args.index_dir)
        print(f"Saved dense index to {args.index_dir}")
    elif args.command == "evaluate":
        cfg = _config(args.config)
        chunks = load_chunks(args.chunks)
        questions = load_questions(args.questions, require_verified=True)
        if not questions:
            raise SystemExit("No manually verified questions found; see data/evaluation/questions.template.jsonl")
        dense = DenseRetriever(chunks, **cfg["embedding"])
        retrievers = {"bm25": BM25Retriever(chunks, cfg["retrieval"]["bm25_k1"], cfg["retrieval"]["bm25_b"]),
                      "dense": dense}
        retrievers["hybrid"] = HybridRetriever(retrievers["bm25"], dense, cfg["retrieval"]["rrf_k"])
        digest = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        report = {"created_at": datetime.now(timezone.utc).isoformat(),
                  "config": cfg, "corpus_chunk_count": len(chunks),
                  "corpus_sha256": digest(args.chunks),
                  "evaluation_dataset": args.questions,
                  "evaluation_dataset_sha256": digest(args.questions),
                  "runtime": {"python": sys.version, "platform": platform.platform()},
                  "strategies": {}}
        failures = {}
        for name, retriever in retrievers.items():
            aggregate, per_query = evaluate_retriever(
                retriever, questions, cfg["retrieval"]["top_k"], tuple(cfg["evaluation"]["ks"]))
            report["strategies"][name] = {"aggregate": aggregate, "per_query": per_query}
            failures[name] = per_query
        report["failure_analysis"] = compare_failure_modes(failures)
        output = Path(args.reports_dir) / f"run-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Report saved to {output}")
        print(json.dumps({name: data["aggregate"] for name, data in report["strategies"].items()}, indent=2))


if __name__ == "__main__":
    main()

