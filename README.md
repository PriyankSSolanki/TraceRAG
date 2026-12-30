# TraceRAG

TraceRAG is a reproducible benchmark for lexical, dense, and hybrid retrieval over Indian food safety regulations. It reports retrieval quality and latency separately from answer generation and carries document, version, source URL, page, and section metadata through each chunk.

## What it implements

- PDF and text ingestion with PyMuPDF. Pages with little extractable text are reported as needing OCR; OCR is not silently inferred.
- Page-local chunks with configurable whitespace token windows and overlap. Section headings are captured when present and chunks never cross a source page.
- BM25 via `rank-bm25`, Sentence Transformers embeddings in a FAISS inner-product index, and Reciprocal Rank Fusion.
- Rank and score preservation for BM25/dense results in hybrid output, with duplicate chunk IDs fused once.
- Recall@1/3/5/10, MRR, mean retrieval latency, per-query output, and a comparison of which method retrieved a relevant item first.
- A Streamlit search/compare app. An optional OpenAI-compatible answer provider reads its key from `OPENAI_API_KEY`; retrieval and evaluation do not require an API key.

## Setup

Python 3.10 or newer is required. Install the project and test tools:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[dev]"
```

## Corpus workflow

The source catalog is [`data/sources.json`](data/sources.json). It points to FSSAI pages or official PDF files for the Act, Rules, licensing, packaging, labelling/display, and product standards. FSSAI notes that compendia consolidate amendments for reference and the original Gazette notifications prevail; use the source landing pages to check the current material and retain the exact downloaded URL in the generated manifest.

```bash
tracerag fetch-sources
tracerag ingest
tracerag build-index
streamlit run app/streamlit_app.py
```

Downloaded PDFs, extracted pages, and generated indexes are excluded from Git. If the FSSAI site changes its page structure and the downloader cannot unambiguously select a PDF, it stops with an error. Download the intended file manually from its official FSSAI page into `data/raw/`; then rerun `tracerag ingest`. Check `data/raw/manifest.json` after downloads and confirm each version is the intended one.

Scanned pages are listed as `OCR_NEEDED` during ingestion. Supply an OCR-processed text source or add an OCR step before treating those pages as searchable. Page numbers in extracted metadata are one-based PDF page numbers.

## Evaluation labels

Copy [`data/evaluation/questions.template.jsonl`](data/evaluation/questions.template.jsonl) to `data/evaluation/questions.jsonl`. Add questions and manually verify their relevant document IDs, page numbers, or chunk IDs. Mark a row `"review_status":"verified"` only after review. For a reviewed question that cannot be answered from the corpus, set `"answerable":false` and leave relevance fields empty. Unreviewed or unanswerable rows are excluded from recall and MRR; they remain counted separately in the report. The project intentionally does not manufacture verified ground truth.

The initial template is not a benchmark set. Build the requested 50–100 reviewed questions as the source corpus and review capacity allow, then run:

```bash
tracerag evaluate
```

Each run writes a timestamped JSON report to `reports/` containing the retrieval configuration, a SHA-256 hash of the chunk corpus and evaluation dataset, Python/platform details, aggregate and per-query metrics, and failure categories. The configured embedding model and random seed are recorded with the run.

## Architecture

```text
src/tracerag/
  ingestion/       PDF/text extraction and official-source downloader
  preprocessing/   normalization and tokenization
  chunking/        page-aware chunk creation
  retrieval/       BM25, FAISS dense retrieval, RRF
  evaluation/      labelled metrics and failure analysis
  generation/      optional provider interface
  citations.py     page-level source formatting
  cli.py           ingestion, indexing, and evaluation commands
app/               Streamlit interface
configs/           retrieval and chunk settings
data/              source catalog and manually reviewed dataset template
tests/             synthetic unit fixtures
```

## Current limitations

- The Git repository contains no regulatory PDFs; fetch them locally with the source command.
- The dataset template has no verified questions yet, so benchmark metrics are not claimed until labels are reviewed.
- Some FSSAI pages load attachments dynamically. The downloader records those entries as `needs_manual_download` instead of silently choosing a file. Review the generated manifest and fetch those official files manually; product standards can be chapter-wise.
- Embedding model files are fetched by Sentence Transformers on first use and cached by that library; no model weights are committed.
- OCR and answer generation are optional and currently require user-supplied OCR text or provider credentials respectively.

