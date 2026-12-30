from tracerag.chunking.chunker import chunk_pages
from tracerag.models import Page


def test_chunks_preserve_page_and_document_metadata():
    page = Page("doc", "Regulation", 7, "1.2 Definitions\n\n" + "word " * 12,
                "https://example.test/doc.pdf", "v1", "2024-01-01")
    chunks = chunk_pages([page], target_tokens=5, overlap_tokens=1, min_tokens=1)
    assert chunks
    assert all(chunk.document_id == "doc" and chunk.page_number == 7 for chunk in chunks)
    assert all(chunk.source_url == page.source_url and chunk.version == "v1" for chunk in chunks)
    assert all(chunk.section_heading == "1.2 Definitions" for chunk in chunks)


def test_chunking_rejects_invalid_overlap():
    page = Page("doc", "Reg", 1, "some text")
    try:
        chunk_pages([page], target_tokens=4, overlap_tokens=4)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected invalid overlap to be rejected")

