import pymupdf

from tracerag.ingestion.pdf import extract_pdf


def test_pdf_extraction_keeps_page_numbers_and_reports_scanned_pages(tmp_path):
    path = tmp_path / "fixture.pdf"
    document = pymupdf.open()
    first = document.new_page()
    first.insert_text((72, 72), "CHAPTER 1\nFood safety regulation text with enough content.")
    document.new_page()
    document.save(path)
    document.close()

    pages, ocr = extract_pdf(path, document_id="fixture", document_name="Fixture",
                             source_url="https://example.test/fixture.pdf", version="v1")
    assert [page.page_number for page in pages] == [1, 2]
    assert pages[0].document_id == "fixture" and pages[0].source_url.endswith("fixture.pdf")
    assert 2 in ocr

