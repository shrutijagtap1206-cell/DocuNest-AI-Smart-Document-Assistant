from pathlib import Path

from pypdf import PdfWriter
from docx import Document

from backend.chunker import chunk_pages
from backend.document_loader import load_document
from backend.text_cleaner import clean_text


def test_load_txt_and_clean(tmp_path: Path) -> None:
    path = tmp_path / "sample.txt"
    path.write_text("  Hello\n\n\nworld  ", encoding="utf-8")
    pages = load_document(path)
    assert pages[0]["page"] == 1
    assert clean_text(pages[0]["text"]) == "Hello\n\nworld"


def test_chunk_pages_keep_metadata() -> None:
    chunks = chunk_pages(
        [{"page": 3, "text": "This is a test document with enough text."}],
        "doc1",
        "sample.pdf",
        chunk_size=20,
        chunk_overlap=5,
    )
    assert chunks
    assert all(chunk["doc_id"] == "doc1" for chunk in chunks)
    assert all(chunk["doc_name"] == "sample.pdf" for chunk in chunks)
    assert all(chunk["page"] == 3 for chunk in chunks)


def test_load_pdf_preserves_page_number(tmp_path: Path) -> None:
    path = tmp_path / "sample.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    writer.write(path)
    pages = load_document(path)
    assert pages == [{"page": 1, "text": ""}]


def test_load_docx_table(tmp_path: Path) -> None:
    path = tmp_path / "sample.docx"
    document = Document()
    document.add_table(rows=1, cols=2)
    document.tables[0].cell(0, 0).text = "Name"
    document.tables[0].cell(0, 1).text = "Value"
    document.save(path)
    pages = load_document(path)
    assert "Name | Value" in pages[0]["text"]
