from pathlib import Path

from docx import Document
from pypdf import PdfReader


def load_document(path: str | Path) -> list[dict]:
    """Load a document and return text grouped by page."""
    source = Path(path)
    suffix = source.suffix.lower()
    if not source.exists():
        raise FileNotFoundError(source)
    if suffix == ".pdf":
        reader = PdfReader(str(source))
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            pages.append({"page": number, "text": text})
        return pages
    if suffix == ".docx":
        document = Document(str(source))
        text = "\n".join(paragraph.text for paragraph in document.paragraphs)
        for table in document.tables:
            rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
            text += "\n" + "\n".join(rows)
        return [{"page": 1, "text": text}]
    if suffix == ".txt":
        text = source.read_text(encoding="utf-8")
        return [{"page": 1, "text": text}]
    raise ValueError(f"Unsupported file type: {suffix}")
