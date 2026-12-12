from pathlib import Path
import tempfile

import fitz
import pytesseract
from PIL import Image


def extract_scanned_pdf(path: str | Path) -> list[dict]:
    """OCR scanned PDF pages with PyMuPDF and Tesseract."""
    document = fitz.open(str(path))
    pages = []
    temp_dir = Path(tempfile.gettempdir())
    for page_number, page in enumerate(document, start=1):
        pixmap = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
        image_path = temp_dir / f"docunest_ocr_{page_number}.png"
        pixmap.save(str(image_path))
        text = pytesseract.image_to_string(Image.open(image_path))
        image_path.unlink(missing_ok=True)
        pages.append({"page": page_number, "text": text})
    return pages
