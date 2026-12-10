from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.text_cleaner import clean_text


def chunk_pages(
    pages: list[dict],
    doc_id: str,
    doc_name: str,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
) -> list[dict]:
    """Split each page while retaining document and page metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    chunk_index = 0
    for page in pages:
        cleaned = clean_text(page["text"])
        if not cleaned:
            continue
        for piece in splitter.split_text(cleaned):
            chunks.append(
                {
                    "chunk_id": 0,
                    "doc_id": doc_id,
                    "doc_name": doc_name,
                    "page": int(page["page"]),
                    "chunk_index": chunk_index,
                    "text": piece,
                }
            )
            chunk_index += 1
    return chunks
