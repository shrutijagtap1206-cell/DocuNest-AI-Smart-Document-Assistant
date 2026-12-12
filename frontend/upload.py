import hashlib
from pathlib import Path

from backend.chunker import chunk_pages
from backend.document_loader import load_document
from backend.embeddings import embed_texts
from backend.vector_store import VectorStore
from config.settings import UPLOAD_DIR, settings
from database.db import Database


def process_document(
    uploaded_file,
    db: Database,
    store: VectorStore,
    upload_dir: Path = UPLOAD_DIR,
) -> dict:
    """Save, load, chunk, embed and index one uploaded document."""
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in {".pdf", ".docx", ".txt"}:
        raise ValueError(f"Unsupported file type: {suffix}")
    content = uploaded_file.getbuffer()
    doc_id = hashlib.sha256(bytes(content)).hexdigest()[:16]
    existing = {row["doc_id"] for row in db.list_documents()}
    if doc_id in existing:
        raise ValueError("This document has already been uploaded.")

    upload_dir.mkdir(parents=True, exist_ok=True)
    destination = upload_dir / f"{doc_id}{suffix}"
    destination.write_bytes(bytes(content))
    pages = load_document(destination)
    chunks = chunk_pages(
        pages,
        doc_id,
        uploaded_file.name,
        settings.chunk_size,
        settings.chunk_overlap,
    )
    if not chunks:
        destination.unlink(missing_ok=True)
        raise ValueError("No readable text was found in the document.")

    vectors = embed_texts([chunk["text"] for chunk in chunks])
    chunk_ids = store.add(vectors)
    for chunk, chunk_id in zip(chunks, chunk_ids, strict=True):
        chunk["chunk_id"] = chunk_id

    try:
        db.add_document(doc_id, uploaded_file.name, suffix.lstrip("."), str(destination))
        db.add_chunks(chunks)
    except Exception:
        db.remove_document(doc_id)
        store.rebuild(db)
        destination.unlink(missing_ok=True)
        raise
    return {"doc_id": doc_id, "doc_name": uploaded_file.name, "chunk_count": len(chunks)}
