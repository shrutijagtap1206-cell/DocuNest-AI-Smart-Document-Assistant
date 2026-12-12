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
    max_file_mb: int | None = None,
    max_pages: int | None = None,
    max_docs: int | None = None,
) -> dict:
    """Save, load, chunk, embed and index one uploaded document."""
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in {".pdf", ".docx", ".txt"}:
        raise ValueError(f"Unsupported file type: {suffix}")
    content = bytes(uploaded_file.getbuffer())
    if max_file_mb is not None and len(content) > max_file_mb * 1024 * 1024:
        raise ValueError(f"File '{uploaded_file.name}' exceeds the {max_file_mb} MB limit.")

    doc_id = hashlib.sha256(content).hexdigest()[:16]
    existing_docs = db.list_documents()
    existing = {row["doc_id"] for row in existing_docs}
    if doc_id in existing:
        raise ValueError("This document has already been uploaded.")
    if max_docs is not None and len(existing_docs) >= max_docs:
        raise ValueError(
            f"Document limit reached ({max_docs} documents max). Remove a document first."
        )

    upload_dir.mkdir(parents=True, exist_ok=True)
    destination = upload_dir / f"{doc_id}{suffix}"
    destination.write_bytes(content)
    pages = load_document(destination)
    if max_pages is not None and len(pages) > max_pages:
        destination.unlink(missing_ok=True)
        raise ValueError(
            f"Document '{uploaded_file.name}' exceeds the {max_pages} page limit "
            f"(found {len(pages)} pages)."
        )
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
