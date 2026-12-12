import logging
import sys

from backend.embeddings import embed_texts
from backend.vector_store import VectorStore
from database.db import Database


def _get_terminal_logger() -> logging.Logger:
    logger = logging.getLogger("docunest.terminal")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("[DocuNest DEBUG] %(message)s"))
        logger.addHandler(handler)
    return logger


def _log_retrieval_debug(
    doc_ids: list[str] | None,
    faiss_ntotal: int,
    sqlite_chunk_count: int,
    results: list[dict],
) -> None:
    logger = _get_terminal_logger()
    logger.info("selected_doc_ids=%s", doc_ids)
    logger.info("faiss_vectors=%d", faiss_ntotal)
    logger.info("sqlite_chunks_for_selection=%d", sqlite_chunk_count)
    logger.info(
        "top_k_chunks=%s",
        [(row["chunk_id"], round(float(row["score"]), 4)) for row in results],
    )
    for rank, row in enumerate(results, start=1):
        preview = row["text"][:200].replace("\n", " ")
        logger.info(
            "chunk[%d] id=%s score=%.4f text=%r",
            rank,
            row["chunk_id"],
            float(row["score"]),
            preview,
        )


def retrieve(
    query: str,
    db: Database,
    store: VectorStore,
    top_k: int = 4,
    doc_ids: list[str] | None = None,
) -> list[dict]:
    """Retrieve grounded chunks, optionally filtering by document IDs."""
    normalized_doc_ids = [str(doc_id) for doc_id in doc_ids] if doc_ids is not None else None
    sqlite_chunk_count, _ = db.get_chunk_stats(normalized_doc_ids)

    if store.index.ntotal == 0 or normalized_doc_ids == []:
        _log_retrieval_debug(normalized_doc_ids, store.index.ntotal, sqlite_chunk_count, [])
        return []

    query_vector = embed_texts([query])
    fetch_count = store.index.ntotal if normalized_doc_ids is not None else top_k
    scores, indices = store.search(query_vector, fetch_count)
    valid_indices = [int(index) for index in indices if int(index) >= 0]
    if not valid_indices:
        _log_retrieval_debug(normalized_doc_ids, store.index.ntotal, sqlite_chunk_count, [])
        return []

    with db.connection() as con:
        if normalized_doc_ids is not None:
            doc_placeholders = ",".join("?" for _ in normalized_doc_ids)
            rows = con.execute(
                "SELECT chunk_id, doc_id, doc_name, page, chunk_index, text "
                f"FROM chunks WHERE doc_id IN ({doc_placeholders})",
                normalized_doc_ids,
            ).fetchall()
        else:
            id_placeholders = ",".join("?" for _ in valid_indices)
            rows = con.execute(
                "SELECT chunk_id, doc_id, doc_name, page, chunk_index, text "
                f"FROM chunks WHERE chunk_id IN ({id_placeholders})",
                valid_indices,
            ).fetchall()

    by_id = {int(row["chunk_id"]): dict(row) for row in rows}
    results = []
    for score, index in zip(scores, indices, strict=False):
        chunk = by_id.get(int(index))
        if chunk:
            chunk["score"] = float(score)
            results.append(chunk)
            if len(results) >= top_k:
                break

    _log_retrieval_debug(normalized_doc_ids, store.index.ntotal, sqlite_chunk_count, results)
    return results
