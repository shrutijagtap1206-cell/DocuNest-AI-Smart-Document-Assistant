from backend.embeddings import embed_texts
from backend.vector_store import VectorStore
from database.db import Database


def retrieve(
    query: str,
    db: Database,
    store: VectorStore,
    top_k: int = 4,
    doc_ids: list[str] | None = None,
) -> list[dict]:
    """Retrieve grounded chunks, optionally filtering by document IDs."""
    if store.index.ntotal == 0 or doc_ids == []:
        return []
    query_vector = embed_texts([query])
    fetch_count = store.index.ntotal if doc_ids is not None else top_k
    scores, indices = store.search(query_vector, fetch_count)
    if not len(indices):
        return []
    placeholders = ",".join("?" for _ in indices if int(_) >= 0)
    params = [int(index) for index in indices if int(index) >= 0]
    if not params:
        return []
    with db.connection() as con:
        sql = (
            "SELECT chunk_id, doc_id, doc_name, page, chunk_index, text "
            f"FROM chunks WHERE chunk_id IN ({placeholders})"
        )
        if doc_ids is not None:
            sql += " AND doc_id IN (" + ",".join("?" for _ in doc_ids) + ")"
        params.extend(doc_ids or [])
        rows = con.execute(sql, params).fetchall()
    by_id = {row["chunk_id"]: dict(row) for row in rows}
    results = []
    for score, index in zip(scores, indices, strict=False):
        chunk = by_id.get(int(index))
        if chunk:
            chunk["score"] = float(score)
            results.append(chunk)
            if len(results) >= top_k:
                break
    return results
