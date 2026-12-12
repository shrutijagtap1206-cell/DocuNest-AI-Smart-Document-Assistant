from pathlib import Path

import faiss
import numpy as np

from config.settings import VECTOR_DIR
from database.db import Database


class VectorStore:
    """FAISS IndexFlatIP persisted alongside SQLite chunk metadata."""

    def __init__(self, directory: Path = VECTOR_DIR) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.index_path = self.directory / "index.faiss"
        self.index = faiss.IndexFlatIP(384)
        if self.index_path.exists() and self.index_path.stat().st_size > 0:
            self.index = faiss.read_index(str(self.index_path))

    def ensure_synced(self, db: Database) -> bool:
        """Rebuild FAISS index if SQLite chunk count or IDs are out of sync."""
        chunk_count, max_chunk_id = db.get_chunk_stats()
        expected_ntotal = (max_chunk_id + 1) if max_chunk_id is not None else 0
        if chunk_count == self.index.ntotal and expected_ntotal == self.index.ntotal:
            return False
        self.rebuild(db)
        return True

    def add(self, vectors: np.ndarray) -> list[int]:
        if vectors.ndim != 2 or vectors.shape[1] != 384:
            raise ValueError("Expected vectors with shape (n, 384)")
        start = self.index.ntotal
        self.index.add(vectors)
        faiss.write_index(self.index, str(self.index_path))
        return list(range(start, start + len(vectors)))

    def search(self, query_vector: np.ndarray, top_k: int = 8) -> tuple[np.ndarray, np.ndarray]:
        if self.index.ntotal == 0:
            return np.empty((0,), dtype="float32"), np.empty((0,), dtype="int64")
        scores, indices = self.index.search(query_vector, min(top_k, self.index.ntotal))
        return scores[0], indices[0]

    def rebuild(self, db: Database) -> None:
        """Rebuild FAISS from current SQLite chunks so removals take effect."""
        from backend.embeddings import embed_texts

        with db.connection() as con:
            rows = con.execute(
                "SELECT doc_id, doc_name, page, chunk_index, text "
                "FROM chunks ORDER BY chunk_id"
            ).fetchall()
        chunk_rows = [dict(row) for row in rows]
        vectors = embed_texts([row["text"] for row in chunk_rows])
        self.index = faiss.IndexFlatIP(384)
        if chunk_rows:
            self.index.add(vectors)
            with db.connection() as con:
                con.execute("DELETE FROM chunks")
                con.executemany(
                    "INSERT INTO chunks(chunk_id, doc_id, doc_name, page, chunk_index, text) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    [
                        (
                            chunk_id,
                            row["doc_id"],
                            row["doc_name"],
                            row["page"],
                            row["chunk_index"],
                            row["text"],
                        )
                        for chunk_id, row in enumerate(chunk_rows)
                    ],
                )
        else:
            with db.connection() as con:
                con.execute("DELETE FROM chunks")
        faiss.write_index(self.index, str(self.index_path))
