import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable

from config.settings import DB_PATH


class Database:
    """Small SQLite wrapper for documents, chunks and chat history."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def connection(self):
        con = sqlite3.connect(self.db_path)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        try:
            yield con
            con.commit()
        finally:
            con.close()

    def _initialize(self) -> None:
        schema = Path(__file__).with_name("schema.sql")
        with self.connection() as con:
            con.executescript(schema.read_text(encoding="utf-8"))

    def add_document(self, doc_id: str, doc_name: str, file_type: str, file_path: str) -> None:
        with self.connection() as con:
            con.execute(
                "INSERT OR REPLACE INTO documents(doc_id, doc_name, file_type, file_path) "
                "VALUES (?, ?, ?, ?)",
                (doc_id, doc_name, file_type, file_path),
            )

    def add_chunks(self, rows: Iterable[dict]) -> None:
        with self.connection() as con:
            con.executemany(
                "INSERT INTO chunks(chunk_id, doc_id, doc_name, page, chunk_index, text) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        row["chunk_id"],
                        row["doc_id"],
                        row["doc_name"],
                        row["page"],
                        row["chunk_index"],
                        row["text"],
                    )
                    for row in rows
                ],
            )

    def get_document_chunks(self, doc_id: str) -> list[dict]:
        with self.connection() as con:
            rows = con.execute(
                "SELECT chunk_id, doc_id, doc_name, page, chunk_index, text "
                "FROM chunks WHERE doc_id=? ORDER BY chunk_id",
                (doc_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_chunk_stats(self, doc_ids: list[str] | None = None) -> tuple[int, int | None]:
        """Return (chunk_count, max_chunk_id) across all or selected documents."""
        with self.connection() as con:
            if doc_ids is None:
                row = con.execute(
                    "SELECT COUNT(*) AS cnt, MAX(chunk_id) AS max_id FROM chunks"
                ).fetchone()
            elif not doc_ids:
                return 0, None
            else:
                placeholders = ",".join("?" for _ in doc_ids)
                row = con.execute(
                    f"SELECT COUNT(*) AS cnt, MAX(chunk_id) AS max_id "
                    f"FROM chunks WHERE doc_id IN ({placeholders})",
                    [str(doc_id) for doc_id in doc_ids],
                ).fetchone()
        return int(row["cnt"]), row["max_id"]

    def list_documents(self) -> list[dict]:
        with self.connection() as con:
            rows = con.execute(
                "SELECT doc_id, doc_name, file_type, file_path, category, created_at "
                "FROM documents ORDER BY created_at DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def remove_document(self, doc_id: str) -> None:
        with self.connection() as con:
            con.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            con.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))

    def set_category(self, doc_id: str, category: str) -> None:
        with self.connection() as con:
            con.execute("UPDATE documents SET category=? WHERE doc_id=?", (category, doc_id))

    def add_chat(self, conversation_id: str, role: str, content: str) -> None:
        with self.connection() as con:
            con.execute(
                "INSERT INTO chat_history(conversation_id, role, content) VALUES (?, ?, ?)",
                (conversation_id, role, content),
            )

    def get_chat_history(self, conversation_id: str) -> list[dict]:
        with self.connection() as con:
            rows = con.execute(
                "SELECT role, content, created_at FROM chat_history "
                "WHERE conversation_id=? ORDER BY id",
                (conversation_id,),
            ).fetchall()
        return [dict(row) for row in rows]
