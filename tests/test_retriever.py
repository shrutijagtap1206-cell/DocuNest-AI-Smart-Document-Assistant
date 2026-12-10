from pathlib import Path

import numpy as np

from backend.retriever import retrieve
from database.db import Database


class RankedStore:
    def __init__(self) -> None:
        self.index = type("Index", (), {"ntotal": 2})()

    def search(self, _query: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        scores = np.array([0.99, 0.75], dtype="float32")[:top_k]
        indices = np.array([1, 0], dtype="int64")[:top_k]
        return scores, indices


def _database(path: Path) -> Database:
    db = Database(path)
    rows = []
    for chunk_id, doc_id, name, text in (
        (0, "selected", "selected.txt", "Selected document"),
        (1, "other", "other.txt", "Other document"),
    ):
        db.add_document(doc_id, name, "txt", str(path.parent / name))
        rows.append(
            {
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "doc_name": name,
                "page": 1,
                "chunk_index": 0,
                "text": text,
            }
        )
    db.add_chunks(rows)
    return db


def test_retrieve_filters_beyond_unselected_top_result(
    tmp_path: Path, monkeypatch
) -> None:
    db = _database(tmp_path / "retrieval.db")
    monkeypatch.setattr(
        "backend.retriever.embed_texts",
        lambda _texts: np.zeros((1, 384), dtype="float32"),
    )

    results = retrieve("query", db, RankedStore(), top_k=1, doc_ids=["selected"])

    assert [row["doc_id"] for row in results] == ["selected"]


def test_empty_document_filter_returns_no_results(tmp_path: Path, monkeypatch) -> None:
    db = _database(tmp_path / "empty-filter.db")
    monkeypatch.setattr(
        "backend.retriever.embed_texts",
        lambda _texts: (_ for _ in ()).throw(AssertionError("must not embed")),
    )

    assert retrieve("query", db, RankedStore(), doc_ids=[]) == []
