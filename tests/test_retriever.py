from pathlib import Path
from collections import Counter

import numpy as np

from backend.retriever import _query_variants, retrieve
from database.db import Database


class RankedStore:
    def __init__(self) -> None:
        self.index = type("Index", (), {"ntotal": 2})()

    def search(self, _query: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        scores = np.array([0.99, 0.75], dtype="float32")[:top_k]
        indices = np.array([1, 0], dtype="int64")[:top_k]
        return scores, indices


class FixedRankedStore:
    def __init__(self, ranked_ids: list[int], scores: list[float]) -> None:
        self.index = type("Index", (), {"ntotal": len(ranked_ids)})()
        self.ranked_ids = ranked_ids
        self.ranked_scores = scores

    def search(self, _query: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.asarray(self.ranked_scores[:top_k], dtype="float32"),
            np.asarray(self.ranked_ids[:top_k], dtype="int64"),
        )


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


def _many_document_database(
    path: Path,
    document_count: int,
    chunks_per_document: int,
) -> tuple[Database, list[str], list[int], list[float]]:
    db = Database(path)
    doc_ids = [f"doc-{index}" for index in range(document_count)]
    rows = []
    for doc_index, doc_id in enumerate(doc_ids):
        name = f"document-{doc_index}.txt"
        db.add_document(doc_id, name, "txt", str(path.parent / name))
        for chunk_index in range(chunks_per_document):
            chunk_id = doc_index * chunks_per_document + chunk_index
            rows.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "doc_name": name,
                    "page": chunk_index + 1,
                    "chunk_index": chunk_index,
                    "text": f"Facts for {name}, chunk {chunk_index}.",
                }
            )
    db.add_chunks(rows)
    ranked_ids = list(range(document_count * chunks_per_document))
    scores = [1.0 - chunk_id / 100 for chunk_id in ranked_ids]
    return db, doc_ids, ranked_ids, scores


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


def test_diverse_retrieval_keeps_two_chunks_per_selected_document(
    tmp_path: Path,
    monkeypatch,
) -> None:
    db, doc_ids, ranked_ids, scores = _many_document_database(
        tmp_path / "diverse.db",
        document_count=2,
        chunks_per_document=4,
    )
    monkeypatch.setattr(
        "backend.retriever.embed_texts",
        lambda _texts: np.zeros((1, 384), dtype="float32"),
    )
    store = FixedRankedStore(ranked_ids, scores)

    diverse = retrieve(
        "revenue question",
        db,
        store,
        top_k=4,
        doc_ids=doc_ids,
    )
    concentrated = retrieve(
        "revenue question",
        db,
        store,
        top_k=4,
        doc_ids=doc_ids,
        diverse=False,
    )

    assert Counter(chunk["doc_id"] for chunk in diverse) == {
        doc_ids[0]: 2,
        doc_ids[1]: 2,
    }
    assert {chunk["doc_id"] for chunk in concentrated} == {doc_ids[0]}


def test_diversity_expands_top_k_for_five_selected_documents(
    tmp_path: Path,
    monkeypatch,
) -> None:
    db, doc_ids, ranked_ids, scores = _many_document_database(
        tmp_path / "five-docs.db",
        document_count=5,
        chunks_per_document=2,
    )
    monkeypatch.setattr(
        "backend.retriever.embed_texts",
        lambda _texts: np.zeros((1, 384), dtype="float32"),
    )

    results = retrieve(
        "latest facts",
        db,
        FixedRankedStore(ranked_ids, scores),
        top_k=8,
        doc_ids=doc_ids,
    )

    assert len(results) == 10
    assert Counter(chunk["doc_id"] for chunk in results) == {
        doc_id: 2 for doc_id in doc_ids
    }


def test_comparison_query_retrieves_each_part_and_merges_chunks(
    tmp_path: Path,
    monkeypatch,
) -> None:
    query = "How much higher is the 2027 revenue target than 2025 revenue?"
    variants = _query_variants(query)
    db = Database(tmp_path / "comparison.db")
    rows = []
    for index in range(3):
        doc_id = f"comparison-{index}"
        name = f"comparison-{index}.txt"
        db.add_document(doc_id, name, "txt", str(tmp_path / name))
        rows.append(
            {
                "chunk_id": index,
                "doc_id": doc_id,
                "doc_name": name,
                "page": 1,
                "chunk_index": 0,
                "text": f"Evidence from query variant {index}.",
            }
        )
    db.add_chunks(rows)
    embedded_queries = []

    def _embed(texts: list[str]) -> np.ndarray:
        embedded_queries.append(texts[0])
        vector = np.zeros((1, 384), dtype="float32")
        vector[0, 0] = len(embedded_queries)
        return vector

    class QueryAwareStore:
        index = type("Index", (), {"ntotal": 3})()

        def search(self, query_vector: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
            chunk_id = int(query_vector[0, 0]) - 1
            scores = np.full(top_k, -1.0, dtype="float32")
            indices = np.full(top_k, -1, dtype="int64")
            scores[0] = 0.9 - chunk_id * 0.1
            indices[0] = chunk_id
            return scores, indices

    monkeypatch.setattr("backend.retriever.embed_texts", _embed)
    results = retrieve(query, db, QueryAwareStore(), top_k=3)

    assert embedded_queries == variants
    assert {chunk["doc_name"] for chunk in results} == {
        "comparison-0.txt",
        "comparison-1.txt",
        "comparison-2.txt",
    }


def test_query_variants_split_temporal_comparisons() -> None:
    variants = _query_variants(
        "What is the free-cancellation window now, and from 1 Feb 2027?"
    )

    assert len(variants) == 3
    assert "free-cancellation window from 1 Feb 2027?" in variants
