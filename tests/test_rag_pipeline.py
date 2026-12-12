from pathlib import Path

import pytest
import requests

from backend.chunker import chunk_pages
from backend.embeddings import embed_texts
from backend.llm import (
    CONTEXT_TOKEN_BUDGET,
    NOT_FOUND,
    _build_context,
    _estimate_tokens,
    generate_answer,
)
from backend.rag_pipeline import answer_question
from backend.retriever import retrieve
from backend.vector_store import VectorStore
from database.db import Database


def test_context_uses_file_labels_and_stays_within_token_budget() -> None:
    context = _build_context(
        [
            {
                "doc_name": "report.pdf",
                "page": 7,
                "text": "Revenue target details. " * 2500,
            },
            {
                "doc_name": "minutes.docx",
                "page": 2,
                "text": "Additional details.",
            },
        ]
    )

    assert "[File: report.pdf | page 7]" in context
    assert _estimate_tokens(context) <= CONTEXT_TOKEN_BUDGET


def test_local_grounded_prompt_prioritizes_latest_conflicts(monkeypatch) -> None:
    captured = {}
    monkeypatch.setattr("backend.llm._active_provider", lambda: "ollama")
    monkeypatch.setattr(
        "backend.llm._call_ollama",
        lambda prompt: captured.setdefault("prompt", prompt) or "answer",
    )

    generate_answer(
        [{"doc_name": "minutes.docx", "page": 2, "text": "The latest value is 72 hours."}],
        "What is the latest value?",
    )

    assert "[File: minutes.docx | page 2]" in captured["prompt"]
    assert "prefer the most recent source by effective date, version number, or meeting date" in captured["prompt"]
    assert "state the older value as well" in captured["prompt"]


def test_index_sample_text_and_retrieve_answer(tmp_path: Path, monkeypatch) -> None:
    db = Database(tmp_path / "docunest.db")
    vector_dir = tmp_path / "vector_store"
    store = VectorStore(vector_dir)

    doc_id = "sampledoc001"
    doc_name = "mars_facts.txt"
    sample_text = (
        "DocuNest internal project notes. "
        "The secret launch code for the Mars rover is ORION-42. "
        "Testing begins in September."
    )
    chunks = chunk_pages([{"page": 1, "text": sample_text}], doc_id, doc_name)
    vectors = embed_texts([chunk["text"] for chunk in chunks])
    chunk_ids = store.add(vectors)
    for chunk, chunk_id in zip(chunks, chunk_ids, strict=True):
        chunk["chunk_id"] = chunk_id

    db.add_document(doc_id, doc_name, "txt", str(tmp_path / doc_name))
    db.add_chunks(chunks)

    # Simulate app restart by reloading the persisted FAISS index from disk.
    reloaded_store = VectorStore(vector_dir)
    assert reloaded_store.index.ntotal == len(chunks)

    question = "What is the secret launch code for the Mars rover?"
    retrieved = retrieve(question, db, reloaded_store, top_k=4, doc_ids=[doc_id])

    assert retrieved
    assert any("ORION-42" in chunk["text"] for chunk in retrieved)

    monkeypatch.setattr(
        "backend.rag_pipeline.generate_answer",
        lambda context_chunks, _q: (
            "ORION-42"
            if any("ORION-42" in chunk["text"] for chunk in context_chunks)
            else NOT_FOUND
        ),
    )
    result = answer_question(question, db, reloaded_store, top_k=4, doc_ids=[doc_id])
    assert result["sources"]
    assert "ORION-42" in result["answer"]


def test_vector_store_ensure_synced_rebuilds_missing_index(tmp_path: Path) -> None:
    db = Database(tmp_path / "sync.db")
    doc_id = "doc_sync"
    chunks = chunk_pages([{"page": 1, "text": "Quantum flux capacitor manual."}], doc_id, "q.txt")
    for idx, chunk in enumerate(chunks):
        chunk["chunk_id"] = idx
    db.add_document(doc_id, "q.txt", "txt", str(tmp_path / "q.txt"))
    db.add_chunks(chunks)

    store = VectorStore(tmp_path / "missing_vectors")
    assert store.index.ntotal == 0
    assert store.ensure_synced(db) is True
    assert store.index.ntotal == len(chunks)
    assert store.ensure_synced(db) is False


def test_generate_answer_surfaces_ollama_error_instead_of_fallback(monkeypatch) -> None:
    def _fail_post(*_args, **_kwargs):
        raise requests.ConnectionError("connection refused on port 11434")

    monkeypatch.setattr("backend.llm.requests.post", _fail_post)

    with pytest.raises(RuntimeError, match="connection refused on port 11434"):
        generate_answer(
            [{"doc_name": "a.txt", "page": 1, "text": "Some context."}],
            "What is here?",
        )


def test_generate_answer_surfaces_empty_ollama_response(monkeypatch) -> None:
    class EmptyResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"response": "   "}

    monkeypatch.setattr("backend.llm.requests.post", lambda *_a, **_kw: EmptyResponse())

    with pytest.raises(RuntimeError, match="empty response"):
        generate_answer(
            [{"doc_name": "a.txt", "page": 1, "text": "Some context."}],
            "What is here?",
        )
