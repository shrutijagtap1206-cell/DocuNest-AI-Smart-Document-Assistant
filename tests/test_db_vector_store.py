from pathlib import Path

from database.db import Database


def test_database_document_chunk_remove(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.db")
    db.add_document("doc1", "sample.txt", "txt", "/tmp/sample.txt")
    db.add_chunks(
        [
            {
                "chunk_id": 0,
                "doc_id": "doc1",
                "doc_name": "sample.txt",
                "page": 1,
                "chunk_index": 0,
                "text": "Test text",
            }
        ]
    )
    assert db.get_document_chunks("doc1")[0]["text"] == "Test text"
    db.remove_document("doc1")
    assert db.list_documents() == []


def test_database_supports_multi_document_filter(tmp_path: Path) -> None:
    db = Database(tmp_path / "multi.db")
    for doc_id, name in (("doc1", "one.txt"), ("doc2", "two.txt")):
        db.add_document(doc_id, name, "txt", f"/tmp/{name}")
        db.add_chunks(
            [
                {
                    "chunk_id": int(doc_id[-1]) - 1,
                    "doc_id": doc_id,
                    "doc_name": name,
                    "page": 1,
                    "chunk_index": 0,
                    "text": f"Text in {name}",
                }
            ]
        )
    assert len(db.list_documents()) == 2
    assert db.get_document_chunks("doc1")[0]["doc_name"] == "one.txt"
