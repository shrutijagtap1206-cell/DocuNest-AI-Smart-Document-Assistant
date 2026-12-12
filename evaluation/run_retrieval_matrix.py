import json
import tempfile
from pathlib import Path

import pandas as pd

from backend.chunker import chunk_pages
from backend.document_loader import load_document
from backend.embeddings import embed_texts
from backend.rag_pipeline import answer_question
from backend.vector_store import VectorStore
from config.settings import settings
from database.db import Database
from evaluation.answer_evaluation import answer_correctness


ROOT = Path(__file__).resolve().parent.parent
TOP_K_VALUES = (4, 8)
CHUNK_SIZES = (500, 800, 1200)
DIVERSITY_VALUES = (False, True)


def _build_index(
    documents: list[dict],
    root: Path,
    chunk_size: int,
) -> tuple[Database, VectorStore]:
    db = Database(root / "docunest.db")
    store = VectorStore(root / "vector_store")
    for document in documents:
        pages = load_document(document["file_path"])
        chunks = chunk_pages(
            pages,
            document["doc_id"],
            document["doc_name"],
            chunk_size,
            settings.chunk_overlap,
        )
        db.add_document(
            document["doc_id"],
            document["doc_name"],
            document["file_type"],
            document["file_path"],
        )
        if not chunks:
            continue
        chunk_ids = store.add(embed_texts([chunk["text"] for chunk in chunks]))
        for chunk, chunk_id in zip(chunks, chunk_ids, strict=True):
            chunk["chunk_id"] = chunk_id
        db.add_chunks(chunks)
    return db, store


def run_matrix(
    db: Database | None = None,
    dataset_path: Path | None = None,
    report_path: Path | None = None,
) -> Path:
    """Run the chunk-size, top-k, and diversity matrix using local Ollama."""
    if settings.is_deploy or settings.llm_provider != "ollama":
        raise RuntimeError(
            "The retrieval matrix uses local Ollama to avoid hosted API calls. "
            "Run it with APP_MODE=local and LLM_PROVIDER=ollama."
        )

    db = db or Database()
    dataset_path = dataset_path or ROOT / "evaluation" / "test_dataset.json"
    report_path = report_path or ROOT / "evaluation" / "reports" / "retrieval_matrix.md"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases = [item for item in dataset if item.get("matrix_case")]
    if not cases:
        raise ValueError(f"No matrix cases found in {dataset_path}")

    documents = db.list_documents()
    documents_by_name = {document["doc_name"]: document for document in documents}
    required_names = {
        name
        for case in cases
        for name in case.get("expected_docs", [])
    }
    missing_names = sorted(required_names - documents_by_name.keys())
    if missing_names:
        raise RuntimeError(
            "Cannot run the SLH retrieval matrix; these expected documents are not "
            f"available in the local index: {', '.join(missing_names)}. "
            "Per-session uploads in the public app are isolated; provide local copies."
        )
    missing_files = sorted(
        document["doc_name"]
        for document in documents
        if not Path(document["file_path"]).is_file()
    )
    if missing_files:
        raise RuntimeError(
            "Cannot re-chunk the matrix corpus because these source files are missing: "
            + ", ".join(missing_files)
        )

    rows = []
    with tempfile.TemporaryDirectory(prefix="docunest-retrieval-matrix-") as temp_dir:
        temp_root = Path(temp_dir)
        for chunk_size in CHUNK_SIZES:
            indexed_db, store = _build_index(
                documents,
                temp_root / str(chunk_size),
                chunk_size,
            )
            selected_doc_ids = [document["doc_id"] for document in documents]
            for top_k in TOP_K_VALUES:
                for diverse in DIVERSITY_VALUES:
                    hits = []
                    correctness_scores = []
                    for case in cases:
                        result = answer_question(
                            case["question"],
                            indexed_db,
                            store,
                            top_k=top_k,
                            doc_ids=selected_doc_ids,
                            diverse=diverse,
                        )
                        retrieved_docs = {
                            source["doc_name"] for source in result["sources"]
                        }
                        expected_docs = set(case.get("expected_docs", []))
                        if expected_docs:
                            hits.append(bool(expected_docs & retrieved_docs))
                        correctness_scores.append(
                            answer_correctness(
                                result["answer"],
                                case.get("expected_answer_facts", []),
                            )
                        )
                    rows.append(
                        {
                            "TOP_K": top_k,
                            "chunk_size": chunk_size,
                            "diversity": diverse,
                            "hit_rate@k": (
                                sum(hits) / len(hits) if hits else None
                            ),
                            "answer_correctness": (
                                sum(correctness_scores) / len(correctness_scores)
                                if correctness_scores else None
                            ),
                        }
                    )

    frame = pd.DataFrame(rows)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    order = frame.sort_values(
        ["hit_rate@k", "answer_correctness"],
        ascending=False,
        na_position="last",
    )
    best = order.iloc[0]
    report = [
        "# Retrieval Configuration Matrix",
        "",
        f"Evaluated {len(cases)} SLH questions using local Ollama.",
        "",
        frame.to_markdown(index=False),
        "",
        "## Best measured configuration",
        (
            f"- TOP_K: {int(best['TOP_K'])}; chunk size: {int(best['chunk_size'])}; "
            f"document diversity: {bool(best['diversity'])}"
        ),
        (
            f"- Hit-rate@k: {best['hit_rate@k']:.3f}; "
            f"answer correctness: {best['answer_correctness']:.3f}"
        ),
    ]
    report_path.write_text("\n".join(report), encoding="utf-8")
    return report_path


if __name__ == "__main__":
    print(run_matrix())
