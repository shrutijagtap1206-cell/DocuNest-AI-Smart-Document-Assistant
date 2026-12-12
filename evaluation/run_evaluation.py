import json
import time
from pathlib import Path

import pandas as pd

from backend.rag_pipeline import answer_question
from backend.vector_store import VectorStore
from config.settings import settings
from database.db import Database
from evaluation.answer_evaluation import (
    answer_correctness,
    answer_relevancy,
    citation_correctness,
    faithfulness,
    unsupported_answer_rate,
)

from evaluation.retrieval_metrics import (
    context_precision,
    context_recall,
    hit_rate_at_k,
    mean_reciprocal_rank,
)

ROOT = Path(__file__).resolve().parent.parent


def run(
    db: Database | None = None,
    store: VectorStore | None = None,
    dataset_path: Path | None = None,
    report_dir: Path | None = None,
) -> Path:
    """Evaluate the configured dataset against the current local document index."""
    db = db or Database()
    store = store or VectorStore()
    dataset_path = dataset_path or ROOT / "evaluation/test_dataset.json"
    report_dir = report_dir or ROOT / "evaluation/reports"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not dataset:
        raise ValueError(f"Evaluation dataset is empty: {dataset_path}")
    if not db.list_documents() or store.index.ntotal == 0:
        raise RuntimeError(
            "No indexed documents found. Upload and process the evaluation documents "
            "before running the evaluation."
        )

    rows = []
    relevance_sets = []
    rankings = []
    answers = []
    contexts = []

    for item in dataset:
        expected_docs = item.get("expected_docs")
        if expected_docs is None:
            expected_doc = item.get("expected_doc", "")
            expected_docs = [expected_doc] if expected_doc else []
        expected_doc = item.get("expected_doc", "")
        expected_page = item.get("expected_page")
        relevant = set(expected_docs) if item["answerable"] else set()
        start = time.perf_counter()
        result = answer_question(item["question"], db, store, top_k=settings.top_k)
        latency = time.perf_counter() - start
        answer = result["answer"]
        sources = result["sources"]
        retrieved = [source["doc_name"] for source in sources]
        retrieved_docs = set(retrieved)
        context = "\n".join(source["text"] for source in sources)
        if relevant:
            relevance_sets.append(relevant)
            rankings.append(retrieved)
        if expected_doc and expected_page is not None:
            citation_score = citation_correctness(sources, expected_doc, expected_page)
        elif expected_docs:
            citation_score = len(set(expected_docs) & retrieved_docs) / len(set(expected_docs))
        else:
            citation_score = None
        answers.append(answer)
        contexts.append(context)
        rows.append(
            {
                "question": item["question"],
                "context_precision": context_precision(relevant, retrieved) if relevant else None,
                "context_recall": context_recall(relevant, retrieved) if relevant else None,
                "expected_source_recall": (
                    len(set(expected_docs) & retrieved_docs) / len(set(expected_docs))
                    if expected_docs else None
                ),
                "faithfulness": faithfulness(answer, context),
                "answer_relevancy": answer_relevancy(answer, item["expected_answer"]),
                "answer_correctness": (
                    answer_correctness(answer, item["expected_answer_facts"])
                    if item.get("expected_answer_facts") else None
                ),
                "citation_correctness": citation_score,
                "latency_seconds": latency,
                "chunk_size": settings.chunk_size,
                "top_k": settings.top_k,
                "hit_rate@k": float(bool(relevant.intersection(retrieved))),
            }
        )

    frame = pd.DataFrame(rows)
    frame["hallucination_rate"] = unsupported_answer_rate(answers, contexts)
    frame["mrr"] = mean_reciprocal_rank(relevance_sets, rankings)
    report_dir.mkdir(parents=True, exist_ok=True)
    csv_path = report_dir / "results.csv"
    frame.to_csv(csv_path, index=False)
    lines = [
        "# DocuNest-AI Evaluation Report",
        "",
        f"Evaluated {len(dataset)} dataset questions against the current local index.",
        "",
        frame.to_markdown(index=False),
        "",
        "## Summary",
        f"- Retrieval hit-rate@k: {hit_rate_at_k(relevance_sets, rankings):.3f}",
        f"- Mean reciprocal rank: {frame['mrr'].mean():.3f}",
        f"- Unsupported-answer rate: {frame['hallucination_rate'].mean():.3f}",
        f"- Answer correctness: {frame['answer_correctness'].mean():.3f}",
    ]
    (report_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return csv_path


if __name__ == "__main__":
    print(run())
