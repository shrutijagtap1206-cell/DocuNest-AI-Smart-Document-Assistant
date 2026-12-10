import json
import time
from pathlib import Path

import pandas as pd

from backend.rag_pipeline import answer_question
from backend.vector_store import VectorStore
from config.settings import settings
from database.db import Database
from evaluation.answer_evaluation import (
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
        expected_doc = item["expected_doc"]
        relevant = {f"{expected_doc}:{item['expected_page']}"} if item["answerable"] else set()
        start = time.perf_counter()
        result = answer_question(item["question"], db, store, top_k=settings.top_k)
        latency = time.perf_counter() - start
        answer = result["answer"]
        sources = result["sources"]
        retrieved = [f"{source['doc_name']}:{source['page']}" for source in sources]
        context = "\n".join(source["text"] for source in sources)
        relevance_sets.append(relevant)
        rankings.append(retrieved)
        answers.append(answer)
        contexts.append(context)
        rows.append(
            {
                "question": item["question"],
                "context_precision": context_precision(relevant, retrieved),
                "context_recall": context_recall(relevant, retrieved),
                "faithfulness": faithfulness(answer, context),
                "answer_relevancy": answer_relevancy(answer, item["expected_answer"]),
                "citation_correctness": citation_correctness(
                    sources, expected_doc, item["expected_page"]
                ),
                "latency_seconds": latency,
                "chunk_size": settings.chunk_size,
                "top_k": settings.top_k,
            }
        )

    frame = pd.DataFrame(rows)
    frame["hallucination_rate"] = unsupported_answer_rate(answers, contexts)
    frame["hit_rate@k"] = hit_rate_at_k(relevance_sets, rankings)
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
        f"- Retrieval hit-rate@k: {frame['hit_rate@k'].iloc[0]:.3f}",
        f"- Mean reciprocal rank: {frame['mrr'].iloc[0]:.3f}",
        f"- Unsupported-answer rate: {frame['hallucination_rate'].iloc[0]:.3f}",
    ]
    (report_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return csv_path


if __name__ == "__main__":
    print(run())
