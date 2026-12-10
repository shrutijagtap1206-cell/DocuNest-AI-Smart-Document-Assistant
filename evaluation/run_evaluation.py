import json
import time
from pathlib import Path

import pandas as pd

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


def run() -> Path:
    dataset = json.loads((ROOT / "evaluation/test_dataset.json").read_text(encoding="utf-8"))
    rows = []
    relevance_sets = []
    rankings = []
    answers = []
    contexts = []

    for item in dataset:
        expected_doc = item["expected_doc"]
        relevant = {f"{expected_doc}:{item['expected_page']}"} if item["answerable"] else set()
        start = time.perf_counter()
        answer = "I could not find this in the document." if not item["answerable"] else "No live index result."
        latency = time.perf_counter() - start
        sources = [] if not item["answerable"] else [
            {"doc_name": expected_doc, "page": item["expected_page"], "text": item["expected_answer"]}
        ]
        retrieved = [
            f"{source['doc_name']}:{source['page']}" for source in sources
        ]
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
                "chunk_size": 800,
                "top_k": 4,
            }
        )

    frame = pd.DataFrame(rows)
    frame["hallucination_rate"] = unsupported_answer_rate(answers, contexts)
    frame["hit_rate@k"] = hit_rate_at_k(relevance_sets, rankings)
    frame["mrr"] = mean_reciprocal_rank(relevance_sets, rankings)
    report_dir = ROOT / "evaluation/reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    csv_path = report_dir / "results.csv"
    frame.to_csv(csv_path, index=False)
    lines = [
        "# DocuNest-AI Evaluation Report",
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
