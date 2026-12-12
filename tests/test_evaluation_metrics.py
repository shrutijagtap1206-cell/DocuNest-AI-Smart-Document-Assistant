import json

import pytest

from backend.vector_store import VectorStore
from database.db import Database
from evaluation.answer_evaluation import answer_correctness, faithfulness
from evaluation.retrieval_metrics import context_precision, context_recall, mean_reciprocal_rank
from evaluation.run_evaluation import run


def test_retrieval_metrics() -> None:
    assert context_precision({"a"}, ["a", "b"]) == 0.5
    assert context_recall({"a", "b"}, ["a"]) == 0.5
    assert mean_reciprocal_rank([{"b"}], [["a", "b"]]) == 0.5


def test_faithfulness_supported_text() -> None:
    assert faithfulness("red apples", "The basket contains red apples.") > 0


def test_answer_correctness_matches_formatted_numbers_and_fact_alternatives() -> None:
    score = answer_correctness(
        "The 2027 target is Rs 2,10,00,000, about 13.8% higher than 2025.",
        [["21000000", "2,10,00,000"], ["13.8%"]],
    )

    assert score == 1.0


def test_evaluation_requires_a_real_index(tmp_path) -> None:
    dataset = tmp_path / "dataset.json"
    dataset.write_text(
        json.dumps(
            [
                {
                    "question": "Question?",
                    "expected_answer": "Answer",
                    "expected_doc": "sample.pdf",
                    "expected_page": 1,
                    "answerable": True,
                }
            ]
        ),
        encoding="utf-8",
    )
    db = Database(tmp_path / "empty.db")
    store = VectorStore(tmp_path / "vector_store")

    with pytest.raises(RuntimeError, match="No indexed documents"):
        run(db, store, dataset, tmp_path / "reports")
