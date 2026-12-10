from evaluation.answer_evaluation import faithfulness
from evaluation.retrieval_metrics import context_precision, context_recall, mean_reciprocal_rank


def test_retrieval_metrics() -> None:
    assert context_precision({"a"}, ["a", "b"]) == 0.5
    assert context_recall({"a", "b"}, ["a"]) == 0.5
    assert mean_reciprocal_rank([{"b"}], [["a", "b"]]) == 0.5


def test_faithfulness_supported_text() -> None:
    assert faithfulness("red apples", "The basket contains red apples.") > 0
