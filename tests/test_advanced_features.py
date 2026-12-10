from features.document_compare import compare_documents
from features.reranker import rerank
from features.version_diff import diff_versions


def test_document_comparison_and_version_diff() -> None:
    comparison = compare_documents("A\nshared", "B\nshared")
    assert "shared" in comparison.similarities
    diff = diff_versions("A\nshared", "B\nshared")
    assert any("A" in line or "B" in line for line in diff)


def test_reranker_without_cross_encoder_for_one_chunk() -> None:
    chunks = [{"text": "single", "page": 1, "doc_name": "a.txt"}]
    assert rerank("single", chunks) == chunks
