from functools import lru_cache
from typing import TYPE_CHECKING

from config.settings import settings

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder


@lru_cache(maxsize=1)
def get_reranker() -> "CrossEncoder":
    """Load cross-encoder reranker lazily once."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")


def rerank(query: str, chunks: list[dict], top_n: int = 4) -> list[dict]:
    """Rerank retrieved chunks with a cross-encoder when enabled."""
    if not settings.enable_reranker or len(chunks) <= 1:
        return chunks[:top_n]
    scores = get_reranker().predict([(query, chunk["text"]) for chunk in chunks])
    ranked = sorted(zip(chunks, scores, strict=True), key=lambda pair: pair[1], reverse=True)
    return [chunk for chunk, _ in ranked[:top_n]]
