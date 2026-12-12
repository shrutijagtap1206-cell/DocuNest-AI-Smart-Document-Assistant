from functools import lru_cache

from sentence_transformers import CrossEncoder

from config.settings import settings


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    """Load cross-encoder reranker once."""
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def rerank(query: str, chunks: list[dict], top_n: int = 4) -> list[dict]:
    """Rerank retrieved chunks with a cross-encoder when enabled."""
    if not settings.enable_reranker or len(chunks) <= 1:
        return chunks[:top_n]
    scores = get_reranker().predict([(query, chunk["text"]) for chunk in chunks])
    ranked = sorted(zip(chunks, scores, strict=True), key=lambda pair: pair[1], reverse=True)
    return [chunk for chunk, _ in ranked[:top_n]]
