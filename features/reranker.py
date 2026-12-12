from backend.reranker import get_reranker
from config.settings import settings


def rerank(query: str, chunks: list[dict], top_n: int = 4) -> list[dict]:
    """Rerank retrieved chunks with a cross-encoder when enabled."""
    if not settings.enable_reranker or len(chunks) <= 1:
        return chunks[:top_n]
    scores = get_reranker().predict([(query, chunk["text"]) for chunk in chunks])
    ranked = sorted(zip(chunks, scores, strict=True), key=lambda pair: pair[1], reverse=True)
    return [chunk for chunk, _ in ranked[:top_n]]
