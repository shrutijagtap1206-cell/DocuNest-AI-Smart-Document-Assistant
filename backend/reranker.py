from functools import lru_cache
from typing import TYPE_CHECKING

from config.settings import settings

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder


@lru_cache(maxsize=1)
def get_reranker() -> "CrossEncoder":
    """Load the cross-encoder reranker lazily once."""
    if not settings.enable_reranker:
        raise RuntimeError("Reranking is disabled in the current configuration.")
    from sentence_transformers import CrossEncoder

    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")
