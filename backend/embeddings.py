from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from config.settings import settings

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


_STREAMLIT_LOADER = None


def _load_sentence_transformer(model_name: str) -> "SentenceTransformer":
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device="cpu")


def _get_streamlit_loader():
    global _STREAMLIT_LOADER
    if _STREAMLIT_LOADER is None:
        import streamlit as st

        @st.cache_resource(show_spinner="Loading embedding model...")
        def _cached(name: str) -> "SentenceTransformer":
            return _load_sentence_transformer(name)

        _STREAMLIT_LOADER = _cached
    return _STREAMLIT_LOADER


@lru_cache(maxsize=1)
def _load_cli_cached(model_name: str) -> "SentenceTransformer":
    return _load_sentence_transformer(model_name)


def get_embedding_model() -> "SentenceTransformer":
    """Load the CPU embedding model lazily, shared across Streamlit sessions."""
    try:
        from streamlit.runtime import exists

        if exists():
            return _get_streamlit_loader()(settings.embedding_model)
    except Exception:
        pass
    return _load_cli_cached(settings.embedding_model)


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed texts and normalize rows for FAISS IndexFlatIP."""
    if not texts:
        return np.empty((0, 384), dtype="float32")
    vectors = get_embedding_model().encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype="float32")
