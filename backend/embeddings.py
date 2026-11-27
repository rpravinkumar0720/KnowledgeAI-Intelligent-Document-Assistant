"""Embedding model loader using HuggingFace / Sentence Transformers."""

from functools import lru_cache
from langchain_huggingface import HuggingFaceEmbeddings

from backend.config import get_settings


@lru_cache(maxsize=2)
def get_embeddings(model_name: str | None = None) -> HuggingFaceEmbeddings:
    """Load and cache the HuggingFace sentence-transformer embedding model.

    Normalizes embeddings so cosine similarity scores fall cleanly in [0, 1].
    """
    settings = get_settings()
    resolved_model = model_name or settings.embedding_model
    return HuggingFaceEmbeddings(
        model_name=resolved_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
