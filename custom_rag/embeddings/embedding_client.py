"""Direct ``sentence-transformers`` embedding client - no LangChain.

This bypasses ``langchain_huggingface.HuggingFaceEmbeddings`` (used by
the LangChain-path retrieval service) and calls the underlying
``SentenceTransformer`` model directly. Same model, same vector space
as the LangChain path (so both pipelines' vectors would be comparable
if ever needed), just a different, LangChain-free code path.
"""
from __future__ import annotations

import threading
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from utils.logger import get_logger

logger = get_logger(__name__)

_MODEL_CACHE: dict[str, SentenceTransformer] = {}
_LOCK = threading.Lock()


def get_model(model_name: Optional[str] = None) -> SentenceTransformer:
    """Return a process-wide cached ``SentenceTransformer`` instance."""
    from config.settings import settings
    name = model_name or settings.default_embedding_model

    with _LOCK:
        if name in _MODEL_CACHE:
            return _MODEL_CACHE[name]
        logger.info("Loading SentenceTransformer (custom_rag) | name=%s", name)
        model = SentenceTransformer(name)
        _MODEL_CACHE[name] = model
        logger.info(
            "Loaded SentenceTransformer (custom_rag) | name=%s dim=%s",
            name, model.get_sentence_embedding_dimension(),
        )
        return model


def embed_texts(
    texts: list[str], model_name: Optional[str] = None,
) -> list[list[float]]:
    """Embed a batch of texts. Vectors are L2-normalised (cosine == dot)."""
    if not texts:
        return []
    model = get_model(model_name)
    vectors: np.ndarray = model.encode(
        texts, normalize_embeddings=True, show_progress_bar=False,
    )
    return vectors.tolist()


def embed_query(text: str, model_name: Optional[str] = None) -> list[float]:
    """Embed a single query string."""
    return embed_texts([text], model_name)[0] if text else []


def embedding_dimension(model_name: Optional[str] = None) -> int:
    return get_model(model_name).get_sentence_embedding_dimension()
