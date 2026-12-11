"""EmbeddingClient — thin, process-cached wrapper over LangChain's
``HuggingFaceEmbeddings`` so every layer (semantic chunker, embedding
service, future retrieval chain) shares one loaded model.

Exposes the LangChain ``Embeddings`` interface directly so it drops
straight into any Runnable / vector store that expects it.
"""
from __future__ import annotations

import threading
from typing import Optional

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from utils.logger import get_logger

logger = get_logger(__name__)

# One instance per model name, process-wide.
_EMBEDDINGS_CACHE: dict[str, HuggingFaceEmbeddings] = {}
_CACHE_LOCK = threading.Lock()


def get_embeddings(model_name: Optional[str] = None) -> HuggingFaceEmbeddings:
    """Return a cached LangChain ``HuggingFaceEmbeddings`` for ``model_name``."""
    from config.settings import settings
    name = model_name or settings.default_embedding_model

    with _CACHE_LOCK:
        if name in _EMBEDDINGS_CACHE:
            return _EMBEDDINGS_CACHE[name]
        logger.info("Loading HuggingFaceEmbeddings | name=%s", name)
        emb = HuggingFaceEmbeddings(
            model_name=name,
            encode_kwargs={"normalize_embeddings": True},
        )
        # Warm up once so .embed_query() is quick afterwards and we can
        # publish the dimension to callers.
        probe = emb.embed_query("warmup")
        dim = len(probe)
        logger.info(
            "Loaded HuggingFaceEmbeddings | name=%s dim=%s", name, dim,
        )
        _EMBEDDINGS_CACHE[name] = emb
        return emb


def embedding_dimension(embeddings: Embeddings) -> int:
    """Return the dimension of the first vector produced by ``embeddings``."""
    probe = embeddings.embed_query("dim-probe")
    return len(probe)
