"""Embeddings — HuggingFaceEmbeddings wrapper + batch service."""
from services.embeddings.embedding_client import (
    embedding_dimension,
    get_embeddings,
)
from services.embeddings.embedding_service import EmbeddingService

__all__ = [
    "get_embeddings",
    "embedding_dimension",
    "EmbeddingService",
]
