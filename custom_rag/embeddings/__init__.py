"""Custom embedding client - direct sentence-transformers, no LangChain."""
from custom_rag.embeddings.embedding_client import (
    embed_query,
    embed_texts,
    get_model,
)

__all__ = ["embed_query", "embed_texts", "get_model"]
