"""CustomRagChunk - one row per chunk + its vector, produced by the
CUSTOM (non-LangChain) ingestion pipeline. Lives in its own collection
(``custom_rag_chunks``) with its own Atlas Vector Search index, fully
separate from ``document_embeddings``.
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from models.base import MongoModel


class CustomRagChunk(MongoModel):
    chunk_id: str
    document_id: str
    chunk_index: int
    chunk_text: str

    chunking_technique: str          # "recursive" | "semantic"
    embedding: list[float]
    embedding_model: str
    vector_dimensions: int

    source_filename: str
    page_number: Optional[int] = None

    created_at: datetime
