"""DTOs for the retrieval layer."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict


class RetrievedChunk(BaseModel):
    """One chunk returned by vector search."""

    model_config = ConfigDict(protected_namespaces=())

    chunk_id: str
    chunk_text: str
    score: float

    document_id: str
    source_filename: str
    chunking_strategy: Optional[str] = None
    chunk_index: Optional[int] = None
    page_number: Optional[int] = None

    knowledge_base_id: str
    visibility: str = "public"
    embedding_model: Optional[str] = None
    index_version: Optional[str] = None


class RetrievalResult(BaseModel):
    query: str
    chunks: list[RetrievedChunk]
    top_k: int
    latency_ms: int
    pre_filter: dict = {}
