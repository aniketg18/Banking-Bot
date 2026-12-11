"""UI <-> controller DTOs for the CUSTOM RAG pipeline's upload page.

Mirrors ``schemas/document_schemas.py`` in shape so the Upload page can
render either pipeline's results with the same card/table layout, but
kept as its own file since the two pipelines' ingestion results carry
different fields (chunking TECHNIQUE instead of strategy, no
embedding-model selector since the custom pipeline always uses the
same direct sentence-transformers model).
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict


class CustomChunkingConfig(BaseModel):
    """Chunking parameters for a custom-pipeline ingestion run."""

    technique: str = "recursive"        # "recursive" | "semantic"
    chunk_size: int = 500
    chunk_overlap: int = 50


class CustomIngestionResult(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    success: bool
    filename: str
    document_id: Optional[str] = None
    file_type: Optional[str] = None
    file_size_bytes: int = 0
    duplicate: bool = False
    error: Optional[str] = None

    extraction_method: Optional[str] = None
    chunking_technique: Optional[str] = None
    total_chunks: int = 0
    embedding_model: Optional[str] = None
    vector_dimensions: Optional[int] = None
    processing_status: Optional[str] = None


class CustomDocumentListItem(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    document_id: str
    filename: str
    file_type: str
    file_size_bytes: int
    processing_status: str
    extraction_method: Optional[str] = None
    chunking_technique: Optional[str] = None
    total_chunks: int = 0
    embedding_model: Optional[str] = None
    vector_dimensions: Optional[int] = None
    created_at: datetime
    updated_at: datetime


class CustomDocumentListPage(BaseModel):
    items: list[CustomDocumentListItem]
    total: int
    page: int
    size: int
