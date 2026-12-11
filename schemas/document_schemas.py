"""UI ↔ controller DTOs for the document pipeline."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict


class ChunkingConfig(BaseModel):
    """Chunking parameters the UI sends when it wants chunking to run."""

    model_config = ConfigDict(protected_namespaces=())

    strategy: str                       # UI label, e.g. "Recursive Character Splitting"
    chunk_size: int = 512
    chunk_overlap: int = 100
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"


class IngestionResult(BaseModel):
    """One row per ingested file — covers extraction + optional chunking."""

    model_config = ConfigDict(protected_namespaces=())

    # --- Extraction phase ---
    success: bool
    filename: str
    document_id: Optional[str] = None
    file_type: Optional[str] = None
    file_size: int = 0
    processing_status: Optional[str] = None
    extraction_method: Optional[str] = None
    chars_extracted: int = 0
    content_hash: Optional[str] = None
    duplicate: bool = False
    error: Optional[str] = None

    # --- Chunking phase (populated when ChunkingConfig is provided) ---
    chunks_created: int = 0
    chunking_strategy: Optional[str] = None
    chunking_error: Optional[str] = None
    index_version: Optional[str] = None

    # --- Embedding phase ---
    embedded: bool = False
    embedding_model: Optional[str] = None
    vector_dimensions: Optional[int] = None
    embedding_error: Optional[str] = None


class ChunkingResult(BaseModel):
    """Result of chunking an existing document."""

    success: bool
    document_id: str
    filename: str
    strategy: Optional[str] = None
    total_chunks: int = 0
    index_version: Optional[str] = None
    error: Optional[str] = None


class DocumentListItem(BaseModel):
    """One row of the Uploaded Documents table."""

    model_config = ConfigDict(protected_namespaces=())

    document_id: str
    filename: str
    file_type: str
    file_size: int
    processing_status: str
    extraction_method: Optional[str] = None
    chunking_strategy: Optional[str] = None
    total_chunks: int = 0
    embedding_model: Optional[str] = None
    vector_dimensions: Optional[int] = None
    is_seed: bool = False
    created_at: datetime
    updated_at: datetime


class DocumentListPage(BaseModel):
    items: list[DocumentListItem]
    total: int
    page: int
    size: int
