"""BankingDocument — one row per uploaded or seeded document."""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import Field

from models.base import MongoModel

FileType = Literal["pdf", "docx", "xlsx", "csv", "txt", "png", "jpg", "jpeg"]
Visibility = Literal["public", "private"]
ProcessingStatus = Literal[
    "seeded",
    "pending",
    "extracting",
    "extracted",
    "chunking",
    "chunked",
    "embedding",
    "completed",
    "failed",
]


class BankingDocument(MongoModel):
    document_id: str
    knowledge_base_id: str
    owner_user_id: Optional[str] = None
    visibility: Visibility = "public"

    filename: str
    file_type: FileType
    file_size: int
    storage_reference: str
    content_hash: Optional[str] = None  # SHA-256 of the raw bytes, for dedup

    extraction_method: Optional[str] = None
    extracted_text_reference: Optional[str] = None

    chunking_strategy: Optional[str] = None
    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None
    embedding_model: Optional[str] = None
    vector_dimensions: Optional[int] = None

    total_chunks: int = 0
    processing_status: ProcessingStatus = "pending"
    processing_errors: Optional[str] = None
    index_version: Optional[str] = None

    is_seed: bool = False
    disclaimer: Optional[str] = None

    created_at: datetime
    updated_at: datetime
