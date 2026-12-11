"""CustomRagDocument - one row per document ingested via the CUSTOM
(non-LangChain) RAG pipeline. Deliberately separate from
``BankingDocument`` (the LangChain-path collection) so the two
pipelines never share state.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import Field

from models.base import MongoModel

CustomFileType = Literal[
    "pdf", "docx", "xlsx", "csv", "txt", "png", "jpg", "jpeg",
]
CustomProcessingStatus = Literal[
    "pending", "extracting", "chunking", "embedding", "completed", "failed",
]
CustomChunkingTechnique = Literal["recursive", "semantic"]
CustomExtractionMethod = Literal["docling", "plain_text"]


class CustomRagDocument(MongoModel):
    document_id: str
    filename: str
    file_type: CustomFileType
    mime_type: Optional[str] = None
    file_size_bytes: int
    content_hash: str

    # Raw bytes live on disk (same pattern as the existing pipeline's
    # storage/originals/) - this row only carries a reference, not the
    # bytes themselves. Keeps us clear of MongoDB's 16MB document cap.
    storage_reference: str
    extracted_text_reference: Optional[str] = None

    extraction_method: Optional[CustomExtractionMethod] = None
    chunking_technique: Optional[CustomChunkingTechnique] = None
    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None
    embedding_model: Optional[str] = None
    vector_dimensions: Optional[int] = None

    total_chunks: int = 0
    processing_status: CustomProcessingStatus = "pending"
    processing_errors: Optional[str] = None

    created_at: datetime
    updated_at: datetime
    metadata: dict = Field(default_factory=dict)
