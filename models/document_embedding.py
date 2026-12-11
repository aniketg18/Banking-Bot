"""DocumentEmbedding — one row per document chunk + its vector."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from models.base import MongoModel
from models.document import Visibility


class DocumentEmbedding(MongoModel):
    chunk_id: str
    document_id: str
    knowledge_base_id: str
    owner_user_id: Optional[str] = None
    visibility: Visibility = "public"

    chunk_index: int
    chunk_text: str
    # Embedding fields become non-None after M8 populates them.
    embedding: Optional[list[float]] = None
    embedding_model: Optional[str] = None
    vector_dimensions: Optional[int] = None

    chunking_strategy: str
    chunk_size: int
    chunk_overlap: int

    source_filename: str
    page_number: Optional[int] = None
    index_version: str

    created_at: datetime
