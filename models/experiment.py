"""RagExperiment — one row per ingestion / retrieval experiment."""
from __future__ import annotations

from datetime import datetime

from pydantic import Field

from models.base import MongoModel


class RagExperiment(MongoModel):
    experiment_id: str
    chunking_strategy: str
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    retrieval_method: str = "similarity"
    top_k: int = 5
    index_version: str
    evaluation_metrics: dict = Field(default_factory=dict)
    created_at: datetime
