"""ChatEmbedding — vector of a chat message for in-session semantic memory."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from models.base import MongoModel

EmbeddableRole = Literal["user", "assistant"]


class ChatEmbedding(MongoModel):
    chat_embedding_id: str
    message_id: str
    session_id: str
    role: EmbeddableRole
    content_snippet: str
    embedding: list[float]
    embedding_model: str
    vector_dimensions: int
    created_at: datetime
