"""ChatMessage — one row per user / assistant / system message."""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import Field

from models.base import MongoModel

MessageRole = Literal["user", "assistant", "system"]


class ChatMessage(MongoModel):
    message_id: str
    session_id: str
    sequence_number: int
    role: MessageRole
    content: str

    created_at: datetime
    model_used: Optional[str] = None
    source_chunk_ids: list[str] = Field(default_factory=list)
    latency_ms: Optional[int] = None
    metadata: dict = Field(default_factory=dict)
