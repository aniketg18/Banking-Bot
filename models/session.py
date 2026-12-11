"""ChatSession — one row per conversation."""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from models.base import MongoModel

SessionStatus = Literal["active", "ended"]


class ChatSession(MongoModel):
    session_id: str
    session_title: str
    knowledge_base_id: str = "general_banking_faq"
    status: SessionStatus = "active"

    created_at: datetime
    updated_at: datetime
    ended_at: Optional[datetime] = None
    last_message_at: Optional[datetime] = None
    message_count: int = 0
