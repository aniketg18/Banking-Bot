"""Repository for the ``chat_sessions`` collection."""
from __future__ import annotations

from typing import Optional

from models.session import ChatSession, SessionStatus
from repositories.base import BaseRepository
from utils.ids import utc_now


class SessionRepository(BaseRepository):
    collection_name = "chat_sessions"

    def insert(self, session: ChatSession) -> str:
        self.collection.insert_one(session.model_dump())
        return session.session_id

    def find_by_id(self, session_id: str) -> Optional[ChatSession]:
        raw = self.collection.find_one({"session_id": session_id})
        return ChatSession(**raw) if raw else None

    def update_activity(self, session_id: str, *, message_count_delta: int = 0) -> None:
        now = utc_now()
        patch = {"$set": {"last_message_at": now, "updated_at": now}}
        if message_count_delta:
            patch["$inc"] = {"message_count": message_count_delta}
        self.collection.update_one({"session_id": session_id}, patch)

    def set_status(self, session_id: str, status: SessionStatus) -> None:
        now = utc_now()
        patch = {"status": status, "updated_at": now}
        if status == "ended":
            patch["ended_at"] = now
        self.collection.update_one({"session_id": session_id}, {"$set": patch})

    def delete(self, session_id: str) -> bool:
        result = self.collection.delete_one({"session_id": session_id})
        return result.deleted_count > 0

    def list_paginated(
        self,
        page: int = 1,
        size: int = 20,
        *,
        status: Optional[SessionStatus] = None,
    ) -> tuple[list[ChatSession], int]:
        query: dict = {}
        if status:
            query["status"] = status
        total = self.collection.count_documents(query)
        skip = max(page - 1, 0) * size
        cursor = (
            self.collection.find(query)
            .sort("last_message_at", -1)
            .skip(skip)
            .limit(size)
        )
        return [ChatSession(**r) for r in cursor], total
