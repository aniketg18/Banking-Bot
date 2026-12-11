"""Repository for the ``chat_messages`` collection."""
from __future__ import annotations

from typing import Optional

from models.message import ChatMessage
from repositories.base import BaseRepository


class MessageRepository(BaseRepository):
    collection_name = "chat_messages"

    def insert(self, message: ChatMessage) -> str:
        self.collection.insert_one(message.model_dump())
        return message.message_id

    def find_by_session(
        self,
        session_id: str,
        *,
        limit: Optional[int] = None,
    ) -> list[ChatMessage]:
        cursor = self.collection.find({"session_id": session_id}).sort(
            "sequence_number", 1
        )
        if limit:
            cursor = cursor.limit(limit)
        return [ChatMessage(**r) for r in cursor]

    def latest_in_session(self, session_id: str, limit: int) -> list[ChatMessage]:
        """Return the newest ``limit`` messages in chronological order."""
        cursor = (
            self.collection.find({"session_id": session_id})
            .sort("sequence_number", -1)
            .limit(limit)
        )
        rows = [ChatMessage(**r) for r in cursor]
        return list(reversed(rows))

    def next_sequence_number(self, session_id: str) -> int:
        last = (
            self.collection.find({"session_id": session_id})
            .sort("sequence_number", -1)
            .limit(1)
        )
        for row in last:
            return row["sequence_number"] + 1
        return 1

    def delete_by_session(self, session_id: str) -> int:
        return self.delete_many({"session_id": session_id})

    def search(
        self,
        query_text: str,
        *,
        page: int = 1,
        size: int = 20,
    ) -> tuple[list[ChatMessage], int]:
        """Keyword search backed by the text index on ``content``."""
        mongo_query = {"$text": {"$search": query_text}}
        projection = {"score": {"$meta": "textScore"}}

        total = self.collection.count_documents(mongo_query)
        skip = max(page - 1, 0) * size
        cursor = (
            self.collection.find(mongo_query, projection)
            .sort([("score", {"$meta": "textScore"})])
            .skip(skip)
            .limit(size)
        )
        return [ChatMessage(**r) for r in cursor], total
