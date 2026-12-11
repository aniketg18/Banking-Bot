"""Repository for the ``chat_embeddings`` collection."""
from __future__ import annotations

from models.chat_embedding import ChatEmbedding
from repositories.base import BaseRepository


class ChatEmbeddingRepository(BaseRepository):
    collection_name = "chat_embeddings"

    def insert(self, chat_embedding: ChatEmbedding) -> str:
        self.collection.insert_one(chat_embedding.model_dump())
        return chat_embedding.chat_embedding_id

    def insert_many(self, chat_embeddings: list[ChatEmbedding]) -> int:
        if not chat_embeddings:
            return 0
        payloads = [c.model_dump() for c in chat_embeddings]
        result = self.collection.insert_many(payloads)
        return len(result.inserted_ids)

    def count_for_session(self, session_id: str) -> int:
        return self.collection.count_documents({"session_id": session_id})

    def delete_by_session(self, session_id: str) -> int:
        return self.delete_many({"session_id": session_id})
