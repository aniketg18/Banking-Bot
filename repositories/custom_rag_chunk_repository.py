"""Repository for the ``custom_rag_chunks`` collection (custom pipeline)."""
from __future__ import annotations

from models.custom_rag_chunk import CustomRagChunk
from repositories.base import BaseRepository


class CustomRagChunkRepository(BaseRepository):
    collection_name = "custom_rag_chunks"

    def insert_many(self, chunks: list[CustomRagChunk]) -> int:
        if not chunks:
            return 0
        self.collection.insert_many([c.model_dump() for c in chunks])
        return len(chunks)

    def find_by_document(self, document_id: str) -> list[CustomRagChunk]:
        cursor = self.collection.find({"document_id": document_id}).sort(
            "chunk_index", 1
        )
        return [CustomRagChunk(**r) for r in cursor]

    def delete_by_document(self, document_id: str) -> int:
        return self.delete_many({"document_id": document_id})

    def count_all(self) -> int:
        return self.count({})
