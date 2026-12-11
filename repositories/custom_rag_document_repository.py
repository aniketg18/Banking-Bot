"""Repository for the ``custom_rag_documents`` collection (custom pipeline)."""
from __future__ import annotations

from typing import Optional

from models.custom_rag_document import CustomRagDocument
from repositories.base import BaseRepository
from utils.ids import utc_now


class CustomRagDocumentRepository(BaseRepository):
    collection_name = "custom_rag_documents"

    def insert(self, doc: CustomRagDocument) -> str:
        self.collection.insert_one(doc.model_dump())
        return doc.document_id

    def find_by_id(self, document_id: str) -> Optional[CustomRagDocument]:
        raw = self.collection.find_one({"document_id": document_id})
        return CustomRagDocument(**raw) if raw else None

    def find_by_hash(self, content_hash: str) -> Optional[CustomRagDocument]:
        raw = self.collection.find_one({"content_hash": content_hash})
        return CustomRagDocument(**raw) if raw else None

    def update_status(self, document_id: str, **fields) -> None:
        fields["updated_at"] = utc_now()
        self.collection.update_one(
            {"document_id": document_id}, {"$set": fields}
        )

    def list_paginated(
        self, page: int = 1, size: int = 20,
    ) -> tuple[list[CustomRagDocument], int]:
        query: dict = {}
        total = self.collection.count_documents(query)
        skip = max(page - 1, 0) * size
        cursor = (
            self.collection.find(query)
            .sort("created_at", -1)
            .skip(skip)
            .limit(size)
        )
        return [CustomRagDocument(**r) for r in cursor], total

    def delete_by_id(self, document_id: str) -> bool:
        result = self.collection.delete_one({"document_id": document_id})
        return result.deleted_count > 0
