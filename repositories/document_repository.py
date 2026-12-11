"""Repository for the ``banking_documents`` collection."""
from __future__ import annotations

from typing import Optional

from models.document import BankingDocument, ProcessingStatus, Visibility
from repositories.base import BaseRepository
from utils.ids import utc_now


class DocumentRepository(BaseRepository):
    collection_name = "banking_documents"

    def insert(self, doc: BankingDocument) -> str:
        self.collection.insert_one(doc.model_dump())
        return doc.document_id

    def find_by_id(self, document_id: str) -> Optional[BankingDocument]:
        raw = self.collection.find_one({"document_id": document_id})
        return BankingDocument(**raw) if raw else None

    def find_by_hash(self, content_hash: str) -> Optional[BankingDocument]:
        raw = self.collection.find_one({"content_hash": content_hash})
        return BankingDocument(**raw) if raw else None

    def update_status(
        self,
        document_id: str,
        status: ProcessingStatus,
        **extra_fields,
    ) -> None:
        patch = {"processing_status": status, "updated_at": utc_now(), **extra_fields}
        self.collection.update_one({"document_id": document_id}, {"$set": patch})

    def find_seeds(self) -> list[BankingDocument]:
        cursor = self.collection.find({"is_seed": True}).sort("filename", 1)
        return [BankingDocument(**r) for r in cursor]

    def list_paginated(
        self,
        page: int = 1,
        size: int = 20,
        *,
        knowledge_base_id: Optional[str] = None,
        visibility: Optional[Visibility] = None,
        owner_user_id: Optional[str] = None,
    ) -> tuple[list[BankingDocument], int]:
        query: dict = {}
        if knowledge_base_id:
            query["knowledge_base_id"] = knowledge_base_id
        if visibility:
            query["visibility"] = visibility
        if owner_user_id:
            query["owner_user_id"] = owner_user_id

        total = self.collection.count_documents(query)
        skip = max(page - 1, 0) * size
        cursor = (
            self.collection.find(query)
            .sort("created_at", -1)
            .skip(skip)
            .limit(size)
        )
        return [BankingDocument(**r) for r in cursor], total
