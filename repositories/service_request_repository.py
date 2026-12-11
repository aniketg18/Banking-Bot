"""Repository for the ``banking_service_requests`` collection."""
from __future__ import annotations

from typing import Optional

from models.banking_service_request import BankingServiceRequest
from repositories.base import BaseRepository


class ServiceRequestRepository(BaseRepository):
    collection_name = "banking_service_requests"

    def insert(self, request: BankingServiceRequest) -> str:
        self.collection.insert_one(request.model_dump())
        return request.request_id

    def find_by_id(self, request_id: str) -> Optional[BankingServiceRequest]:
        raw = self.collection.find_one({"request_id": request_id})
        return BankingServiceRequest(**raw) if raw else None

    def list_for_customer(
        self, customer_id: str, *, limit: int = 20,
    ) -> list[BankingServiceRequest]:
        cursor = (
            self.collection.find({"customer_id": customer_id})
            .sort("created_at", -1)
            .limit(max(1, limit))
        )
        return [BankingServiceRequest(**r) for r in cursor]
