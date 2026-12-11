"""Repository for the ``auth_rate_limits`` collection (phone-wide OTP cap)."""
from __future__ import annotations

from typing import Optional

from models.auth_rate_limit import AuthRateLimit
from repositories.base import BaseRepository


class AuthRateLimitRepository(BaseRepository):
    collection_name = "auth_rate_limits"

    def find_by_phone(self, phone: str) -> Optional[AuthRateLimit]:
        raw = self.collection.find_one({"phone": phone})
        return AuthRateLimit(**raw) if raw else None

    def upsert(self, record: AuthRateLimit) -> None:
        self.collection.update_one(
            {"phone": record.phone},
            {"$set": record.model_dump()},
            upsert=True,
        )
