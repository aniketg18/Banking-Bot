"""Base repository — shared boilerplate for all collection repositories."""
from __future__ import annotations

from typing import Optional

from pymongo.collection import Collection

from database.mongo_client import get_db


class BaseRepository:
    """Subclasses set ``collection_name``. All DB access funnels through here."""

    collection_name: str = ""

    def __init__(self, collection_name: Optional[str] = None) -> None:
        if collection_name:
            self.collection_name = collection_name
        if not self.collection_name:
            raise ValueError("collection_name must be set on the subclass or passed in.")

    @property
    def collection(self) -> Collection:
        return get_db()[self.collection_name]

    def count(self, query: Optional[dict] = None) -> int:
        return self.collection.count_documents(query or {})

    def delete_many(self, query: dict) -> int:
        return self.collection.delete_many(query).deleted_count
