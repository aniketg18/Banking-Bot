"""Shared Pydantic model config for MongoDB-backed documents."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class MongoModel(BaseModel):
    """Base model that quietly discards MongoDB's ``_id`` on load."""

    model_config = ConfigDict(
        extra="ignore",
        str_strip_whitespace=True,
        protected_namespaces=(),  # allow fields like `model_used` without warnings
    )
