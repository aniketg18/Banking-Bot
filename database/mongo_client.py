"""MongoDB Atlas client — single lazy-initialised instance for the whole app."""
from __future__ import annotations

from typing import Optional

from pymongo import MongoClient
from pymongo.database import Database
from pymongo.errors import ConfigurationError, ServerSelectionTimeoutError

from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

_client: Optional[MongoClient] = None


def get_client() -> MongoClient:
    """Return the shared MongoClient, connecting on first use."""
    global _client
    if _client is not None:
        return _client

    if not settings.mongodb_uri:
        raise RuntimeError(
            "MONGODB_URI is not configured. Copy .env.example to .env and set it."
        )

    logger.info("Connecting to MongoDB Atlas (database=%s)", settings.mongodb_database)
    try:
        client = MongoClient(
            settings.mongodb_uri,
            serverSelectionTimeoutMS=10000,
            tz_aware=True,
        )
        client.admin.command("ping")
    except (ConfigurationError, ServerSelectionTimeoutError) as exc:
        logger.error("MongoDB connection failed: %s", exc)
        raise

    logger.info("MongoDB Atlas connection established")
    _client = client
    return _client


def get_db() -> Database:
    """Return the application database handle."""
    return get_client()[settings.mongodb_database]


def close_client() -> None:
    """Close the shared client (used in tests / shutdown)."""
    global _client
    if _client is not None:
        _client.close()
        _client = None
        logger.info("MongoDB client closed")
