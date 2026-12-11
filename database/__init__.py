"""MongoDB client + bootstrap utilities."""
from database.mongo_client import close_client, get_client, get_db

__all__ = ["get_client", "get_db", "close_client"]
