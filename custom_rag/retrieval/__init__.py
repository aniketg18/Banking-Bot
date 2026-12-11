"""Custom retrieval - raw pymongo ``$vectorSearch``, no LangChain
``MongoDBAtlasVectorSearch`` wrapper."""
from custom_rag.retrieval.vector_search import CUSTOM_VECTOR_INDEX_NAME, search

__all__ = ["search", "CUSTOM_VECTOR_INDEX_NAME"]
