"""Custom vector retrieval - hand-written pymongo ``$vectorSearch``
aggregation against ``custom_rag_chunks``. No LangChain vector-store
abstraction anywhere in this file.
"""
from __future__ import annotations

import time
from typing import TypedDict

from custom_rag.embeddings.embedding_client import embed_query
from database.mongo_client import get_db
from utils.logger import get_logger

logger = get_logger(__name__)

CUSTOM_VECTOR_INDEX_NAME = "custom_rag_vector_index"
TARGET_COLLECTION = "custom_rag_chunks"


class RetrievedCustomChunk(TypedDict):
    chunk_id: str
    document_id: str
    chunk_text: str
    source_filename: str
    chunk_index: int
    chunking_technique: str
    score: float


def search(query: str, *, top_k: int = 5) -> list[RetrievedCustomChunk]:
    """Embed ``query`` ourselves, then run a raw ``$vectorSearch``
    aggregation pipeline against the custom chunk collection.

    Returns an empty list (not an exception) when the index isn't
    ready yet or the collection is empty - the caller (FAQ generation)
    handles an empty-context case gracefully.
    """
    query = (query or "").strip()
    if not query:
        return []

    vector = embed_query(query)
    if not vector:
        return []

    coll = get_db()[TARGET_COLLECTION]
    pipeline = [
        {
            "$vectorSearch": {
                "index": CUSTOM_VECTOR_INDEX_NAME,
                "path": "embedding",
                "queryVector": vector,
                "numCandidates": max(top_k * 10, 50),
                "limit": top_k,
            }
        },
        {
            "$project": {
                "_id": 0,
                "chunk_id": 1,
                "document_id": 1,
                "chunk_text": 1,
                "source_filename": 1,
                "chunk_index": 1,
                "chunking_technique": 1,
                "score": {"$meta": "vectorSearchScore"},
            }
        },
    ]

    started = time.perf_counter()
    try:
        results = list(coll.aggregate(pipeline))
    except Exception as exc:
        # Most common cause: the Atlas Search index isn't created/ready
        # yet. Log and return empty rather than crashing the pipeline.
        logger.warning(
            "Custom vector search failed (index missing/building?) | "
            "query=%r error=%s", query, exc,
        )
        return []
    latency_ms = int((time.perf_counter() - started) * 1000)

    logger.info(
        "Custom retrieval done | query=%r hits=%s top_score=%.4f latency_ms=%s",
        query, len(results), results[0]["score"] if results else 0.0, latency_ms,
    )
    return results  # type: ignore[return-value]
