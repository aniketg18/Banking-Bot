"""LangChain tool: semantic search over the banking knowledge base.

This file is deliberately thin. All real work lives in RetrievalService;
the ``@tool`` wrapper only:
  * exposes a clean JSON-schema contract for the LLM to call,
  * clamps the parameters,
  * shapes the return value into a simple dict the LLM can read.
"""
from __future__ import annotations

from typing import Optional

from langchain_core.tools import tool

from services.retrieval.retrieval_service import RetrievalService
from utils.logger import get_logger

logger = get_logger(__name__)

# Lazy singleton — avoids loading the embedding model at import time.
_service: Optional[RetrievalService] = None


def _svc() -> RetrievalService:
    global _service
    if _service is None:
        _service = RetrievalService()
    return _service


@tool
def retrieve_banking_docs(query: str, top_k: int = 5) -> list[dict]:
    """Search the banking knowledge base for passages relevant to a question.

    Use this tool for any banking-policy, product, procedure, or FAQ question.
    It returns the most semantically relevant chunks from the stored banking
    documents, with a similarity score (0.0–1.0, higher = better) for each.

    Args:
        query: The user's natural-language banking question.
        top_k: How many chunks to return. Default 5. Clamped to 1–10.

    Returns:
        A list of dicts: {chunk_text, score, source_filename, chunking_strategy,
        chunk_index, document_id}. Empty list when nothing was retrieved
        (e.g. empty query).
    """
    if not query or not query.strip():
        logger.info("retrieve_banking_docs | empty query — returning []")
        return []

    top_k = max(1, min(int(top_k or 5), 10))
    result = _svc().search(query=query.strip(), top_k=top_k)

    return [
        {
            "chunk_text": c.chunk_text,
            "score": round(c.score, 4),
            "source_filename": c.source_filename,
            "chunking_strategy": c.chunking_strategy,
            "chunk_index": c.chunk_index,
            "document_id": c.document_id,
        }
        for c in result.chunks
    ]
