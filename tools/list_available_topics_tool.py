"""LangChain tool: list the banking documents currently in the knowledge base.

Thin ``@tool`` wrapper around ``DocumentRepository.list_paginated``.
Used when the LLM needs to tell the user what topics it can answer.
"""
from __future__ import annotations

from langchain_core.tools import tool

from repositories.document_repository import DocumentRepository
from utils.logger import get_logger

logger = get_logger(__name__)


@tool
def list_available_topics() -> list[dict]:
    """List every banking document currently searchable in the knowledge base.

    Use this when the user asks:
      * "what topics can you help with?"
      * "what documents do you know about?"
      * "list the banking FAQs you have"

    Returns:
        A list of dicts, one per *completed* document (so only docs with
        embeddings ready to retrieve):
          {filename, chunking_strategy, total_chunks, source}
        where ``source`` is "seed" (demo content) or "uploaded" (user).
    """
    repo = DocumentRepository()
    docs, _ = repo.list_paginated(page=1, size=100)
    topics = [
        {
            "filename": d.filename,
            "chunking_strategy": d.chunking_strategy or "unknown",
            "total_chunks": d.total_chunks,
            "source": "seed" if d.is_seed else "uploaded",
        }
        for d in docs
        if d.processing_status == "completed"
    ]
    logger.info("list_available_topics | returned=%s", len(topics))
    return topics
