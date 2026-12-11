"""LangChain tool: RAG over the banking knowledge base.

Used by the agent for policy, product, procedure, and FAQ questions.
This is the only tool that doesn't require authentication.
"""
from __future__ import annotations

from typing import Optional

from langchain_core.tools import tool

from services.retrieval.retrieval_service import RetrievalService
from utils.logger import get_logger

logger = get_logger(__name__)

_service: Optional[RetrievalService] = None


def _svc() -> RetrievalService:
    global _service
    if _service is None:
        _service = RetrievalService()
    return _service


@tool
def search_banking_knowledge(query: str) -> str:
    """Search the banking knowledge base for policy, product, procedure,
    FAQ, or compliance content (AML, KYC, UPI, NEFT, debit cards, savings
    account rules, overdraft, interest rates, etc.).

    Use this tool for ANY general banking question that is NOT about a
    specific customer's own account. If the user is asking something like
    "what is my balance" or "show my transactions", do NOT use this tool -
    use the account-data tools after authentication instead.

    Args:
        query: The user's natural-language banking question. Keep it short
            but descriptive (3-15 words).

    Returns:
        A plain-text block with the top retrieved passages, each prefixed
        with its source filename. Empty string when nothing relevant was
        found - in that case tell the user you don't have that information
        in the knowledge base.
    """
    query = (query or "").strip()
    if not query:
        return ""
    result = _svc().search(query, top_k=5)
    if not result.chunks:
        return ""
    parts: list[str] = []
    for c in result.chunks:
        parts.append(
            f"[source: {c.source_filename}, score {c.score:.2f}]\n{c.chunk_text}"
        )
    logger.info(
        "Tool search_banking_knowledge | q=%r hits=%s top_score=%.2f",
        query, len(result.chunks), result.chunks[0].score,
    )
    return "\n\n---\n\n".join(parts)
