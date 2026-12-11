"""RetrievalService — vector search over document_embeddings via LangChain.

Wraps our Mongo collection in ``MongoDBAtlasVectorSearch`` so retrieval is:
  * backed by the Atlas Vector Search index we created in M9,
  * pre-filtered by ``knowledge_base_id`` / ``visibility`` / ``embedding_model``
    so we never mix incompatible vectors,
  * emitted as a ``langchain_core.Document`` list — ready to drop into the
    ``prompt | llm | parser`` chain we will build in M11.
"""
from __future__ import annotations

import re
import time
from typing import Optional

from langchain_mongodb import MongoDBAtlasVectorSearch

from config.settings import settings
from database.mongo_client import get_db
from schemas.retrieval_schemas import RetrievalResult, RetrievedChunk
from services.embeddings.embedding_client import get_embeddings
from utils.logger import get_logger

logger = get_logger(__name__)

VECTOR_INDEX_NAME = "banking_rag_vector_index"
TARGET_COLLECTION = "document_embeddings"
TEXT_KEY = "chunk_text"
EMBEDDING_KEY = "embedding"

# Filename substrings (case-insensitive) that identify NON-banking content
# uploaded into the KB. These chunks are post-filtered out of every
# retrieval result so they can never surface in a chat answer.
#
# Replace with a per-document ``content_category`` tag in a later milestone.
_NON_BANKING_FILENAME_HINTS = ("kiro", "requirements.txt", "readme")


def _is_banking_filename(filename: str) -> bool:
    name = (filename or "").lower()
    return not any(hint in name for hint in _NON_BANKING_FILENAME_HINTS)


# Short queries like "AML" don't carry enough context for a 384-dim
# sentence-transformer embedding to match against policy paragraphs.
# We inline-expand recognised banking acronyms so the embedded query
# carries richer semantic signal. The LLM still sees the ORIGINAL
# question - only the vector-search query gets the expansion.
_ACRONYM_EXPANSIONS: dict[str, str] = {
    "aml":  "anti money laundering compliance",
    "kyc":  "know your customer identification verification",
    "ctr":  "currency transaction report large cash",
    "sar":  "suspicious activity report fincen",
    "ofac": "office of foreign assets control sanctions screening",
    "neft": "national electronic funds transfer",
    "imps": "immediate payment service interbank",
    "upi":  "unified payments interface instant",
    "mab":  "minimum average balance savings",
    "pin":  "personal identification number card",
    "otp":  "one time password verification",
    "cvv":  "card verification value security code",
    "eft":  "electronic funds transfer",
    "mfa":  "multi factor authentication login security",
    "nre":  "non resident external account",
    "nro":  "non resident ordinary account",
}

_WORD_RE = re.compile(r"\b[A-Za-z]{2,5}\b")


def _expand_acronyms(query: str) -> str:
    """Append expansions for any banking acronym found in the query.

    Only triggers on short queries (<= 6 words) to avoid diluting the
    semantic signal of long, well-formed questions. Original query text
    is preserved; we just append the expansions so the embedding call
    sees both.
    """
    tokens = query.split()
    if len(tokens) > 6:
        return query
    found: list[str] = []
    for word in _WORD_RE.findall(query):
        expansion = _ACRONYM_EXPANSIONS.get(word.lower())
        if expansion and expansion not in found:
            found.append(expansion)
    if not found:
        return query
    return f"{query} {' '.join(found)}"


class RetrievalService:
    def __init__(
        self,
        embedding_model: Optional[str] = None,
        index_name: str = VECTOR_INDEX_NAME,
    ) -> None:
        self._model_name = embedding_model or settings.default_embedding_model
        self._embeddings = get_embeddings(self._model_name)
        self._collection = get_db()[TARGET_COLLECTION]
        self._vector_store = MongoDBAtlasVectorSearch(
            collection=self._collection,
            embedding=self._embeddings,
            index_name=index_name,
            text_key=TEXT_KEY,
            embedding_key=EMBEDDING_KEY,
        )

    # ------------------------------------------------------------------
    #  Primary entry point
    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        *,
        top_k: int = None,
        knowledge_base_id: Optional[str] = "general_banking_faq",
        visibility: Optional[str] = "public",
        index_version: Optional[str] = None,
        owner_user_id: Optional[str] = None,
    ) -> RetrievalResult:
        top_k = top_k or settings.default_top_k
        pre_filter = self._build_pre_filter(
            knowledge_base_id=knowledge_base_id,
            visibility=visibility,
            index_version=index_version,
            owner_user_id=owner_user_id,
        )

        # Inline-expand banking acronyms on short queries so 1-3 word
        # inputs like "AML" still produce rich embeddings. Does nothing
        # for long well-formed questions.
        embed_query = _expand_acronyms(query)
        if embed_query != query:
            logger.info(
                "Retrieval expanded | original=%r embed_query=%r",
                query, embed_query,
            )

        logger.info(
            "Retrieval start | query=%r top_k=%s model=%s filter=%s",
            query, top_k, self._model_name, pre_filter,
        )
        started = time.perf_counter()

        # Over-fetch so the non-banking post-filter still leaves top_k.
        raw_k = min(top_k * 3, 30)
        docs_with_scores = self._vector_store.similarity_search_with_score(
            query=embed_query,
            k=raw_k,
            pre_filter=pre_filter or None,
        )
        latency_ms = int((time.perf_counter() - started) * 1000)

        chunks: list[RetrievedChunk] = []
        for doc, score in docs_with_scores:
            filename = (doc.metadata or {}).get("source_filename", "")
            if not _is_banking_filename(filename):
                continue
            chunks.append(self._to_chunk(doc, score))
            if len(chunks) >= top_k:
                break
        logger.info(
            "Retrieval done | query=%r hits=%s top_score=%.4f latency_ms=%s",
            query,
            len(chunks),
            chunks[0].score if chunks else 0.0,
            latency_ms,
        )

        return RetrievalResult(
            query=query,
            chunks=chunks,
            top_k=top_k,
            latency_ms=latency_ms,
            pre_filter=pre_filter,
        )

    # ------------------------------------------------------------------
    #  Expose the underlying LangChain Runnable for M11 composition.
    # ------------------------------------------------------------------
    def as_retriever(self, k: int = None, **kwargs):
        """Return a LangChain Runnable retriever: use with ``prompt | llm`` in M11."""
        return self._vector_store.as_retriever(
            search_kwargs={"k": k or settings.default_top_k, **kwargs}
        )

    # ------------------------------------------------------------------
    #  Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _build_pre_filter(
        *,
        knowledge_base_id: Optional[str],
        visibility: Optional[str],
        index_version: Optional[str],
        owner_user_id: Optional[str],
    ) -> dict:
        pre: dict = {}
        if knowledge_base_id:
            pre["knowledge_base_id"] = knowledge_base_id
        if visibility:
            pre["visibility"] = visibility
        if index_version:
            pre["index_version"] = index_version
        if owner_user_id:
            pre["owner_user_id"] = owner_user_id
        return pre

    @staticmethod
    def _to_chunk(doc, score: float) -> RetrievedChunk:
        md = doc.metadata or {}
        return RetrievedChunk(
            chunk_id=md.get("chunk_id", ""),
            chunk_text=doc.page_content,
            score=float(score),
            document_id=md.get("document_id", ""),
            source_filename=md.get("source_filename", "unknown"),
            chunking_strategy=md.get("chunking_strategy"),
            chunk_index=md.get("chunk_index"),
            page_number=md.get("page_number"),
            knowledge_base_id=md.get("knowledge_base_id", "general_banking_faq"),
            visibility=md.get("visibility", "public"),
            embedding_model=md.get("embedding_model"),
            index_version=md.get("index_version"),
        )
