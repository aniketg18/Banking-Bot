"""EmbeddingService — fills in the ``embedding`` field of every chunk row.

Reads chunks from ``document_embeddings``, calls LangChain's
``HuggingFaceEmbeddings.embed_documents`` in batches, writes the vectors
back, and flips the parent ``banking_documents`` row to ``completed``.
"""
from __future__ import annotations

from typing import Optional

from langchain_core.embeddings import Embeddings

from models.document import BankingDocument
from repositories.document_embedding_repository import DocumentEmbeddingRepository
from repositories.document_repository import DocumentRepository
from services.embeddings.embedding_client import embedding_dimension, get_embeddings
from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_BATCH_SIZE = 32


class EmbeddingService:
    def __init__(
        self,
        document_repo: Optional[DocumentRepository] = None,
        embedding_repo: Optional[DocumentEmbeddingRepository] = None,
    ) -> None:
        self._doc_repo = document_repo or DocumentRepository()
        self._emb_repo = embedding_repo or DocumentEmbeddingRepository()

    # ------------------------------------------------------------------
    #  Public API
    # ------------------------------------------------------------------
    def embed_document(
        self,
        document_id: str,
        *,
        embedding_model: Optional[str] = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> BankingDocument:
        doc = self._doc_repo.find_by_id(document_id)
        if doc is None:
            raise ValueError(f"document_id {document_id!r} not found")
        if doc.processing_status not in {"chunked", "embedding", "completed", "failed"}:
            raise ValueError(
                f"Cannot embed document in status={doc.processing_status!r}. "
                "Chunk it first (Milestone 7)."
            )

        # Prefer the per-document planned model stamped at chunking time.
        model_name = embedding_model or doc.embedding_model
        if not model_name:
            raise ValueError(
                f"Document {document_id!r} has no embedding_model; "
                "re-chunk with a selected model."
            )

        embeddings: Embeddings = get_embeddings(model_name)
        dim = embedding_dimension(embeddings)

        chunks = self._emb_repo.find_unembedded(document_id)
        if not chunks:
            logger.info(
                "Nothing to embed | document_id=%s (already has vectors)",
                document_id,
            )
            # Still make sure the parent row reflects completion.
            self._mark_completed(document_id, model_name, dim)
            return self._doc_repo.find_by_id(document_id)  # type: ignore[return-value]

        logger.info(
            "Embedding start | document_id=%s chunks=%s model=%s dim=%s",
            document_id, len(chunks), model_name, dim,
        )
        self._doc_repo.update_status(document_id, status="embedding")

        try:
            total_updated = 0
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start : start + batch_size]
                texts = [c.chunk_text for c in batch]
                # LangChain's canonical embed-batch call:
                vectors = embeddings.embed_documents(texts)

                updates = [
                    (batch[i].chunk_id, vectors[i]) for i in range(len(batch))
                ]
                updated = self._emb_repo.bulk_attach_vectors(
                    updates,
                    embedding_model=model_name,
                    vector_dimensions=dim,
                )
                total_updated += updated
                logger.info(
                    "Embedding batch | document_id=%s %s/%s",
                    document_id,
                    min(start + batch_size, len(chunks)),
                    len(chunks),
                )
        except Exception as exc:
            logger.exception(
                "Embedding failed | document_id=%s", document_id
            )
            self._doc_repo.update_status(
                document_id,
                status="failed",
                processing_errors=f"Embedding: {exc}",
            )
            raise

        logger.info(
            "Embedding complete | document_id=%s vectors_written=%s dim=%s",
            document_id, total_updated, dim,
        )
        self._mark_completed(document_id, model_name, dim)

        refreshed = self._doc_repo.find_by_id(document_id)
        assert refreshed is not None
        return refreshed

    def embed_all_chunked(
        self,
        *,
        embedding_model: Optional[str] = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> list[tuple[str, int]]:
        """Embed every document in ``chunked`` status. Returns
        ``[(document_id, total_chunks), ...]``."""
        done: list[tuple[str, int]] = []
        for doc in self._doc_repo.collection.find({"processing_status": "chunked"}):
            doc_id = doc["document_id"]
            refreshed = self.embed_document(
                doc_id,
                embedding_model=embedding_model,
                batch_size=batch_size,
            )
            done.append((doc_id, refreshed.total_chunks))
        return done

    # ------------------------------------------------------------------
    #  Helpers
    # ------------------------------------------------------------------
    def _mark_completed(self, document_id: str, model_name: str, dim: int) -> None:
        self._doc_repo.update_status(
            document_id,
            status="completed",
            embedding_model=model_name,
            vector_dimensions=dim,
        )
