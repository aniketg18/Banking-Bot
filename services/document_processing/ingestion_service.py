"""IngestionService — the end-to-end M5 pipeline.

validate → hash → dedup check → save original → insert row (status=extracting) →
extract text → persist extracted text → update row (status=extracted).

Chunking + embedding are deliberately out of scope (M7/M8).
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

from config.settings import settings
from models.document import BankingDocument
from models.document_embedding import DocumentEmbedding
from repositories.document_embedding_repository import DocumentEmbeddingRepository
from repositories.document_repository import DocumentRepository
from services.chunking import canonical_strategy_name, get_chunker
from services.document_processing.exceptions import (
    ExtractionError,
    ValidationError,
)
from services.document_processing.extractors import get_extractor
from services.document_processing.validators import validate
from utils.ids import generate_id, utc_now
from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_KNOWLEDGE_BASE_ID = "general_banking_faq"


class IngestionService:
    def __init__(
        self,
        document_repo: Optional[DocumentRepository] = None,
        embedding_repo: Optional[DocumentEmbeddingRepository] = None,
        storage_dir: Optional[Path] = None,
    ) -> None:
        self._repo = document_repo or DocumentRepository()
        self._embedding_repo = embedding_repo or DocumentEmbeddingRepository()
        self._storage_dir = Path(storage_dir or settings.storage_dir).resolve()
        self._storage_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    #  Public API
    # ------------------------------------------------------------------
    def ingest(
        self,
        content: bytes,
        filename: str,
        *,
        knowledge_base_id: str = DEFAULT_KNOWLEDGE_BASE_ID,
        owner_user_id: Optional[str] = None,
        visibility: str = "public",
    ) -> tuple[BankingDocument, bool]:
        """Run the full M5 pipeline for a single file.

        Returns ``(document, is_duplicate)``. When ``is_duplicate`` is True the
        returned document is the existing row; no new file is written, no new
        row inserted.
        """
        logger.info("Ingestion start | filename=%s size=%s", filename, len(content))

        # 1. Validate (extension + size + magic bytes).
        ext = validate(content, filename)
        logger.info("Ingestion validated | filename=%s ext=%s", filename, ext)

        # 2. Content hash (SHA-256) — identity of the raw bytes.
        content_hash = hashlib.sha256(content).hexdigest()

        # 3. Dedup check.
        existing = self._repo.find_by_hash(content_hash)
        if existing is not None and existing.processing_status != "failed":
            # Clean duplicate — return the existing row untouched.
            logger.info(
                "Ingestion duplicate | filename=%s matches existing_doc=%s",
                filename, existing.document_id,
            )
            return existing, True

        if existing is not None and existing.processing_status == "failed":
            # Previous attempt failed (e.g. OCR without Tesseract).
            # Re-run extraction on the SAME document_id in place.
            logger.info(
                "Ingestion retry | filename=%s existing_doc=%s was failed — "
                "clearing error and re-extracting",
                filename, existing.document_id,
            )
            return self._retry_extraction(existing, content, ext), False

        # 4. New document — persist the raw bytes under a document_id-named file.
        document_id = generate_id("doc")
        safe_name = f"{document_id}.{ext}"
        save_path = self._storage_dir / safe_name
        save_path.write_bytes(content)
        logger.info("Ingestion saved | document_id=%s path=%s", document_id, save_path)

        # 5. Insert the row with status=extracting.
        now = utc_now()
        doc = BankingDocument(
            document_id=document_id,
            knowledge_base_id=knowledge_base_id,
            owner_user_id=owner_user_id,
            visibility=visibility,
            filename=filename,
            file_type=ext,
            file_size=len(content),
            storage_reference=str(save_path),
            content_hash=content_hash,
            processing_status="extracting",
            created_at=now,
            updated_at=now,
        )
        self._repo.insert(doc)
        logger.info(
            "Ingestion row inserted | document_id=%s status=extracting hash=%s",
            document_id, content_hash[:12],
        )

        # 6. Extract text.
        try:
            result = get_extractor(ext).extract(save_path)
        except ExtractionError as exc:
            logger.warning(
                "Ingestion extraction failed | document_id=%s reason=%s",
                document_id, exc,
            )
            self._repo.update_status(
                document_id,
                status="failed",
                processing_errors=str(exc),
                extraction_method=get_extractor(ext).method_name,
            )
            raise
        except Exception as exc:
            logger.exception("Ingestion unexpected failure | document_id=%s", document_id)
            self._repo.update_status(
                document_id,
                status="failed",
                processing_errors=f"Unexpected: {exc}",
            )
            raise ExtractionError(str(exc)) from exc

        # 7. Persist the extracted plain text alongside the original.
        text_path = self._storage_dir / f"{document_id}.extracted.txt"
        text_path.write_text(result.full_text, encoding="utf-8")

        # 8. Flip to `extracted`.
        self._repo.update_status(
            document_id,
            status="extracted",
            extraction_method=result.method,
            extracted_text_reference=str(text_path),
        )
        logger.info(
            "Ingestion complete | document_id=%s method=%s chars=%s pages=%s",
            document_id, result.method, len(result.full_text), result.page_count or "n/a",
        )

        refreshed = self._repo.find_by_id(document_id)
        assert refreshed is not None
        return refreshed, False


    # ==================================================================
    #  M7 — Chunking phase
    # ==================================================================
    def chunk_document(
        self,
        document_id: str,
        *,
        strategy_label: str,
        chunk_size: int,
        chunk_overlap: int,
        embedding_model: str,
    ) -> BankingDocument:
        """Chunk a previously-extracted document. Idempotent: re-running
        replaces the document's existing chunks."""
        doc = self._repo.find_by_id(document_id)
        if doc is None:
            raise ValueError(f"document_id {document_id!r} not found")
        if doc.processing_status not in {
            "extracted", "chunked", "completed", "failed",
        }:
            raise ValueError(
                f"Cannot chunk document in status={doc.processing_status!r}. "
                "Needs to be extracted or already processed."
            )
        if not doc.extracted_text_reference:
            raise ValueError(
                f"Document {document_id!r} has no extracted_text_reference."
            )

        text_path = Path(doc.extracted_text_reference)
        if not text_path.exists():
            raise ValueError(
                f"Extracted text file missing on disk: {text_path}"
            )
        text = text_path.read_text(encoding="utf-8")

        logger.info(
            "Chunking start | document_id=%s strategy=%s size=%s overlap=%s model=%s",
            document_id, strategy_label, chunk_size, chunk_overlap, embedding_model,
        )

        # Flip to `chunking`.
        self._repo.update_status(document_id, status="chunking")

        try:
            chunker = get_chunker(strategy_label, chunk_size, chunk_overlap)
            chunks = chunker.chunk(text)
        except Exception as exc:
            logger.exception("Chunking failed | document_id=%s", document_id)
            self._repo.update_status(
                document_id, status="failed", processing_errors=f"Chunking: {exc}"
            )
            raise

        strategy_canonical = canonical_strategy_name(strategy_label)
        index_version = f"v_{utc_now().strftime('%Y%m%d%H%M%S')}_{strategy_canonical}"

        # Replace any existing chunks for this document.
        removed = self._embedding_repo.delete_by_document(document_id)
        if removed:
            logger.info(
                "Chunking replaced | document_id=%s removed_existing=%s",
                document_id, removed,
            )

        now = utc_now()
        records: list[DocumentEmbedding] = []
        for i, c in enumerate(chunks):
            records.append(
                DocumentEmbedding(
                    chunk_id=generate_id("chk"),
                    document_id=document_id,
                    knowledge_base_id=doc.knowledge_base_id,
                    owner_user_id=doc.owner_user_id,
                    visibility=doc.visibility,
                    chunk_index=i,
                    chunk_text=c.text,
                    embedding=None,
                    embedding_model=None,
                    vector_dimensions=None,
                    chunking_strategy=strategy_canonical,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    source_filename=doc.filename,
                    page_number=c.page_number,
                    index_version=index_version,
                    created_at=now,
                )
            )

        inserted = self._embedding_repo.insert_many(records)
        logger.info(
            "Chunking persisted | document_id=%s chunks=%s index_version=%s",
            document_id, inserted, index_version,
        )

        self._repo.update_status(
            document_id,
            status="chunked",
            chunking_strategy=strategy_canonical,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embedding_model=embedding_model,  # planned; actual set in M8
            total_chunks=inserted,
            index_version=index_version,
        )

        refreshed = self._repo.find_by_id(document_id)
        assert refreshed is not None
        return refreshed


    # ==================================================================
    #  Retry path for previously-failed documents
    # ==================================================================
    def _retry_extraction(
        self,
        existing: BankingDocument,
        content: bytes,
        ext: str,
    ) -> BankingDocument:
        """Re-run extraction on an existing failed row. Keeps document_id."""
        save_path = Path(existing.storage_reference)
        if not save_path.exists():
            # The file may have been deleted; recreate it.
            save_path.parent.mkdir(parents=True, exist_ok=True)
            save_path.write_bytes(content)

        self._repo.update_status(
            existing.document_id,
            status="extracting",
            processing_errors=None,
        )

        try:
            result = get_extractor(ext).extract(save_path)
        except ExtractionError as exc:
            self._repo.update_status(
                existing.document_id,
                status="failed",
                processing_errors=str(exc),
            )
            raise
        except Exception as exc:
            logger.exception(
                "Retry extraction failed unexpectedly | document_id=%s",
                existing.document_id,
            )
            self._repo.update_status(
                existing.document_id,
                status="failed",
                processing_errors=f"Unexpected: {exc}",
            )
            raise ExtractionError(str(exc)) from exc

        text_path = self._storage_dir / f"{existing.document_id}.extracted.txt"
        text_path.write_text(result.full_text, encoding="utf-8")

        self._repo.update_status(
            existing.document_id,
            status="extracted",
            extraction_method=result.method,
            extracted_text_reference=str(text_path),
        )
        logger.info(
            "Retry complete | document_id=%s method=%s chars=%s",
            existing.document_id, result.method, len(result.full_text),
        )
        refreshed = self._repo.find_by_id(existing.document_id)
        assert refreshed is not None
        return refreshed
