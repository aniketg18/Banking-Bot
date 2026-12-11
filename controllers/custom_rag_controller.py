"""Controller for the CUSTOM RAG pipeline's Upload page actions.

Mirrors ``controllers/document_controller.py`` in shape (ingest_batch,
list_documents, delete_document) so the Upload page toggle can swap
between the two pipelines with parallel code paths, but routes
everything through ``custom_rag.ingestion.CustomRagIngestionService``
instead of the LangChain-chunking/embedding pipeline.
"""
from __future__ import annotations

from pathlib import Path

from custom_rag.ingestion import CustomRagIngestionService
from repositories.custom_rag_document_repository import (
    CustomRagDocumentRepository,
)
from schemas.custom_rag_schemas import (
    CustomChunkingConfig,
    CustomDocumentListItem,
    CustomDocumentListPage,
    CustomIngestionResult,
)
from utils.logger import get_logger
from utils.request_context import new_request_id

logger = get_logger(__name__)


def ingest_file(
    filename: str, content: bytes, config: CustomChunkingConfig,
) -> CustomIngestionResult:
    new_request_id()
    svc = CustomRagIngestionService()
    try:
        doc, is_dup = svc.ingest(
            content, filename,
            chunking_technique=config.technique,  # type: ignore[arg-type]
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
    except ValueError as exc:
        # Unsupported extension - clean, expected rejection.
        logger.warning("Custom ingest rejected | filename=%s reason=%s", filename, exc)
        return CustomIngestionResult(success=False, filename=filename, error=str(exc))
    except Exception as exc:
        logger.exception("Custom ingest failed | filename=%s", filename)
        return CustomIngestionResult(
            success=False, filename=filename, error=f"Unexpected: {exc}",
        )

    return CustomIngestionResult(
        success=True,
        filename=doc.filename,
        document_id=doc.document_id,
        file_type=doc.file_type,
        file_size_bytes=doc.file_size_bytes,
        duplicate=is_dup,
        extraction_method=doc.extraction_method,
        chunking_technique=doc.chunking_technique,
        total_chunks=doc.total_chunks,
        embedding_model=doc.embedding_model,
        vector_dimensions=doc.vector_dimensions,
        processing_status=doc.processing_status,
    )


def ingest_batch(
    files: list[tuple[str, bytes]], config: CustomChunkingConfig,
) -> list[CustomIngestionResult]:
    return [ingest_file(name, content, config) for name, content in files]


def list_documents(page: int = 1, size: int = 20) -> CustomDocumentListPage:
    repo = CustomRagDocumentRepository()
    docs, total = repo.list_paginated(page=page, size=size)
    items = [
        CustomDocumentListItem(
            document_id=d.document_id,
            filename=d.filename,
            file_type=d.file_type,
            file_size_bytes=d.file_size_bytes,
            processing_status=d.processing_status,
            extraction_method=d.extraction_method,
            chunking_technique=d.chunking_technique,
            total_chunks=d.total_chunks,
            embedding_model=d.embedding_model,
            vector_dimensions=d.vector_dimensions,
            created_at=d.created_at,
            updated_at=d.updated_at,
        )
        for d in docs
    ]
    return CustomDocumentListPage(items=items, total=total, page=page, size=size)


def delete_document(document_id: str) -> bool:
    """Permanently remove a custom-pipeline document, its chunks, and
    its on-disk files."""
    new_request_id()
    from repositories.custom_rag_chunk_repository import CustomRagChunkRepository

    doc_repo = CustomRagDocumentRepository()
    chunk_repo = CustomRagChunkRepository()

    doc = doc_repo.find_by_id(document_id)
    if doc is None:
        logger.warning("Custom delete miss | document_id=%s not found", document_id)
        return False

    removed_chunks = chunk_repo.delete_by_document(document_id)
    removed_files = 0
    for p in (doc.storage_reference, doc.extracted_text_reference):
        if p:
            try:
                path = Path(p)
                if path.exists():
                    path.unlink()
                    removed_files += 1
            except OSError as exc:
                logger.warning("Could not delete file %s: %s", p, exc)

    doc_repo.delete_by_id(document_id)
    logger.info(
        "Custom document deleted | document_id=%s chunks=%s files=%s",
        document_id, removed_chunks, removed_files,
    )
    return True
