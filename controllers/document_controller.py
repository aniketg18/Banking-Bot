"""Document controller — the only surface Streamlit touches for uploads."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from repositories.document_embedding_repository import DocumentEmbeddingRepository
from repositories.document_repository import DocumentRepository
from schemas.document_schemas import (
    ChunkingConfig,
    ChunkingResult,
    DocumentListItem,
    DocumentListPage,
    IngestionResult,
)
from services.document_processing.exceptions import (
    ExtractionError,
    ValidationError,
)
from services.document_processing.ingestion_service import IngestionService
from services.embeddings.embedding_service import EmbeddingService
from utils.logger import get_logger
from utils.request_context import new_request_id

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
#  Full pipeline for new uploads: extract → chunk → embed
# ---------------------------------------------------------------------------
def ingest_file(
    filename: str,
    content: bytes,
    *,
    chunking_config: Optional[ChunkingConfig] = None,
) -> IngestionResult:
    new_request_id()
    svc = IngestionService()

    try:
        doc, is_duplicate = svc.ingest(content, filename)
    except ValidationError as exc:
        logger.warning("Ingest validation failed | filename=%s reason=%s", filename, exc)
        return IngestionResult(success=False, filename=filename, error=str(exc))
    except ExtractionError as exc:
        logger.warning("Ingest extraction failed | filename=%s reason=%s", filename, exc)
        return IngestionResult(success=False, filename=filename, error=str(exc))
    except Exception as exc:
        logger.exception("Ingest unexpected failure | filename=%s", filename)
        return IngestionResult(success=False, filename=filename, error=f"Unexpected: {exc}")

    chars = 0
    if doc.extracted_text_reference:
        try:
            # Real character count, not byte count (CRLF / UTF-8 multi-byte
            # chars make st.st_size differ from len(text)).
            chars = len(
                Path(doc.extracted_text_reference).read_text(encoding="utf-8")
            )
        except OSError:
            chars = 0

    result = IngestionResult(
        success=True,
        duplicate=is_duplicate,
        filename=doc.filename,
        document_id=doc.document_id,
        file_type=doc.file_type,
        file_size=doc.file_size,
        processing_status=doc.processing_status,
        extraction_method=doc.extraction_method,
        chars_extracted=chars,
        content_hash=doc.content_hash,
    )

    if chunking_config is not None:
        chunked = _apply_chunking(doc.document_id, doc.filename, chunking_config)
        result.chunks_created = chunked.total_chunks
        result.chunking_strategy = chunked.strategy
        result.chunking_error = chunked.error
        result.index_version = chunked.index_version

        if chunked.success:
            embedded_ok, embed_error = _apply_embedding(doc.document_id)
            result.embedded = embedded_ok
            result.embedding_error = embed_error
            refreshed = DocumentRepository().find_by_id(doc.document_id)
            if refreshed is not None:
                result.processing_status = refreshed.processing_status
                result.embedding_model = refreshed.embedding_model
                result.vector_dimensions = refreshed.vector_dimensions
        else:
            refreshed = DocumentRepository().find_by_id(doc.document_id)
            if refreshed is not None:
                result.processing_status = refreshed.processing_status

    return result


def ingest_batch(
    files: list[tuple[str, bytes]],
    *,
    chunking_config: Optional[ChunkingConfig] = None,
) -> list[IngestionResult]:
    return [
        ingest_file(name, content, chunking_config=chunking_config)
        for name, content in files
    ]


# ---------------------------------------------------------------------------
#  M7 — Chunking only
# ---------------------------------------------------------------------------
def chunk_document(document_id: str, config: ChunkingConfig) -> ChunkingResult:
    new_request_id()
    repo = DocumentRepository()
    doc = repo.find_by_id(document_id)
    if doc is None:
        return ChunkingResult(
            success=False, document_id=document_id, filename="?",
            error=f"document_id {document_id!r} not found",
        )
    return _apply_chunking(document_id, doc.filename, config)


def chunk_batch(
    document_ids: list[str], config: ChunkingConfig
) -> list[ChunkingResult]:
    return [chunk_document(doc_id, config) for doc_id in document_ids]


def chunk_all_pending(config: ChunkingConfig) -> list[ChunkingResult]:
    """Chunk every document in ``extracted``, ``chunked`` or ``completed`` status."""
    repo = DocumentRepository()
    page = 1
    chunkable_statuses = {"extracted", "chunked", "completed"}
    doc_ids: list[str] = []
    while True:
        items, total = repo.list_paginated(page=page, size=100)
        if not items:
            break
        for d in items:
            if d.processing_status in chunkable_statuses:
                doc_ids.append(d.document_id)
        if len(items) < 100:
            break
        page += 1
    logger.info("chunk_all_pending | candidates=%s", len(doc_ids))
    return chunk_batch(doc_ids, config)


def count_chunkable() -> int:
    repo = DocumentRepository()
    return repo.count(
        {"processing_status": {"$in": ["extracted", "chunked", "completed"]}}
    )


# ---------------------------------------------------------------------------
#  M8 — Embedding only
# ---------------------------------------------------------------------------
def embed_document(document_id: str) -> tuple[bool, Optional[str]]:
    return _apply_embedding(document_id)


def embed_all_chunked() -> list[tuple[str, bool, Optional[str]]]:
    """Returns ``[(document_id, success, error), ...]``."""
    repo = DocumentRepository()
    results: list[tuple[str, bool, Optional[str]]] = []
    for row in repo.collection.find({"processing_status": "chunked"}):
        doc_id = row["document_id"]
        ok, err = _apply_embedding(doc_id)
        results.append((doc_id, ok, err))
    return results


def count_embeddable() -> int:
    return DocumentRepository().count({"processing_status": "chunked"})


# ---------------------------------------------------------------------------
#  Shared helpers
# ---------------------------------------------------------------------------
def _apply_chunking(
    document_id: str, filename: str, config: ChunkingConfig
) -> ChunkingResult:
    svc = IngestionService()
    try:
        doc = svc.chunk_document(
            document_id,
            strategy_label=config.strategy,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            embedding_model=config.embedding_model,
        )
    except Exception as exc:
        logger.warning(
            "Chunking failed | document_id=%s reason=%s", document_id, exc
        )
        return ChunkingResult(
            success=False, document_id=document_id, filename=filename,
            error=str(exc),
        )

    return ChunkingResult(
        success=True,
        document_id=document_id,
        filename=filename,
        strategy=doc.chunking_strategy,
        total_chunks=doc.total_chunks,
        index_version=doc.index_version,
    )


def _apply_embedding(document_id: str) -> tuple[bool, Optional[str]]:
    svc = EmbeddingService()
    try:
        svc.embed_document(document_id)
    except Exception as exc:
        logger.warning("Embedding failed | document_id=%s reason=%s", document_id, exc)
        return False, str(exc)
    return True, None


# ---------------------------------------------------------------------------
#  Listing
# ---------------------------------------------------------------------------
def list_documents(
    page: int = 1,
    size: int = 20,
    *,
    knowledge_base_id: Optional[str] = None,
) -> DocumentListPage:
    repo = DocumentRepository()
    docs, total = repo.list_paginated(
        page=page, size=size, knowledge_base_id=knowledge_base_id,
    )
    items = [
        DocumentListItem(
            document_id=d.document_id,
            filename=d.filename,
            file_type=d.file_type,
            file_size=d.file_size,
            processing_status=d.processing_status,
            extraction_method=d.extraction_method,
            chunking_strategy=d.chunking_strategy,
            total_chunks=d.total_chunks,
            embedding_model=d.embedding_model,
            vector_dimensions=d.vector_dimensions,
            is_seed=d.is_seed,
            created_at=d.created_at,
            updated_at=d.updated_at,
        )
        for d in docs
    ]
    return DocumentListPage(items=items, total=total, page=page, size=size)



# ---------------------------------------------------------------------------
#  Permanent deletion (Mongo rows + disk files + chunk rows)
# ---------------------------------------------------------------------------
def delete_document(document_id: str) -> bool:
    """Permanently remove a document, its chunks, and its on-disk files.

    Returns True if a row was deleted, False if the document didn't exist.
    """
    new_request_id()
    doc_repo = DocumentRepository()
    emb_repo = DocumentEmbeddingRepository()

    doc = doc_repo.find_by_id(document_id)
    if doc is None:
        logger.warning("Delete miss | document_id=%s not found", document_id)
        return False

    removed_chunks = emb_repo.delete_by_document(document_id)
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

    doc_repo.collection.delete_one({"document_id": document_id})
    logger.info(
        "Document deleted | document_id=%s chunks=%s files=%s",
        document_id, removed_chunks, removed_files,
    )
    return True
