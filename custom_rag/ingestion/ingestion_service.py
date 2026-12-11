"""CustomRagIngestionService - the custom pipeline's end-to-end ingestion.

store raw bytes to disk -> insert DB row (pending) -> extract (Docling,
falling back to plain text) -> chunk (recursive or semantic, caller's
choice) -> embed (direct sentence-transformers) -> store chunks ->
mark completed.

Deliberately accepts every file type we can read as text/bytes - no
topic or content-category gatekeeping. The only validation applied is
a basic extension allow-list (security: we still don't want to store
and later "extract text from" an .exe or .zip).
"""
from __future__ import annotations

import hashlib
from datetime import timezone
from pathlib import Path
from typing import Literal, Optional

from config.settings import settings
from custom_rag.chunking import recursive_chunk, semantic_chunk
from custom_rag.embeddings.embedding_client import embed_texts, embedding_dimension
from custom_rag.ingestion.extractors import extract_plain_text, extract_with_docling
from models.custom_rag_chunk import CustomRagChunk
from models.custom_rag_document import CustomRagDocument
from repositories.custom_rag_chunk_repository import CustomRagChunkRepository
from repositories.custom_rag_document_repository import CustomRagDocumentRepository
from utils.ids import generate_id, utc_now
from utils.logger import get_logger

logger = get_logger(__name__)

# Broad allow-list - "accept every document" per the product decision,
# but still reject obviously-non-document binaries (.exe, .zip, etc.)
# for basic safety. Add to this list freely; nothing here gates on topic.
ALLOWED_EXTENSIONS: set[str] = {
    "pdf", "docx", "doc", "xlsx", "xls", "pptx", "csv", "txt", "md",
    "png", "jpg", "jpeg",
}

ChunkingTechnique = Literal["recursive", "semantic"]

DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50


class CustomRagIngestionService:
    def __init__(
        self,
        document_repo: Optional[CustomRagDocumentRepository] = None,
        chunk_repo: Optional[CustomRagChunkRepository] = None,
        storage_dir: Optional[Path] = None,
    ) -> None:
        self._doc_repo = document_repo or CustomRagDocumentRepository()
        self._chunk_repo = chunk_repo or CustomRagChunkRepository()
        self._storage_dir = (
            Path(storage_dir) if storage_dir
            else Path(settings.storage_dir).resolve().parent / "custom_rag_originals"
        )
        self._storage_dir.mkdir(parents=True, exist_ok=True)

    def ingest(
        self,
        content: bytes,
        filename: str,
        *,
        chunking_technique: ChunkingTechnique = "recursive",
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> tuple[CustomRagDocument, bool]:
        """Run the full custom ingestion pipeline for one file.

        Returns ``(document, is_duplicate)``.
        """
        ext = Path(filename).suffix.lstrip(".").lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise ValueError(
                f"File type '.{ext}' isn't supported. Allowed: "
                f"{', '.join(sorted(ALLOWED_EXTENSIONS))}"
            )

        content_hash = hashlib.sha256(content).hexdigest()
        existing = self._doc_repo.find_by_hash(content_hash)
        if existing is not None and existing.processing_status != "failed":
            logger.info(
                "Custom ingestion duplicate | filename=%s matches=%s",
                filename, existing.document_id,
            )
            return existing, True

        document_id = generate_id("crdoc")
        save_path = self._storage_dir / f"{document_id}.{ext}"
        save_path.write_bytes(content)

        now = utc_now()
        doc = CustomRagDocument(
            document_id=document_id,
            filename=filename,
            file_type=ext,  # type: ignore[arg-type]
            file_size_bytes=len(content),
            content_hash=content_hash,
            storage_reference=str(save_path),
            processing_status="extracting",
            created_at=now,
            updated_at=now,
        )
        self._doc_repo.insert(doc)
        logger.info(
            "Custom ingestion started | document_id=%s filename=%s",
            document_id, filename,
        )

        try:
            text, method = self._extract(save_path, ext)
            text_path = self._storage_dir / f"{document_id}.extracted.txt"
            text_path.write_text(text, encoding="utf-8")

            self._doc_repo.update_status(
                document_id,
                processing_status="chunking",
                extraction_method=method,
                extracted_text_reference=str(text_path),
            )

            chunks_text = self._chunk(
                text, chunking_technique, chunk_size, chunk_overlap,
            )

            self._doc_repo.update_status(document_id, processing_status="embedding")
            vectors = embed_texts(chunks_text)
            dim = embedding_dimension()
            model_name = settings.default_embedding_model

            records = [
                CustomRagChunk(
                    chunk_id=generate_id("crchk"),
                    document_id=document_id,
                    chunk_index=i,
                    chunk_text=chunk_text,
                    chunking_technique=chunking_technique,
                    embedding=vector,
                    embedding_model=model_name,
                    vector_dimensions=dim,
                    source_filename=filename,
                    created_at=utc_now(),
                )
                for i, (chunk_text, vector) in enumerate(zip(chunks_text, vectors))
            ]
            self._chunk_repo.insert_many(records)

            self._doc_repo.update_status(
                document_id,
                processing_status="completed",
                chunking_technique=chunking_technique,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                embedding_model=model_name,
                vector_dimensions=dim,
                total_chunks=len(records),
            )
            logger.info(
                "Custom ingestion complete | document_id=%s chunks=%s "
                "technique=%s extraction=%s",
                document_id, len(records), chunking_technique, method,
            )
        except Exception as exc:
            logger.exception(
                "Custom ingestion failed | document_id=%s", document_id,
            )
            self._doc_repo.update_status(
                document_id,
                processing_status="failed",
                processing_errors=str(exc),
            )
            raise

        refreshed = self._doc_repo.find_by_id(document_id)
        assert refreshed is not None
        return refreshed, False

    # ------------------------------------------------------------------
    #  Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _extract(path: Path, ext: str) -> tuple[str, str]:
        """Return ``(text, method_used)``. Tries Docling first for any
        format it supports; falls back to a plain-text read for the
        formats Docling doesn't handle or if it fails outright."""
        if ext in {"txt", "md", "csv"}:
            return extract_plain_text(path), "plain_text"

        docling_text = extract_with_docling(path)
        if docling_text is not None and docling_text.strip():
            return docling_text, "docling"

        # Fallback - try a raw text read (works for some simple files;
        # for binary formats like .pdf this will usually come back
        # empty/garbled, which the caller's empty-context handling
        # already accounts for downstream).
        return extract_plain_text(path), "plain_text"

    @staticmethod
    def _chunk(
        text: str,
        technique: ChunkingTechnique,
        chunk_size: int,
        chunk_overlap: int,
    ) -> list[str]:
        if technique == "semantic":
            return semantic_chunk(text)
        return recursive_chunk(
            text, chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        )
