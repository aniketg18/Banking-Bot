"""PDF extraction using PyMuPDF (fitz). Handles encrypted PDFs gracefully."""
from __future__ import annotations

from pathlib import Path

import fitz  # PyMuPDF

from services.document_processing.exceptions import ExtractionError
from services.document_processing.extractors.base import Extractor, ExtractionResult
from utils.logger import get_logger

logger = get_logger(__name__)


class PdfExtractor(Extractor):
    method_name = "pymupdf"

    def extract(self, path: Path) -> ExtractionResult:
        try:
            doc = fitz.open(path)
        except Exception as exc:  # corrupt / unreadable file
            raise ExtractionError(f"PDF could not be opened: {exc}") from exc

        if doc.is_encrypted:
            doc.close()
            raise ExtractionError(
                "PDF is password-protected. Unlock the file before uploading."
            )

        pages: list[dict] = []
        parts: list[str] = []
        try:
            for i, page in enumerate(doc, start=1):
                text = page.get_text("text") or ""
                pages.append({"page_number": i, "text": text})
                parts.append(text)
        finally:
            doc.close()

        full_text = "\n\n".join(p for p in parts if p.strip())
        if not full_text.strip():
            raise ExtractionError(
                "PDF contains no extractable text — the file may be scanned "
                "(use an image-with-OCR path once Milestone 6 lands)."
            )

        logger.info(
            "PDF extracted | path=%s pages=%s chars=%s",
            path.name, len(pages), len(full_text),
        )
        return ExtractionResult(
            method=self.method_name,
            full_text=full_text,
            page_count=len(pages),
            pages=pages,
        )
