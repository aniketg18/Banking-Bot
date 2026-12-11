"""DOCX extraction using python-docx — paragraphs + table cells."""
from __future__ import annotations

from pathlib import Path

from docx import Document as DocxDocument
from docx.opc.exceptions import PackageNotFoundError

from services.document_processing.exceptions import ExtractionError
from services.document_processing.extractors.base import Extractor, ExtractionResult
from utils.logger import get_logger

logger = get_logger(__name__)


class DocxExtractor(Extractor):
    method_name = "python-docx"

    def extract(self, path: Path) -> ExtractionResult:
        try:
            doc = DocxDocument(str(path))
        except PackageNotFoundError as exc:
            raise ExtractionError(
                "DOCX is unreadable (missing or corrupted). "
                "If this is a legacy .doc file, re-save it as .docx and retry."
            ) from exc
        except Exception as exc:  # pragma: no cover
            raise ExtractionError(f"DOCX could not be opened: {exc}") from exc

        parts: list[str] = []
        for paragraph in doc.paragraphs:
            if paragraph.text and paragraph.text.strip():
                parts.append(paragraph.text.strip())

        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    parts.append(row_text)

        full_text = "\n\n".join(parts)
        if not full_text.strip():
            raise ExtractionError("DOCX contains no extractable text.")

        logger.info("DOCX extracted | path=%s chars=%s", path.name, len(full_text))
        return ExtractionResult(method=self.method_name, full_text=full_text)
