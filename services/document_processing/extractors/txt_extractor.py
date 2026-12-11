"""Plain-text extractor — UTF-8 with graceful fallback to Latin-1."""
from __future__ import annotations

from pathlib import Path

from services.document_processing.exceptions import ExtractionError
from services.document_processing.extractors.base import Extractor, ExtractionResult
from utils.logger import get_logger

logger = get_logger(__name__)


class TxtExtractor(Extractor):
    method_name = "plain_text"

    def extract(self, path: Path) -> ExtractionResult:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            logger.warning("TXT not UTF-8 | path=%s — falling back to latin-1", path.name)
            try:
                text = path.read_text(encoding="latin-1")
            except Exception as exc:  # pragma: no cover
                raise ExtractionError(f"TXT could not be decoded: {exc}") from exc
        except Exception as exc:
            raise ExtractionError(f"TXT could not be read: {exc}") from exc

        if not text.strip():
            raise ExtractionError("TXT file is empty.")

        logger.info("TXT extracted | path=%s chars=%s", path.name, len(text))
        return ExtractionResult(method=self.method_name, full_text=text)
