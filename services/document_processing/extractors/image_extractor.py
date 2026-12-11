"""Image extractor — OCR via Tesseract (pytesseract + Pillow)."""
from __future__ import annotations

from pathlib import Path

from config.settings import settings
from services.document_processing.exceptions import ExtractionError
from services.document_processing.extractors.base import Extractor, ExtractionResult
from utils.logger import get_logger

logger = get_logger(__name__)


def _configure_tesseract() -> None:
    """Point pytesseract at the configured binary, if any."""
    import pytesseract
    if settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd


class ImageExtractor(Extractor):
    method_name = "tesseract_ocr"

    def extract(self, path: Path) -> ExtractionResult:
        try:
            import pytesseract
            from PIL import Image, UnidentifiedImageError
        except ImportError as exc:  # pragma: no cover
            raise ExtractionError(
                "OCR dependencies missing. Run `pip install pytesseract Pillow`."
            ) from exc

        _configure_tesseract()

        try:
            with Image.open(path) as img:
                img.load()  # fail fast on truncated files
                text = pytesseract.image_to_string(img, lang=settings.ocr_language)
        except UnidentifiedImageError as exc:
            raise ExtractionError(
                f"Image could not be opened — the file may be corrupt. ({exc})"
            ) from exc
        except pytesseract.TesseractNotFoundError as exc:
            raise ExtractionError(
                "Tesseract binary not found. Install it from "
                "https://github.com/UB-Mannheim/tesseract/wiki and either add it "
                "to PATH or set TESSERACT_CMD in .env to the full path of "
                "tesseract.exe."
            ) from exc
        except Exception as exc:
            raise ExtractionError(f"OCR failed: {exc}") from exc

        text = (text or "").strip()
        if not text:
            raise ExtractionError(
                "OCR produced no text. The image may be blank, too low-resolution, "
                "or contain only non-text content."
            )

        logger.info("OCR extracted | path=%s chars=%s lang=%s",
                    path.name, len(text), settings.ocr_language)
        return ExtractionResult(method=self.method_name, full_text=text)
