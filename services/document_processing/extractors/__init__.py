"""Text-extraction plug-ins + factory registry."""
from __future__ import annotations

from services.document_processing.exceptions import ExtractionError
from services.document_processing.extractors.base import Extractor, ExtractionResult
from services.document_processing.extractors.csv_extractor import CsvExtractor
from services.document_processing.extractors.docx_extractor import DocxExtractor
from services.document_processing.extractors.image_extractor import ImageExtractor
from services.document_processing.extractors.pdf_extractor import PdfExtractor
from services.document_processing.extractors.txt_extractor import TxtExtractor
from services.document_processing.extractors.xlsx_extractor import XlsxExtractor

_REGISTRY: dict[str, Extractor] = {
    "pdf": PdfExtractor(),
    "docx": DocxExtractor(),
    "txt": TxtExtractor(),
    "csv": CsvExtractor(),
    "xlsx": XlsxExtractor(),
    "png": ImageExtractor(),
    "jpg": ImageExtractor(),
    "jpeg": ImageExtractor(),
}


def get_extractor(file_type: str) -> Extractor:
    ext = file_type.lower().lstrip(".")
    if ext not in _REGISTRY:
        raise ExtractionError(f"No extractor registered for file type: {ext!r}")
    return _REGISTRY[ext]


def supported_extensions() -> set[str]:
    return set(_REGISTRY.keys())


__all__ = [
    "Extractor",
    "ExtractionResult",
    "get_extractor",
    "supported_extensions",
]
