"""Custom pipeline extractors - Docling primary, plain-text fallback."""
from custom_rag.ingestion.extractors.docling_extractor import extract_with_docling
from custom_rag.ingestion.extractors.plain_text_extractor import (
    extract_plain_text,
)

__all__ = ["extract_with_docling", "extract_plain_text"]
