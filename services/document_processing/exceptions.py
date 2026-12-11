"""Typed errors for the document-processing pipeline."""
from __future__ import annotations


class DocumentProcessingError(Exception):
    """Base class for pipeline-level errors."""


class ValidationError(DocumentProcessingError):
    """Raised when a file fails pre-ingestion validation."""


class ExtractionError(DocumentProcessingError):
    """Raised when text extraction fails."""


class PendingExtractorError(ExtractionError):
    """Raised when the file type is accepted by the validator but not yet
    supported by an extractor (e.g. images before OCR lands in Milestone 6)."""
