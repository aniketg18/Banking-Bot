"""Extractor interface + shared result type."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class ExtractionResult:
    method: str                                  # e.g. "pymupdf", "python-docx"
    full_text: str                               # concatenated plain text
    page_count: Optional[int] = None             # PDFs only
    pages: list[dict] = field(default_factory=list)  # [{page_number, text}, ...]


class Extractor(ABC):
    """Implementations must be stateless so the factory can share one instance."""

    method_name: str = ""

    @abstractmethod
    def extract(self, path: Path) -> ExtractionResult:
        """Extract plain text from ``path`` or raise an ExtractionError."""
