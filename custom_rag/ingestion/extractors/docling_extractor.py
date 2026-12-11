"""Docling-based extraction for the custom pipeline.

Docling parses PDFs, DOCX, XLSX, PPTX, and images with LAYOUT and
TABLE-STRUCTURE awareness - a real upgrade over PyMuPDF for anything
with tables (fee schedules, rate tables, transaction limit tables),
which is exactly the kind of content a banking knowledge base has.

Windows note: Docling's models are pulled from Hugging Face Hub on
first use. Hugging Face Hub's default cache layout tries to create a
symlink from the blob store to the snapshot folder, which Windows
blocks unless Developer Mode or admin rights are enabled. We disable
symlinks (falls back to plain file copies) so this works out of the
box on a stock Windows machine.
"""
from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")

from pathlib import Path  # noqa: E402
from typing import Optional  # noqa: E402

from utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)

_converter = None  # lazy singleton - loading the models is expensive


def _get_converter():
    global _converter
    if _converter is None:
        from docling.document_converter import DocumentConverter
        logger.info("Loading Docling DocumentConverter (first call only)...")
        _converter = DocumentConverter()
    return _converter


def extract_with_docling(file_path: str | Path) -> Optional[str]:
    """Return the document's content as Markdown, or ``None`` on failure.

    Markdown (not plain text) is returned deliberately - it preserves
    table structure (`| col | col |` rows) and headings, both of which
    help the custom chunker produce more coherent chunks than flat text.
    """
    path = Path(file_path)
    try:
        converter = _get_converter()
        result = converter.convert(str(path))
        markdown = result.document.export_to_markdown()
        logger.info(
            "Docling extraction OK | file=%s chars=%s",
            path.name, len(markdown),
        )
        return markdown
    except Exception as exc:
        logger.warning(
            "Docling extraction failed | file=%s error=%s", path.name, exc,
        )
        return None
