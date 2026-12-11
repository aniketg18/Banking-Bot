"""Minimal fallback extractor for the custom pipeline - handles plain
.txt / .csv directly, and is the safety net when Docling fails on a
file (unsupported format, corrupted file, model load failure).
"""
from __future__ import annotations

from pathlib import Path

from utils.logger import get_logger

logger = get_logger(__name__)


def extract_plain_text(file_path: str | Path) -> str:
    """Best-effort plain-text read. Tries UTF-8, falls back to latin-1."""
    path = Path(file_path)
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        logger.info("Falling back to latin-1 decode | file=%s", path.name)
        return path.read_text(encoding="latin-1", errors="replace")
    except Exception as exc:
        logger.error("Plain-text extraction failed | file=%s error=%s", path.name, exc)
        return ""
