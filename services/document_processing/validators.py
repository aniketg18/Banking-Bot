"""Pre-ingestion file validation — extension, size, and magic-byte sanity."""
from __future__ import annotations

from pathlib import Path

from services.document_processing.exceptions import ValidationError
from services.document_processing.extractors import supported_extensions

# 10 MB cap per file. Tune via settings if we start handling larger PDFs.
MAX_FILE_SIZE_BYTES: int = 10 * 1024 * 1024


_MAGIC_SIGNATURES: dict[str, list[bytes]] = {
    "pdf": [b"%PDF-"],
    "docx": [b"PK\x03\x04"],           # DOCX is a ZIP container
    "xlsx": [b"PK\x03\x04"],           # XLSX is also a ZIP container
    "png": [b"\x89PNG\r\n\x1a\n"],
    "jpg": [b"\xff\xd8\xff"],
    "jpeg": [b"\xff\xd8\xff"],
    # TXT and CSV have no reliable magic bytes — accepted on extension + size.
}


def _resolve_extension(filename: str) -> str:
    ext = Path(filename).suffix.lower().lstrip(".")
    if not ext:
        raise ValidationError(f"Filename has no extension: {filename!r}")
    return ext


def validate(content: bytes, filename: str) -> str:
    """Raise on failure; return the normalised extension on success."""
    if not content:
        raise ValidationError(f"File is empty: {filename!r}")

    size = len(content)
    if size > MAX_FILE_SIZE_BYTES:
        mb = size / (1024 * 1024)
        raise ValidationError(
            f"File too large ({mb:.1f} MB). Max allowed is "
            f"{MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB."
        )

    ext = _resolve_extension(filename)
    if ext not in supported_extensions():
        raise ValidationError(
            f"Unsupported file type: .{ext}. "
            f"Allowed: {', '.join(sorted(supported_extensions()))}"
        )

    signatures = _MAGIC_SIGNATURES.get(ext)
    if signatures:
        header = content[:16]
        if not any(header.startswith(sig) for sig in signatures):
            raise ValidationError(
                f"File signature does not match .{ext}. "
                "The file may be renamed, corrupted, or a different format."
            )
    # TXT has no reliable magic bytes — accepted after extension + size checks.

    return ext
