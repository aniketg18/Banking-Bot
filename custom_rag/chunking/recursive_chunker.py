"""Hand-rolled recursive-character chunking - no LangChain.

Mirrors the BEHAVIOUR of ``RecursiveCharacterTextSplitter`` (try
paragraph breaks first, then line breaks, then sentence breaks, then
spaces, then hard character slicing) without importing it. Implemented
as our own two-step algorithm:

  1. Recursively split the text into atomic pieces no larger than
     ``chunk_size`` using the separator priority list.
  2. Greedily re-merge adjacent atomic pieces into windows up to
     ``chunk_size``, carrying ``chunk_overlap`` characters of trailing
     context from one chunk into the start of the next.
"""
from __future__ import annotations

from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_SEPARATORS: list[str] = ["\n\n", "\n", ". ", " ", ""]


def _split_once(text: str, separator: str) -> list[str]:
    if separator == "":
        return list(text)
    return [p for p in text.split(separator) if p != ""]


def _split_atomic(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    """Recursively break ``text`` down until every piece is
    <= chunk_size, trying separators in priority order."""
    if len(text) <= chunk_size:
        return [text] if text else []
    if not separators:
        # Last resort: hard character slicing.
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    sep, remaining = separators[0], separators[1:]
    pieces = _split_once(text, sep)
    if len(pieces) <= 1:
        # This separator didn't help (not present) - try the next one.
        return _split_atomic(text, chunk_size, remaining)

    result: list[str] = []
    for piece in pieces:
        result.extend(_split_atomic(piece, chunk_size, remaining))
    return result


def _merge_with_overlap(
    pieces: list[str], chunk_size: int, chunk_overlap: int,
) -> list[str]:
    """Greedily pack atomic pieces into chunk_size windows, carrying
    chunk_overlap characters of trailing context between chunks."""
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if not piece.strip():
            continue
        joiner = "" if not current or current.endswith(("\n", " ")) else " "
        candidate = f"{current}{joiner}{piece}" if current else piece
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            chunks.append(current)
        overlap_text = current[-chunk_overlap:] if chunk_overlap else ""
        current = f"{overlap_text} {piece}".strip() if overlap_text else piece
    if current.strip():
        chunks.append(current)
    return chunks


def recursive_chunk(
    text: str,
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    separators: list[str] | None = None,
) -> list[str]:
    """Split ``text`` into chunks of roughly ``chunk_size`` characters,
    each overlapping the previous by ``chunk_overlap`` characters.
    Returns a list of plain strings (no index wrapper - the caller
    assigns ``chunk_index`` when persisting).
    """
    text = (text or "").strip()
    if not text:
        return []

    seps = separators or DEFAULT_SEPARATORS
    atomic_pieces = _split_atomic(text, chunk_size, seps)
    chunks = _merge_with_overlap(atomic_pieces, chunk_size, chunk_overlap)

    logger.info(
        "Custom recursive chunker | size=%s overlap=%s input_chars=%s chunks=%s",
        chunk_size, chunk_overlap, len(text), len(chunks),
    )
    return chunks
