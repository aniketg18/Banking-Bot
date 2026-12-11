"""Hand-rolled semantic (embedding-breakpoint) chunking - no
``langchain_experimental``.

Mirrors the technique LangChain's ``SemanticChunker`` uses:
  1. Split text into sentences.
  2. Embed every sentence.
  3. Compute the cosine DISTANCE between each pair of consecutive
     sentence embeddings.
  4. The Nth percentile of those distances (default 95th) becomes the
     "breakpoint threshold" - wherever two consecutive sentences are
     more different than that threshold, we cut a chunk boundary there.
  5. Group sentences between breakpoints into chunks.

Uses ``custom_rag.embeddings`` for the embedding step - same model as
retrieval, zero LangChain.
"""
from __future__ import annotations

import re

import numpy as np

from custom_rag.embeddings.embedding_client import embed_texts
from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_BREAKPOINT_PERCENTILE = 95

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]


def semantic_chunk(
    text: str,
    *,
    breakpoint_percentile: float = DEFAULT_BREAKPOINT_PERCENTILE,
) -> list[str]:
    """Split ``text`` into chunks at embedding-similarity breakpoints.

    Unlike the recursive chunker, this ignores a fixed chunk_size -
    boundaries are decided by where the TOPIC actually shifts, not by
    character count. Returns a list of plain strings.
    """
    text = (text or "").strip()
    if not text:
        return []

    sentences = _split_sentences(text)
    if len(sentences) <= 1:
        return [text]

    vectors = embed_texts(sentences)  # already L2-normalised
    arr = np.array(vectors)

    # Cosine distance between consecutive sentence embeddings.
    # Normalised vectors -> dot product == cosine similarity.
    similarities = np.sum(arr[:-1] * arr[1:], axis=1)
    distances = 1.0 - similarities

    if len(distances) == 0:
        return [" ".join(sentences)]

    threshold = float(np.percentile(distances, breakpoint_percentile))

    chunks: list[str] = []
    current = [sentences[0]]
    for i, dist in enumerate(distances):
        if dist > threshold:
            chunks.append(" ".join(current))
            current = [sentences[i + 1]]
        else:
            current.append(sentences[i + 1])
    if current:
        chunks.append(" ".join(current))

    logger.info(
        "Custom semantic chunker | sentences=%s threshold=%.4f chunks=%s",
        len(sentences), threshold, len(chunks),
    )
    return chunks
