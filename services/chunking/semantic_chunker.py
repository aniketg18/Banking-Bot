"""Semantic chunking — splits by embedding-similarity breakpoints.

Uses LangChain's ``SemanticChunker`` with our cached
``HuggingFaceEmbeddings`` so chunking and later retrieval share one loaded
model.

``chunk_size`` / ``chunk_overlap`` from the UI are intentionally ignored
here — semantic chunking uses sentence-level embedding breakpoints, not
fixed-size windows. We log that so the user isn't surprised.
"""
from __future__ import annotations

from typing import Optional

from langchain_core.embeddings import Embeddings
from langchain_experimental.text_splitter import SemanticChunker as LCSemanticChunker

from services.chunking.base import Chunk, Chunker
from services.embeddings.embedding_client import get_embeddings
from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_BREAKPOINT_TYPE = "percentile"
DEFAULT_BREAKPOINT_AMOUNT = 95


class SemanticChunker(Chunker):
    strategy_name = "semantic"

    def __init__(
        self,
        chunk_size: int,
        chunk_overlap: int,
        *,
        embeddings: Optional[Embeddings] = None,
        breakpoint_threshold_type: str = DEFAULT_BREAKPOINT_TYPE,
        breakpoint_threshold_amount: float = DEFAULT_BREAKPOINT_AMOUNT,
    ) -> None:
        super().__init__(chunk_size, chunk_overlap)
        self._embeddings = embeddings or get_embeddings()
        self._splitter = LCSemanticChunker(
            self._embeddings,
            breakpoint_threshold_type=breakpoint_threshold_type,
            breakpoint_threshold_amount=breakpoint_threshold_amount,
        )

    def chunk(self, text: str) -> list[Chunk]:
        if not text or not text.strip():
            return []

        if self.chunk_size or self.chunk_overlap:
            logger.info(
                "Semantic chunker | ignoring chunk_size/overlap "
                "(size=%s overlap=%s) — breakpoints are embedding-driven",
                self.chunk_size, self.chunk_overlap,
            )

        parts = self._splitter.split_text(text)
        chunks = [Chunk(text=p, index=i) for i, p in enumerate(parts) if p.strip()]
        logger.info(
            "Semantic chunker | input_chars=%s chunks=%s",
            len(text), len(chunks),
        )
        return chunks
