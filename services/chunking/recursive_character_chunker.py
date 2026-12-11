"""Recursive character splitting — the sensible default for mixed prose."""
from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from services.chunking.base import Chunk, Chunker
from utils.logger import get_logger

logger = get_logger(__name__)


class RecursiveCharacterChunker(Chunker):
    strategy_name = "recursive_character"

    def chunk(self, text: str) -> list[Chunk]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )
        parts = splitter.split_text(text or "")
        chunks = [Chunk(text=p, index=i) for i, p in enumerate(parts) if p.strip()]
        logger.info(
            "Recursive chunker | size=%s overlap=%s input_chars=%s chunks=%s",
            self.chunk_size, self.chunk_overlap, len(text or ""), len(chunks),
        )
        return chunks
