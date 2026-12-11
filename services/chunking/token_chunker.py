"""Token-based splitting — counts tokens via tiktoken (GPT-4 cl100k_base)."""
from __future__ import annotations

from langchain_text_splitters import TokenTextSplitter

from services.chunking.base import Chunk, Chunker
from utils.logger import get_logger

logger = get_logger(__name__)


class TokenChunker(Chunker):
    strategy_name = "token"

    def chunk(self, text: str) -> list[Chunk]:
        splitter = TokenTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            encoding_name="cl100k_base",
        )
        parts = splitter.split_text(text or "")
        chunks = [Chunk(text=p, index=i) for i, p in enumerate(parts) if p.strip()]
        logger.info(
            "Token chunker | tokens=%s overlap=%s input_chars=%s chunks=%s",
            self.chunk_size, self.chunk_overlap, len(text or ""), len(chunks),
        )
        return chunks
