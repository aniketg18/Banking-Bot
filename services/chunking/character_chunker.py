"""Character splitting — hard split at the chosen separator with overlap."""
from __future__ import annotations

from langchain_text_splitters import CharacterTextSplitter

from services.chunking.base import Chunk, Chunker
from utils.logger import get_logger

logger = get_logger(__name__)


class CharacterChunker(Chunker):
    strategy_name = "character"

    def chunk(self, text: str) -> list[Chunk]:
        splitter = CharacterTextSplitter(
            separator="\n\n",
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            is_separator_regex=False,
        )
        parts = splitter.split_text(text or "")
        chunks = [Chunk(text=p, index=i) for i, p in enumerate(parts) if p.strip()]
        logger.info(
            "Character chunker | size=%s overlap=%s input_chars=%s chunks=%s",
            self.chunk_size, self.chunk_overlap, len(text or ""), len(chunks),
        )
        return chunks
