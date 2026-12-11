"""Chunker factory — maps UI strategy label to a Chunker implementation."""
from __future__ import annotations

from typing import Optional

from langchain_core.embeddings import Embeddings

from services.chunking.base import Chunker
from services.chunking.character_chunker import CharacterChunker
from services.chunking.recursive_character_chunker import RecursiveCharacterChunker
from services.chunking.semantic_chunker import SemanticChunker
from services.chunking.token_chunker import TokenChunker

# Map the labels shown in the Streamlit dropdown AND internal strategy_name
# back to the Chunker class. Accept both forms so callers can use either.
_STRATEGY_MAP: dict[str, type[Chunker]] = {
    # UI labels
    "Recursive Character Splitting": RecursiveCharacterChunker,
    "Character Splitting": CharacterChunker,
    "Token-Based Splitting": TokenChunker,
    "Semantic Chunking": SemanticChunker,
    # Canonical names
    "recursive_character": RecursiveCharacterChunker,
    "character": CharacterChunker,
    "token": TokenChunker,
    "semantic": SemanticChunker,
}


def get_chunker(
    strategy: str,
    chunk_size: int,
    chunk_overlap: int,
    *,
    embedding_client: Optional[Embeddings] = None,
) -> Chunker:
    if strategy not in _STRATEGY_MAP:
        raise ValueError(
            f"Unknown chunking strategy: {strategy!r}. "
            f"Available: {sorted(set(_STRATEGY_MAP.keys()))}"
        )
    cls = _STRATEGY_MAP[strategy]

    if cls is SemanticChunker:
        from services.embeddings.embedding_client import get_embeddings
        embeddings = get_embeddings() if embedding_client is None else embedding_client
        return SemanticChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embeddings=embeddings,
        )
    return cls(chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def canonical_strategy_name(label: str) -> str:
    """Normalise a UI label to its canonical ``strategy_name``."""
    cls = _STRATEGY_MAP.get(label)
    if cls is None:
        raise ValueError(f"Unknown chunking strategy: {label!r}")
    return cls.strategy_name
