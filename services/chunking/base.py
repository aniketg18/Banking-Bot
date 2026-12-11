"""Chunker interface and shared `Chunk` dataclass."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Chunk:
    text: str
    index: int
    page_number: Optional[int] = None
    metadata: dict = field(default_factory=dict)


class Chunker(ABC):
    """Every chunker implementation must be stateless from the factory's view."""

    strategy_name: str = ""

    def __init__(self, chunk_size: int, chunk_overlap: int) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @abstractmethod
    def chunk(self, text: str) -> list[Chunk]:
        """Split ``text`` into zero or more chunks."""
