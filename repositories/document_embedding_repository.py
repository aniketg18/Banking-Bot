"""Repository for the ``document_embeddings`` collection (chunks + vectors)."""
from __future__ import annotations

from typing import Optional

from models.document_embedding import DocumentEmbedding
from repositories.base import BaseRepository


class DocumentEmbeddingRepository(BaseRepository):
    collection_name = "document_embeddings"

    def insert_many(self, chunks: list[DocumentEmbedding]) -> int:
        if not chunks:
            return 0
        payloads = [c.model_dump() for c in chunks]
        result = self.collection.insert_many(payloads)
        return len(result.inserted_ids)

    def delete_by_document(self, document_id: str) -> int:
        return self.delete_many({"document_id": document_id})

    def find_by_document(self, document_id: str) -> list[DocumentEmbedding]:
        cursor = self.collection.find({"document_id": document_id}).sort("chunk_index", 1)
        return [DocumentEmbedding(**r) for r in cursor]

    def count_for_index(
        self,
        knowledge_base_id: str,
        embedding_model: str,
        index_version: Optional[str] = None,
    ) -> int:
        query = {
            "knowledge_base_id": knowledge_base_id,
            "embedding_model": embedding_model,
        }
        if index_version:
            query["index_version"] = index_version
        return self.collection.count_documents(query)

    def find_unembedded(self, document_id: str) -> list[DocumentEmbedding]:
        cursor = self.collection.find(
            {"document_id": document_id, "embedding": None}
        ).sort("chunk_index", 1)
        return [DocumentEmbedding(**r) for r in cursor]

    def attach_vector(
        self,
        chunk_id: str,
        *,
        embedding: list[float],
        embedding_model: str,
        vector_dimensions: int,
    ) -> None:
        self.collection.update_one(
            {"chunk_id": chunk_id},
            {
                "$set": {
                    "embedding": embedding,
                    "embedding_model": embedding_model,
                    "vector_dimensions": vector_dimensions,
                }
            },
        )

    def bulk_attach_vectors(
        self,
        updates: list[tuple[str, list[float]]],
        *,
        embedding_model: str,
        vector_dimensions: int,
    ) -> int:
        """``updates`` is a list of ``(chunk_id, vector)`` tuples."""
        if not updates:
            return 0
        from pymongo import UpdateOne
        ops = [
            UpdateOne(
                {"chunk_id": chunk_id},
                {
                    "$set": {
                        "embedding": vec,
                        "embedding_model": embedding_model,
                        "vector_dimensions": vector_dimensions,
                    }
                },
            )
            for chunk_id, vec in updates
        ]
        result = self.collection.bulk_write(ops, ordered=False)
        return result.modified_count
