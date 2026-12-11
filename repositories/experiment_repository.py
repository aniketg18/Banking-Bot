"""Repository for the ``rag_experiments`` collection."""
from __future__ import annotations

from typing import Optional

from models.experiment import RagExperiment
from repositories.base import BaseRepository


class ExperimentRepository(BaseRepository):
    collection_name = "rag_experiments"

    def insert(self, experiment: RagExperiment) -> str:
        self.collection.insert_one(experiment.model_dump())
        return experiment.experiment_id

    def find_by_id(self, experiment_id: str) -> Optional[RagExperiment]:
        raw = self.collection.find_one({"experiment_id": experiment_id})
        return RagExperiment(**raw) if raw else None

    def list_recent(self, limit: int = 20) -> list[RagExperiment]:
        cursor = self.collection.find({}).sort("created_at", -1).limit(limit)
        return [RagExperiment(**r) for r in cursor]
