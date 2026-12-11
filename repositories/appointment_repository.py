"""Repository for the ``banking_appointments`` collection - the
permanent, confirmed booking records."""
from __future__ import annotations

from typing import Optional

from models.banking_appointment import BankingAppointment
from repositories.base import BaseRepository


class AppointmentRepository(BaseRepository):
    collection_name = "banking_appointments"

    def insert(self, appointment: BankingAppointment) -> str:
        self.collection.insert_one(appointment.model_dump())
        return appointment.appointment_id

    def find_by_id(self, appointment_id: str) -> Optional[BankingAppointment]:
        raw = self.collection.find_one({"appointment_id": appointment_id})
        return BankingAppointment(**raw) if raw else None

    def list_for_customer(
        self, customer_id: str, *, limit: int = 20,
    ) -> list[BankingAppointment]:
        cursor = (
            self.collection.find({"customer_id": customer_id})
            .sort("created_at", -1)
            .limit(max(1, limit))
        )
        return [BankingAppointment(**r) for r in cursor]
