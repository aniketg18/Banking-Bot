"""BankingAppointment - one row per CONFIRMED branch appointment.

The permanent record, separate from the in-progress flow state
(``AppointmentState``, embedded on the session). This is only ever
written once booking actually succeeds - a half-finished flow never
creates a row here.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from models.base import MongoModel

AppointmentStatus = Literal["scheduled", "completed", "cancelled"]


class BankingAppointment(MongoModel):
    appointment_id: str
    customer_id: str
    account_number: str

    branch: str
    purpose: str
    appointment_date: str   # "YYYY-MM-DD"
    appointment_time: str   # "HH:MM", 24h, on the hour

    status: AppointmentStatus = "scheduled"
    created_at: datetime
