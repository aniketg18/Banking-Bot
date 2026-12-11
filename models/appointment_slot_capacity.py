"""AppointmentSlotCapacity - one counter row per (branch, date, time)
slot, used ONLY to make capacity reservation atomic.

This is deliberately a separate, tiny collection from
``banking_appointments`` rather than counting rows in that collection
on every booking attempt - counting-then-inserting across two
separate operations is a race condition (two requests can both read
"2 of 3 booked" and both proceed). A single atomic ``$inc`` against
this counter, guarded by a unique index on the three key fields, is
what actually makes the capacity limit race-safe. See
``repositories/appointment_slot_repository.py``.
"""
from __future__ import annotations

from models.base import MongoModel


class AppointmentSlotCapacity(MongoModel):
    branch: str
    appointment_date: str   # "YYYY-MM-DD"
    appointment_time: str   # "HH:MM"
    booked_count: int = 0
