"""Repository for the ``appointment_slot_capacity`` counter collection.

``reserve_slot`` is the one method that matters here - it's the
atomic, race-safe capacity check discussed and approved in the build
plan. See ``models/appointment_slot_capacity.py`` for why this is a
separate collection from ``banking_appointments``.
"""
from __future__ import annotations

from pymongo.errors import DuplicateKeyError

from repositories.base import BaseRepository


class AppointmentSlotRepository(BaseRepository):
    collection_name = "appointment_slot_capacity"

    def reserve_slot(
        self, branch: str, appointment_date: str, appointment_time: str,
        capacity: int,
    ) -> bool:
        """Atomically claim one seat in this (branch, date, time) slot.

        Returns ``True`` if a seat was claimed, ``False`` if the slot
        is already full. Safe under concurrent callers: MongoDB
        serialises writes to the same document, so when two requests
        race for the last seat, only one ``update_one`` below actually
        matches the ``$lt`` filter and increments. The loser's filter
        no longer matches anything (the count has already moved), so
        with ``upsert=True`` it tries to INSERT a new document instead
        - which collides with the unique index on
        (branch, appointment_date, appointment_time) and raises
        ``DuplicateKeyError``. That error means "no room", not "we
        just happened to insert the exact same document twice".
        """
        try:
            self.collection.update_one(
                {
                    "branch": branch,
                    "appointment_date": appointment_date,
                    "appointment_time": appointment_time,
                    "booked_count": {"$lt": capacity},
                },
                {"$inc": {"booked_count": 1}},
                upsert=True,
            )
            return True
        except DuplicateKeyError:
            return False

    def release_slot(
        self, branch: str, appointment_date: str, appointment_time: str,
    ) -> None:
        """Free one seat. Not called anywhere yet (cancellation isn't
        in scope for v1) - kept here now so the counter never drifts
        if cancellation is added later without remembering this.
        """
        self.collection.update_one(
            {
                "branch": branch,
                "appointment_date": appointment_date,
                "appointment_time": appointment_time,
                "booked_count": {"$gt": 0},
            },
            {"$inc": {"booked_count": -1}},
        )
