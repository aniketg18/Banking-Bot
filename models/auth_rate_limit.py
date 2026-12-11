"""AuthRateLimit - per-phone OTP attempt counter + lockout timer.

Lives in its own collection ``auth_rate_limits`` so a lockout survives
page refreshes AND new chat sessions started by the same user. Keyed
on ``phone`` (unique index).

Semantics:
  - ``attempts_left`` starts at 3 (max). Decrements on every wrong OTP.
  - When it hits 0, ``locked_until`` is set to now + 60 seconds.
  - Any new attempt while ``locked_until`` is in the future is rejected
    with the remaining lockout time.
  - Once ``locked_until`` has passed, ``attempts_left`` resets to 3 on
    the next attempt and a fresh cycle begins.
  - A SUCCESSFUL OTP fully resets both fields.
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from models.base import MongoModel


class AuthRateLimit(MongoModel):
    phone: str
    attempts_left: int = 3
    locked_until: Optional[datetime] = None
    updated_at: datetime
