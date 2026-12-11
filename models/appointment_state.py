"""AppointmentState - per-session appointment-booking flow state.

Mirrors ``models/auth_state.py`` exactly: persisted as a sub-document
on ``chat_sessions.appointment_state`` so the flow survives page
reloads, with a narrow stage set and "pending" scratch fields filled
in one at a time.

"confirmed" is NOT one of the stages. The instant a booking is
committed, the flow resets straight back to "idle" in the same
operation (see ``services/appointment/appointment_service``'s
``confirm_pending_appointment``) so a finished booking can never be
mistaken for an active one on the next, unrelated message.

"awaiting_approval" (Pass 2 / LangGraph human-in-the-loop only) sits
between "collecting" and a committed booking: all four slots are
valid and present, but the authenticated customer hasn't yet said
yes/no to the confirmation prompt. The custom_rag pipeline never
leaves a session in this stage - it calls ``book_appointment()``,
which resolves straight through to "idle" (confirmed) or back to
"collecting" (slot_full) in one call, exactly as before. Only the
LangChain agent's graph (which pauses on a real ``interrupt()``) can
leave a session sitting in "awaiting_approval" across turns.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from models.base import MongoModel

AppointmentStage = Literal["idle", "collecting", "awaiting_approval"]


class AppointmentState(MongoModel):
    stage: AppointmentStage = "idle"

    # Filled in one at a time (or several at once, if the LLM-assisted
    # extraction in the custom_rag pipeline pulls more than one out of
    # a single free-text message). Never partially-invalid - each
    # field only gets written once it has passed validation.
    pending_purpose: Optional[str] = None
    pending_branch: Optional[str] = None
    pending_date: Optional[str] = None   # normalised "YYYY-MM-DD"
    pending_time: Optional[str] = None   # normalised "HH:MM" (24h, on the hour)

    updated_at: Optional[datetime] = None
