"""Tracks the user's original request while they're mid-login, so it
can be replayed automatically once authentication succeeds instead of
the bot asking "how can I help?" and making them repeat themselves.

Mirrors services/auth and services/appointment's own pattern exactly:
persisted as a sub-document on ``chat_sessions``, keyed by session_id.

Generic on purpose - this isn't appointment-specific. Whatever the
user asked for while anon ("book an appointment", "what's my
balance", "show my transactions", ...) gets captured the same way and
replayed the same way once they're authenticated.
"""
from __future__ import annotations

from typing import Optional

from utils.ids import utc_now


def _sessions():
    from database.mongo_client import get_db
    return get_db()["chat_sessions"]


def get_pending_intent(session_id: str) -> Optional[str]:
    if not session_id:
        return None
    row = _sessions().find_one(
        {"session_id": session_id}, {"pending_intent": 1},
    )
    sub = (row or {}).get("pending_intent")
    if not sub:
        return None
    return sub.get("text") or None


def save_pending_intent(session_id: str, text: str) -> None:
    _sessions().update_one(
        {"session_id": session_id},
        {"$set": {"pending_intent": {"text": text, "updated_at": utc_now()}}},
    )


def clear_pending_intent(session_id: str) -> None:
    _sessions().update_one(
        {"session_id": session_id},
        {"$unset": {"pending_intent": ""}},
    )
