"""Tracks a paused LangGraph interrupt per chat session (Pass 2),
so a LATER turn can resume the exact same paused graph execution
instead of starting a fresh one. Mirrors services/auth and
services/appointment's own pattern exactly: persisted as a
sub-document on ``chat_sessions``, keyed by session_id.

Only the LangChain agent ever creates one of these (today, only the
appointment-approval interrupt in agent_graph.py). custom_rag never
touches this collection/field at all.

Security: ``customer_id`` is captured at creation time and MUST be
re-checked against the session's CURRENT authenticated customer
before a resume is honored (see agent_service.py) - a session that
logged out and a different customer logged back in on must never be
able to resume someone else's pending approval just by sharing a
session_id.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from utils.ids import utc_now


def _sessions():
    from database.mongo_client import get_db
    return get_db()["chat_sessions"]


@dataclass
class PendingInterrupt:
    thread_id: str
    customer_id: str


def get_pending_interrupt(session_id: str) -> Optional[PendingInterrupt]:
    if not session_id:
        return None
    row = _sessions().find_one(
        {"session_id": session_id}, {"pending_graph_interrupt": 1},
    )
    sub = (row or {}).get("pending_graph_interrupt")
    if not sub:
        return None
    return PendingInterrupt(
        thread_id=sub["thread_id"], customer_id=sub.get("customer_id", ""),
    )


def save_pending_interrupt(session_id: str, *, thread_id: str, customer_id: str) -> None:
    _sessions().update_one(
        {"session_id": session_id},
        {
            "$set": {
                "pending_graph_interrupt": {
                    "thread_id": thread_id,
                    "customer_id": customer_id,
                    "updated_at": utc_now(),
                },
            },
        },
    )


def clear_pending_interrupt(session_id: str) -> None:
    _sessions().update_one(
        {"session_id": session_id},
        {"$unset": {"pending_graph_interrupt": ""}},
    )
