"""Session controller — create/list/view chat sessions in MongoDB."""
from __future__ import annotations

from typing import Optional

from models.message import ChatMessage
from models.session import ChatSession
from repositories.message_repository import MessageRepository
from repositories.session_repository import SessionRepository
from utils.ids import generate_id, utc_now
from utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
#  Session lifecycle
# ---------------------------------------------------------------------------
def start_session(
    title: str = "New chat",
    knowledge_base_id: str = "general_banking_faq",
) -> ChatSession:
    """Create a new session row and return it."""
    now = utc_now()
    session = ChatSession(
        session_id=generate_id("sess"),
        session_title=title[:80] if title else "New chat",
        knowledge_base_id=knowledge_base_id,
        status="active",
        created_at=now,
        updated_at=now,
        last_message_at=now,
        message_count=0,
    )
    SessionRepository().insert(session)
    logger.info("Session started | session_id=%s", session.session_id)
    return session


def end_session(session_id: str) -> None:
    SessionRepository().set_status(session_id, "ended")
    logger.info("Session ended | session_id=%s", session_id)


def resume_session(session_id: str) -> None:
    """Flip an ``ended`` session back to ``active``. Used when the user
    clicks a past session and starts typing — they're resuming it."""
    SessionRepository().set_status(session_id, "active")
    logger.info("Session resumed | session_id=%s", session_id)


def set_title(session_id: str, title: str) -> None:
    """Rename a session — handy once we know the first user message."""
    title = (title or "").strip()
    if not title:
        return
    repo = SessionRepository()
    repo.collection.update_one(
        {"session_id": session_id},
        {"$set": {"session_title": title[:80], "updated_at": utc_now()}},
    )


# ---------------------------------------------------------------------------
#  Messages
# ---------------------------------------------------------------------------
def append_message(
    session_id: str,
    *,
    role: str,
    content: str,
    model_used: Optional[str] = None,
    source_chunk_ids: Optional[list[str]] = None,
    latency_ms: Optional[int] = None,
    metadata: Optional[dict] = None,
) -> ChatMessage:
    """Insert one message and bump the session's activity + count."""
    msg_repo = MessageRepository()
    sequence_number = msg_repo.next_sequence_number(session_id)

    message = ChatMessage(
        message_id=generate_id("msg"),
        session_id=session_id,
        sequence_number=sequence_number,
        role=role,
        content=content,
        created_at=utc_now(),
        model_used=model_used,
        source_chunk_ids=source_chunk_ids or [],
        latency_ms=latency_ms,
        metadata=metadata or {},
    )
    msg_repo.insert(message)

    SessionRepository().update_activity(session_id, message_count_delta=1)
    return message


def get_messages(session_id: str) -> list[ChatMessage]:
    return MessageRepository().find_by_session(session_id)


# ---------------------------------------------------------------------------
#  Listing for the sidebar
# ---------------------------------------------------------------------------
def list_recent_sessions(limit: int = 30) -> list[ChatSession]:
    """Return non-empty sessions ordered by most recent activity."""
    repo = SessionRepository()
    cursor = (
        repo.collection.find({"message_count": {"$gt": 0}})
        .sort("last_message_at", -1)
        .limit(limit)
    )
    return [ChatSession(**r) for r in cursor]


def get_session(session_id: str) -> Optional[ChatSession]:
    return SessionRepository().find_by_id(session_id)


# ---------------------------------------------------------------------------
#  Keyword search across message content (M16)
# ---------------------------------------------------------------------------
def search_messages(
    query: str, *, max_sessions: int = 30, matches_per_session: int = 3,
) -> list[dict]:
    """Full-text search across all messages, grouped by session.

    Uses the ``content_text`` index on ``chat_messages.content`` created
    by ``database.indexes``. Returns one row per matching session, with
    its top-ranked message snippets attached.

    Returns:
        A list of ``{"session": ChatSession, "matches": list[ChatMessage],
        "total_matches_in_session": int}`` ordered so that the session
        containing the single best-matching message comes first.
    """
    query = (query or "").strip()
    if not query:
        return []

    msg_repo = MessageRepository()
    # Pull a wide first page so one hot session doesn't crowd the results.
    messages, _ = msg_repo.search(query, page=1, size=200)

    by_session: dict[str, list[ChatMessage]] = {}
    session_order: list[str] = []
    for m in messages:
        bucket = by_session.get(m.session_id)
        if bucket is None:
            by_session[m.session_id] = [m]
            session_order.append(m.session_id)
        else:
            bucket.append(m)

    sess_repo = SessionRepository()
    results: list[dict] = []
    for sid in session_order[:max_sessions]:
        session = sess_repo.find_by_id(sid)
        if session is None:
            continue  # orphaned messages - skip
        hits = by_session[sid]
        results.append(
            {
                "session": session,
                "matches": hits[:matches_per_session],
                "total_matches_in_session": len(hits),
            }
        )
    logger.info(
        "Message search | q=%r messages=%s sessions=%s",
        query, len(messages), len(results),
    )
    return results



def delete_session(session_id: str) -> dict:
    """Permanently remove a chat session + all its messages + its chat_embeddings.

    Returns a summary dict ``{session_removed, messages_removed, embeddings_removed}``.
    This is an actual DB delete — it cannot be undone.
    """
    from repositories.chat_embedding_repository import ChatEmbeddingRepository

    msg_repo = MessageRepository()
    sess_repo = SessionRepository()
    emb_repo = ChatEmbeddingRepository()

    messages_removed = msg_repo.delete_by_session(session_id)
    embeddings_removed = emb_repo.delete_by_session(session_id)
    session_removed = sess_repo.delete(session_id)

    logger.info(
        "Session deleted | session_id=%s session_removed=%s "
        "messages=%s embeddings=%s",
        session_id, session_removed, messages_removed, embeddings_removed,
    )
    return {
        "session_removed": session_removed,
        "messages_removed": messages_removed,
        "embeddings_removed": embeddings_removed,
    }
