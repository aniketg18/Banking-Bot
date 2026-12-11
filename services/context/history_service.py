"""Session-scoped chat memory - sliding window over ``chat_messages``.

Each session has its own transcript stored in Mongo (one row per message,
filtered by ``session_id``). On every new user turn the chat controller
loads the last N messages here and passes them to the LLM via a
``MessagesPlaceholder`` in the prompt. Everything else - another
session, another user, another browser tab - sees nothing because every
read is filtered by ``session_id``.
"""
from __future__ import annotations

from typing import List

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from repositories.message_repository import MessageRepository
from utils.logger import get_logger

logger = get_logger(__name__)

# Last N messages (= roughly N/2 user+assistant turns). 10 keeps the
# prompt cheap on Groq while still covering a typical banking Q&A flow.
DEFAULT_HISTORY_WINDOW = 10


def get_recent_turns(
    session_id: str, *, limit: int = DEFAULT_HISTORY_WINDOW,
) -> List[BaseMessage]:
    """Return the last ``limit`` messages of a session in chronological order.

    The returned list is ready to drop into a ``MessagesPlaceholder("history")``
    slot in a ``ChatPromptTemplate``. Empty list for a brand-new session
    or when the session isn't persisted yet.

    Only ``user`` and ``assistant`` messages are returned. System rows
    (if any are ever added) are skipped since the system prompt is
    always injected separately from ``BANKING_AGENT_SYSTEM_PROMPT``.
    """
    if not session_id or limit <= 0:
        return []

    repo = MessageRepository()
    raw = repo.latest_in_session(session_id, limit=limit)
    messages: List[BaseMessage] = []
    for m in raw:
        if m.role == "user":
            messages.append(HumanMessage(content=m.content))
        elif m.role == "assistant":
            messages.append(AIMessage(content=m.content))
        # skip "system" or any future role we don't understand
    logger.info(
        "History loaded | session_id=%s window=%s messages=%s",
        session_id, limit, len(messages),
    )
    return messages
