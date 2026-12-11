"""Custom session-history shaping - plain dicts, not LangChain message
objects (``HumanMessage``/``AIMessage``), so the custom pipeline's
prompt assembly (see ``generation/faq_responder.py``) never imports
``langchain_core``.

Message STORAGE itself is shared infrastructure - both pipelines write
to and read from the same ``chat_messages`` collection via
``MessageRepository``, since persisting a chat transcript isn't a
"LangChain vs. custom" concern, it's just the database. Only the SHAPE
returned here (plain dict) is custom-pipeline-specific.
"""
from __future__ import annotations

from repositories.message_repository import MessageRepository
from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_HISTORY_WINDOW = 10


def get_recent_turns(
    session_id: str, *, limit: int = DEFAULT_HISTORY_WINDOW,
) -> list[dict]:
    """Return the last ``limit`` messages of a session as plain dicts:
    ``[{"role": "user"|"assistant", "content": "..."}, ...]``.

    Session-isolated the same way as the LangChain path: every read is
    filtered by ``session_id``, so no cross-session leakage is possible.
    """
    if not session_id or limit <= 0:
        return []

    repo = MessageRepository()
    raw = repo.latest_in_session(session_id, limit=limit)
    turns = [
        {"role": m.role, "content": m.content}
        for m in raw
        if m.role in ("user", "assistant")
    ]
    logger.info(
        "Custom pipeline history loaded | session_id=%s window=%s turns=%s",
        session_id, limit, len(turns),
    )
    return turns


def format_history_for_prompt(turns: list[dict]) -> str:
    """Render plain-dict turns into a short transcript block for the
    custom generation prompt. No ChatPromptTemplate, no
    MessagesPlaceholder - just a formatted string."""
    if not turns:
        return "(no prior messages in this session)"
    lines = []
    for t in turns:
        speaker = "User" if t["role"] == "user" else "Assistant"
        lines.append(f"{speaker}: {t['content']}")
    return "\n".join(lines)
