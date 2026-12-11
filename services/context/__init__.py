"""Session-scoped context layer.

Currently provides a sliding-window chat-history loader so the LLM can
"remember" what the user said earlier in THIS session only. Memory is
never shared across sessions because every read is filtered by
``session_id``.
"""
from services.context.history_service import (
    DEFAULT_HISTORY_WINDOW,
    get_recent_turns,
)

__all__ = ["DEFAULT_HISTORY_WINDOW", "get_recent_turns"]
