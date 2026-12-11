"""Custom session-history handling - plain dicts, not LangChain messages."""
from custom_rag.context.session_history import (
    format_history_for_prompt,
    get_recent_turns,
)

__all__ = ["get_recent_turns", "format_history_for_prompt"]
