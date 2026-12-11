"""UI ↔ controller DTOs for chat."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict


class ChatSource(BaseModel):
    """One retrieved chunk cited behind an assistant answer."""

    model_config = ConfigDict(protected_namespaces=())

    chunk_id: str
    document_id: str
    source_filename: str
    chunk_index: Optional[int] = None
    chunking_strategy: Optional[str] = None
    score: Optional[float] = None


class ChatResponse(BaseModel):
    """The assistant's reply + evidence + diagnostics."""

    model_config = ConfigDict(protected_namespaces=())

    answer: str
    sources: list[ChatSource] = []
    latency_ms: int = 0
    model_used: str = ""
    # Which tier of the fallback chain actually produced the reply:
    #   "primary"  - Groq 120b worked (normal case)
    #   "fallback" - Groq 120b failed, Groq 20b succeeded
    #   "gemini"   - Both Groq models failed, Gemini succeeded
    #   "error"    - All models failed; see ``error`` for details
    model_tier: str = "primary"
    error: Optional[str] = None
    # Names of the tools the agent called this turn (in order).
    # Used by the controller to mask retroactively when the LLM chained
    # auth tools from an anon starting stage.
    tools_called: list[str] = []
    # Which internal route answered this turn - only populated by the
    # custom RAG pipeline ("greeting" | "faq" | "tool calling" |
    # "rejected"). Empty for the LangChain agent, which doesn't have a
    # discrete router stage (the LLM decides everything itself).
    route: str = ""
    # Clickable chips rendered under the latest bot bubble. Each entry
    # is the EXACT text that will be submitted as the next user turn
    # if the chip is clicked. Populated by the agent service based on
    # the post-turn stage + recent bot actions.
    suggested_replies: list[str] = []
