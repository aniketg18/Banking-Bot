"""LLM wiring (fallback chain) + the tool-calling agent."""
from services.chatbot.agent_service import AgentService, get_agent_service
from services.chatbot.llm_factory import (
    build_llm_pair,
    build_llm_with_fallbacks,
    model_chain_summary,
)

__all__ = [
    "AgentService",
    "get_agent_service",
    "build_llm_pair",
    "build_llm_with_fallbacks",
    "model_chain_summary",
]
