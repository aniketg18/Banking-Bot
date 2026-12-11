"""LLM factory — builds the chat model with ``with_fallbacks()`` chain.

Fallback order:
  1. Groq primary  (GROQ_MODEL_PRIMARY)
  2. Groq fallback (GROQ_MODEL_FALLBACK) — different model, same provider,
     recovers from the primary being throttled or temporarily broken.
  3. Gemini        (GEMINI_MODEL) — different provider entirely, recovers
     from Groq being completely down. Skipped when GOOGLE_API_KEY is empty.

Fallbacks trigger on provider exceptions only. Application-level outcomes
(empty input, guardrail rejection, no relevant retrieved docs) must NOT
trigger a fallback — the spec explicitly forbids that.
"""
from __future__ import annotations

from typing import List

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq

from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

# Keep generation deterministic-ish for factual Q&A; we're not writing prose.
DEFAULT_TEMPERATURE = 0.1
DEFAULT_MAX_TOKENS = 1024
DEFAULT_TIMEOUT = 30


def _build_groq(model_name: str) -> ChatGroq:
    return ChatGroq(
        model=model_name,
        temperature=DEFAULT_TEMPERATURE,
        groq_api_key=settings.groq_api_key,
        max_tokens=DEFAULT_MAX_TOKENS,
        timeout=DEFAULT_TIMEOUT,
    )


def _build_gemini() -> BaseChatModel:
    # Imported lazily so the Gemini SDK is only loaded when a key is set.
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.google_api_key,
        temperature=DEFAULT_TEMPERATURE,
        max_output_tokens=DEFAULT_MAX_TOKENS,
        timeout=DEFAULT_TIMEOUT,
    )


def build_llm_with_fallbacks() -> Runnable:
    """Return a Runnable: ``primary.with_fallbacks([fallback, gemini?])``.

    Use this for a plain (non-tool-calling) chat chain. For an agent
    that binds tools, use ``build_llm_pair`` so tools bind to each model
    before fallbacks are chained.
    """
    if not settings.groq_api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it to .env and reload."
        )

    primary, fallback_models = build_llm_pair()

    logger.info(
        "LLM chain built | primary=%s fallback=%s gemini=%s",
        settings.groq_model_primary,
        settings.groq_model_fallback,
        settings.gemini_model if fallback_models[1:] else "disabled",
    )
    return primary.with_fallbacks(fallback_models)


def build_llm_pair() -> tuple[BaseChatModel, List[BaseChatModel]]:
    """Return ``(primary_model, [fallback_models...])``.

    Caller is expected to ``bind_tools(...)`` to each model and then
    chain them via ``primary_with_tools.with_fallbacks([fallback_with_tools])``.
    This is the correct pattern for tool-calling agents - otherwise
    ``bind_tools`` on a ``with_fallbacks`` wrapper only propagates to
    the primary, so when the primary 429s the fallback is called
    without tools and either fails or returns a plain text reply with
    no tool_calls.

    Order:
      - Primary: Groq ``groq_model_primary`` (default openai/gpt-oss-120b)
      - Fallback 1: Groq ``groq_model_fallback`` (default openai/gpt-oss-20b
        - has its OWN daily token quota on Groq free tier)
      - Fallback 2: Google ``gemini_model`` IF ``GOOGLE_API_KEY`` is set
        (cross-provider safety net for when Groq org is fully throttled)
    """
    if not settings.groq_api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it to .env and reload."
        )

    primary = _build_groq(settings.groq_model_primary)
    fallbacks: List[BaseChatModel] = [
        _build_groq(settings.groq_model_fallback),
    ]
    if settings.google_api_key:
        fallbacks.append(_build_gemini())

    return primary, fallbacks


def model_chain_summary() -> dict:
    """Return the configured model names for inclusion in responses/logs."""
    return {
        "primary": settings.groq_model_primary,
        "fallback": settings.groq_model_fallback,
        "gemini": (
            settings.gemini_model if settings.google_api_key else None
        ),
    }
