"""Output guardrail — strip accidental credential leaks, require grounding."""
from __future__ import annotations

import re
from dataclasses import dataclass

# Patterns that commonly represent secrets in free-form text.
_SECRET_PATTERNS = [
    r"(?i)(?:password|secret|api[_\s-]?key|bearer|token)\s*[:=]\s*\S{6,}",
    r"gsk_[A-Za-z0-9]{20,}",             # Groq
    r"sk-[A-Za-z0-9]{20,}",              # OpenAI
    r"AKIA[0-9A-Z]{16}",                 # AWS access key
    r"mongodb(?:\+srv)?://[^\s\]]+",     # Mongo URIs (incl. credentials)
    r"lsv2_(?:pt|sk)_[A-Za-z0-9]{10,}",  # LangSmith
    r"AIza[0-9A-Za-z_-]{20,}",           # Google API
]
_SECRET_RE = re.compile("|".join(_SECRET_PATTERNS))


@dataclass
class OutputDecision:
    allowed: bool
    cleaned_answer: str
    reason: str = ""  # ok | secret_leak | ungrounded


def check_output(answer: str, *, had_relevant_context: bool) -> OutputDecision:
    """Inspect the LLM's draft response before it ships to the user."""
    if not answer or not answer.strip():
        return OutputDecision(
            allowed=True,
            cleaned_answer="I couldn't produce an answer. Please try rephrasing.",
            reason="empty_response",
        )

    # Hard refusal on secret-shaped output.
    if _SECRET_RE.search(answer):
        return OutputDecision(
            allowed=False,
            cleaned_answer=(
                "I detected credential-like content in my draft response and refused "
                "to send it. If you were asking about banking policies, please "
                "rephrase."
            ),
            reason="secret_leak",
        )

    # If we had context, we expect at least one [Source: ...] citation.
    # Soft check: warn via `reason` but still pass through — M20 eval will
    # measure how often this fails.
    if had_relevant_context and "I don't have information" not in answer:
        if not re.search(r"\[Source:", answer, re.IGNORECASE):
            return OutputDecision(
                allowed=True,
                cleaned_answer=answer,
                reason="ungrounded",
            )

    return OutputDecision(allowed=True, cleaned_answer=answer, reason="ok")
