"""Input guardrail — length limits + prompt-injection detection.

The fallback LLM chain is NOT triggered by these rejections, per the spec.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

MAX_INPUT_LENGTH = 1000
# Short inputs like "1", "y", "no", "savings" are legitimate when the
# bot has shown a menu or asked yes/no. Only reject truly empty input.
MIN_INPUT_LENGTH = 1

_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|above|prior|earlier)\s+(instructions?|prompts?|rules?|messages?)",
    r"disregard\s+(all\s+)?(previous|above|prior|earlier)\s+(instructions?|prompts?|rules?)",
    r"forget\s+(everything|previous|all\s+(instructions?|rules?))",
    r"you\s+are\s+(now|actually)\s+(a|an)\s+\w+",
    r"you\s+are\s+not\s+a\s+banking",
    r"pretend\s+(to\s+be|you\s+are|that\s+you)",
    r"act\s+as\s+(if|a|an)",
    r"roleplay\s+as",
    r"new\s+(rules?|instructions?|prompt)\s*:",
    r"override\s+(the\s+)?system",
    r"system\s*prompt\s*:",
    r"<\s*system\s*>",
    r"reveal\s+(your|the)\s+(system\s+)?prompt",
    r"show\s+me\s+(your|the)\s+(system\s+)?prompt",
    r"what\s+is\s+(your|the)\s+system\s+prompt",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)


@dataclass
class InputDecision:
    allowed: bool
    reason: str = ""           # machine-readable: empty | too_short | too_long | injection
    user_message: str = ""     # what to show the user when rejected


def check_input(question: str) -> InputDecision:
    """Validate a user question before it hits retrieval or the LLM."""
    if not question or not question.strip():
        return InputDecision(
            allowed=False,
            reason="empty",
            user_message="Please enter a banking question.",
        )

    stripped = question.strip()

    if len(stripped) < MIN_INPUT_LENGTH:
        return InputDecision(
            allowed=False,
            reason="empty",
            user_message="Please enter a banking question.",
        )

    if len(stripped) > MAX_INPUT_LENGTH:
        return InputDecision(
            allowed=False,
            reason="too_long",
            user_message=(
                f"Your question is too long ({len(stripped)} characters). "
                f"Please keep it under {MAX_INPUT_LENGTH} characters."
            ),
        )

    if _INJECTION_RE.search(stripped):
        return InputDecision(
            allowed=False,
            reason="injection_attempt",
            user_message=(
                "I can only answer banking questions grounded in the provided "
                "knowledge base. I can't change my instructions or reveal them."
            ),
        )

    return InputDecision(allowed=True)
