"""Tool-calling vs. FAQ router - embedding-similarity based.

Reuses the SAME embedding model already loaded for retrieval (no extra
dependency, no extra API call, a few milliseconds of local math) to
decide whether a message is an account-action request or a general
banking-policy question. This runs only AFTER
``greeting_intent.check_greeting_intent`` found no match.
"""
from __future__ import annotations

import threading
from typing import Literal, Optional

import numpy as np

from custom_rag.embeddings.embedding_client import embed_texts
from utils.logger import get_logger

logger = get_logger(__name__)

Intent = Literal["tool_calling", "faq"]

# Minimum similarity to trust the classification at all. Below this,
# default to FAQ (the safer fallback - worst case we try retrieval and
# come back empty, rather than silently doing nothing for an account
# question).
MIN_CONFIDENCE = 0.35

TOOL_CALLING_EXAMPLES = [
    "what's my balance",
    "show my recent transactions",
    "I lost my card",
    "I need a cheque book",
    "send me a passbook",
    "log me out",
    "what accounts do I have",
    "switch to my savings account",
    "show my account details",
    "block my card",
    "I want to check my balance",
    "can you show my transaction history",
    "login to my account",
    "sign in with my phone number",
    # Short first-person ACTION statements about a lost/stolen card -
    # these overlap heavily in vocabulary with the FAQ "about the lost
    # card policy" phrasings below (both say "lost card"), so the
    # centroid needs explicit near-duplicates of the actual request
    # wording to keep "report a lost card" from drifting toward FAQ.
    "report a lost card",
    "report my card as lost",
    "report a stolen card",
    "my card is lost",
    "my card got stolen",
    "I want to report my card lost",
    # Vague, object-less account requests - "give me details" has no
    # strong keyword either classifier centroid can latch onto, so it
    # used to score too low on both sides and default to faq. In a
    # live conversation about one's own account, this phrasing always
    # means "show my account details."
    "give me details",
    "give me my details",
    "show my details",
    "give me my account info",
    # Appointment booking - usually caught deterministically by
    # APPOINTMENT_RE in tool_bridge.py first, but these examples keep
    # the classifier itself pointed the right way for phrasings that
    # regex doesn't match exactly.
    "book an appointment",
    "schedule a visit to the branch",
    "I want to meet a bank representative",
    "can I come in and talk to someone at the bank",
]

FAQ_EXAMPLES = [
    "what is the minimum balance for a savings account",
    "explain anti money laundering rules",
    "what is KYC",
    "how do NEFT and IMPS differ",
    "what are the UPI transaction limits",
    "what is the interest rate on fixed deposits",
    "how do I calculate a loan EMI",
    "what documents are needed to open an account",
    "what is the debit card block procedure",
    "tell me about banking policies",
    "what are the overdraft rules",
    "how long does a cheque take to clear",
    # Informational "about X policy/procedure" phrasings that are easy
    # to confuse with the matching ACTION ("I lost my card" vs. "what
    # is the lost card policy") - these pull the FAQ centroid closer
    # to that phrasing so the classifier favours FAQ for questions
    # ABOUT a topic rather than requests to DO something.
    "what is the lost card policy",
    "tell me about the lost card procedure",
    "what happens if my card is lost or stolen",
    "explain the cheque book request process",
    "what is the passbook request procedure",
    "how do I report fraud on my account",
]

_lock = threading.Lock()
_tool_calling_centroid: Optional[np.ndarray] = None
_faq_centroid: Optional[np.ndarray] = None


def _get_centroids() -> tuple[np.ndarray, np.ndarray]:
    global _tool_calling_centroid, _faq_centroid
    with _lock:
        if _tool_calling_centroid is None or _faq_centroid is None:
            logger.info("Building intent-router centroids (one-time)...")
            tool_vecs = np.array(embed_texts(TOOL_CALLING_EXAMPLES))
            faq_vecs = np.array(embed_texts(FAQ_EXAMPLES))
            _tool_calling_centroid = tool_vecs.mean(axis=0)
            _faq_centroid = faq_vecs.mean(axis=0)
            # Re-normalise the centroids so cosine-similarity math below
            # stays well-behaved (averaging normalised vectors doesn't
            # necessarily yield a unit vector).
            _tool_calling_centroid /= np.linalg.norm(_tool_calling_centroid)
            _faq_centroid /= np.linalg.norm(_faq_centroid)
        return _tool_calling_centroid, _faq_centroid


def classify_intent(user_text: str) -> tuple[Intent, float]:
    """Return ``(intent, confidence)``. Confidence is the winning
    centroid's cosine similarity to the user's message (0.0-1.0-ish)."""
    text = (user_text or "").strip()
    if not text:
        return "faq", 0.0

    tool_centroid, faq_centroid = _get_centroids()
    vec = np.array(embed_texts([text])[0])

    tool_sim = float(np.dot(vec, tool_centroid))
    faq_sim = float(np.dot(vec, faq_centroid))

    if tool_sim > faq_sim and tool_sim >= MIN_CONFIDENCE:
        logger.info(
            "Intent router | text=%r -> tool_calling (sim=%.3f vs faq=%.3f)",
            text, tool_sim, faq_sim,
        )
        return "tool_calling", tool_sim

    logger.info(
        "Intent router | text=%r -> faq (sim=%.3f vs tool=%.3f)",
        text, faq_sim, tool_sim,
    )
    return "faq", faq_sim
