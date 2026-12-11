"""Tool-calling vs. FAQ classifier for ``langgraph_pipeline`` -
embedding-similarity based, same technique as
``custom_rag/routing/intent_router.py``.

The DECISION logic here (example sentences, threshold, which wins) is
an OWN COPY, not imported - same decoupling reasoning as greeting.py.
It starts identical to custom_rag's and is free to diverge.

The embedding MODEL LOADER (``custom_rag.embeddings.embedding_client``)
IS imported directly, as a deliberate, narrow exception: it's a
generic "load this sentence-transformers model and embed text" utility
with no banking-specific decision logic in it at all, and importing it
avoids loading a second copy of the same ~90MB model into memory for
no benefit. This is NOT the same kind of coupling as importing
routing/decision code - nothing here breaks if custom_rag's PIPELINE
behavior changes, only if the embedding model's identity changes,
which would be a deliberate, rare, explicit choice either way.
"""
from __future__ import annotations

import threading
from typing import Literal, Optional

import numpy as np

from custom_rag.embeddings.embedding_client import embed_texts
from utils.logger import get_logger

logger = get_logger(__name__)

Intent = Literal["tool_calling", "faq"]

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
    "report a lost card",
    "report my card as lost",
    "report a stolen card",
    "my card is lost",
    "my card got stolen",
    "I want to report my card lost",
    "give me details",
    "give me my details",
    "show my details",
    "give me my account info",
    # Appointment booking - usually caught deterministically by
    # looks_like_appointment_trigger (regex) first, but these examples
    # keep the classifier itself pointed the right way for phrasings -
    # including typos - that the regex doesn't match exactly. Missing
    # here was the actual root cause of typo'd appointment requests
    # ("bok an apointmetn") drifting into the FAQ bucket instead.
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
            logger.info("Building langgraph_pipeline intent-router centroids...")
            tool_vecs = np.array(embed_texts(TOOL_CALLING_EXAMPLES))
            faq_vecs = np.array(embed_texts(FAQ_EXAMPLES))
            _tool_calling_centroid = tool_vecs.mean(axis=0)
            _faq_centroid = faq_vecs.mean(axis=0)
            _tool_calling_centroid /= np.linalg.norm(_tool_calling_centroid)
            _faq_centroid /= np.linalg.norm(_faq_centroid)
        return _tool_calling_centroid, _faq_centroid


def classify_intent(user_text: str) -> tuple[Intent, float]:
    text = (user_text or "").strip()
    if not text:
        return "faq", 0.0

    tool_centroid, faq_centroid = _get_centroids()
    vec = np.array(embed_texts([text])[0])

    tool_sim = float(np.dot(vec, tool_centroid))
    faq_sim = float(np.dot(vec, faq_centroid))

    if tool_sim > faq_sim and tool_sim >= MIN_CONFIDENCE:
        logger.info(
            "langgraph_pipeline intent | text=%r -> tool_calling (sim=%.3f vs faq=%.3f)",
            text, tool_sim, faq_sim,
        )
        return "tool_calling", tool_sim

    logger.info(
        "langgraph_pipeline intent | text=%r -> faq (sim=%.3f vs tool=%.3f)",
        text, faq_sim, tool_sim,
    )
    return "faq", faq_sim
