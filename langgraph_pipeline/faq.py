"""FAQ retrieval + generation + grading for ``langgraph_pipeline`` -
the only place in this pipeline an LLM exercises its own judgment.

Two separate grading checks, per the agreed refinement:
  - ``grade_retrieval`` - were the retrieved documents even relevant?
    Rule-based: score threshold against the SAME ``custom_rag_chunks``
    vector index custom_rag already built.
  - ``grade_answer`` - does the generated answer stay within that
    evidence? Rule-based heuristic (required source-attribution
    marker + a lenient lexical-overlap check). This is explicitly a
    V1 safety net, NOT a semantic-correctness checker - true semantic
    grounding checking would need an LLM-as-judge, deliberately
    deferred (see the plan discussion).

Safety rule: if retrieval comes back with nothing relevant, the
answer must say so plainly - it must never be presented as verified
banking information. See ``graph.py``'s ``insufficient_info_node``.

Retrieval reuses ``custom_rag_chunks`` AS-IS (own copy of the query
logic, since query shape isn't required to match anything, but the
EMBEDDING MODEL import is a deliberate exception - see
intent_classifier.py's docstring for why). Generation reuses
``services/chatbot/llm_factory.py`` (shared, generic LLM-with-
fallback infra, not owned by any one pipeline) rather than duplicating
custom_rag's raw-Groq-SDK approach - this pipeline isn't trying to be
LangChain-free, so there's no reason to avoid langchain_groq here.
"""
from __future__ import annotations

import re
import threading
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.messages import HumanMessage, SystemMessage

from custom_rag.embeddings.embedding_client import embed_query
from database.mongo_client import get_db
from services.chatbot.llm_factory import build_llm_pair
from utils.logger import get_logger

logger = get_logger(__name__)

CUSTOM_VECTOR_INDEX_NAME = "custom_rag_vector_index"
TARGET_COLLECTION = "custom_rag_chunks"

RELEVANCE_THRESHOLD = 0.35          # same convention as intent_classifier.MIN_CONFIDENCE
ANSWER_OVERLAP_THRESHOLD = 0.08     # deliberately lenient - a crude off-topic safety net,
                                     # NOT a semantic-correctness check (see module docstring)
MAX_FAQ_ATTEMPTS = 4                # 1 initial + 3 retries, per the agreed retry sequencing

SYSTEM_PROMPT = """\
You are a Banking Assistant. You have two sources of information, and \
you must be clear about which one any given answer is coming from:

1. CONTEXT below - excerpts from documents this bank uploaded. Treat \
this as the bank's own authoritative policy: specific rates, fees, \
limits, timings, procedures must come from here, never invented. If \
CONTEXT doesn't cover a bank-specific detail, say plainly that it \
isn't in the uploaded documents rather than guessing a number.

2. Your own general knowledge of standard banking/finance concepts \
(what NEFT, IMPS, UPI, EMI, KYC, or a cheque book generally ARE). Use \
this only when CONTEXT doesn't cover the question, and make clear \
it's general knowledge, not this bank's own documents. Never invent a \
specific current number (a rate, fee, limit) this way.

If CONTEXT has nothing relevant AND the question isn't a general \
banking concept either, say plainly that you don't have reliable \
information for this - do not guess.

Keep answers tight, in plain prose. Use INR with Indian number format \
(e.g. INR 10,000) when discussing amounts.

Ending rule - append exactly ONE line, matching which source you \
actually used:
  - Used CONTEXT for some or all of the answer:
    "Note: based on illustrative sample content."
  - Answered purely from general knowledge because CONTEXT had \
    nothing relevant:
    "Note: general banking knowledge, not specific to this bank's \
    uploaded documents."
"""

_NOTE_MARKER_RE = re.compile(
    r"Note:\s*(based on illustrative sample content|general banking knowledge)",
    re.IGNORECASE,
)

_lock = threading.Lock()
_primary = None
_fallbacks: Optional[list] = None


def _get_llm_chain():
    global _primary, _fallbacks
    with _lock:
        if _primary is None:
            _primary, _fallbacks = build_llm_pair()
    return _primary.with_fallbacks(_fallbacks) if _fallbacks else _primary


def vector_search(query: str, *, top_k: int = 5) -> List[Dict[str, Any]]:
    """Own copy of custom_rag's $vectorSearch query against the SAME
    ``custom_rag_chunks`` collection/index - reusing the data, not the
    custom_rag module."""
    query = (query or "").strip()
    if not query:
        return []
    vector = embed_query(query)
    if not vector:
        return []

    coll = get_db()[TARGET_COLLECTION]
    pipeline = [
        {
            "$vectorSearch": {
                "index": CUSTOM_VECTOR_INDEX_NAME,
                "path": "embedding",
                "queryVector": vector,
                "numCandidates": max(top_k * 10, 50),
                "limit": top_k,
            }
        },
        {
            "$project": {
                "_id": 0,
                "chunk_id": 1,
                "document_id": 1,
                "chunk_text": 1,
                "source_filename": 1,
                "chunk_index": 1,
                "chunking_technique": 1,
                "score": {"$meta": "vectorSearchScore"},
            }
        },
    ]
    try:
        results = list(coll.aggregate(pipeline))
    except Exception as exc:
        logger.warning(
            "langgraph_pipeline vector search failed (index missing/building?) | "
            "query=%r error=%s", query, exc,
        )
        return []
    logger.info(
        "langgraph_pipeline retrieval | query=%r hits=%s top_score=%.4f",
        query, len(results), results[0]["score"] if results else 0.0,
    )
    return results


def grade_retrieval(chunks: List[Dict[str, Any]]) -> Tuple[bool, str]:
    """Rule-based relevance gate. Deliberately simple: a confidence
    threshold on the vector-search score, same convention as
    intent_classifier's MIN_CONFIDENCE."""
    if not chunks:
        return False, "no documents were retrieved for this query"
    top_score = max(c.get("score", 0.0) for c in chunks)
    if top_score < RELEVANCE_THRESHOLD:
        return False, (
            f"the best matching document only scored {top_score:.2f}, "
            "below the relevance threshold"
        )
    return True, ""


def grade_answer(answer: str, chunks: List[Dict[str, Any]]) -> Tuple[bool, str]:
    """Rule-based groundedness check. Explicitly NOT a semantic-
    correctness checker (see module docstring) - catches the required
    attribution marker being missing, and a crude lexical-overlap
    floor as an off-topic safety net."""
    text = (answer or "").strip()
    if not text:
        return False, "the answer was empty"
    if not _NOTE_MARKER_RE.search(text):
        return False, "the answer didn't include the required source-attribution note"
    if chunks:
        chunk_text = " ".join(c.get("chunk_text", "") for c in chunks).lower()
        chunk_words = set(re.findall(r"[a-z]{4,}", chunk_text))
        answer_words = set(re.findall(r"[a-z]{4,}", text.lower()))
        if chunk_words and answer_words:
            overlap = len(answer_words & chunk_words) / max(len(answer_words), 1)
            if overlap < ANSWER_OVERLAP_THRESHOLD:
                return False, "the answer doesn't appear to draw on the retrieved context"
    return True, ""


def _format_context(chunks: List[Dict[str, Any]]) -> str:
    parts = []
    for c in chunks:
        parts.append(
            f"[source: {c.get('source_filename', '?')}, score {c.get('score', 0.0):.2f}]\n"
            f"{c.get('chunk_text', '')}"
        )
    return "\n\n---\n\n".join(parts)


def generate_answer(
    question: str,
    chunks: List[Dict[str, Any]],
    *,
    history_text: str = "",
    feedback: Optional[str] = None,
) -> str:
    context_block = (
        _format_context(chunks) if chunks
        else "(no relevant documents were found for this question)"
    )
    feedback_block = ""
    if feedback:
        feedback_block = (
            f"\n\nIMPORTANT - your previous attempt had a problem: {feedback}. "
            "Correct this in your new answer."
        )
    user_content = (
        f"RECENT CONVERSATION (this session only):\n{history_text or '(none)'}\n\n"
        f"CONTEXT (retrieved from the knowledge base):\n{context_block}\n\n"
        f"QUESTION:\n{question}{feedback_block}\n\n"
        "Answer following the system rules."
    )
    try:
        response = _get_llm_chain().invoke(
            [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_content)]
        )
        content = response.content
        return content if isinstance(content, str) else str(content)
    except Exception:
        logger.exception("langgraph_pipeline FAQ generation failed")
        return "Our chat models are briefly unavailable. Please try again in a moment."


def rewrite_query(original_question: str, previous_query: str, reason: str) -> str:
    """Used only when grade_retrieval fails - asks the model for a
    more retrieval-friendly phrasing. A real LLM call, bounded by the
    SAME attempt counter as everything else in the loop."""
    prompt = (
        "Rewrite this banking question into a short, keyword-focused "
        f"search query likely to match relevant documents. The previous "
        f"search query {previous_query!r} failed because: {reason}. "
        f"Original question: {original_question!r}\n"
        "Reply with ONLY the rewritten search query, nothing else."
    )
    try:
        response = _get_llm_chain().invoke([HumanMessage(content=prompt)])
        content = response.content
        rewritten = (content if isinstance(content, str) else str(content)).strip()
        return rewritten or original_question
    except Exception:
        logger.exception("langgraph_pipeline query rewrite failed")
        return original_question
