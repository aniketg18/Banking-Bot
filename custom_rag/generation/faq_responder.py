"""FAQ generation - raw Groq SDK call, no ``langchain_groq.ChatGroq``,
no ``ChatPromptTemplate``, no chain composition. Prompt is a plain
Python string; the model call is the SDK's own client directly.
"""
from __future__ import annotations

from groq import Groq

from config.settings import settings
from custom_rag.retrieval.vector_search import RetrievedCustomChunk
from utils.logger import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = """\
You are a Banking Assistant. You have two sources of information, and \
you must be clear about which one any given answer is coming from:

1. CONTEXT below - excerpts from documents this bank uploaded. Treat \
this as the bank's own authoritative policy: specific rates, fees, \
limits, timings, procedures, and the bank's own name/identity must \
come from here, never invented. If CONTEXT doesn't cover a \
bank-specific detail, say plainly that it isn't in the uploaded \
documents rather than guessing a number.

2. Your own general knowledge of standard banking/finance concepts \
(e.g. what NEFT, IMPS, UPI, EMI, KYC, or a cheque book generally ARE, \
how they generally work). Use this to explain a general concept when \
CONTEXT doesn't cover it, but:
   - make clear the explanation is general knowledge, not this bank's \
     own policy or documents,
   - never attribute a general explanation to this bank (or any other \
     named bank) unless CONTEXT actually says so,
   - still don't invent a specific CURRENT number (a rate, fee, or \
     limit) that could be wrong or outdated - describe the general \
     mechanism instead, and note that exact current figures depend on \
     the bank and regulator.

Only refuse outright when the question has nothing to do with banking \
or finance at all.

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

_client: Groq | None = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        _client = Groq(api_key=settings.groq_api_key)
    return _client


def _format_context(chunks: list[RetrievedCustomChunk]) -> str:
    parts = []
    for c in chunks:
        parts.append(
            f"[source: {c['source_filename']}, score {c['score']:.2f}]\n"
            f"{c['chunk_text']}"
        )
    return "\n\n---\n\n".join(parts)


def generate_faq_answer(
    question: str,
    chunks: list[RetrievedCustomChunk],
    *,
    history_text: str = "",
) -> str:
    """Build the prompt ourselves and call Groq directly. Falls back
    from the primary model to the secondary Groq model with a plain
    try/except - no LangChain ``with_fallbacks`` involved."""
    # NOTE: we deliberately do NOT short-circuit to NO_CONTEXT_REPLY
    # when retrieval comes back empty. That used to skip the LLM call
    # entirely, so a question like "what is NEFT" that matched nothing
    # in the uploaded documents got the same canned "I don't have
    # that" reply as a genuinely unrelated question - even though an
    # LLM can perfectly well explain a standard banking concept like
    # NEFT on its own. Always calling the model lets the SYSTEM_PROMPT
    # rule above decide: answer general concepts from general
    # knowledge, but still refuse anything with no banking relevance.
    context_block = (
        _format_context(chunks) if chunks
        else "(no relevant documents were found for this question)"
    )
    user_content = (
        f"RECENT CONVERSATION (this session only):\n{history_text or '(none)'}\n\n"
        f"CONTEXT (retrieved from the custom knowledge base):\n{context_block}\n\n"
        f"QUESTION:\n{question}\n\n"
        "Answer following the system rules."
    )

    client = _get_client()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    for model_name in (settings.groq_model_primary, settings.groq_model_fallback):
        try:
            resp = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=0.1,
                max_tokens=600,
            )
            answer = resp.choices[0].message.content or ""
            logger.info(
                "Custom FAQ generation OK | model=%s chunks=%s answer_len=%s",
                model_name, len(chunks), len(answer),
            )
            return answer
        except Exception as exc:
            logger.warning(
                "Custom FAQ generation failed on %s | error=%s", model_name, exc,
            )
            continue

    return (
        "Our chat models are briefly unavailable. Please try again in a moment."
    )
