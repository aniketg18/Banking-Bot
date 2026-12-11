"""Domain guardrail — refuse weak-retrieval questions before hitting the LLM.

One rule: if the top retrieval score is below RELEVANCE_MIN (or we have
zero chunks) the question is off-topic for the banking knowledge base.
The refusal message hints at the kinds of questions we CAN answer, so the
user isn't left guessing.
"""
from __future__ import annotations

from dataclasses import dataclass

from schemas.retrieval_schemas import RetrievalResult

RELEVANCE_MIN = 0.60

_REFUSAL_WITH_HINT = (
    "I don't have information on that in the banking knowledge base. "
    "I can help with questions about savings accounts (minimum balance, "
    "interest rates, documents required), fund transfers (NEFT / IMPS / UPI "
    "limits and timing), and debit card procedures (blocking a lost card, "
    "replacement). Ask me a question about any of those topics."
)


@dataclass
class DomainDecision:
    on_topic: bool
    top_score: float
    reason: str = ""      # ok | no_chunks | off_topic_low_score
    user_message: str = ""


def check_domain(result: RetrievalResult) -> DomainDecision:
    if not result.chunks:
        return DomainDecision(
            on_topic=False,
            top_score=0.0,
            reason="no_chunks",
            user_message=_REFUSAL_WITH_HINT,
        )

    top = result.chunks[0]
    if top.score < RELEVANCE_MIN:
        return DomainDecision(
            on_topic=False,
            top_score=top.score,
            reason="off_topic_low_score",
            user_message=_REFUSAL_WITH_HINT,
        )

    return DomainDecision(on_topic=True, top_score=top.score, reason="ok")
