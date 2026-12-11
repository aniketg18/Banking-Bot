"""Chat controller - guardrails + session + pipeline orchestration.

Routes every turn to ONE of two independent answer pipelines, chosen
by the caller (the Chat page's toggle):

  pipeline="langchain"  (default) -> services/chatbot/agent_service.py
      The existing tool-calling LangChain agent. Unchanged.

  pipeline="custom_rag"           -> custom_rag/pipeline_service.py
      The custom, LangChain-free RAG pipeline: relocated keyword
      greeting router, embedding-similarity tool_calling/faq router,
      hand-rolled chunking/retrieval/generation.

  pipeline="langgraph"            -> langgraph_pipeline/pipeline_service.py
      A third, independent pipeline built with LangGraph (nodes,
      conditional edges, a MongoDB checkpointer) - a learning-focused
      sibling to custom_rag, reusing the same shared tools/services but
      with its own routing logic and its own FAQ retrieve-generate-
      grade retry loop. Neither of the other two pipelines is touched
      by this.

Both paths share:
  - Input guardrail masking of phone/OTP before persisting to Mongo.
  - Session creation/resume via session_controller.
  - The same chat_messages collection for storage.

Every turn logs WHICH pipeline answered it, so "are we using custom
or langchain" is always visible in the server log.
"""
from __future__ import annotations

from typing import Literal, Optional

from controllers import session_controller
from schemas.chat_schemas import ChatResponse
from services import auth
from services.auth.masking import mask_in_text
from services.chatbot.agent_service import get_agent_service
from services.context import get_recent_turns
from services.guardrails import check_input
from utils.logger import get_logger
from utils.request_context import new_request_id

logger = get_logger(__name__)

Pipeline = Literal["langchain", "custom_rag", "langgraph"]


def ask(
    question: str,
    *,
    session_id: Optional[str] = None,
    persist: bool = True,
    pipeline: Pipeline = "langchain",
) -> tuple[ChatResponse, Optional[str]]:
    """Answer one user turn with guardrails + session + the selected pipeline.

    Returns ``(response, session_id)``.
    """
    rid = new_request_id()

    # ---- M13 layer 1: input guardrail (length + injection) - SHARED ----
    decision = check_input(question)
    if not decision.allowed:
        logger.info(
            "Input guardrail rejected | pipeline=%s reason=%s request_id=%s",
            pipeline, decision.reason, rid,
        )
        return (
            ChatResponse(
                answer=decision.user_message,
                sources=[],
                latency_ms=0,
                model_used="guardrail",
                error=f"input:{decision.reason}",
            ),
            session_id,
        )

    cleaned_question = question.strip()

    # ---- Ensure a session exists ----
    if persist and session_id is None:
        session = session_controller.start_session(title=cleaned_question[:60])
        session_id = session.session_id
    elif persist and session_id is not None:
        existing = session_controller.get_session(session_id)
        if existing is None:
            session_id = session_controller.start_session(
                title=cleaned_question[:60]
            ).session_id
        elif existing.status == "ended":
            session_controller.resume_session(session_id)

    # ---- Read auth stage BEFORE the turn to decide masking ----
    # Both pipelines drive the SAME services.auth state machine, so one
    # masking decision covers either path.
    stage_before = (
        auth.get_auth_state(session_id).stage if persist and session_id
        else "anon"
    )
    if stage_before == "awaiting_phone":
        persisted_content = mask_in_text(cleaned_question, "phone")
    elif stage_before == "awaiting_otp":
        persisted_content = mask_in_text(cleaned_question, "otp")
    else:
        persisted_content = cleaned_question

    # ---- Persist the (possibly masked) user message ----
    if persist and session_id:
        session_controller.append_message(
            session_id, role="user", content=persisted_content,
        )

    # ---- Route to the selected pipeline ----
    logger.info(
        "[pipeline=%s] routing turn | session=%s q=%r",
        pipeline, session_id, cleaned_question,
    )
    if pipeline == "custom_rag":
        response = _ask_custom_rag(cleaned_question, session_id or "")
    elif pipeline == "langgraph":
        response = _ask_langgraph(cleaned_question, session_id or "")
    else:
        response = _ask_langchain(cleaned_question, session_id or "")

    # ---- Persist the assistant message ----
    if persist and session_id:
        source_chunk_ids = [s.chunk_id for s in response.sources if s.chunk_id]
        meta: dict = {"model_tier": response.model_tier, "pipeline": pipeline}
        if response.route:
            meta["route"] = response.route
        if response.error:
            meta["error"] = response.error
        session_controller.append_message(
            session_id,
            role="assistant",
            content=response.answer,
            model_used=response.model_used,
            source_chunk_ids=source_chunk_ids,
            latency_ms=response.latency_ms,
            metadata=meta,
        )

    return response, session_id


# ---------------------------------------------------------------------------
#  Pipeline A - the existing LangChain tool-calling agent (unchanged)
# ---------------------------------------------------------------------------
def _ask_langchain(cleaned_question: str, session_id: str) -> ChatResponse:
    history = get_recent_turns(session_id) if session_id else []
    agent = get_agent_service()
    response = agent.answer(
        cleaned_question, session_id=session_id, history=history,
    )

    # Retroactive masking: if the agent chained start_account_access ->
    # submit_phone/submit_otp in a single turn starting from an anon
    # stage, re-mask the user message we already persisted.
    if session_id and response.tools_called:
        needs_phone_mask = "submit_phone" in response.tools_called
        needs_otp_mask = "submit_otp" in response.tools_called
        if needs_phone_mask or needs_otp_mask:
            fixed = cleaned_question
            if needs_phone_mask:
                fixed = mask_in_text(fixed, "phone")
            if needs_otp_mask:
                fixed = mask_in_text(fixed, "otp")
            if fixed != cleaned_question:
                _update_last_user_message(session_id, fixed)

    logger.info(
        "[pipeline=langchain] answered | session=%s model=%s tier=%s "
        "latency_ms=%s",
        session_id, response.model_used, response.model_tier,
        response.latency_ms,
    )
    return response


# ---------------------------------------------------------------------------
#  Pipeline C - the LangGraph-based learning pipeline
# ---------------------------------------------------------------------------
def _ask_langgraph(cleaned_question: str, session_id: str) -> ChatResponse:
    from langgraph_pipeline.pipeline_service import answer as langgraph_answer

    result = langgraph_answer(cleaned_question, session_id)

    logger.info(
        "[pipeline=langgraph] answered | session=%s intent=%s latency_ms=%s",
        session_id, result.intent, result.latency_ms,
    )

    # Same reasoning as custom_rag below: this pipeline's retrieved
    # chunks aren't shaped like ChatSource, and its UI treatment
    # doesn't need the Sources panel - empty list, answer speaks for
    # itself.
    return ChatResponse(
        answer=result.answer,
        sources=[],
        latency_ms=result.latency_ms,
        model_used="langgraph_pipeline",
        model_tier="langgraph",
        error=result.error or None,
        tools_called=[],
        suggested_replies=[],
        route=result.route,
    )


# ---------------------------------------------------------------------------
#  Pipeline B - the custom, LangChain-free RAG pipeline
# ---------------------------------------------------------------------------
def _ask_custom_rag(cleaned_question: str, session_id: str) -> ChatResponse:
    from custom_rag.pipeline_service import answer as custom_answer

    result = custom_answer(cleaned_question, session_id)

    logger.info(
        "[pipeline=custom_rag] answered | session=%s intent=%s "
        "latency_ms=%s sources=%s",
        session_id, result.intent, result.latency_ms, len(result.sources),
    )

    # custom_rag's retrieved chunks don't carry a chunk_id field shaped
    # like ChatSource (they're plain TypedDicts from vector_search.py) -
    # the custom pipeline's UI treatment doesn't need the Sources panel
    # the LangChain path uses, so we deliberately return an empty
    # sources list here and let the answer text speak for itself.
    return ChatResponse(
        answer=result.answer,
        sources=[],
        latency_ms=result.latency_ms,
        model_used="custom_rag_pipeline",
        model_tier="custom",
        error=result.error or None,
        tools_called=[],
        suggested_replies=[],
        route=result.route,
    )


def _update_last_user_message(session_id: str, new_content: str) -> None:
    """Rewrite the content of the most-recent user message in the session.

    Used when a pipeline chained an auth tool call from an anon stage,
    so we need to mask the user's phone/OTP after the fact.
    """
    from repositories.message_repository import MessageRepository
    repo = MessageRepository()
    last = (
        repo.collection.find({"session_id": session_id, "role": "user"})
        .sort("sequence_number", -1)
        .limit(1)
    )
    for row in last:
        repo.collection.update_one(
            {"message_id": row["message_id"]},
            {"$set": {"content": new_content}},
        )
        logger.info(
            "Retroactive mask applied | session=%s msg=%s",
            session_id, row["message_id"],
        )
        break
