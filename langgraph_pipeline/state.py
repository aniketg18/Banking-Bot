"""Shared LangGraph state for ``langgraph_pipeline``.

Unlike ``services/chatbot/agent_state.py`` (where the checkpointer is
deliberately NOT the memory - see that module's docstring for why),
THIS pipeline's checkpointer IS the memory: ``pipeline_service.py``
uses one stable ``thread_id`` per session and only ever appends the
newest message each turn, never a rebuilt full history. That's safe
here specifically because nothing in this pipeline re-sends old
turns - the ``add_messages`` reducer only ever sees genuinely NEW
content, so there's no duplication risk the way there would be if we
mixed "rebuild full history every turn" with "also accumulate forever
in a checkpoint" (that combination is exactly what Pass 1 of the main
agent's LangGraph migration had to avoid).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import Annotated, TypedDict


class PipelineState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    session_id: str

    # Set by classify_node; read by the graph's conditional edge to
    # decide greeting_node / tool_node / the FAQ loop.
    intent: Optional[str]

    # --- FAQ retrieve/generate/grade loop (see faq.py, graph.py) ---
    faq_query: Optional[str]                  # may be rewritten on retry
    faq_chunks: Optional[List[Dict[str, Any]]]
    faq_answer: Optional[str]
    faq_attempts: int                         # 1 initial + up to 3 retries
    faq_grade_reason: Optional[str]           # fed back into the next retry
    faq_grade_kind: Optional[str]             # "retrieval" | "groundedness" - which
                                               # check failed, decides whether the next
                                               # retry rewrites the search query or just
                                               # regenerates the answer

    # --- Appointment approval (interrupt()-based, mirrors the main
    # agent's Pass 2 design) ---
    appointment_outcome: Optional[str]        # outcome string from stage_appointment/
                                               # confirm_pending_appointment/cancel_*
    appointment_fingerprint: Optional[Dict[str, Any]]  # exact staged fields, captured
                                               # into STATE (not a local) so it survives
                                               # the interrupt() pause unchanged - see
                                               # agent_state.py's identical field for
                                               # why a Python local wouldn't work here

    # --- Cheque-book approval (interrupt()-based, same pattern as
    # the appointment fields above and for the same reason - leaves
    # has to survive the interrupt() pause, so it lives in STATE, not
    # a local inside await_chequebook_approval) ---
    chequebook_outcome: Optional[str]
    chequebook_leaves: Optional[int]

    # --- Passbook approval (interrupt()-based, same pattern as above) ---
    passbook_outcome: Optional[str]

    # Final output, read by pipeline_service.answer().
    answer: Optional[str]
