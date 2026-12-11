"""Typed state for the LangGraph agent (Pass 1 of the LangGraph migration).

Mirrors exactly what the old manual loop in ``agent_service.py`` tracked
in local variables: the running message transcript, which tool names
were called this turn, the hard round counter, and (new) the structured
appointment outcome read off a tool's artifact instead of re-parsing
its prose reply.

Only ``messages`` needs a merge reducer for LangGraph's intra-turn
looping (call_model <-> execute_tools) to accumulate correctly.
``tool_names_called`` also needs one since multiple rounds each add
their own tool names and the old loop accumulated them across the
whole turn. ``appointment_outcome``, ``appointment_fingerprint`` and
``rounds_used`` are plain last-write-wins fields - each node computes
and returns the full value, never a partial one.

``appointment_fingerprint`` (Pass 2): the exact purpose/branch/date/
time shown to the customer at the moment ``execute_tools`` saw a
"ready_to_confirm" artifact. Captured into STATE (not a Python local)
specifically because it must survive a real ``interrupt()`` pause -
when the graph resumes, the node that reads it runs again from the
top, so anything that must carry over unchanged has to live in the
checkpointed state, not a variable computed fresh on each re-run. It's
passed back to ``confirm_pending_appointment`` as ``expected_fields``
so an approval can only ever authorize the EXACT details the customer
was shown, never anything that changed underneath it meanwhile.
"""
from __future__ import annotations

import operator
from typing import Any, Dict, List, Optional

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import Annotated, TypedDict


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    session_id: str
    tool_names_called: Annotated[List[str], operator.add]
    appointment_outcome: Optional[str]
    appointment_fingerprint: Optional[Dict[str, Any]]
    rounds_used: int
    # True only when the FINAL message was produced directly by
    # await_appointment_approval (a deterministic confirm/cancel/
    # give-up result, never an LLM call) - agent_service.py uses this
    # to tag the turn "system" instead of running it through the
    # normal LLM-attribution (_extract_model_name/_classify_tier)
    # pipeline, which would otherwise misread the manufactured
    # AIMessage's absent response_metadata as "the configured primary
    # model answered".
    system_answered: Optional[bool]
