"""Input / domain / output guardrails for the chat pipeline (M13).

Note: the greeting/meta/thanks/goodbye keyword detector that used to
live here as ``intent_guard.py`` has been RELOCATED to
``custom_rag/routing/greeting_intent.py`` - it was unused by the
LangChain agent (which handles greetings via its system prompt) and is
now the custom pipeline's first routing layer instead.
"""
from services.guardrails.domain_guard import (
    RELEVANCE_MIN,
    DomainDecision,
    check_domain,
)
from services.guardrails.input_guard import (
    MAX_INPUT_LENGTH,
    MIN_INPUT_LENGTH,
    InputDecision,
    check_input,
)
from services.guardrails.output_guard import OutputDecision, check_output

__all__ = [
    "InputDecision",
    "DomainDecision",
    "OutputDecision",
    "check_input",
    "check_domain",
    "check_output",
    "MAX_INPUT_LENGTH",
    "MIN_INPUT_LENGTH",
    "RELEVANCE_MIN",
]
