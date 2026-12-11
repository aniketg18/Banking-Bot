"""LangChain tools used by the agent."""
from tools.account_data_tools import (
    get_my_account_details,
    get_my_balance,
    get_my_transactions,
    list_my_accounts,
    report_lost_card,
    request_cheque_book,
    request_passbook,
)
from tools.appointment_tools import book_appointment, cancel_appointment
from tools.auth_flow_tools import (
    cancel_authentication,
    logout,
    pick_account_type,
    start_account_access,
    submit_otp,
    submit_phone,
    switch_account_type,
)
from tools.banking_knowledge_tool import search_banking_knowledge
from tools.utility_tools import calculate_loan_emi

# Tools available based on the session's current auth stage. Keeping
# stage-specific tool sets lets the LLM focus and reduces mis-tool-use.
STAGE_TOOLS = {
    "anon": [
        search_banking_knowledge,
        calculate_loan_emi,
        start_account_access,
    ],
    "awaiting_phone": [
        submit_phone,
        pick_account_type,
        cancel_authentication,
    ],
    "awaiting_otp": [
        submit_otp,
        cancel_authentication,
    ],
    "authenticated": [
        search_banking_knowledge,
        calculate_loan_emi,
        # Account data
        get_my_balance,
        get_my_transactions,
        get_my_account_details,
        list_my_accounts,
        # Service requests (actions)
        request_cheque_book,
        request_passbook,
        report_lost_card,
        # Appointment booking
        book_appointment,
        cancel_appointment,
        # Account switching within the same customer - no OTP needed.
        switch_account_type,
        # Session control
        logout,
    ],
}

__all__ = [
    "search_banking_knowledge",
    "start_account_access",
    "submit_phone",
    "submit_otp",
    "pick_account_type",
    "switch_account_type",
    "cancel_authentication",
    "logout",
    "get_my_balance",
    "get_my_transactions",
    "get_my_account_details",
    "list_my_accounts",
    "request_cheque_book",
    "request_passbook",
    "report_lost_card",
    "calculate_loan_emi",
    "book_appointment",
    "cancel_appointment",
    "STAGE_TOOLS",
]
