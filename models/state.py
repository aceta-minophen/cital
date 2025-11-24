# models/chat_state.py
from typing import TypedDict, List, Any, Optional, Dict


class ChatState(TypedDict, total=False):
    """
    Shared state passed between nodes in the LangGraph workflow.

    total=False => all keys are optional; nodes can add them as needed.
    """

    # Core conversation
    messages: List[Any]

    # Routing info from SupervisorNode
    intent: Optional[str]
    needs_policy_lookup: Optional[bool]
    needs_employee_lookup: Optional[bool]
    routing_reasoning: Optional[str]

    # Identity / DB-related
    employee_id: Optional[str]
    employee_profile: Optional[Dict[str, Any]]
    leave_balance: Optional[Dict[str, Any]]
    leave_history: List[Dict[str, Any]]
    db_error: Optional[str]

    # Vector store / policy retrieval
    policy_docs: List[str]
    policy_docs_metadata: List[Dict[str, Any]]
    policy_summary: Optional[str]

    # Eligibility analysis
    eligibility_analysis: Optional[Dict[str, Any]]

    # Convenience
    last_answer: Optional[str]
