# models/routing.py
from typing import Literal, Optional
from pydantic import BaseModel


class LeaveQueryRouting(BaseModel):
    """
    Decision made by the LLM-based supervisor about how to handle a query.
    """

    # High-level intent for ChatbotNode to see
    intent: Literal[
        "policy_info",      # Ask about company leave policies, rules, entitlements
        "eligibility_check",# "Can I take X days off on these dates?"
        "balance_check",    # "How many casual leaves do I have left?"
        "other",            # Small talk / unrelated questions
    ]

    # Tool flags (what the supervisor should trigger before handing off to chatbot)
    needs_policy_lookup: bool
    needs_employee_lookup: bool

    # Optional explanation (useful for debugging / logs)
    reasoning: Optional[str] = None
