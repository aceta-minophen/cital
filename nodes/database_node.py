# nodes/database_node.py
from typing import Any, Optional, Dict

from models import ChatState          # or: from typing import Dict as ChatState alias
from services.database_service import DatabaseService


class DatabaseNode:
    """
    Node responsible for fetching employee-specific data from the database.

    Expected input in state:
      - state["employee_id"]: str (e.g. "EMP001")

    Populates in state:
      - state["employee_profile"]: dict | None
      - state["leave_balance"]: dict | None
      - state["leave_history"]: list[dict]
      - state["db_error"]: str (only if something went wrong)
    """

    def __init__(self, db_service: DatabaseService) -> None:
        self.db = db_service

    # ---- internal helper(s) ---- #

    def _get_employee_id(self, state: ChatState) -> Optional[str]:
        """
        For now we expect the frontend / app to set state["employee_id"].
        You can extend this later to infer from email/name in messages if needed.
        """
        return state.get("employee_id")

    # ---- LangGraph entrypoint ---- #

    def __call__(self, state: ChatState) -> ChatState:
        employee_id = self._get_employee_id(state)

        if not employee_id:
            state["db_error"] = (
                "Missing employee_id in state; cannot fetch employee data from database."
            )
            # Still return state so ChatbotNode can handle this gracefully.
            return state

        # Fetch employee profile
        profile = self.db.get_employee_by_id(employee_id)
        if profile is None:
            state["db_error"] = f"No employee found with ID '{employee_id}'."
            state["employee_profile"] = None
            state["leave_balance"] = None
            state["leave_history"] = []
            return state

        # Always attach profile
        state["employee_profile"] = profile

        # Now fetch balances & history
        balance = self.db.get_leave_balance(employee_id)
        history = self.db.get_leave_history(employee_id, limit=10)

        state["leave_balance"] = balance
        state["leave_history"] = history

        # You can optionally add a convenience field for remaining leaves
        if balance is not None:
            state["sick_leave_remaining"] = balance.get("sick_leave_remaining")
            state["casual_leave_remaining"] = balance.get("casual_leave_remaining")
            state["earned_leave_remaining"] = balance.get("earned_leave_remaining")

        return state
