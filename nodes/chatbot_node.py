# nodes/chatbot_node.py
from typing import Any, Dict, List, Optional
from datetime import datetime, date

from models import ChatState
from models.leave_request import LeaveRequest
from services.llm_service import LLMService


class ChatbotNode:
    """
    Final node that crafts the answer to the user.

    It uses:
      - intent
      - routing_reasoning
      - employee_profile
      - leave_balance
      - leave_history
      - policy_summary
      - db_error
      - eligibility_analysis (for eligibility_check intent)
    """

    def __init__(self, llm_service: LLMService) -> None:
        self.llm_service = llm_service

    # ---------- eligibility helpers ---------- #

    def _evaluate_eligibility(
        self,
        req: LeaveRequest,
        leave_balance: Dict[str, Any],
        leave_history: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Deterministic eligibility checks:
        - Compare days_requested to remaining balance for the requested leave_type.
        - Detect overlapping leaves in history (Approved / Pending).
        """

        reasons: List[str] = []
        is_eligible: Optional[bool] = None
        conflicts: List[Dict[str, Any]] = []

        # Map leave_type -> remaining column
        remaining_key_map = {
            "sick": "sick_leave_remaining",
            "casual": "casual_leave_remaining",
            "earned": "earned_leave_remaining",
        }

        # Balance check
        if req.leave_type in remaining_key_map and req.days_requested is not None:
            remaining_key = remaining_key_map[req.leave_type]
            remaining = leave_balance.get(remaining_key)
            if remaining is None:
                reasons.append(
                    f"Could not find remaining balance for {req.leave_type} leave."
                )
                is_eligible = None
            else:
                if req.days_requested <= remaining:
                    reasons.append(
                        f"Requested {req.days_requested} {req.leave_type} day(s); "
                        f"{remaining} day(s) remaining -> sufficient balance."
                    )
                    # Tentatively eligible; may be overridden by conflicts
                    is_eligible = True
                else:
                    reasons.append(
                        f"Requested {req.days_requested} {req.leave_type} day(s) but only "
                        f"{remaining} day(s) remaining -> insufficient balance."
                    )
                    is_eligible = False
        else:
            reasons.append(
                "Could not reliably evaluate balance (unknown leave type or missing days_requested)."
            )
            is_eligible = None

        # Conflict check (date overlaps)
        def parse_date_safe(d: Any) -> Optional[date]:
            if d is None:
                return None
            if isinstance(d, date):
                return d
            try:
                return datetime.strptime(str(d), "%Y-%m-%d").date()
            except Exception:
                return None

        req_start = parse_date_safe(req.start_date)
        req_end = parse_date_safe(req.end_date)

        if req_start and req_end:
            for record in leave_history:
                status = (record.get("status") or "").lower()
                if status not in ("approved", "pending"):
                    continue

                h_start = parse_date_safe(record.get("start_date"))
                h_end = parse_date_safe(record.get("end_date"))
                if not h_start or not h_end:
                    continue

                # Overlap if ranges intersect
                if not (req_end < h_start or req_start > h_end):
                    conflicts.append(record)

            if conflicts:
                reasons.append(
                    f"Found {len(conflicts)} overlapping leave(s) in history for the requested period."
                )
                # If there are conflicts and we previously thought it's eligible,
                # we can mark as unsure or not eligible depending on your preference.
                if is_eligible is True:
                    is_eligible = None  # Eligible on balance, but conflicting bookings
            else:
                reasons.append("No overlapping approved or pending leaves found for the requested period.")
        else:
            reasons.append(
                "Could not fully check date conflicts (start_date or end_date missing or invalid)."
            )

        # Remaining after (hypothetical)
        remaining_after = None
        if (
            is_eligible in (True, False)
            and req.leave_type in remaining_key_map
            and req.days_requested is not None
        ):
            remaining_key = remaining_key_map[req.leave_type]
            current_remaining = leave_balance.get(remaining_key)
            if isinstance(current_remaining, int):
                remaining_after = current_remaining - req.days_requested

        return {
            "parsed_request": req.dict(),
            "is_eligible": is_eligible,
            "reasons": reasons,
            "conflicts": conflicts,
            "remaining_after": remaining_after,
        }

    def _maybe_add_eligibility_analysis(self, state: ChatState) -> None:
        """
        If this is an eligibility_check and we have DB info,
        parse the leave request and run deterministic checks.
        Results are stored in state["eligibility_analysis"].
        """
        if state.get("intent") != "eligibility_check":
            return

        leave_balance = state.get("leave_balance")
        leave_history = state.get("leave_history")

        if not leave_balance:
            # Can't do much without balances
            state["eligibility_analysis"] = {
                "error": "Missing leave balance; cannot run eligibility analysis."
            }
            return

        # Use last user message as the request text
        messages = state.get("messages", [])
        if not messages:
            return
        last_msg = messages[-1]
        if isinstance(last_msg, dict):
            user_text = last_msg.get("content", "")
        else:
            user_text = getattr(last_msg, "content", str(last_msg))

        req = self.llm_service.parse_leave_request(user_text)
        if not req:
            state["eligibility_analysis"] = {
                "error": "Failed to parse leave request from user message."
            }
            return

        analysis = self._evaluate_eligibility(
            req=req,
            leave_balance=leave_balance,
            leave_history=leave_history or [],
        )
        state["eligibility_analysis"] = analysis

    # ---------- existing helpers (context + messages) ---------- #

    @staticmethod
    def _as_user_text(message: Any) -> str:
        if hasattr(message, "content"):
            return message.content
        if isinstance(message, dict) and "content" in message:
            return message["content"]
        return str(message)

    def _build_context_system_prompt(self, state: ChatState) -> str:
        intent = state.get("intent", "other")
        routing_reasoning = state.get("routing_reasoning")
        policy_summary = state.get("policy_summary")
        employee_profile = state.get("employee_profile") or {}
        leave_balance = state.get("leave_balance") or {}
        leave_history = state.get("leave_history") or []
        db_error = state.get("db_error")
        eligibility_analysis = state.get("eligibility_analysis")

        lines: List[str] = []

        lines.append(
            "You are an HR leave assistant for a company. "
            "Your job is to answer employee questions about leave balances, eligibility, and policies "
            "based on the provided context."
        )

        # Intent
        lines.append(f"\n[INTENT]: {intent}")
        if routing_reasoning:
            lines.append(f"[INTENT_REASONING]: {routing_reasoning}")

        # DB / profile info
        if db_error:
            lines.append(
                f"\n[DATABASE_ERROR]: {db_error}. "
                "If this prevents answering the question precisely, explain what information is missing "
                "and what the employee should do next (e.g., contact HR)."
            )

        if employee_profile:
            lines.append("\n[EMPLOYEE_PROFILE]:")
            lines.append(
                f"- ID: {employee_profile.get('employee_id')}"
                f"\n- Name: {employee_profile.get('name')}"
                f"\n- Email: {employee_profile.get('email')}"
                f"\n- Department: {employee_profile.get('department')}"
                f"\n- Join date: {employee_profile.get('join_date')}"
            )

        if leave_balance:
            lines.append("\n[LEAVE_BALANCE]:")
            lines.append(
                f"- Year: {leave_balance.get('year')}"
                f"\n- Sick leave: total={leave_balance.get('sick_leave_total')}, "
                f"used={leave_balance.get('sick_leave_used')}, "
                f"remaining={leave_balance.get('sick_leave_remaining')}"
                f"\n- Casual leave: total={leave_balance.get('casual_leave_total')}, "
                f"used={leave_balance.get('casual_leave_used')}, "
                f"remaining={leave_balance.get('casual_leave_remaining')}"
                f"\n- Earned leave: total={leave_balance.get('earned_leave_total')}, "
                f"used={leave_balance.get('earned_leave_used')}, "
                f"remaining={leave_balance.get('earned_leave_remaining')}"
            )

        if leave_history:
            lines.append("\n[RECENT_LEAVE_HISTORY] (most recent first, up to 10):")
            for record in leave_history:
                lines.append(
                    f"- {record.get('leave_type')} from {record.get('start_date')} "
                    f"to {record.get('end_date')} for {record.get('days')} day(s), "
                    f"status={record.get('status')}, reason={record.get('reason')}"
                )

        if policy_summary:
            lines.append("\n[RELEVANT_POLICY_SUMMARY]:")
            lines.append(policy_summary)
        else:
            lines.append(
                "\n[RELEVANT_POLICY_SUMMARY]: Not provided for this question. "
                "If needed, answer based on general best practices and mention that "
                "exact company policy details might differ."
            )

        # NEW: Eligibility analysis
        if eligibility_analysis:
            lines.append("\n[ELIGIBILITY_ANALYSIS]:")
            lines.append(str(eligibility_analysis))

        # Answering style
        lines.append(
            "\n[ANSWERING_GUIDELINES]:\n"
            "- Be concise and clear.\n"
            "- Use the leave balances and policy summary above when relevant.\n"
            "- For balance_check: clearly state remaining balances.\n"
            "- For eligibility_check: use the [ELIGIBILITY_ANALYSIS] to answer clearly:"
            "  say whether the request appears eligible or not, and explain the reasoning step by step.\n"
            "- Mention if there are overlapping leaves or if you are uncertain due to missing info.\n"
            "- For policy_info: explain the policy in simple terms.\n"
            "- If information is missing or uncertain, say so explicitly and suggest what the user can do next."
        )

        return "\n".join(lines)

    def _normalize_messages_for_llm(self, state: ChatState, system_prompt: str) -> list:
        msgs = state.get("messages", [])

        normalized: List[Dict[str, str]] = []
        for m in msgs:
            if hasattr(m, "type") and hasattr(m, "content"):
                role = getattr(m, "type", "user")
                normalized.append({"role": role, "content": m.content})
            elif isinstance(m, dict) and "role" in m and "content" in m:
                normalized.append({"role": m["role"], "content": m["content"]})
            else:
                normalized.append({"role": "user", "content": str(m)})

        return [{"role": "system", "content": system_prompt}] + normalized

    # ---------- LangGraph entrypoint ---------- #

    def __call__(self, state: ChatState) -> ChatState:
        # NEW: run eligibility analysis if needed
        self._maybe_add_eligibility_analysis(state)

        # Build system prompt & messages
        system_prompt = self._build_context_system_prompt(state)
        llm_messages = self._normalize_messages_for_llm(state, system_prompt)

        ai_msg = self.llm_service.invoke(llm_messages)
        content = getattr(ai_msg, "content", str(ai_msg))

        if "messages" not in state or state["messages"] is None:
            state["messages"] = []

        state["messages"].append({
            "role": "assistant",
            "content": content,
        })
        state["last_answer"] = content

        return state
