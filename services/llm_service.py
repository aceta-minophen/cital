# services/llm_service.py
from langchain_ollama import ChatOllama
from pydantic import ValidationError
import json
from datetime import date

from config import settings
from models.routing import LeaveQueryRouting
from models.leave_request import LeaveRequest

class LLMService:
    """Wrapper for LLM operations"""
    
    def __init__(self):
        self.llm = ChatOllama(
            model=settings.MODEL_NAME,
            temperature=settings.LLM_TEMPERATURE
        )
    
    def invoke(self, messages):
        """Generate response from messages"""
        return self.llm.invoke(messages)
    
    def get_llm(self):
        """Get the underlying LLM instance"""
        return self.llm

    # ---------- NEW: classification helper ---------- #

    def classify_leave_query(self, question: str) -> LeaveQueryRouting:
        """
        Uses the LLM to classify a user's question about leaves into:
        - policy_info
        - eligibility_check
        - balance_check
        - other

        And decide which tools we need: policy lookup / employee lookup.
        """

        system_prompt = """
You are an intent classification model for an HR leave assistant.

The assistant can:
1) Read company leave policies from documents (policy lookup).
2) Read employee-specific data from a database (employee lookup), such as leave balances and past leave records.
3) Answer small talk or non-leave questions without any lookup.

Your job is to look at the user's question and decide:
- What the high-level intent is.
- Whether we need policy lookup.
- Whether we need employee lookup.

INTENT DEFINITIONS:

1. "policy_info"
   - The user is asking about rules, policy details, or general entitlements.
   - Examples:
     - "What is the maternity leave policy?"
     - "How many casual leaves can an employee take per year?"

2. "eligibility_check"
   - The user is asking if they personally can take a specific leave, given their situation.
   - Typically requires both policy and employee data.
   - Examples:
     - "Can I take 5 days of vacation next month?"
     - "Am I eligible for paternity leave this year?"

3. "balance_check"
   - The user is asking about their remaining leave balances.
   - Examples:
     - "How many sick leaves do I have left?"
     - "What is my remaining paid leave balance?"

4. "other"
   - Small talk, greetings, or anything unrelated to leave or HR policies.

TOOL FLAGS:

- needs_policy_lookup:
    true if you need to read company policy documents to answer.
- needs_employee_lookup:
    true if you need employee-specific data such as balances or history.

GENERAL RULES:
- "policy_info": usually needs_policy_lookup = true, needs_employee_lookup = false.
- "eligibility_check": usually needs_policy_lookup = true, needs_employee_lookup = true.
- "balance_check": usually needs_policy_lookup = false, needs_employee_lookup = true.
- "other": both false.

Return ONLY a valid JSON object with keys:
- "intent" (one of: "policy_info", "eligibility_check", "balance_check", "other")
- "needs_policy_lookup" (boolean)
- "needs_employee_lookup" (boolean)
- "reasoning" (short natural language explanation)
"""
        user_prompt = f"User question:\n{question}"

        # LangChain ChatOllama expects a list of messages
        ai_msg = self.llm.invoke(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )

        raw_content = getattr(ai_msg, "content", str(ai_msg))

        # Try to parse JSON
        try:
            data = json.loads(raw_content)
            return LeaveQueryRouting(**data)
        except (json.JSONDecodeError, ValidationError):
            # Very common fix: model wrapped JSON in text. Try to extract {...}.
            try:
                start = raw_content.index("{")
                end = raw_content.rindex("}") + 1
                data = json.loads(raw_content[start:end])
                return LeaveQueryRouting(**data)
            except Exception:
                # Final fallback: treat as 'other'
                return LeaveQueryRouting(
                    intent="other",
                    needs_policy_lookup=False,
                    needs_employee_lookup=False,
                    reasoning=f"Failed to parse structured response. Raw: {raw_content}",
                )

    
    def parse_leave_request(self, question: str, today: date | None = None) -> LeaveRequest | None:
        """
        Uses the LLM to extract a structured leave request from the user's text.

        - Resolves leave_type into: "sick", "casual", "earned", or "unknown"
        - Extracts start_date and end_date as ISO dates where possible
        - Extracts days_requested (integer) where possible

        Returns None if parsing fails.
        """
        if today is None:
            today = date.today()

        system_prompt = f"""
You are an information extraction model for an HR leave assistant.

Today's date is {today.isoformat()}.

Your job is to extract a structured leave request from the user's question.

SUPPORTED LEAVE TYPES:
- sick
- casual
- earned

If the user refers to "sick leave" or similar, map to "sick".
If "casual leave" or "CL", map to "casual".
If "earned leave", "vacation", or "paid leave", map to "earned".
If you are unsure, use "unknown".

DATE HANDLING:
- Convert any mentioned dates into ISO format (YYYY-MM-DD).
- If the user says things like "next week", "from 10th to 14th of next month", etc.:
    - Use today's date ({today.isoformat()}) as reference.
    - Reason out concrete start_date and end_date as best as you can.

DURATION:
- Extract the number of days requested as an integer when possible.
- If both explicit dates and day count are given, ensure they are consistent.
- If you cannot infer the number of days, set "days_requested" to null.

OUTPUT:
Return ONLY a JSON object with keys:
- "leave_type": "sick" | "casual" | "earned" | "unknown"
- "start_date": "YYYY-MM-DD" | null
- "end_date": "YYYY-MM-DD" | null
- "days_requested": integer | null
- "is_half_day": boolean
- "notes": short text with any extra important info or assumptions
"""

        user_prompt = f"User question:\n{question}"

        ai_msg = self.llm.invoke(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )

        raw_content = getattr(ai_msg, "content", str(ai_msg))

        try:
            data = json.loads(raw_content)
            return LeaveRequest(**data)
        except (json.JSONDecodeError, ValidationError):
            # Try to extract JSON from surrounding text
            try:
                start = raw_content.index("{")
                end = raw_content.rindex("}") + 1
                data = json.loads(raw_content[start:end])
                return LeaveRequest(**data)
            except Exception:
                return None