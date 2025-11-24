# nodes/summarization_node.py
from typing import Any, Dict, List

from models import ChatState
from services.llm_service import LLMService


class SummarizationNode:
    """
    Summarize retrieved policy documents into a concise, question-focused summary.

    Reads:
      - state["policy_docs"]: list[str]
      - state["messages"]: conversation (to know the user question)

    Writes:
      - state["policy_summary"]: str
    """

    def __init__(self, llm_service: LLMService) -> None:
        self.llm_service = llm_service

    @staticmethod
    def _extract_user_text(state: ChatState) -> str:
        messages = state.get("messages", [])
        if not messages:
            return ""
        last_msg = messages[-1]
        if hasattr(last_msg, "content"):
            return last_msg.content
        if isinstance(last_msg, dict) and "content" in last_msg:
            return last_msg["content"]
        return str(last_msg)

    def __call__(self, state: ChatState) -> ChatState:
        docs = state.get("policy_docs") or []
        question = self._extract_user_text(state)

        if not docs:
            state["policy_summary"] = ""
            return state

        joined_docs = "\n\n---\n\n".join(docs)

        system_prompt = """
You are an assistant that summarizes company leave policy documents.

Given:
- The user's question
- Several retrieved text chunks from the leave policy

Produce a concise summary that contains ONLY the information relevant to answering the question.
If the policy does not clearly specify the answer, explicitly say that the policy is unclear.
"""

        user_prompt = f"User question:\n{question}\n\nPolicy text chunks:\n{joined_docs}"

        ai_msg = self.llm_service.invoke(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )

        content = getattr(ai_msg, "content", str(ai_msg))
        state["policy_summary"] = content
        return state
