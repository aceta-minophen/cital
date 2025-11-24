# nodes/supervisor_node.py
from typing import Any

from models import ChatState
from models.routing import LeaveQueryRouting
from services.llm_service import LLMService
from . import RetrievalNode, SummarizationNode, DatabaseNode


class SupervisorNode:
    """
    First node in the graph.

    1. Uses LLMService to classify the user query into leave-related intents.
    2. Based on the routing decision:
       - Optionally calls RetrievalNode + SummarizationNode to fetch/summarise leave policies.
       - Optionally calls DatabaseNode to fetch employee-specific info.
    3. Annotates the state with intent and tool usage so ChatbotNode can craft a good answer.
    """

    def __init__(
        self,
        llm_service: LLMService,
        database_node: DatabaseNode,
        retrieval_node: RetrievalNode,
        summarization_node: SummarizationNode,
    ) -> None:
        self.llm_service = llm_service
        self.database_node = database_node
        self.retrieval_node = retrieval_node
        self.summarization_node = summarization_node

    # -------- helpers -------- #

    @staticmethod
    def _extract_user_text(state: ChatState) -> str:
        """
        Get the latest user message text from the state.
        Works with dict-style or LangChain message objects.
        """
        messages = state.get("messages", [])
        if not messages:
            return ""

        last_msg = messages[-1]

        # LangChain-style
        if hasattr(last_msg, "content"):
            return last_msg.content

        # Dict-style: {"role": "user", "content": "..."}
        if isinstance(last_msg, dict) and "content" in last_msg:
            return last_msg["content"]

        return str(last_msg)

    # -------- main entrypoint for LangGraph -------- #

    def __call__(self, state: ChatState) -> ChatState:
        user_text = self._extract_user_text(state)
        print(f"[Supervisor] user_text: {user_text}")   # TEMP DEBUG

        routing: LeaveQueryRouting = self.llm_service.classify_leave_query(user_text)
        print(f"[Supervisor] routing: {routing}")       # TEMP DEBUG
        # Store routing decision in state
        state["intent"] = routing.intent
        state["needs_policy_lookup"] = routing.needs_policy_lookup
        state["needs_employee_lookup"] = routing.needs_employee_lookup
        state["routing_reasoning"] = routing.reasoning

        # 1) Policy / leave rules lookup
        if routing.needs_policy_lookup:
            state = self.retrieval_node(state)      # e.g. fills state["policy_docs"]
            state = self.summarization_node(state)  # e.g. fills state["policy_summary"]

        # 2) Employee-specific data
        if routing.needs_employee_lookup:
            state = self.database_node(state)       # e.g. fills state["employee_profile"], state["leave_balances"]

        return state
