# nodes/retrieval_node.py
from typing import Any, Dict, List

from models import ChatState
from services.vector_store_service import VectorStoreService


class RetrievalNode:
    """
    Node that retrieves relevant leave policy chunks from the vector store.

    Reads:
      - state["messages"] (to get the latest user question)
      - optionally state["intent"] (can be used to tweak behavior if you want)

    Writes:
      - state["policy_docs"]: list of raw text chunks
      - state["policy_docs_metadata"]: list of metadata dicts (optional, for debugging)
    """

    def __init__(self, vector_store_service: VectorStoreService) -> None:
        self.vs = vector_store_service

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
        query = self._extract_user_text(state)
        if not query:
            state["policy_docs"] = []
            state["policy_docs_metadata"] = []
            return state

        docs = self.vs.similarity_search(query, k=4)

        state["policy_docs"] = [d.page_content for d in docs]
        state["policy_docs_metadata"] = [d.metadata for d in docs]

        return state
