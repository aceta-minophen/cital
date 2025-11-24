from models import ChatState
from langchain_core.messages import HumanMessage

class SupervisorNode:
    """Supervisor agent for query routing and context aggregation"""

    def __init__(self, db_node, rag_node):
        self.db_node = db_node
        self.rag_node = rag_node

    def __call__(self, state: ChatState) -> dict:
        user_message = next((m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None)
        if not user_message:
            return {"supervisor_contexts": []}

        query = user_message.content.lower()
        contexts = []

        # Naive intent detection (replace with classifier if you wish)
        wants_db = any(w in query for w in [
            "my leave", "how many leaves do i have", "my balance", "my remaining leave", "leaves left", "show my leaves"
        ])
        wants_policy = any(w in query for w in [
            "policy", "company leave", "holiday", "carry forward", "as per policy", "vacation policy"
        ])

        # DB node
        db_ctx = self.db_node(state) if wants_db else {}
        if db_ctx and db_ctx.get("retrieved_context"):
            contexts.append(("database", db_ctx["retrieved_context"]))

        # RAG node
        rag_ctx = self.rag_node(state) if wants_policy or not contexts else {}
        if rag_ctx and rag_ctx.get("retrieved_context"):
            contexts.append(("rag", rag_ctx["retrieved_context"]))

        return {"supervisor_contexts": contexts}
