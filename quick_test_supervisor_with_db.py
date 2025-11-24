# quick_test_full.py
from services.llm_service import LLMService
from services.database_service import DatabaseService
from nodes.supervisor_node import SupervisorNode
from nodes.database_node import DatabaseNode
from nodes.chatbot_node import ChatbotNode


class DummyRetrievalNode:
    def __call__(self, state):
        state["policy_docs"] = [
            "Sick leave: up to 10 days per year.",
            "Casual leave: up to 12 days per year.",
        ]
        return state


class DummySummarizationNode:
    def __init__(self, llm_service: LLMService) -> None:
        self.llm_service = llm_service

    def __call__(self, state):
        docs = state.get("policy_docs", [])
        state["policy_summary"] = " ".join(docs)
        return state


if __name__ == "__main__":
    llm_service = LLMService()
    db_service = DatabaseService()

    db_node = DatabaseNode(db_service)
    retrieval_node = DummyRetrievalNode()
    summarization_node = DummySummarizationNode(llm_service)
    supervisor = SupervisorNode(llm_service, db_node, retrieval_node, summarization_node)
    chatbot = ChatbotNode(llm_service)

    state = {
        "employee_id": "EMP001",
        "messages": [
            {"role": "user", "content": "How many sick leaves do I have left?"}
        ],
    }

    state = supervisor(state)
    state = chatbot(state)

    print("Intent:", state.get("intent"))
    print("Assistant reply:", state.get("last_answer"))
