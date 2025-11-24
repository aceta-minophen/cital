# quick_test_policy_question.py
from services.llm_service import LLMService
from services.vector_store_service import VectorStoreService
from services.database_service import DatabaseService
from nodes.database_node import DatabaseNode
from nodes.retrieval_node import RetrievalNode
from nodes.summarization_node import SummarizationNode
from nodes.chatbot_node import ChatbotNode
from nodes.supervisor_node import SupervisorNode


if __name__ == "__main__":
    llm_service = LLMService()
    vs_service = VectorStoreService()
    db_service = DatabaseService()

    vs_service.initialize()

    db_node = DatabaseNode(db_service)
    retrieval_node = RetrievalNode(vs_service)
    summarization_node = SummarizationNode(llm_service)
    supervisor = SupervisorNode(llm_service, db_node, retrieval_node, summarization_node)
    chatbot = ChatbotNode(llm_service)

    state = {
        # For pure policy question, employee_id is optional
        "messages": [
            {"role": "user", "content": "What is the maternity leave policy?"}
        ]
    }

    state = supervisor(state)  # should do policy lookup + summarization, no DB
    state = chatbot(state)

    print("Intent:", state.get("intent"))
    print("needs_policy_lookup:", state.get("needs_policy_lookup"))
    print("needs_employee_lookup:", state.get("needs_employee_lookup"))
    print("Policy summary:", state.get("policy_summary")[:400], "...")
    print("Assistant reply:", state.get("last_answer"))
