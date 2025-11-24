# chat_workflow.py (simplified)
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from models import ChatState
from services.llm_service import LLMService
from services.vector_store_service import VectorStoreService
from services.database_service import DatabaseService
from nodes.database_node import DatabaseNode
from nodes.retrieval_node import RetrievalNode
from nodes.summarization_node import SummarizationNode
from nodes.chatbot_node import ChatbotNode
from nodes.supervisor_node import SupervisorNode


class ChatWorkflow:
    """Manages the LangGraph workflow"""
    
    def __init__(self):
        # Initialize services
        self.llm_service = LLMService()
        self.vector_store_service = VectorStoreService(
            pdf_path="Leave-and-Holiday-Policy.pdf"  # or whatever you use
        )
        self.database_service = DatabaseService()
        
        # Initialize vector store
        self.vector_store_service.initialize()
        
        # Initialize nodes
        self.database_node = DatabaseNode(self.database_service)
        self.retrieval_node = RetrievalNode(self.vector_store_service)
        self.summarization_node = SummarizationNode(self.llm_service)
        self.chatbot_node = ChatbotNode(self.llm_service)

        # ⬇️ IMPORTANT: llm_service is the *first* arg
        self.supervisor_node = SupervisorNode(
            self.llm_service,
            self.database_node,
            self.retrieval_node,
            self.summarization_node,
        )
        
        # Build graph
        self.app = self._build_graph()
    
    def _build_graph(self):
        workflow = StateGraph(ChatState)
        workflow.add_node("supervisor", self.supervisor_node)
        workflow.add_node("chatbot", self.chatbot_node)

        workflow.add_edge(START, "supervisor")
        workflow.add_edge("supervisor", "chatbot")
        workflow.add_edge("chatbot", END)

        memory = MemorySaver()
        return workflow.compile(checkpointer=memory)

    def get_app(self):
        return self.app
    
    def reset_vector_store(self):
        self.vector_store_service.delete_vector_store()
        self.vector_store_service.initialize()
        self.retrieval_node = RetrievalNode(self.vector_store_service)
