"""LangGraph workflow definition"""
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from models import ChatState
from nodes import RetrievalNode, SummarizationNode, ChatbotNode, DatabaseNode
from services import LLMService, VectorStoreService, DatabaseService

class ChatWorkflow:
    """Manages the LangGraph workflow"""
    
    def __init__(self):
        # Initialize services
        self.llm_service = LLMService()
        self.vector_store_service = VectorStoreService()
        self.database_service = DatabaseService()
        
        # Initialize vector store
        self.vector_store_service.initialize()
        
        # Initialize nodes
        self.database_node = DatabaseNode(self.database_service)
        self.retrieval_node = RetrievalNode(self.vector_store_service)
        self.summarization_node = SummarizationNode(self.llm_service)
        self.chatbot_node = ChatbotNode(self.llm_service)
        
        # Build graph
        self.app = self._build_graph()
    
    def _build_graph(self):
        """Build the LangGraph workflow with database node and conditional routing"""
        workflow = StateGraph(ChatState)
        
        # Add nodes
        workflow.add_node("database", self.database_node)
        workflow.add_node("retrieve", self.retrieval_node)
        workflow.add_node("summarize", self.summarization_node)
        workflow.add_node("chatbot", self.chatbot_node)
        
        # Set entry
        workflow.add_edge(START, "database")
        
        # Conditional route! If DB answered, skip to summarize; else, retrieve
        def should_retrieve(state: ChatState) -> str:
            # If 'retrieved_context' is not populated, go to 'retrieve' node
            if not state.get("retrieved_context"):
                return "retrieve"
            else:
                return "summarize"
        
        workflow.add_conditional_edges(
            "database",
            should_retrieve,
            {
                "retrieve": "retrieve",
                "summarize": "summarize"
            }
        )
        workflow.add_edge("retrieve", "summarize")
        workflow.add_edge("summarize", "chatbot")
        workflow.add_edge("chatbot", END)
        
        memory = MemorySaver()
        return workflow.compile(checkpointer=memory)

    
    def get_app(self):
        """Get the compiled graph"""
        return self.app
    
    def reset_vector_store(self):
        """Reset the vector store and rebuild"""
        self.vector_store_service.delete_vector_store()
        self.vector_store_service.initialize()
        self.retrieval_node = RetrievalNode(self.vector_store_service)
