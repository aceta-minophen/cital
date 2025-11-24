"""Retrieval node for RAG"""
from models import ChatState
from langchain_core.messages import HumanMessage
from config import settings

class RetrievalNode:
    """Handles document retrieval from vector store"""
    
    def __init__(self, vector_store_service):
        self.vector_store = vector_store_service
    
    def __call__(self, state: ChatState) -> dict:
        """
        Retrieve relevant context from vector store
        
        Args:
            state: Current chat state
            
        Returns:
            Updated state with retrieved context
        """
        messages = state["messages"]
        
        # Get the latest user message
        user_messages = [m for m in messages if isinstance(m, HumanMessage)]
        if not user_messages:
            return {}
        
        query = user_messages[-1].content
        
        # Retrieve relevant documents (without scores for now due to ChromaDB warning)
        docs = self.vector_store.search(query, k=settings.TOP_K_RETRIEVAL)
        
        if docs:
            # Format context with more detail
            context_parts = []
            for i, doc in enumerate(docs):
                # Include metadata if available
                metadata = doc.metadata if hasattr(doc, 'metadata') else {}
                page_info = f"Page {metadata.get('page', '?')}" if metadata else ""
                
                context_parts.append(
                    f"=== Document {i+1} {page_info} ===\n{doc.page_content}"
                )
            
            context = "\n\n".join(context_parts)
            
            print(f"[Retrieved {len(docs)} relevant documents]")
            
            return {"retrieved_context": context}
        else:
            print("[No relevant documents found]")
            return {"retrieved_context": ""}
