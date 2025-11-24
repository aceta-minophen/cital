"""Chatbot node for response generation"""
from models import ChatState
from langchain_core.messages import SystemMessage

class ChatbotNode:
    """Handles response generation with RAG and database data"""
    
    def __init__(self, llm_service):
        self.llm = llm_service
    
    def __call__(self, state: ChatState) -> dict:
        """
        Generate response using retrieved context (database or documents)
        
        Args:
            state: Current chat state
            
        Returns:
            Updated state with AI response
        """
        messages = state["messages"]
        retrieved_context = state.get("retrieved_context", "")
        
        if retrieved_context:
            # Inject context into conversation
            messages_with_context = self._inject_context(messages, retrieved_context)
            response = self.llm.invoke(messages_with_context)
        else:
            # Normal conversation without context
            response = self.llm.invoke(messages)
        
        return {"messages": [response]}
    
    def _inject_context(self, messages, context: str) -> list:
        """Inject retrieved context into messages with improved prompt"""
        
        # Detect if this is database context or document context
        is_database_context = "=== Employee Information ===" in context or "=== Leave Balance" in context
        
        if is_database_context:
            context_msg = SystemMessage(
                content=f"""You are a helpful HR assistant with access to the employee's personal leave data.

IMPORTANT INSTRUCTIONS:
1. Use the EXACT information from the employee database below
2. Include SPECIFIC NUMBERS for leave balances
3. Be conversational and helpful
4. If asked about leave policies (not personal data), acknowledge you can help with that too

EMPLOYEE LEAVE DATA:
{context}

Answer the user's question about their leave information using the data above."""
            )
        else:
            context_msg = SystemMessage(
                content=f"""You are a helpful HR assistant answering questions about the company's leave policy.

IMPORTANT INSTRUCTIONS:
1. Use the EXACT information from the retrieved documents below
2. Include SPECIFIC NUMBERS, dates, and details from the policy
3. DO NOT use placeholders like [X] - use the actual numbers from the documents
4. Quote the policy directly when appropriate
5. If the documents don't contain the answer, clearly say "I don't see this information in the policy"

RETRIEVED LEAVE POLICY INFORMATION:
{context}

Answer the user's question accurately using the above information. Be specific and include exact numbers."""
            )
        
        messages_with_context = list(messages)
        messages_with_context.insert(-1, context_msg)
        
        return messages_with_context
