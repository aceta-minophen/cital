"""Summarization node for memory management"""
from models import ChatState
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from config import settings

class SummarizationNode:
    """Handles conversation summarization"""
    
    def __init__(self, llm_service):
        self.llm = llm_service
    
    def __call__(self, state: ChatState) -> dict:
        """
        Summarize conversation if threshold exceeded
        
        Args:
            state: Current chat state
            
        Returns:
            Updated state with summarized messages
        """
        messages = list(state["messages"])
        current_summary = state.get("summary", "")
        
        # Separate system and conversation messages
        system_msgs = [m for m in messages if isinstance(m, SystemMessage)]
        conversation_msgs = [m for m in messages if not isinstance(m, SystemMessage)]
        
        # Check if summarization needed
        if len(conversation_msgs) <= settings.SUMMARIZATION_THRESHOLD:
            return {}
        
        # Split messages
        messages_to_summarize = conversation_msgs[:-settings.KEEP_RECENT_MESSAGES]
        recent_messages = conversation_msgs[-settings.KEEP_RECENT_MESSAGES:]
        
        # Format conversation for summarization
        conversation_text = "\n".join([
            f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
            for m in messages_to_summarize
        ])
        
        # Create prompt
        if current_summary:
            prompt = self._create_incremental_summary_prompt(current_summary, conversation_text)
        else:
            prompt = self._create_initial_summary_prompt(conversation_text)
        
        # Generate summary
        print("\n[Summarizing conversation history...]")
        summary_response = self.llm.invoke(prompt)
        new_summary = summary_response.content
        
        # Create system message with summary
        summary_system_msg = SystemMessage(
            content=f"Previous conversation summary: {new_summary}"
        )
        
        new_messages = [summary_system_msg] + recent_messages
        
        print(f"[Reduced from {len(messages)} to {len(new_messages)} messages]")
        
        return {
            "messages": new_messages,
            "summary": new_summary
        }
    
    def _create_initial_summary_prompt(self, conversation_text: str) -> str:
        """Create prompt for initial summarization"""
        return f"""Summarize the following conversation concisely. Focus on key information, user preferences, and important context:

{conversation_text}

Summary:"""
    
    def _create_incremental_summary_prompt(self, current_summary: str, new_conversation: str) -> str:
        """Create prompt for incremental summarization"""
        return f"""You are summarizing an ongoing conversation. Here is the summary so far:

Previous Summary: {current_summary}

New conversation to add to summary:
{new_conversation}

Provide a concise, comprehensive summary that combines the previous summary with the new conversation. Focus on key information, user preferences, and important context.

Combined Summary:"""
