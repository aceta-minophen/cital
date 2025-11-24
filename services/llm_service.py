"""LLM service for text generation"""
from langchain_ollama import ChatOllama
from config import settings

class LLMService:
    """Wrapper for LLM operations"""
    
    def __init__(self):
        self.llm = ChatOllama(
            model=settings.MODEL_NAME,
            temperature=settings.LLM_TEMPERATURE
        )
    
    def invoke(self, messages):
        """Generate response from messages"""
        return self.llm.invoke(messages)
    
    def get_llm(self):
        """Get the underlying LLM instance"""
        return self.llm
