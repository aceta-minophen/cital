"""Embedding service for text embeddings"""
from langchain_ollama import OllamaEmbeddings
from config import settings

class EmbeddingService:
    """Wrapper for embedding operations"""
    
    def __init__(self):
        self.embeddings = OllamaEmbeddings(
            model=settings.EMBEDDING_MODEL
        )
    
    def embed_query(self, text: str):
        """Embed a single query"""
        return self.embeddings.embed_query(text)
    
    def embed_documents(self, texts: list[str]):
        """Embed multiple documents"""
        return self.embeddings.embed_documents(texts)
    
    def get_embeddings(self):
        """Get the underlying embeddings instance"""
        return self.embeddings
