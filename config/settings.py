"""Configuration settings for the RAG chatbot"""
import os

class Settings:
    # LLM Configuration
    MODEL_NAME = "deepseek-r1:14b"
    EMBEDDING_MODEL = "deepseek-r1:14b"
    LLM_TEMPERATURE = 0.1  # Lower temperature for more factual responses
    
    # Vector Store Configuration
    VECTOR_STORE_TYPE = "chroma"
    CHROMA_PERSIST_DIR = "./chroma_db"
    COLLECTION_NAME = "leave_policy"
    
    # Document Processing - IMPROVED
    PDF_PATH = "Leave-and-Holiday-Policy.pdf"
    CHUNK_SIZE = 1000  # Increased for better context
    CHUNK_OVERLAP = 200  # Increased overlap
    
    # Retrieval Configuration
    TOP_K_RETRIEVAL = 5  # Retrieve more documents
    
    # Memory Management
    SUMMARIZATION_THRESHOLD = 10
    KEEP_RECENT_MESSAGES = 4
    
    # Session Configuration
    DEFAULT_THREAD_ID = "user_session_1"
    
    # Environment
    LANGCHAIN_TRACING = os.getenv("LANGCHAIN_TRACING_V2", "false")

settings = Settings()
