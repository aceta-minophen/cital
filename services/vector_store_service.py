"""Vector store service for document retrieval using ChromaDB"""
from langchain_chroma import Chroma
from config import settings
from services.embedding_service import EmbeddingService
from utils.document_loader import DocumentProcessor
import os
import shutil
import time
import gc

class VectorStoreService:
    """Manages vector store operations using ChromaDB"""
    
    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.vector_store = None
        self.initialized = False
        self._client = None  # Track the underlying client
    
    def initialize(self):
        """Initialize or load ChromaDB vector store"""
        try:
            # Check if vector store already exists
            if self._vector_store_exists():
                print("\n[Loading existing ChromaDB vector store...]")
                self._load_vector_store()
            else:
                print("\n[Initializing ChromaDB vector store for the first time...]")
                self._create_and_populate_vector_store()
            
            self.initialized = True
            print("[ChromaDB vector store ready!]")
            
        except Exception as e:
            print(f"[Error initializing vector store: {e}]")
            import traceback
            print(f"[Traceback: {traceback.format_exc()}]")
            raise
    
    def _vector_store_exists(self) -> bool:
        """Check if ChromaDB vector store directory exists and has data"""
        chroma_path = settings.CHROMA_PERSIST_DIR
        if not os.path.exists(chroma_path):
            return False
        
        # Check if directory has ChromaDB files
        try:
            chroma_files = os.listdir(chroma_path)
            # Check if it has actual data files
            has_data = any(f.endswith('.sqlite3') or f.endswith('.parquet') for f in chroma_files)
            return has_data
        except Exception:
            return False
    
    def _load_vector_store(self):
        """Load existing ChromaDB vector store from disk"""
        self.vector_store = Chroma(
            collection_name=settings.COLLECTION_NAME,
            embedding_function=self.embedding_service.get_embeddings(),
            persist_directory=settings.CHROMA_PERSIST_DIR
        )
        
        # Store reference to client
        self._client = self.vector_store._client
        
        # Get collection info
        collection = self.vector_store._collection
        count = collection.count()
        print(f"[Loaded ChromaDB with {count} documents from {settings.CHROMA_PERSIST_DIR}]")
    
    def _create_and_populate_vector_store(self):
        """Create ChromaDB vector store and populate with documents"""
        # Load and chunk documents
        doc_processor = DocumentProcessor()
        chunks = doc_processor.load_and_chunk_pdf(settings.PDF_PATH)
        
        if not chunks:
            raise ValueError("No chunks created from PDF")
        
        # Create ChromaDB vector store from documents
        print(f"[Creating embeddings and building ChromaDB index...]")
        print(f"[Processing {len(chunks)} chunks...]")
        
        # Ensure directory exists
        os.makedirs(settings.CHROMA_PERSIST_DIR, exist_ok=True)
        
        # Create vector store with persistence
        self.vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=self.embedding_service.get_embeddings(),
            collection_name=settings.COLLECTION_NAME,
            persist_directory=settings.CHROMA_PERSIST_DIR
        )
        
        # Store reference to client
        self._client = self.vector_store._client
        
        print(f"[ChromaDB index created with {len(chunks)} documents]")
        print(f"[Vector store persisted to {settings.CHROMA_PERSIST_DIR}]")
    
    def _close_connections(self):
        """Properly close all ChromaDB connections"""
        print("[Closing ChromaDB connections...]")
        
        try:
            # Clear the client reference
            if self._client:
                # ChromaDB doesn't have an explicit close, but we can clear references
                self._client = None
            
            # Clear the vector store
            if self.vector_store:
                # Clear internal references
                self.vector_store = None
            
            # Force garbage collection to close file handles
            gc.collect()
            
            # Give the system time to release file handles
            time.sleep(1)
            
            print("[Connections closed]")
        except Exception as e:
            print(f"[Warning during connection close: {e}]")
    
    def search(self, query: str, k: int = None) -> list:
        """
        Search for relevant documents using ChromaDB
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of relevant documents
        """
        if not self.initialized:
            raise RuntimeError("Vector store not initialized")
        
        if k is None:
            k = settings.TOP_K_RETRIEVAL
        
        try:
            docs = self.vector_store.similarity_search(query, k=k)
            return docs
        except Exception as e:
            print(f"[Search error: {e}]")
            return []
    
    def add_documents(self, documents):
        """
        Add new documents to the vector store
        
        Args:
            documents: List of documents to add
        """
        if not self.initialized:
            raise RuntimeError("Vector store not initialized")
        
        try:
            self.vector_store.add_documents(documents)
            print(f"[Added {len(documents)} documents to ChromaDB]")
        except Exception as e:
            print(f"[Error adding documents: {e}]")
            raise
    
    def delete_vector_store(self):
        """Delete the vector store (for reset) - FIXED VERSION"""
        print("[Preparing to delete vector store...]")
        
        # CRITICAL: Close all connections first
        self._close_connections()
        
        # Mark as not initialized
        self.initialized = False
        
        # Now safe to remove directory
        if os.path.exists(settings.CHROMA_PERSIST_DIR):
            try:
                print(f"[Removing directory: {settings.CHROMA_PERSIST_DIR}]")
                shutil.rmtree(settings.CHROMA_PERSIST_DIR)
                time.sleep(10)  # Give time for OS to release handles
                print(f"[Deleted ChromaDB at {settings.CHROMA_PERSIST_DIR}]")
                
            except Exception as e:
                print(f"[Error deleting directory: {e}]")
                # Try alternative method
                import subprocess
                try:
                    subprocess.run(['rm', '-rf', settings.CHROMA_PERSIST_DIR], check=True)
                    print("[Deleted using system command]")
                except Exception as e2:
                    print(f"[Could not delete: {e2}]")
                    raise
    
    def get_collection_stats(self):
        """Get statistics about the collection"""
        if not self.initialized:
            return None
        
        try:
            collection = self.vector_store._collection
            return {
                "count": collection.count(),
                "name": collection.name,
            }
        except Exception as e:
            print(f"[Error getting stats: {e}]")
            return None
