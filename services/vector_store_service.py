# services/vector_store_service.py
from typing import List, Optional
import os
import shutil

from langchain_ollama import OllamaEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import settings


class VectorStoreService:
    """
    Manages the vector store for leave policy documents.

    - Loads a leave policy PDF
    - Splits it into chunks
    - Creates embeddings using OllamaEmbeddings
    - Stores them in a ChromaDB persistent directory
    """

    def __init__(
        self,
        pdf_path: str = "Leave-and-Holiday-Policy.pdf",
        persist_directory: str = "./chroma_leave_policy",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> None:
        self.pdf_path = pdf_path
        self.persist_directory = persist_directory
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Use a dedicated embedding model if you have one; otherwise reuse MODEL_NAME
        embed_model_name = getattr(settings, "EMBED_MODEL_NAME", settings.MODEL_NAME)
        self.embeddings = OllamaEmbeddings(model=embed_model_name)

        self.vectorstore: Optional[Chroma] = None

    # ---------- lifecycle ---------- #

    def initialize(self) -> None:
        """
        Initialize or load the Chroma vector store.
        If the persist_directory exists and is non-empty, loads it.
        Otherwise, creates a new index from the PDF.
        """
        os.makedirs(self.persist_directory, exist_ok=True)
        has_index = bool(os.listdir(self.persist_directory))

        if has_index:
            print(f"[VectorStoreService] Loading existing Chroma index from {self.persist_directory}")
            self.vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings,
            )
            return

        # No existing index -> build from PDF
        print(f"[VectorStoreService] Building new Chroma index from PDF: {self.pdf_path}")
        if not os.path.exists(self.pdf_path):
            raise FileNotFoundError(
                f"Leave policy PDF not found at {self.pdf_path}. "
                "Please place your policy document there or configure the path."
            )

        loader = PyPDFLoader(self.pdf_path)
        docs = loader.load()

        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        split_docs = splitter.split_documents(docs)

        self.vectorstore = Chroma.from_documents(
            documents=split_docs,
            embedding=self.embeddings,
            persist_directory=self.persist_directory,
        )
        print("[VectorStoreService] Chroma index built and persisted.")

    def delete_vector_store(self) -> None:
        """Delete the Chroma persistence directory to reset the index."""
        if os.path.exists(self.persist_directory):
            shutil.rmtree(self.persist_directory)
            print(f"[VectorStoreService] Deleted vector store at {self.persist_directory}")
        self.vectorstore = None

    # ---------- query ---------- #

    def similarity_search(self, query: str, k: int = 4):
        """
        Run a similarity search over the policy documents.
        Returns a list of Document objects (LangChain docs).
        """
        if self.vectorstore is None:
            raise RuntimeError("Vector store not initialized. Call initialize() first.")

        return self.vectorstore.similarity_search(query, k=k)
