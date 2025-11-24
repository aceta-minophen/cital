"""Document loading and processing utilities"""
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import settings

class DocumentProcessor:
    """Handles document loading and chunking"""
    
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            length_function=len
        )
    
    def load_and_chunk_pdf(self, pdf_path: str):
        """
        Load PDF and split into chunks
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            List of document chunks
        """
        print(f"[Loading PDF: {pdf_path}]")
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        print(f"[Loaded {len(documents)} pages]")
        
        chunks = self.text_splitter.split_documents(documents)
        print(f"[Created {len(chunks)} chunks]")
        
        return chunks
