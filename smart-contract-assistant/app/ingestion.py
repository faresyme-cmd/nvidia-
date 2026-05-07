import os
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import fitz  # PyMuPDF
import docx
from .config import config

def parse_pdf(file_path: str) -> List[Document]:
    """Extracts text from a PDF file page by page."""
    documents = []
    doc = fitz.open(file_path)
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text()
        if text.strip():
            documents.append(
                Document(
                    page_content=text,
                    metadata={"source": os.path.basename(file_path), "page": page_num + 1}
                )
            )
    return documents

def parse_docx(file_path: str) -> List[Document]:
    """Extracts text from a DOCX file paragraph by paragraph."""
    documents = []
    doc = docx.Document(file_path)
    
    # Grouping paragraphs into pseudo-pages for chunking, or just raw paragraphs
    # Here we treat the entire document as a single page or group by chunks roughly
    full_text = []
    for para in doc.paragraphs:
        if para.text.strip():
            full_text.append(para.text)
            
    # For simplicity, docx has no page numbers natively, so we use section/para metadata or just "1"
    content = "\n".join(full_text)
    if content.strip():
        documents.append(
            Document(
                page_content=content,
                metadata={"source": os.path.basename(file_path), "page": 1}
            )
        )
    return documents

def ingest_file(file_path: str) -> List[Document]:
    """Loads a file and splits it into chunks."""
    ext = os.path.splitext(file_path)[1].lower()
    
    if ext == ".pdf":
        raw_docs = parse_pdf(file_path)
    elif ext == ".docx":
        raw_docs = parse_docx(file_path)
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    # Chunking
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    
    chunks = text_splitter.split_documents(raw_docs)
    return chunks
