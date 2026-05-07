import os
from typing import List
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from .config import config

def get_embeddings():
    """Returns the embedding model."""
    return HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)

def get_vector_store() -> Chroma:
    """Returns the Chroma vector store instance."""
    return Chroma(
        persist_directory=config.CHROMA_PERSIST_DIR,
        embedding_function=get_embeddings()
    )

def add_documents_to_store(chunks: List[Document]):
    """Adds chunked documents to the Chroma vector store."""
    vector_store = get_vector_store()
    vector_store.add_documents(chunks)
    
def get_retriever():
    """Returns the configured retriever for semantic search."""
    vector_store = get_vector_store()
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": config.TOP_K}
    )
