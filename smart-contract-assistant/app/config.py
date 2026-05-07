import os
from pydantic import BaseModel

class Config(BaseModel):
    # Chunking Configuration
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    
    # Vector Store
    CHROMA_PERSIST_DIR: str = os.path.join(os.path.dirname(os.path.dirname(__file__)), "chroma_db")
    
    # Embeddings & LLM
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    LLM_MODEL: str = "gemini-2.5-flash"
    TEMPERATURE: float = 0.0
    
    # Retrieval
    TOP_K: int = 4

config = Config()

# Create directory if it doesn't exist
os.makedirs(config.CHROMA_PERSIST_DIR, exist_ok=True)
