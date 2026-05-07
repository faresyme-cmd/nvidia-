import os
import sys
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langserve import add_routes
import uvicorn
from dotenv import load_dotenv

from .ingestion import ingest_file
from .vector_store import add_documents_to_store
from .retrieval import create_qa_chain

# 1. Load environment variables (like OPENAI_API_KEY)
load_dotenv()

# 2. Initialize FastAPI App
app = FastAPI(
    title="Smart Contract Q&A API",
    version="1.0",
    description="A RAG-based API for analyzing and chatting with Smart Contracts",
)

# 3. Configure CORS (Required for Gradio/Frontend to connect)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure temp directory exists for uploads
UPLOAD_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "temp_uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# 4. Endpoints
@app.get("/")
async def redirect_to_docs():
    return {"message": "Smart Contract Assistant API is running. Go to /docs for Swagger UI."}

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Uploads a PDF or DOCX file, parses it, chunks it, and adds the chunks to the Vector Store.
    """
    if not file.filename.endswith((".pdf", ".docx")):
        raise HTTPException(status_code=400, detail="Only PDF and DOCX files are supported.")
    
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    
    try:
        # Save file temporarily
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Ingestion pipeline
        chunks = ingest_file(file_path)
        
        # Vector store pipeline
        add_documents_to_store(chunks)
        
        return {
            "info": f"Successfully processed '{file.filename}'.",
            "chunks_added": len(chunks)
        }
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Clean up the temporary file
        if os.path.exists(file_path):
            os.remove(file_path)

# 5. LangServe Routes
# Create the chain instance
try:
    chain = create_qa_chain()
    add_routes(
        app,
        chain,
        path="/chat",
    )
except Exception as e:
    print(f"Warning: Could not initialize QA chain (Did you set OPENAI_API_KEY?): {e}")

# 6. Entry point to run the server
if __name__ == "__main__":
    # Run on localhost:8000
    uvicorn.run(app, host="0.0.0.0", port=8000)