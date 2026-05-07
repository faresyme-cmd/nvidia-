# Smart Contract Summary & Q&A Assistant

A production-ready **Retrieval-Augmented Generation (RAG)** pipeline designed to ingest, process, and analyze long smart contract documents (PDF and DOCX). This application allows users to upload their documents and interact with them via a conversational assistant, which provides accurate, context-aware answers accompanied by strict source citations.

## Features
- **Document Ingestion**: Seamlessly upload and parse `.pdf` and `.docx` files.
- **Local Embeddings**: Utilizes HuggingFace `all-MiniLM-L6-v2` local sentence transformers to completely bypass API safety filters and quota limits during the embedding phase.
- **Persistent Vector Store**: Uses `ChromaDB` for fast, persistent, and local similarity search.
- **State-of-the-Art LLM**: Powered by Google's `gemini-2.5-flash` model for high-quality conversational responses.
- **Source Citations**: The assistant strictly grounds its answers in the provided context and returns exact source metadata (filename and page number).
- **Microservice Architecture**: Exposes the RAG pipeline as REST APIs via FastAPI and LangServe.
- **Interactive UI**: A user-friendly Gradio interface featuring dedicated tabs for uploading documents and chatting.

## Project Structure
```text
smart-contract-assistant/
├── app/
│   ├── __init__.py
│   ├── config.py           # Core configuration schemas (chunk sizes, models)
│   ├── ingestion.py        # PDF & DOCX parsing and text chunking
│   ├── retrieval.py        # LangChain LCEL RAG pipeline with citation grounding
│   ├── server.py           # FastAPI server & LangServe routes
│   └── vector_store.py     # ChromaDB and HuggingFace Embeddings initialization
├── ui/
│   └── gradio_app.py       # Frontend Gradio application
├── chroma_db/              # Local persistent vector database (Auto-generated)
├── temp_uploads/           # Temporary directory for uploaded files (Auto-generated)
├── .env                    # Environment variables (API Keys)
└── requirements.txt        # Project dependencies
```

## Prerequisites

- **Python 3.9+**
- A valid **Google Gemini API Key**.

## Installation

1. **Clone or Navigate to the project directory:**
   ```bash
   cd smart-contract-assistant
   ```

2. **Create a virtual environment (Optional but recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   pip install langchain-google-genai langchain-huggingface sentence-transformers torch
   ```

4. **Configure Environment Variables:**
   Create a `.env` file in the root directory and add your Google API key:
   ```env
   GOOGLE_API_KEY=your_gemini_api_key_here
   ```

## Running the Application

This project operates using a split architecture (Backend API + Frontend UI).

### 1. Start the Backend Server (FastAPI)
Open a terminal and run:
```bash
python -m app.server
```
*The server will start on `http://localhost:8000`. You can access the automatic API documentation at `http://localhost:8000/docs`.*

### 2. Start the Frontend Interface (Gradio)
Open a **new** terminal window and run:
```bash
python -m ui.gradio_app
```
*The Gradio UI will launch and typically be accessible at `http://localhost:7860`. Check the terminal output for your local link.*

## Usage Workflow

1. **Upload**: Navigate to the "Upload Document" tab in the Gradio UI. Select your Smart Contract (`.pdf` or `.docx`) and click **Process Document**. Wait for the success message.
2. **Chat**: Switch to the "Chat with Assistant" tab. Ask complex questions about the contract (e.g., "What are the termination clauses?", "What is the governing law?").
3. **Verify Citations**: Observe the citations appended to the assistant's responses `[Source: document.pdf, Page: X]` to manually verify the information.

## Troubleshooting
- **Port 8000 already in use**: Ensure you don't have multiple instances of the backend server running simultaneously. Use `taskkill` (Windows) or `kill` (Linux/Mac) to terminate old processes.
- **Missing HuggingFace Models**: The first time you upload a document, the backend will download the local embedding model (`all-MiniLM-L6-v2`) which is about ~100MB. This might take a few seconds depending on your internet connection.
