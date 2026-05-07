import gradio as gr
import requests
import os
from langserve import RemoteRunnable

API_URL = "http://localhost:8000"

def upload_file(file):
    if file is None:
        return "No file selected."
    
    try:
        # Send file to FastAPI backend
        with open(file.name, "rb") as f:
            response = requests.post(f"{API_URL}/upload", files={"file": (os.path.basename(file.name), f)})
            
        if response.status_code == 200:
            data = response.json()
            return f"Success: {data.get('info')} (Chunks added: {data.get('chunks_added')})"
        return f"Error: {response.text}"
    except Exception as e:
        return f"Connection Error: Is the FastAPI server running? Details: {str(e)}"

def chat_interface(message, history):
    try:
        # Connect to LangServe /chat endpoint
        chain = RemoteRunnable(f"{API_URL}/chat")
        
        # Format chat history for LangChain
        # Gradio provides history as a list of lists: [[user_msg, ai_msg], ...]
        formatted_history = []
        for user_msg, ai_msg in history:
            formatted_history.extend([
                ("human", user_msg),
                ("ai", ai_msg)
            ])
            
        # Invoke the chain
        response = chain.invoke({
            "input": message,
            "chat_history": formatted_history
        })
        
        # Extract the answer
        answer = response.get("answer", "No answer found.")
        
        # We can also look at context/sources if needed, but our prompt instructs the LLM
        # to include citations directly in the answer string.
        
        return answer
        
    except Exception as e:
        return f"Error communicating with backend: {str(e)}"

with gr.Blocks(title="Smart Contract Assistant", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 📜 Smart Contract Summary & Q&A Assistant")
    
    with gr.Tabs():
        with gr.TabItem("Upload Document"):
            gr.Markdown("### Upload a PDF or DOCX Smart Contract")
            file_input = gr.File(label="Select File", file_types=[".pdf", ".docx"])
            upload_button = gr.Button("Process Document", variant="primary")
            upload_output = gr.Textbox(label="Status")
            
            upload_button.click(upload_file, inputs=file_input, outputs=upload_output)
            
        with gr.TabItem("Chat with Contract"):
            gr.ChatInterface(
                fn=chat_interface,
                chatbot=gr.Chatbot(height=500),
                textbox=gr.Textbox(placeholder="Ask a question about the contract... (e.g., 'What are the termination clauses?')", container=False, scale=7),
                title="Contract Q&A",
                description="Answers are grounded in the uploaded document. Citations will be provided.",
            )

if __name__ == "__main__":
    demo.launch(server_port=7860)
