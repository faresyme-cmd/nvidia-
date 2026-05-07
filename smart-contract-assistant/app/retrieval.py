from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from .config import config
from .vector_store import get_retriever

def get_llm():
    return ChatGoogleGenerativeAI(model=config.LLM_MODEL, temperature=config.TEMPERATURE)

def format_docs(docs):
    """Formats retrieved documents with their metadata for citations."""
    formatted = []
    for doc in docs:
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")
        formatted.append(f"Content:\n{doc.page_content}\n[Source: {source}, Page: {page}]")
    return "\n\n".join(formatted)

def create_qa_chain():
    """
    Creates an end-to-end RAG conversational chain using LCEL.
    """
    llm = get_llm()
    retriever = get_retriever()

    # This prompt strictly instructs the LLM to use the provided context and cite sources
    qa_system_prompt = (
        "You are an expert legal assistant analyzing a smart contract. "
        "Use the following pieces of retrieved context to answer the user's question.\n"
        "If you don't know the answer or the context doesn't contain the information, "
        "just say that you don't know. Do NOT hallucinate.\n"
        "IMPORTANT: You MUST include source citations in your answer. "
        "At the end of your relevant sentences or paragraphs, append the exact source and page "
        "in brackets like this: [Source: filename.pdf, Page: X].\n\n"
        "Context:\n{context}"
    )
    
    qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", qa_system_prompt),
            MessagesPlaceholder(variable_name="chat_history", optional=True),
            ("human", "{input}"),
        ]
    )

    def process_input(inputs):
        # We need to extract the input string properly depending on how LangServe sends it
        input_text = inputs.get("input", "")
        return input_text
        
    def process_history(inputs):
        return inputs.get("chat_history", [])

    # We use a simple LCEL chain that fetches context based on the input question directly
    # For a full history-aware retriever, we could add a standalone question generator step.
    # To keep it simple and robust, we pass the raw input to the retriever here.
    rag_chain = (
        RunnablePassthrough.assign(
            context=(lambda x: x["input"]) | retriever | format_docs
        )
        | qa_prompt
        | llm
        | StrOutputParser()
    )
    
    # Wrap it so it acts like a dictionary output similar to create_retrieval_chain
    # to be compatible with our existing Gradio code logic
    def format_output(response: str):
        return {"answer": response}
        
    return rag_chain | format_output
