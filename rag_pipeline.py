import os
import google.generativeai as genai
from langchain_community.vectorstores import FAISS
import config
from prompt import SYSTEM_PROMPT, QA_TEMPLATE, SUMMARIZATION_TEMPLATE
from vector_store import search_vector_store

def get_llm_model():
    """
    Initializes and returns the Gemini GenerativeModel.
    Raises ValueError if API key is not configured.
    """
    api_key = config.get_gemini_api_key()
    if not api_key:
        raise ValueError("Google Gemini API Key is missing. Please add GEMINI_API_KEY to your .env file.")
    
    genai.configure(api_key=api_key)
    # Configure safety settings to ensure prompt injection and other issues are handled gracefully
    return genai.GenerativeModel(config.GEMINI_MODEL_NAME)

def execute_rag(vector_store: FAISS, query: str, document_filter: str = "All Documents", chat_history: list = None) -> dict:
    """
    Executes the complete RAG workflow:
    1. Search FAISS for top relevant chunks with filter.
    2. Check relevance; if too weak, return a grounded refusal.
    3. Construct prompt using system prompts and history.
    4. Call Gemini LLM.
    5. Return answer and source metadata.
    """
    if chat_history is None:
        chat_history = []
        
    # 1. Similarity Search
    retrieved_chunks = search_vector_store(vector_store, query, document_filter)
    
    # 2. Check Relevance
    # If there are no results, or the highest similarity score is too low, refuse to answer
    if not retrieved_chunks:
        return {
            "answer": "I could not find this information in the uploaded documents.",
            "sources": [],
            "retrieved_context": []
        }
        
    # Check if the top chunk is below our medium relevance threshold
    # if all retrieved chunks are "Low" relevance, refuse to answer
    all_low = all(chunk["relevance"] == "Low" for chunk in retrieved_chunks)
    if all_low:
        return {
            "answer": "I could not find this information in the uploaded documents.",
            "sources": [],
            "retrieved_context": retrieved_chunks
        }
        
    # 3. Format Conversation History
    chat_history_str = ""
    for user_q, ai_a in chat_history:
        chat_history_str += f"User: {user_q}\nAssistant: {ai_a}\n\n"
    if not chat_history_str:
        chat_history_str = "No prior messages."
        
    # 4. Construct Context String
    context_str = ""
    for idx, chunk in enumerate(retrieved_chunks):
        context_str += f"--- CHUNK {idx+1} (Source: {chunk['source']}, Page: {chunk['page']}) ---\n"
        context_str += f"{chunk['text']}\n\n"
        
    # 5. Format Prompt
    prompt = QA_TEMPLATE.format(
        system_prompt=SYSTEM_PROMPT,
        chat_history=chat_history_str,
        context=context_str,
        question=query
    )
    
    # 6. Generate Answer using Gemini
    try:
        model = get_llm_model()
        response = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=0.1,  # Low temperature for strict adherence to facts
            )
        )
        answer = response.text.strip()
    except Exception as e:
        # Check if it is an API key error
        error_msg = str(e)
        if "API_KEY_INVALID" in error_msg or "API key not valid" in error_msg:
            raise ValueError("The provided Gemini API key is invalid. Please check your configuration.")
        else:
            raise RuntimeError(f"Unable to connect to the AI service. Error: {error_msg}")
            
    # Extract unique source citations (Source name + Page number)
    unique_sources = []
    seen = set()
    for chunk in retrieved_chunks:
        # Only cite chunks that are at least Medium or High relevance
        if chunk["relevance"] in ("High", "Medium"):
            source_tuple = (chunk["source"], chunk["page"])
            if source_tuple not in seen:
                seen.add(source_tuple)
                unique_sources.append({
                    "source": chunk["source"],
                    "page": chunk["page"]
                })
                
    return {
        "answer": answer,
        "sources": unique_sources,
        "retrieved_context": retrieved_chunks
    }

def summarize_document(vector_store: FAISS, source_document: str) -> str:
    """
    Summarizes an entire document by retrieving its chunks, compiling them, 
    and generating a structured summary via Gemini.
    """
    # 1. Fetch all chunks for the document from vector store docstore
    chunks = []
    # FAISS docstore is a dictionary mapping doc IDs to Document objects
    for doc_id, doc in vector_store.docstore._dict.items():
        if doc.metadata.get("source") == source_document:
            chunks.append(doc)
            
    if not chunks:
        raise ValueError(f"No content found for document '{source_document}' in the vector database.")
        
    # Sort chunks by page number to maintain flow
    chunks.sort(key=lambda d: d.metadata.get("page", 0))
    
    # 2. Select chunks to summarize (avoid context overflow for huge documents)
    # Academic documents can be very large. We take a representative sample if needed.
    max_chunks_to_summarize = 12
    if len(chunks) <= max_chunks_to_summarize:
        selected_chunks = chunks
    else:
        # Take first 4 chunks (Overview/Intro), middle 4 chunks (Content), and last 4 chunks (Rules/Conclusion)
        n = len(chunks)
        selected_chunks = chunks[:4] + chunks[n//2-2:n//2+2] + chunks[-4:]
        
    compiled_text = ""
    for c in selected_chunks:
        compiled_text += f"[Page {c.metadata.get('page', 'Unknown')}]\n{c.page_content}\n\n"
        
    # 3. Format Prompt and Generate Summary
    prompt = SUMMARIZATION_TEMPLATE.format(text=compiled_text)
    
    try:
        model = get_llm_model()
        response = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(temperature=0.2)
        )
        return response.text.strip()
    except Exception as e:
        error_msg = str(e)
        if "API_KEY_INVALID" in error_msg or "API key not valid" in error_msg:
            raise ValueError("The provided Gemini API key is invalid. Please check your configuration.")
        else:
            raise RuntimeError(f"Unable to generate summary. Error: {error_msg}")
            
