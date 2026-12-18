import os
import sys
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv

# Load local environment variables from .env
load_dotenv()

# Add parent directory to path to ensure imports work correctly
sys.path.append(str(Path(__file__).resolve().parent))

import config
import document_loader
import vector_store
import rag_pipeline

# Initialize session state variables
if "file_uploader_key" not in st.session_state:
    st.session_state.file_uploader_key = 1
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "processed_docs" not in st.session_state:

    # List of processed documents info: {"name": ..., "size_kb": ..., "pages": ..., "chunks": ...}
    st.session_state.processed_docs = []
if "vector_store_loaded" not in st.session_state:
    st.session_state.vector_store_loaded = False
if "db" not in st.session_state:
    # Try to load existing vector store on startup
    loaded_db = vector_store.load_vector_store()
    if loaded_db is not None:
        st.session_state.db = loaded_db
        st.session_state.vector_store_loaded = True
        # Re-populate processed docs metadata if db exists
        unique_sources = set()
        for doc_id, doc in loaded_db.docstore._dict.items():
            unique_sources.add(doc.metadata.get("source"))
        
        # We can construct a simple metadata profile based on chunks in DB
        processed = []
        for src in unique_sources:
            if src:
                # Count pages and chunks
                src_chunks = [d for d in loaded_db.docstore._dict.values() if d.metadata.get("source") == src]
                pages = len(set(d.metadata.get("page", 1) for d in src_chunks))
                processed.append({
                    "name": src,
                    "size_kb": "Unknown",
                    "pages": pages,
                    "chunks": len(src_chunks)
                })
        st.session_state.processed_docs = processed
    else:
        st.session_state.db = None

if "feedback" not in st.session_state:
    # Dictionary to keep feedback: {message_index: 'like' | 'dislike'}
    st.session_state.feedback = {}

# Set page configuration
st.set_page_config(
    page_title="Academic Document AI Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------- SIDEBAR -----------------
with st.sidebar:
    st.title("📄 Upload Academic Documents")
    st.markdown("Use this panel to manage and process your academic PDFs (regulations, manuals, etc.).")
    
    # 1. API Configuration
    st.subheader("🔑 API Configuration")
    env_key = os.getenv("GEMINI_API_KEY", "")
    if not env_key:
        env_key = st.session_state.get("session_api_key", "")
        
    if not env_key:
        api_key_input = st.text_input("Enter Gemini API Key:", type="password", help="Get a key from Google AI Studio")
        if api_key_input:
            st.session_state.session_api_key = api_key_input
            os.environ["GEMINI_API_KEY"] = api_key_input
            st.success("API Key applied for session!")
            st.rerun()
    else:
        os.environ["GEMINI_API_KEY"] = env_key
        st.info("Using Gemini API Key.")
        
    st.divider()
    
    # 2. PDF Upload
    st.subheader("📂 Upload PDFs")
    uploaded_files = st.file_uploader(
        "Select academic PDFs", 
        type=["pdf"], 
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.file_uploader_key}",
        help="Upload multiple documents to query them collectively."
    )
    
    # Save uploaded files to config.DOCUMENTS_DIR
    active_uploaded_names = []
    if uploaded_files:
        st.markdown("### Uploaded Files:")
        for uf in uploaded_files:
            file_path = config.DOCUMENTS_DIR / uf.name
            # Write to disk
            with open(file_path, "wb") as f:
                f.write(uf.getbuffer())
            
            size_kb = uf.size / 1024
            st.text(f"• {uf.name} ({size_kb:.1f} KB)")
            active_uploaded_names.append(uf.name)
            
        # Sync: remove local PDFs that are not in the uploaded list
        for local_pdf in config.DOCUMENTS_DIR.glob("*.pdf"):
            if local_pdf.name not in active_uploaded_names:
                try:
                    os.remove(local_pdf)
                except Exception:
                    pass
            
    # Show existing files in config.DOCUMENTS_DIR that are not in active upload if any
    all_local_pdfs = [f.name for f in config.DOCUMENTS_DIR.glob("*.pdf")]
    
    # Action Buttons
    col1, col2 = st.columns(2)
    with col1:
        process_btn = st.button("🔄 Process Docs", use_container_width=True)
    with col2:
        clear_btn = st.button("🗑️ Clear Docs", use_container_width=True)
        
    if process_btn:
        pdf_files = list(config.DOCUMENTS_DIR.glob("*.pdf"))
        if not pdf_files:
            st.error("No documents to process. Please upload PDFs first.")
        else:
            with st.spinner("Processing documents..."):
                status_area = st.empty()
                
                # Step 1: Read and extract
                status_area.info("Reading documents & page text...")
                all_extracted_pages = []
                pages_count = 0
                error_occurred = False
                
                for f_path in pdf_files:
                    try:
                        extracted = document_loader.extract_pages_and_metadata(f_path)
                        all_extracted_pages.extend(extracted)
                        pages_count += len(extracted)
                    except Exception as e:
                        st.error(f"Error reading '{f_path.name}': {str(e)}")
                        error_occurred = True
                        break
                
                if not error_occurred and all_extracted_pages:
                    # Step 2: Split text
                    status_area.info("Splitting text into chunks...")
                    chunks = document_loader.chunk_documents(all_extracted_pages)
                    
                    # Step 3: Embed & Index
                    status_area.info("Generating embeddings & building FAISS index...")
                    try:
                        db = vector_store.build_vector_store(chunks)
                        st.session_state.db = db
                        st.session_state.vector_store_loaded = True
                        
                        # Populate metadata
                        processed = []
                        for f_path in pdf_files:
                            size_kb = f_path.stat().st_size / 1024
                            doc_chunks = [c for c in chunks if c.metadata.get("source") == f_path.name]
                            doc_pages = len(set(c.metadata.get("page", 1) for c in doc_chunks))
                            processed.append({
                                "name": f_path.name,
                                "size_kb": f"{size_kb:.1f}",
                                "pages": doc_pages,
                                "chunks": len(doc_chunks)
                            })
                        st.session_state.processed_docs = processed
                        
                        status_area.success("Documents processed successfully!")
                        st.balloons()
                    except Exception as e:
                        st.error(f"Error building vector store: {str(e)}")
                elif not error_occurred:
                    st.error("No readable text found in any of the uploaded documents.")
                    
    if clear_btn:
        # Delete local PDFs
        for f in config.DOCUMENTS_DIR.glob("*.pdf"):
            try:
                os.remove(f)
            except Exception:
                pass
                
        # Delete FAISS index
        for f in config.VECTOR_STORE_DIR.glob("*"):
            try:
                os.remove(f)
            except Exception:
                pass
                
        st.session_state.db = None
        st.session_state.vector_store_loaded = False
        st.session_state.processed_docs = []
        st.session_state.chat_history = []
        st.session_state.file_uploader_key += 1
        st.success("All documents and indices cleared.")
        st.rerun()

    # 3. Document selector / filter
    st.divider()
    st.subheader("🔍 Document Filtering")
    
    doc_options = ["All Documents"] + [doc["name"] for doc in st.session_state.processed_docs]
    selected_doc_filter = st.selectbox(
        "Ask about:", 
        options=doc_options,
        index=0,
        help="Restrict retrieval to a single document or search all processed documents."
    )
    
    st.divider()
    st.markdown("### 📚 Project Metadata")
    st.caption("B.Tech Major Project\nCSE (AI & ML)\nTopic: Domain-Specific RAG Chatbot")


# ----------------- MAIN AREA -----------------
st.title("📚 Academic Document AI Assistant")
st.markdown("##### Ask questions and get grounded answers from your academic documents.")

# Welcome Screen (No documents processed)
if not st.session_state.processed_docs:
    st.info("👈 **Get started by uploading and processing your academic PDF documents in the sidebar.**")
    
    st.subheader("💡 What you can ask:")
    st.markdown("""
    * *"What is the minimum attendance requirement?"*
    * *"What are the examination grading policies?"*
    * *"What is the eligibility criteria for placements?"*
    * *"Provide an overview/summary of the regulations manual."*
    """)
    
    st.markdown("---")
    st.markdown("#### System Grounding & Safety Guardrails")
    st.write(
        "This assistant is designed to prevent AI hallucinations. It will only answer based on "
        "the content inside your uploaded documents. If the requested information is not available "
        "in the text, the assistant will refuse to guess."
    )
else:
    # Document statistics display
    stats_cols = st.columns(4)
    with stats_cols[0]:
        st.metric("Documents Processed", len(st.session_state.processed_docs))
    with stats_cols[1]:
        total_pages = sum(
            int(float(doc["pages"])) 
            if (isinstance(doc.get("pages"), (int, float)) or (isinstance(doc.get("pages"), str) and doc.get("pages").isdigit()))
            else 0 
            for doc in st.session_state.processed_docs
        )
        st.metric("Extracted Pages", total_pages)
    with stats_cols[2]:
        total_chunks = sum(int(doc["chunks"]) for doc in st.session_state.processed_docs)
        st.metric("Generated Chunks", total_chunks)
    with stats_cols[3]:
        st.metric("Vector Index", "Ready", delta_color="normal")
        
    st.divider()
    
    # Create Tabs: 1. Q&A Chat, 2. Document Summary, 3. Feedback Stats
    tab_chat, tab_summary = st.tabs(["💬 Ask Questions", "📄 Summarize Document"])
    
    # ----------------- TAB 1: CHAT INTERFACE -----------------
    with tab_chat:
        # Suggested questions buttons
        st.markdown("##### 💡 Suggested Questions")
        sug_col1, sug_col2, sug_col3, sug_col4 = st.columns(4)
        
        sug_q = None
        with sug_col1:
            if st.button("What is the attendance requirement?", use_container_width=True):
                sug_q = "What is the attendance requirement?"
        with sug_col2:
            if st.button("What are the examination rules?", use_container_width=True):
                sug_q = "What are the examination rules?"
        with sug_col3:
            if st.button("What are the eligibility requirements?", use_container_width=True):
                sug_q = "What are the eligibility requirements?"
        with sug_col4:
            if st.button("What are the placement training guidelines?", use_container_width=True):
                sug_q = "What are the placement training guidelines?"
                
        # Handle clear chat
        if st.button("🗑️ Clear Chat History", key="clear_chat_history"):
            st.session_state.chat_history = []
            st.session_state.feedback = {}
            st.success("Chat history cleared!")
            st.rerun()
            
        st.divider()
        
        # Display chat history
        chat_container = st.container()
        with chat_container:
            for idx, msg in enumerate(st.session_state.chat_history):
                if msg["role"] == "user":
                    st.chat_message("user").write(msg["content"])
                else:
                    with st.chat_message("assistant"):
                        st.write(msg["content"])
                        
                        # Sources Citation
                        if msg.get("sources"):
                            st.markdown("#### 📚 Sources")
                            for source_item in msg["sources"]:
                                st.markdown(f"- **{source_item['source']}** — Page {source_item['page']}")
                                
                        # Retrieved Context Expander
                        if msg.get("context"):
                            with st.expander("🔎 View Retrieved Context (RAG Inspection)"):
                                for chunk_idx, chunk in enumerate(msg["context"]):
                                    st.markdown(f"**Chunk {chunk_idx + 1}** | Source: `{chunk['source']}` | Page: `{chunk['page']}` | Similarity Score: `{chunk['similarity']:.3f}` | **Source Relevance: {chunk['relevance']}**")
                                    st.info(chunk["text"])
                                    
                        # Feedback system
                        feed_col1, feed_col2, feed_txt = st.columns([0.1, 0.1, 0.8])
                        with feed_col1:
                            if st.button("👍", key=f"like_{idx}"):
                                st.session_state.feedback[idx] = "like"
                                st.toast("Thank you for your feedback!")
                        with feed_col2:
                            if st.button("👎", key=f"dislike_{idx}"):
                                st.session_state.feedback[idx] = "dislike"
                                st.toast("Feedback recorded. We'll improve!")
                        
                        if idx in st.session_state.feedback:
                            status_str = "Helpful" if st.session_state.feedback[idx] == "like" else "Not Helpful"
                            feed_txt.markdown(f"*(You marked this as: **{status_str}**)*")

        # Chat Input
        query = st.chat_input("Ask a question about the uploaded academic documents:")
        
        # Override input query with suggested question if clicked
        if sug_q:
            query = sug_q
            
        if query:
            # Check setup
            if not st.session_state.vector_store_loaded or st.session_state.db is None:
                st.error("No processed documents found. Please process documents in the sidebar first.")
            elif not os.environ.get("GEMINI_API_KEY"):
                st.error("Gemini API key is not configured. Please supply it in the sidebar or check `.env`.")
            else:
                # Add user query to chat history
                st.session_state.chat_history.append({"role": "user", "content": query})
                
                # Fetch history for conversation memory context
                # Format memory context from the last 3 exchanges
                last_history = []
                history_depth = 6  # 3 exchanges = 6 messages
                valid_history = st.session_state.chat_history[:-1] # Exclude current query
                
                # Construct list of (User, Assistant) tuples
                paired_history = []
                for i in range(0, len(valid_history), 2):
                    if i + 1 < len(valid_history):
                        paired_history.append((valid_history[i]["content"], valid_history[i+1]["content"]))
                
                # Execute RAG
                with st.spinner("Retrieving relevant document segments and generating grounded answer..."):
                    try:
                        result = rag_pipeline.execute_rag(
                            vector_store=st.session_state.db,
                            query=query,
                            document_filter=selected_doc_filter,
                            chat_history=paired_history[-3:] # Last 3 QA tuples
                        )
                        
                        # Add response
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": result["answer"],
                            "sources": result["sources"],
                            "context": result["retrieved_context"]
                        })
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
                        # Remove the user query from history to avoid confusion if it failed
                        st.session_state.chat_history.pop()
                        
                st.rerun()
                
    # ----------------- TAB 2: SUMMARIZATION -----------------
    with tab_summary:
        st.subheader("📄 Generate Document Summary")
        st.write("Select a processed academic document to generate an AI-powered summary grounded only in its content.")
        
        selected_sum_doc = st.selectbox(
            "Select Document to Summarize:", 
            options=[doc["name"] for doc in st.session_state.processed_docs],
            key="summary_doc_selector"
        )
        
        sum_btn = st.button("⚡ Generate Structured Summary")
        
        if sum_btn:
            if not st.session_state.vector_store_loaded or st.session_state.db is None:
                st.error("No documents processed. Please upload and process documents first.")
            elif not os.environ.get("GEMINI_API_KEY"):
                st.error("Gemini API key is not configured. Please supply it in the sidebar or check `.env`.")
            else:
                with st.spinner(f"Generating summary for {selected_sum_doc}..."):
                    try:
                        summary_result = rag_pipeline.summarize_document(
                            st.session_state.db,
                            selected_sum_doc
                        )
                        st.success("Summary generated successfully!")
                        st.markdown("---")
                        st.markdown(summary_result)
                    except Exception as e:
                        st.error(f"Error generating summary: {str(e)}")
