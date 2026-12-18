# Domain-Specific RAG Chatbot for Academic PDF Question Answering

This repository contains the complete implementation of a **Domain-Specific Retrieval-Augmented Generation (RAG) Chatbot for Academic PDF Question Answering**, developed as a B.Tech CSE (Artificial Intelligence & Machine Learning) Major Project.

The system allows users to upload academic PDFs (such as college handbooks, regulations manuals, course notes, and examination guidelines) and ask natural-language questions. The bot retrieves the most relevant content segments from the documents and uses a Large Language Model (LLM) to generate highly grounded, factual responses, complete with exact source file names and page citations.

---

## 📄 Abstract
Traditional search tools and standard LLMs often fail when queried about private, domain-specific academic documents. Traditional keyword search lacks semantic understanding, while general LLMs are prone to "hallucinations" (inventing incorrect answers) due to the absence of specialized training on a specific institution's guidelines. This project proposes an AI-powered document question-answering system using Retrieval-Augmented Generation (RAG). By extracting PDF text page-by-page, chunking the content, embedding it using a Sentence Transformers model (`all-MiniLM-L6-v2`), and indexing it in a FAISS vector database, we construct a semantic retrieval pipeline. When a user asks a question, the relevant chunks are fetched and passed along with system guardrails to the Google Gemini API to produce factually grounded answers. The system achieves high accuracy, prevents prompt injection, and refuses to answer when information is unavailable.

---

## 🎯 Problem Statement & Objectives

### The Problem
Students, faculty, and administrative staff must constantly parse complex, multi-page PDFs to find rules regarding attendance, exam eligibility, course grading, or placement procedures. Keyword matching (Ctrl+F) is ineffective for conceptual queries, and general LLMs like ChatGPT do not have access to these private academic manuals and will hallucinate answers if asked.

### Objectives
1. Build a complete, modular, and demonstrable RAG application from scratch.
2. Implement PDF text extraction while preserving critical page-level metadata.
3. Generate local vector indexes using a lightweight, open-source embedding model.
4. Integrate a state-of-the-art LLM (Google Gemini) for fact-grounded answer generation.
5. Prevent AI hallucinations using strict system prompts and confidence thresholds.
6. Provide a web-based, interactive interface supporting multiple uploads, filters, and chat history.
7. Include helper tools for document summarization and feedback collection.

---

## 🛠️ Technology Stack
- **Programming Language**: Python (verified on Python 3.14+)
- **Frontend**: Streamlit
- **PDF Parsing**: PyPDF
- **Text Chunking**: LangChain Text Splitters
- **Embeddings**: Sentence Transformers (`all-MiniLM-L6-v2`)
- **Vector Index**: FAISS (Facebook AI Similarity Search)
- **Generative LLM**: Google Gemini API (`gemini-1.5-flash`)
- **Environment Management**: Python-dotenv & virtualenv

---

## 📐 RAG Architecture & Workflow

### Architectural Diagram
```
USER ──(Ask Question)──► STREAMLIT UI ──(Selected Filter)──► RAG PIPELINE
                                                                │
                                                         (Query Embedding)
                                                                ▼
   LLM (Gemini 1.5) ◄──(Strict Prompt + Context)── SEARCH FAISS INDEX (Filtered)
          │                                                     ▲
          ▼                                                     │
   GROUNDED ANSWER & CITATIONS ─────────────────────────────────┘
```

### Document Loading Workflow (Indexing)
1. **Upload**: User uploads one or multiple PDF documents via the sidebar.
2. **Text Extraction**: `PyPDF` parses each page, keeping track of page numbers and document names.
3. **Chunking**: Chunks of size 900 characters with a 120-character overlap are created, preserving page metadata.
4. **Embeddings**: Chunks are embedded using `all-MiniLM-L6-v2`.
5. **Storage**: Vectors and metadata are stored in a local FAISS index under the `vector_store/` directory.

### Query Lifecycle (Retrieval & Generation)
1. **Query**: User enters a question in the chat input.
2. **Semantic Search**: The query is embedded and compared against indexed vectors using cosine distance.
3. **Filtering**: If a specific document is selected, FAISS matches only that document's metadata.
4. **Relevance Check**: Distance values are normalized. If similarity is too low (< 0.5), the system refuses to answer.
5. **Prompt Construction**: Relevant chunks, system rules, and chat history are packaged.
6. **Gemini Generation**: Gemini generates a grounded response.
7. **Rendering**: The UI displays the response, exact citations (filename, page), and the raw context.

---

## 📁 Folder Structure
```
domain_rag_chatbot/
│
├── app.py                  # Streamlit Web Application and UI Layout
├── rag_pipeline.py         # Retrieval-Augmented Generation execution & LLM call
├── document_loader.py      # PDF parser and LangChain metadata text chunker
├── vector_store.py         # FAISS Vector Index setup, saving, loading, and filtering
├── prompt.py               # Grounding system prompt & template definitions
├── config.py               # Global configurations, thresholds, and paths
├── requirements.txt        # Package dependencies list
├── .env.example            # Template for local environment variables
├── .gitignore              # Files and folders excluded from Git
├── README.md               # Project documentation (This file)
├── ARCHITECTURE.md         # Extended engineering architecture guide
│
├── documents/              # Storage directory for local PDF files
├── vector_store/           # Directory where FAISS binary files are saved
│
└── tests/
    └── test_questions.csv  # 15 testing queries for validation and viva
```

---

## ⚙️ Installation & Configuration

### Prerequisites
- Python 3.10+ installed
- Google Gemini API Key

### Steps
1. **Clone the Repository**:
   ```bash
   git clone https://github.com/your-username/academic-rag-chatbot.git
   cd academic-rag-chatbot
   ```

2. **Create a Virtual Environment**:
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure Environment Variables**:
   Create a `.env` file in the root folder using `.env.example` as a template:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key_here
   ```

---

## 🚀 How to Run the Application

Start the Streamlit development server:
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your web browser to interact with the system.

---

## 💡 How to Use
1. **Configure API**: Ensure your Gemini API key is active.
2. **Upload Manuals**: Drag and drop one or more academic PDFs in the sidebar (e.g. `Academic_Handbook.pdf`).
3. **Index Chunks**: Click `Process Docs`. Wait for the balloons to verify indexing is completed.
4. **Chat**: Use the main chat block to ask questions.
5. **Inspect Sources**: Expand `View Retrieved Context` to review similarity metrics and retrieved text.
6. **Filter Queries**: Change the `Ask about:` filter in the sidebar to search only a specific manual.
7. **Document Summarization**: Click the "Summarize Document" tab, select a file, and get an outline.

---

## 🧪 Testing Dataset
The `tests/test_questions.csv` contains 15 detailed scenarios covering:
- Grounded QA queries.
- Out-of-bounds/hallucination checks (French capital, soccer statistics).
- Conversation history tracking.
- Document-restricted search.
- Prompt injection attempts.

Review the spreadsheet in `tests/test_questions.csv` to run these checks during project reviews or viva presentations.

---

## 🛡️ Security & Responsible AI
- **No Hardcoded Secrets**: Keys are managed using `.env` and loaded dynamically.
- **Strict Anti-Hallucination Guardrails**: Prompts explicitly forbid external reasoning, ensuring responses are derived solely from documents.
- **Prompt Injection Defense**: PDF content is enclosed inside protective HTML/XML blocks and flagged as untrusted raw text, forcing the LLM to ignore nested commands.
- **Local Vectors**: Vector database remains local and is not shared with third-party indices.
