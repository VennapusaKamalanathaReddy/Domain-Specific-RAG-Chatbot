import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
VECTOR_STORE_DIR = BASE_DIR / "vector_store"
DOCUMENTS_DIR = BASE_DIR / "documents"

# Ensure directories exist
VECTOR_STORE_DIR.mkdir(exist_ok=True)
DOCUMENTS_DIR.mkdir(exist_ok=True)

# Chunking Config
CHUNK_SIZE = 900
CHUNK_OVERLAP = 120

# Retrieval Config
TOP_K = 4
SIMILARITY_THRESHOLD_HIGH = 0.65  # Cosine similarity metric or normalized distance thresholds
SIMILARITY_THRESHOLD_MEDIUM = 0.45

# Models Config
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
GEMINI_MODEL_NAME = "gemini-3.6-flash"

# File Processing Config
MAX_FILE_SIZE_MB = 50
ALLOWED_EXTENSIONS = {".pdf"}

# API key helper (should be populated from dotenv)
def get_gemini_api_key():
    return os.environ.get("GEMINI_API_KEY", "")
