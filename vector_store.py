import os
from pathlib import Path
from sentence_transformers import SentenceTransformer
from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
import config

class CustomSentenceTransformerEmbeddings(Embeddings):
    """
    Custom wrapper for SentenceTransformers to ensure high stability
    and avoid changing imports in langchain_community or langchain_huggingface.
    """
    def __init__(self, model_name: str = config.EMBEDDING_MODEL_NAME):
        # Cache model loading
        self.model = SentenceTransformer(model_name)
        
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.model.encode(texts, show_progress_bar=False)
        return [e.tolist() for e in embeddings]
        
    def embed_query(self, text: str) -> list[float]:
        embedding = self.model.encode(text, show_progress_bar=False)
        return embedding.tolist()

# Global cache for embeddings to avoid loading multiple times
_embeddings_instance = None

def get_embeddings():
    global _embeddings_instance
    if _embeddings_instance is None:
        _embeddings_instance = CustomSentenceTransformerEmbeddings()
    return _embeddings_instance

def build_vector_store(documents: list[Document]) -> FAISS:
    """
    Builds a FAISS vector store from a list of documents and saves it locally.
    """
    embeddings = get_embeddings()
    vector_store = FAISS.from_documents(documents, embeddings)
    
    # Save locally
    os.makedirs(config.VECTOR_STORE_DIR, exist_ok=True)
    vector_store.save_local(str(config.VECTOR_STORE_DIR))
    return vector_store

def load_vector_store() -> FAISS | None:
    """
    Loads the FAISS vector store from local directory.
    Returns None if index does not exist.
    """
    embeddings = get_embeddings()
    index_path = config.VECTOR_STORE_DIR / "index.faiss"
    if not index_path.exists():
        return None
    try:
        # allow_dangerous_deserialization=True is required for loading FAISS index files locally
        return FAISS.load_local(
            str(config.VECTOR_STORE_DIR), 
            embeddings, 
            allow_dangerous_deserialization=True
        )
    except Exception as e:
        # If load fails, return None (or log/raise)
        return None

def search_vector_store(vector_store: FAISS, query: str, document_filter: str = "All Documents") -> list[dict]:
    """
    Searches the FAISS vector store for top matching chunks.
    Applies metadata filtering if a specific document is chosen.
    Returns a list of dicts with: text, source, page, distance, and relevance category.
    """
    # Build filter dictionary if filter is not "All Documents"
    filter_dict = None
    if document_filter and document_filter != "All Documents":
        filter_dict = {"source": document_filter}
        
    # FAISS returns (document, score) where score is L2 distance (lower is closer)
    results = vector_store.similarity_search_with_score(
        query, 
        k=config.TOP_K, 
        filter=filter_dict
    )
    
    formatted_results = []
    for doc, distance in results:
        # Map L2 distance to standard relevance categories
        # For normalized embeddings, L2 distance is between 0 and 2. 
        # Convert to a similarity score between 0 and 1.
        similarity = max(0.0, 1.0 - (distance / 2.0))
        
        if similarity >= config.SIMILARITY_THRESHOLD_HIGH:
            relevance = "High"
        elif similarity >= config.SIMILARITY_THRESHOLD_MEDIUM:
            relevance = "Medium"
        else:
            relevance = "Low"
            
        formatted_results.append({
            "text": doc.page_content,
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page", "Unknown"),
            "distance": float(distance),
            "similarity": similarity,
            "relevance": relevance
        })
        
    return formatted_results
