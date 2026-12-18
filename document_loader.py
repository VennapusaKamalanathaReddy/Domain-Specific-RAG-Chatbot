import os
from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import config

def validate_pdf(file_path: Path) -> bool:
    """
    Validates if the file exists, is not empty, and is a valid PDF.
    Raises FileNotFoundError or ValueError if invalid.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path.name}")
    
    # Check file size
    file_size = file_path.stat().st_size
    if file_size == 0:
        raise ValueError(f"The file '{file_path.name}' is empty (0 bytes).")
    
    if file_size > config.MAX_FILE_SIZE_MB * 1024 * 1024:
        raise ValueError(f"The file '{file_path.name}' exceeds the maximum allowed size of {config.MAX_FILE_SIZE_MB}MB.")
    
    # Attempt to read PDF structure to detect corruption
    try:
        reader = PdfReader(file_path)
        _ = len(reader.pages)
    except Exception as e:
        raise ValueError(f"The file '{file_path.name}' appears to be corrupted or is not a valid PDF. Error: {str(e)}")
    
    return True

def extract_pages_and_metadata(file_path: Path):
    """
    Extracts text from each page of the PDF, keeping track of page metadata.
    Skips empty pages. Raises ValueError if no readable text is found.
    """
    validate_pdf(file_path)
    
    reader = PdfReader(file_path)
    extracted_pages = []
    source_name = file_path.name
    
    total_extracted_text = ""
    
    for page_idx, page in enumerate(reader.pages):
        page_num = page_idx + 1
        try:
            page_text = page.extract_text()
        except Exception as e:
            # Handle extraction failure for specific page gracefully
            continue
            
        if page_text and page_text.strip():
            cleaned_text = page_text.strip()
            total_extracted_text += cleaned_text
            extracted_pages.append({
                "text": cleaned_text,
                "metadata": {
                    "source": source_name,
                    "page": page_num
                }
            })
            
    if not total_extracted_text.strip():
        raise ValueError(f"No readable text was found in the PDF '{source_name}'. It might be scanned or image-only.")
        
    return extracted_pages

def chunk_documents(extracted_pages) -> list[Document]:
    """
    Splits the extracted pages into smaller chunks while preserving metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        length_function=len
    )
    
    chunks = []
    for page_data in extracted_pages:
        page_chunks = splitter.create_documents(
            texts=[page_data["text"]],
            metadatas=[page_data["metadata"]]
        )
        chunks.extend(page_chunks)
        
    # Remove any empty chunks (shouldn't happen with splitter, but double-check)
    chunks = [c for c in chunks if c.page_content.strip()]
    return chunks
