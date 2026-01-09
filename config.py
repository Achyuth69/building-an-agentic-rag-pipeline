"""
Configuration settings for the Agentic RAG Pipeline
"""

import os
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).parent
DOCUMENTS_DIR = BASE_DIR / "documents"
DATABASE_DIR = BASE_DIR / "chroma_db"
MODELS_DIR = BASE_DIR / "models"

# Model configurations
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "google/flan-t5-base"

# Text processing settings
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
MAX_CHUNKS_PER_QUERY = 3

# LLM generation settings
MAX_LENGTH = 512
TEMPERATURE = 0.7
DO_SAMPLE = True

# Search keywords that trigger document retrieval
SEARCH_KEYWORDS = [
    "pdf", "document", "file", "summary", "summarize", 
    "extract", "find", "search", "what does", "according to",
    "in the document", "from the file", "analyze", "review",
    "content", "information", "details", "explain from",
    "based on the document", "what is mentioned", "describe from"
]

# General knowledge keywords that suggest direct answering
DIRECT_ANSWER_KEYWORDS = [
    "what is", "how to", "explain", "define", "tell me about",
    "how does", "why", "when", "where", "who", "general",
    "concept", "theory", "principle", "basic", "fundamental"
]

# Logging configuration
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# Performance settings
BATCH_SIZE = 32
MAX_MEMORY_USAGE = "4GB"  # Approximate memory limit

# File type support
SUPPORTED_FILE_TYPES = [".pdf"]
MAX_FILE_SIZE_MB = 100

# Vector database settings
VECTOR_DB_SETTINGS = {
    "similarity_threshold": 0.7,
    "max_results": 3,
    "search_type": "similarity"
}

# Model download settings
MODEL_CACHE_DIR = os.path.expanduser("~/.cache/huggingface/transformers")
DOWNLOAD_TIMEOUT = 300  # 5 minutes

# Error messages
ERROR_MESSAGES = {
    "no_documents": "❌ No documents available for search. Please add PDF files to the documents folder.",
    "no_relevant_docs": "❌ No relevant information found in the documents.",
    "model_load_error": "❌ Error loading language model. Please check your internet connection and available memory.",
    "search_error": "❌ Error during document search.",
    "generation_error": "❌ Error generating answer.",
    "file_load_error": "❌ Error loading file."
}

# Success messages
SUCCESS_MESSAGES = {
    "pipeline_ready": "✅ Pipeline initialization complete!",
    "documents_loaded": "✅ Documents loaded successfully",
    "vector_store_created": "✅ Vector store created successfully",
    "model_loaded": "✅ Language model loaded successfully"
}

# Create directories if they don't exist
def ensure_directories():
    """Create necessary directories"""
    DOCUMENTS_DIR.mkdir(exist_ok=True)
    DATABASE_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

# Validate configuration
def validate_config():
    """Validate configuration settings"""
    if CHUNK_SIZE <= 0:
        raise ValueError("CHUNK_SIZE must be positive")
    
    if CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError("CHUNK_OVERLAP must be less than CHUNK_SIZE")
    
    if MAX_CHUNKS_PER_QUERY <= 0:
        raise ValueError("MAX_CHUNKS_PER_QUERY must be positive")
    
    if TEMPERATURE < 0 or TEMPERATURE > 2:
        raise ValueError("TEMPERATURE must be between 0 and 2")

# Environment-specific overrides
def load_env_overrides():
    """Load configuration overrides from environment variables"""
    global CHUNK_SIZE, CHUNK_OVERLAP, MAX_LENGTH, TEMPERATURE
    
    if os.getenv("RAG_CHUNK_SIZE"):
        CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE"))
    
    if os.getenv("RAG_CHUNK_OVERLAP"):
        CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP"))
    
    if os.getenv("RAG_MAX_LENGTH"):
        MAX_LENGTH = int(os.getenv("RAG_MAX_LENGTH"))
    
    if os.getenv("RAG_TEMPERATURE"):
        TEMPERATURE = float(os.getenv("RAG_TEMPERATURE"))

# Initialize configuration
if __name__ == "__main__":
    ensure_directories()
    load_env_overrides()
    validate_config()
    print("✅ Configuration validated successfully")