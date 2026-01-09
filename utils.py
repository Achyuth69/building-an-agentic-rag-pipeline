"""
Utility functions for the Agentic RAG Pipeline
"""

import os
import time
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
import hashlib


def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """Setup logging configuration"""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("agentic_rag.log")
        ]
    )
    return logging.getLogger(__name__)


def format_time(seconds: float) -> str:
    """Format time duration in a human-readable way"""
    if seconds < 1:
        return f"{seconds*1000:.0f}ms"
    elif seconds < 60:
        return f"{seconds:.1f}s"
    else:
        minutes = int(seconds // 60)
        remaining_seconds = seconds % 60
        return f"{minutes}m {remaining_seconds:.1f}s"


def get_file_hash(file_path: str) -> str:
    """Generate MD5 hash of a file for change detection"""
    hash_md5 = hashlib.md5()
    try:
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    except Exception:
        return ""


def get_file_info(file_path: str) -> Dict[str, Any]:
    """Get comprehensive file information"""
    path = Path(file_path)
    
    if not path.exists():
        return {}
    
    stat = path.stat()
    return {
        "name": path.name,
        "size": stat.st_size,
        "size_mb": round(stat.st_size / (1024 * 1024), 2),
        "modified": time.ctime(stat.st_mtime),
        "created": time.ctime(stat.st_ctime),
        "extension": path.suffix.lower(),
        "hash": get_file_hash(file_path)
    }


def validate_pdf_file(file_path: str) -> bool:
    """Validate if a file is a readable PDF"""
    try:
        from pypdf import PdfReader
        
        if not file_path.lower().endswith('.pdf'):
            return False
        
        if not os.path.exists(file_path):
            return False
        
        # Try to read the PDF
        reader = PdfReader(file_path)
        
        # Check if it has pages
        if len(reader.pages) == 0:
            return False
        
        # Try to extract text from first page
        first_page = reader.pages[0]
        text = first_page.extract_text()
        
        return True
        
    except Exception:
        return False


def clean_text(text: str) -> str:
    """Clean and normalize text content"""
    if not text:
        return ""
    
    # Remove excessive whitespace
    text = " ".join(text.split())
    
    # Remove special characters that might cause issues
    text = text.replace('\x00', '')  # Remove null bytes
    text = text.replace('\ufffd', '')  # Remove replacement characters
    
    return text.strip()


def truncate_text(text: str, max_length: int = 100, suffix: str = "...") -> str:
    """Truncate text to specified length with suffix"""
    if len(text) <= max_length:
        return text
    
    return text[:max_length - len(suffix)] + suffix


def estimate_tokens(text: str) -> int:
    """Rough estimation of token count (1 token ≈ 4 characters)"""
    return len(text) // 4


def format_file_size(size_bytes: int) -> str:
    """Format file size in human-readable format"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} TB"


def create_progress_bar(current: int, total: int, width: int = 50) -> str:
    """Create a simple text progress bar"""
    if total == 0:
        return "[" + "=" * width + "]"
    
    progress = current / total
    filled = int(width * progress)
    bar = "=" * filled + "-" * (width - filled)
    percentage = int(progress * 100)
    
    return f"[{bar}] {percentage}% ({current}/{total})"


def safe_filename(filename: str) -> str:
    """Create a safe filename by removing/replacing problematic characters"""
    # Remove or replace problematic characters
    safe_chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_."
    safe_name = "".join(c if c in safe_chars else "_" for c in filename)
    
    # Ensure it's not too long
    if len(safe_name) > 100:
        name, ext = os.path.splitext(safe_name)
        safe_name = name[:100-len(ext)] + ext
    
    return safe_name


def check_system_resources() -> Dict[str, Any]:
    """Check available system resources"""
    try:
        import psutil
        
        return {
            "cpu_percent": psutil.cpu_percent(interval=1),
            "memory_percent": psutil.virtual_memory().percent,
            "memory_available_gb": psutil.virtual_memory().available / (1024**3),
            "disk_free_gb": psutil.disk_usage('.').free / (1024**3)
        }
    except ImportError:
        return {
            "cpu_percent": "N/A",
            "memory_percent": "N/A", 
            "memory_available_gb": "N/A",
            "disk_free_gb": "N/A"
        }


def print_system_info():
    """Print system information for debugging"""
    try:
        resources = check_system_resources()
        print(f"💻 System Resources:")
        print(f"   CPU Usage: {resources['cpu_percent']:.1f}%")
        print(f"   Memory Usage: {resources['memory_percent']:.1f}%")
        print(f"   Available Memory: {resources['memory_available_gb']:.1f} GB")
        print(f"   Free Disk Space: {resources['disk_free_gb']:.1f} GB")
    except ImportError:
        print("💻 System info unavailable (psutil not installed)")
    except Exception as e:
        print(f"💻 System info error: {e}")


def benchmark_function(func, *args, **kwargs):
    """Benchmark a function execution time"""
    start_time = time.time()
    result = func(*args, **kwargs)
    end_time = time.time()
    
    execution_time = end_time - start_time
    
    return {
        "result": result,
        "execution_time": execution_time,
        "formatted_time": format_time(execution_time)
    }


def validate_query(query: str) -> Dict[str, Any]:
    """Validate and analyze a user query"""
    if not query or not query.strip():
        return {
            "valid": False,
            "error": "Query cannot be empty"
        }
    
    query = query.strip()
    
    # Basic validation
    if len(query) < 3:
        return {
            "valid": False,
            "error": "Query too short (minimum 3 characters)"
        }
    
    if len(query) > 1000:
        return {
            "valid": False,
            "error": "Query too long (maximum 1000 characters)"
        }
    
    # Analysis
    word_count = len(query.split())
    estimated_tokens = estimate_tokens(query)
    
    return {
        "valid": True,
        "query": query,
        "word_count": word_count,
        "character_count": len(query),
        "estimated_tokens": estimated_tokens,
        "is_question": query.strip().endswith('?'),
        "has_keywords": any(keyword in query.lower() for keyword in [
            "what", "how", "why", "when", "where", "who", "which"
        ])
    }


class Timer:
    """Context manager for timing operations"""
    
    def __init__(self, description: str = "Operation"):
        self.description = description
        self.start_time = None
        self.end_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.time()
        duration = self.end_time - self.start_time
        print(f"⏱️  {self.description}: {format_time(duration)}")
    
    @property
    def duration(self) -> Optional[float]:
        if self.start_time and self.end_time:
            return self.end_time - self.start_time
        return None


# Example usage
if __name__ == "__main__":
    # Test utility functions
    print("🧪 Testing utility functions...")
    
    # Test timer
    with Timer("Sample operation"):
        time.sleep(0.1)
    
    # Test query validation
    test_queries = [
        "What is AI?",
        "",
        "A" * 1001,
        "How does machine learning work?"
    ]
    
    for query in test_queries:
        result = validate_query(query)
        print(f"Query: '{truncate_text(query, 50)}'")
        print(f"Valid: {result['valid']}")
        if not result['valid']:
            print(f"Error: {result['error']}")
        print()
    
    # Test system info
    print_system_info()
    
    print("✅ Utility functions test completed")