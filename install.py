#!/usr/bin/env python3
"""
Installation and setup script for Agentic RAG Pipeline
"""

import os
import sys
import subprocess
import platform
from pathlib import Path


def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required")
        print(f"   Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    
    print(f"✅ Python version: {version.major}.{version.minor}.{version.micro}")
    return True


def check_system_requirements():
    """Check system requirements"""
    print("🔍 Checking system requirements...")
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Check available memory
    try:
        import psutil
        memory_gb = psutil.virtual_memory().total / (1024**3)
        print(f"✅ Available memory: {memory_gb:.1f} GB")
        
        if memory_gb < 4:
            print("⚠️  Warning: Less than 4GB RAM available. Models may not load properly.")
    except ImportError:
        print("⚠️  Cannot check memory (psutil not installed)")
    
    # Check disk space
    try:
        import shutil
        free_gb = shutil.disk_usage('.').free / (1024**3)
        print(f"✅ Free disk space: {free_gb:.1f} GB")
        
        if free_gb < 5:
            print("⚠️  Warning: Less than 5GB free space. Model downloads may fail.")
    except Exception:
        print("⚠️  Cannot check disk space")
    
    return True


def install_requirements():
    """Install Python requirements"""
    print("\n📦 Installing Python requirements...")
    
    requirements_file = Path(__file__).parent / "requirements.txt"
    
    if not requirements_file.exists():
        print("❌ requirements.txt not found")
        return False
    
    try:
        # Upgrade pip first
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "--upgrade", "pip"
        ])
        
        # Install requirements
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-r", str(requirements_file)
        ])
        
        print("✅ Requirements installed successfully")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing requirements: {e}")
        return False


def setup_directories():
    """Create necessary directories"""
    print("\n📁 Setting up directories...")
    
    base_dir = Path(__file__).parent
    directories = [
        base_dir / "documents",
        base_dir / "chroma_db",
        base_dir / "models"
    ]
    
    for directory in directories:
        try:
            directory.mkdir(exist_ok=True)
            print(f"✅ Created: {directory.name}/")
        except Exception as e:
            print(f"❌ Error creating {directory}: {e}")
            return False
    
    return True


def test_installation():
    """Test if installation was successful"""
    print("\n🧪 Testing installation...")
    
    try:
        # Test imports
        import langchain
        import transformers
        import sentence_transformers
        import chromadb
        print("✅ All packages imported successfully")
        
        # Test basic functionality
        from utils import validate_query, clean_text
        
        test_query = "What is AI?"
        result = validate_query(test_query)
        if result['valid']:
            print("✅ Utility functions working")
        else:
            print("❌ Utility functions failed")
            return False
        
        cleaned = clean_text("  Hello   world  ")
        if cleaned == "Hello world":
            print("✅ Text processing working")
        else:
            print("❌ Text processing failed")
            return False
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Test error: {e}")
        return False


def download_models():
    """Pre-download models to avoid delays during first run"""
    print("\n🤖 Pre-downloading models (this may take a while)...")
    
    try:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        from sentence_transformers import SentenceTransformer
        
        # Download embedding model
        print("   Downloading embedding model...")
        SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        print("   ✅ Embedding model downloaded")
        
        # Download language model
        print("   Downloading language model...")
        AutoTokenizer.from_pretrained("google/flan-t5-base")
        AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
        print("   ✅ Language model downloaded")
        
        return True
        
    except Exception as e:
        print(f"   ⚠️  Model download failed: {e}")
        print("   Models will be downloaded on first use")
        return False


def create_sample_files():
    """Create sample files for testing"""
    print("\n📄 Creating sample files...")
    
    base_dir = Path(__file__).parent
    
    # Create a simple test script
    test_script = base_dir / "quick_test.py"
    test_content = '''#!/usr/bin/env python3
"""Quick test script for Agentic RAG Pipeline"""

from agentic_rag import AgenticRAGPipeline

def main():
    print("🚀 Quick Test - Agentic RAG Pipeline")
    print("=" * 50)
    
    try:
        # Initialize pipeline
        rag = AgenticRAGPipeline()
        
        # Test direct answer
        query = "What is artificial intelligence?"
        print(f"\\nQuery: {query}")
        answer = rag.query(query)
        print(f"Answer: {answer}")
        
        print("\\n✅ Quick test completed successfully!")
        
    except Exception as e:
        print(f"\\n❌ Test failed: {e}")

if __name__ == "__main__":
    main()
'''
    
    try:
        with open(test_script, 'w', encoding='utf-8') as f:
            f.write(test_content)
        print("✅ Created quick_test.py")
        
        return True
        
    except Exception as e:
        print(f"❌ Error creating sample files: {e}")
        return False


def print_next_steps():
    """Print next steps for the user"""
    print("\n🎉 INSTALLATION COMPLETE!")
    print("=" * 50)
    print("\n📋 Next Steps:")
    print("1. Add PDF files to the 'documents/' folder (optional)")
    print("2. Run the pipeline:")
    print("   • Interactive mode: python run.py")
    print("   • Demo mode: python run.py --mode demo")
    print("   • Quick test: python quick_test.py")
    print("\n💡 Tips:")
    print("• First run may be slow due to model loading")
    print("• Use 'python run.py --help' for more options")
    print("• Check README.md for detailed documentation")
    print("\n🚀 Happy coding!")


def main():
    """Main installation process"""
    print("🛠️  AGENTIC RAG PIPELINE - INSTALLATION")
    print("=" * 60)
    
    # Check system requirements
    if not check_system_requirements():
        print("\n❌ System requirements not met")
        return False
    
    # Install requirements
    if not install_requirements():
        print("\n❌ Failed to install requirements")
        return False
    
    # Setup directories
    if not setup_directories():
        print("\n❌ Failed to setup directories")
        return False
    
    # Test installation
    if not test_installation():
        print("\n❌ Installation test failed")
        return False
    
    # Create sample files
    create_sample_files()
    
    # Pre-download models (optional)
    download_models()
    
    # Print next steps
    print_next_steps()
    
    return True


if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n❌ Installation cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error during installation: {e}")
        sys.exit(1)