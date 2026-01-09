#!/usr/bin/env python3
"""
Main entry point for the Agentic RAG Pipeline
Provides different modes of operation
"""

import sys
import argparse
from pathlib import Path

# Add current directory to path for imports
sys.path.append(str(Path(__file__).parent))

from agentic_rag import AgenticRAGPipeline
from example_usage import (
    basic_usage_example,
    custom_configuration_example,
    batch_processing_example,
    interactive_session_example,
    performance_test_example
)
from utils import print_system_info, Timer
import config
import time


def run_interactive_mode():
    """Run the pipeline in interactive mode"""
    print("🤖 AGENTIC RAG PIPELINE - INTERACTIVE MODE")
    print("=" * 60)
    print("Type 'help' for commands, 'quit' to exit")
    print()
    
    # Initialize pipeline
    with Timer("Pipeline initialization"):
        rag = AgenticRAGPipeline()
    
    print("\n💬 Ready for your questions!")
    print("-" * 40)
    
    while True:
        try:
            user_input = input("\n❓ Your question: ").strip()
            
            if not user_input:
                continue
            
            # Handle special commands
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            elif user_input.lower() == 'help':
                print_help()
                continue
            
            elif user_input.lower() == 'info':
                print_system_info()
                continue
            
            elif user_input.lower() == 'clear':
                import os
                os.system('cls' if os.name == 'nt' else 'clear')
                continue
            
            # Process the query
            with Timer("Query processing"):
                answer = rag.query(user_input)
            
            print(f"\n🤖 Answer: {answer}")
            print("-" * 40)
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("Please try again or type 'quit' to exit.")


def run_batch_mode(queries_file: str):
    """Run the pipeline in batch mode with queries from file"""
    print("📦 AGENTIC RAG PIPELINE - BATCH MODE")
    print("=" * 60)
    
    # Read queries from file
    try:
        with open(queries_file, 'r', encoding='utf-8') as f:
            queries = [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        print(f"❌ File not found: {queries_file}")
        return
    except Exception as e:
        print(f"❌ Error reading file: {e}")
        return
    
    if not queries:
        print("❌ No queries found in file")
        return
    
    print(f"📋 Processing {len(queries)} queries from {queries_file}")
    
    # Initialize pipeline
    with Timer("Pipeline initialization"):
        rag = AgenticRAGPipeline()
    
    # Process queries
    results = []
    for i, query in enumerate(queries, 1):
        print(f"\n[{i}/{len(queries)}] Processing: {query}")
        
        with Timer(f"Query {i}"):
            answer = rag.query(query)
        
        results.append({
            "query": query,
            "answer": answer
        })
        
        print(f"Answer: {answer[:100]}...")
    
    # Save results
    output_file = f"batch_results_{int(time.time())}.txt"
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("AGENTIC RAG PIPELINE - BATCH RESULTS\n")
            f.write("=" * 60 + "\n\n")
            
            for i, result in enumerate(results, 1):
                f.write(f"Query {i}: {result['query']}\n")
                f.write(f"Answer: {result['answer']}\n")
                f.write("-" * 40 + "\n\n")
        
        print(f"\n✅ Results saved to: {output_file}")
        
    except Exception as e:
        print(f"❌ Error saving results: {e}")


def run_demo_mode():
    """Run demonstration with example queries"""
    print("🎭 AGENTIC RAG PIPELINE - DEMO MODE")
    print("=" * 60)
    
    examples = [
        basic_usage_example,
        custom_configuration_example,
        batch_processing_example,
        interactive_session_example,
        performance_test_example
    ]
    
    for i, example_func in enumerate(examples, 1):
        print(f"\n[{i}/{len(examples)}] Running: {example_func.__name__}")
        try:
            example_func()
        except Exception as e:
            print(f"❌ Error in {example_func.__name__}: {e}")
        
        if i < len(examples):
            input("\nPress Enter to continue to next example...")


def run_test_mode():
    """Run the test suite"""
    print("🧪 AGENTIC RAG PIPELINE - TEST MODE")
    print("=" * 60)
    
    try:
        from test_pipeline import main as run_tests
        run_tests()
    except ImportError:
        print("❌ Test module not found")
    except Exception as e:
        print(f"❌ Error running tests: {e}")


def print_help():
    """Print help information"""
    help_text = """
🤖 AGENTIC RAG PIPELINE - HELP

Available Commands:
  help     - Show this help message
  info     - Display system information
  clear    - Clear the screen
  quit/q   - Exit the program

Query Examples:
  Direct Answers:
    • "What is artificial intelligence?"
    • "How do neural networks work?"
    • "Explain machine learning concepts"
  
  Document Search (when PDFs are available):
    • "Summarize the PDF document"
    • "What does the document say about AI?"
    • "Find information about machine learning in the files"

Tips:
  • Add PDF files to the 'documents' folder for document search
  • Use specific keywords to trigger document search
  • The system automatically decides whether to search or answer directly
"""
    print(help_text)


def main():
    """Main entry point with argument parsing"""
    parser = argparse.ArgumentParser(
        description="Agentic RAG Pipeline - Intelligent document Q&A system",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py                          # Interactive mode
  python run.py --mode demo              # Run demonstrations
  python run.py --mode batch queries.txt # Batch process queries from file
  python run.py --mode test              # Run test suite
  python run.py --info                   # Show system information
        """
    )
    
    parser.add_argument(
        '--mode', 
        choices=['interactive', 'batch', 'demo', 'test'],
        default='interactive',
        help='Operation mode (default: interactive)'
    )
    
    parser.add_argument(
        'file',
        nargs='?',
        help='File path for batch mode (queries file)'
    )
    
    parser.add_argument(
        '--info',
        action='store_true',
        help='Show system information and exit'
    )
    
    parser.add_argument(
        '--config',
        action='store_true',
        help='Show configuration and exit'
    )
    
    args = parser.parse_args()
    
    # Handle special flags
    if args.info:
        print_system_info()
        return
    
    if args.config:
        print("⚙️  CONFIGURATION")
        print("=" * 40)
        print(f"Documents folder: {config.DOCUMENTS_DIR}")
        print(f"Database folder: {config.DATABASE_DIR}")
        print(f"Embedding model: {config.EMBEDDING_MODEL}")
        print(f"LLM model: {config.LLM_MODEL}")
        print(f"Chunk size: {config.CHUNK_SIZE}")
        print(f"Chunk overlap: {config.CHUNK_OVERLAP}")
        print(f"Max chunks per query: {config.MAX_CHUNKS_PER_QUERY}")
        return
    
    # Run based on mode
    try:
        if args.mode == 'interactive':
            run_interactive_mode()
        
        elif args.mode == 'batch':
            if not args.file:
                print("❌ Batch mode requires a queries file")
                print("Usage: python run.py --mode batch queries.txt")
                return
            run_batch_mode(args.file)
        
        elif args.mode == 'demo':
            run_demo_mode()
        
        elif args.mode == 'test':
            run_test_mode()
    
    except KeyboardInterrupt:
        print("\n\n👋 Operation cancelled by user")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        print("Please check your configuration and try again")


if __name__ == "__main__":
    main()