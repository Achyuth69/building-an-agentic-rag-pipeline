"""
Example usage of the Agentic RAG Pipeline
Demonstrates different ways to use the system
"""

from agentic_rag import AgenticRAGPipeline
import time


def basic_usage_example():
    """Basic usage example"""
    print("🔥 Basic Usage Example")
    print("=" * 50)
    
    # Initialize the pipeline
    rag = AgenticRAGPipeline()
    
    # Test queries
    queries = [
        "What is machine learning?",
        "Summarize the main points from the PDF",
        "How does neural network training work?",
        "What information is in the document about AI?"
    ]
    
    for query in queries:
        print(f"\n❓ Query: {query}")
        answer = rag.query(query)
        print(f"🤖 Answer: {answer}")
        time.sleep(1)  # Small delay for readability


def custom_configuration_example():
    """Example with custom configuration"""
    print("\n🛠️  Custom Configuration Example")
    print("=" * 50)
    
    # Custom configuration
    rag = AgenticRAGPipeline(
        pdf_folder="custom_docs",
        persist_directory="custom_db"
    )
    
    # Test with custom setup
    query = "What is artificial intelligence?"
    print(f"\n❓ Query: {query}")
    answer = rag.query(query)
    print(f"🤖 Answer: {answer}")


def batch_processing_example():
    """Example of processing multiple queries in batch"""
    print("\n📦 Batch Processing Example")
    print("=" * 50)
    
    rag = AgenticRAGPipeline()
    
    # Batch of queries
    batch_queries = [
        "Define artificial intelligence",
        "What are the benefits of automation?",
        "Explain deep learning concepts",
        "How do recommendation systems work?",
        "What is natural language processing?"
    ]
    
    results = []
    for i, query in enumerate(batch_queries, 1):
        print(f"\n[{i}/{len(batch_queries)}] Processing: {query}")
        answer = rag.query(query)
        results.append({"query": query, "answer": answer})
        print(f"✅ Completed")
    
    # Display results
    print("\n📋 Batch Results:")
    print("-" * 50)
    for i, result in enumerate(results, 1):
        print(f"\n{i}. Q: {result['query']}")
        print(f"   A: {result['answer'][:100]}...")


def interactive_session_example():
    """Example of an interactive session"""
    print("\n💬 Interactive Session Example")
    print("=" * 50)
    
    rag = AgenticRAGPipeline()
    
    # Simulate an interactive conversation
    conversation = [
        "Hello, what can you help me with?",
        "What is machine learning?",
        "Can you explain it in simpler terms?",
        "What are some real-world applications?",
        "Thank you for the information!"
    ]
    
    print("🎭 Simulated Conversation:")
    for i, user_input in enumerate(conversation, 1):
        print(f"\n👤 User: {user_input}")
        
        if "hello" in user_input.lower() or "thank you" in user_input.lower():
            # Handle greetings and thanks
            if "hello" in user_input.lower():
                response = "Hello! I'm an AI assistant that can answer questions directly or search through your documents. What would you like to know?"
            else:
                response = "You're welcome! Feel free to ask more questions anytime."
        else:
            response = rag.query(user_input)
        
        print(f"🤖 Assistant: {response}")
        time.sleep(1)


def performance_test_example():
    """Example performance testing"""
    print("\n⚡ Performance Test Example")
    print("=" * 50)
    
    rag = AgenticRAGPipeline()
    
    test_queries = [
        "What is AI?",
        "Explain machine learning",
        "Define neural networks",
        "What is deep learning?",
        "How does NLP work?"
    ]
    
    total_time = 0
    for i, query in enumerate(test_queries, 1):
        start_time = time.time()
        answer = rag.query(query)
        end_time = time.time()
        
        query_time = end_time - start_time
        total_time += query_time
        
        print(f"Query {i}: {query_time:.2f}s - {query}")
    
    avg_time = total_time / len(test_queries)
    print(f"\n📊 Performance Summary:")
    print(f"   Total time: {total_time:.2f}s")
    print(f"   Average time per query: {avg_time:.2f}s")
    print(f"   Queries per minute: {60/avg_time:.1f}")


def main():
    """Run all examples"""
    print("🚀 AGENTIC RAG PIPELINE - EXAMPLES")
    print("=" * 60)
    
    try:
        # Run examples
        basic_usage_example()
        custom_configuration_example()
        batch_processing_example()
        interactive_session_example()
        performance_test_example()
        
        print("\n✅ All examples completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Error running examples: {e}")
        print("💡 Make sure you have installed all requirements: pip install -r requirements.txt")


if __name__ == "__main__":
    main()