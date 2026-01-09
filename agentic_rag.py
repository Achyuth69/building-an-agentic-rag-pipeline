"""
Agentic RAG Pipeline Implementation


This implementation creates an intelligent RAG system that decides whether to search
documents or answer directly based on the user's query intent.
"""

import os
import glob
from typing import List, Optional
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline


class AgenticRAGPipeline:
    """
    An intelligent RAG pipeline that decides whether to search documents
    or answer directly based on query analysis.
    """
    
    def __init__(self, pdf_folder: str = "documents", persist_directory: str = "chroma_db"):
        self.pdf_folder = pdf_folder
        self.persist_directory = persist_directory
        self.vectorstore = None
        self.llm = None
        self.retriever = None
        
        # Keywords that indicate document search is needed
        self.search_keywords = [
            "pdf", "document", "file", "summary", "summarize", 
            "extract", "find", "search", "what does", "according to",
            "in the document", "from the file"
        ]
        
        self._setup_components()
    
    def _setup_components(self):
        """Initialize all pipeline components"""
        print("🚀 Initializing Agentic RAG Pipeline...")
        
        # Step 1: Load documents
        documents = self._load_documents()
        
        if documents:
            # Step 2: Split documents into chunks
            chunks = self._chunk_documents(documents)
            
            # Step 3: Create embeddings and vector store
            self._create_vector_store(chunks)
        
        # Step 4: Initialize the language model
        self._setup_llm()
        
        print("✅ Pipeline initialization complete!")
    
    def _load_documents(self) -> List:
        """
        Step 1: Loading the Knowledge
        Scan folder for PDFs and load them page by page
        """
        print(f"📚 Loading documents from {self.pdf_folder}...")
        
        # Create documents folder if it doesn't exist
        os.makedirs(self.pdf_folder, exist_ok=True)
        
        documents = []
        pdf_files = glob.glob(os.path.join(self.pdf_folder, "*.pdf"))
        
        if not pdf_files:
            print(f"⚠️  No PDF files found in {self.pdf_folder}")
            print(f"   Please add PDF files to the '{self.pdf_folder}' folder")
            return documents
        
        for pdf_path in pdf_files:
            try:
                print(f"   Loading: {os.path.basename(pdf_path)}")
                loader = PyPDFLoader(pdf_path)
                docs = loader.load()
                documents.extend(docs)
            except Exception as e:
                print(f"   ❌ Error loading {pdf_path}: {e}")
        
        print(f"   Loaded {len(documents)} pages from {len(pdf_files)} PDF files")
        return documents
    
    def _chunk_documents(self, documents: List) -> List:
        """
        Step 2: Chunking
        Split documents into manageable chunks with overlap
        """
        print("✂️  Chunking documents...")
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=80,  # Preserve semantic context across breaks
            length_function=len,
        )
        
        chunks = text_splitter.split_documents(documents)
        print(f"   Created {len(chunks)} chunks")
        return chunks
    
    def _create_vector_store(self, chunks: List):
        """
        Step 3: Embeddings & Vector Store
        Convert text to vectors and store in ChromaDB
        """
        print("🔢 Creating embeddings and vector store...")
        
        # Using all-MiniLM-L6-v2 - small, fast model for local development
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        
        # Create or load vector store
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=self.persist_directory
        )
        
        # Create retriever
        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3}  # Return top 3 most relevant chunks
        )
        
        print("   ✅ Vector store created successfully")
    
    def _setup_llm(self):
        """
        Step 4: The Brain
        Initialize the language model for generating answers
        """
        print("🧠 Setting up language model...")
        
        try:
            # Load Google's Flan-T5 model
            model_name = "google/flan-t5-base"
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            
            # Create pipeline
            pipe = pipeline(
                "text2text-generation",
                model=model,
                tokenizer=tokenizer,
                max_length=512,
                temperature=0.7,
                do_sample=True
            )
            
            self.llm = HuggingFacePipeline(pipeline=pipe)
            print("   ✅ Language model loaded successfully")
            
        except Exception as e:
            print(f"   ❌ Error loading language model: {e}")
            print("   💡 Tip: Make sure you have enough RAM and a stable internet connection")
            raise
    
    def _should_search_documents(self, query: str) -> bool:
        """
        Step 5: The Agent - Decision Making
        Analyze user intent to decide whether to search documents
        """
        query_lower = query.lower()
        
        # Check if query contains search-indicating keywords
        for keyword in self.search_keywords:
            if keyword in query_lower:
                return True
        
        return False
    
    def _search_and_answer(self, query: str) -> str:
        """Search documents and generate answer based on retrieved context"""
        if not self.retriever:
            return "❌ No documents available for search. Please add PDF files to the documents folder."
        
        try:
            # Retrieve relevant documents
            docs = self.retriever.invoke(query)
            
            if not docs:
                return "❌ No relevant information found in the documents."
            
            # Combine retrieved context
            context = "\n\n".join([doc.page_content for doc in docs])
            
            # Create prompt for the LLM
            prompt = f"""Based on the following context, answer the question accurately and concisely.

Context:
{context}

Question: {query}

Answer:"""
            
            # Generate answer
            response = self.llm.invoke(prompt)
            return response
            
        except Exception as e:
            return f"❌ Error during document search: {e}"
    
    def _direct_answer(self, query: str) -> str:
        """Generate direct answer without document search"""
        try:
            prompt = f"Answer the following question clearly and helpfully: {query}"
            response = self.llm.invoke(prompt)
            return response
        except Exception as e:
            return f"❌ Error generating answer: {e}"
    
    def query(self, user_input: str) -> str:
        """
        Step 6: The Execution Loop
        Main method to process user queries
        """
        if not user_input.strip():
            return "Please provide a question or query."
        
        print(f"\n🤔 Analyzing query: '{user_input}'")
        
        # Agent decision: Should we search documents?
        if self._should_search_documents(user_input):
            print("🔍 Decision: Searching documents...")
            return self._search_and_answer(user_input)
        else:
            print("💭 Decision: Answering directly...")
            return self._direct_answer(user_input)


def main():
    """Demo function to test the Agentic RAG Pipeline"""
    print("=" * 60)
    print("🤖 AGENTIC RAG PIPELINE DEMO")
    print("=" * 60)
    
    # Initialize the pipeline
    rag = AgenticRAGPipeline()
    
    # Example queries
    test_queries = [
        "What is artificial intelligence?",  # Should answer directly
        "Summarize the PDF document",        # Should search documents
        "How do I write a resume?",          # Should answer directly
        "What does the document say about machine learning?"  # Should search documents
    ]
    
    print("\n🧪 Testing with example queries:")
    print("-" * 40)
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        answer = rag.query(query)
        print(f"Answer: {answer}")
        print("-" * 40)
    
    # Interactive mode
    print("\n🎯 Interactive Mode (type 'quit' to exit):")
    while True:
        user_query = input("\nYour question: ").strip()
        
        if user_query.lower() in ['quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break
        
        if user_query:
            answer = rag.query(user_query)
            print(f"\n🤖 Answer: {answer}")


if __name__ == "__main__":
    main()