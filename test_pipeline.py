"""
Test suite for the Agentic RAG Pipeline
"""

import unittest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch, MagicMock

from agentic_rag import AgenticRAGPipeline
from utils import validate_query, clean_text, estimate_tokens, format_time


class TestAgenticRAGPipeline(unittest.TestCase):
    """Test cases for the main pipeline"""
    
    def setUp(self):
        """Set up test environment"""
        self.test_dir = tempfile.mkdtemp()
        self.docs_dir = Path(self.test_dir) / "documents"
        self.db_dir = Path(self.test_dir) / "chroma_db"
        self.docs_dir.mkdir()
    
    def tearDown(self):
        """Clean up test environment"""
        shutil.rmtree(self.test_dir, ignore_errors=True)
    
    def test_initialization(self):
        """Test pipeline initialization"""
        with patch('agentic_rag.AgenticRAGPipeline._setup_components'):
            pipeline = AgenticRAGPipeline(
                pdf_folder=str(self.docs_dir),
                persist_directory=str(self.db_dir)
            )
            self.assertEqual(pipeline.pdf_folder, str(self.docs_dir))
            self.assertEqual(pipeline.persist_directory, str(self.db_dir))
    
    def test_should_search_documents(self):
        """Test document search decision logic"""
        with patch('agentic_rag.AgenticRAGPipeline._setup_components'):
            pipeline = AgenticRAGPipeline()
            
            # Should search
            self.assertTrue(pipeline._should_search_documents("Summarize the PDF"))
            self.assertTrue(pipeline._should_search_documents("What does the document say?"))
            self.assertTrue(pipeline._should_search_documents("Find information in the file"))
            
            # Should not search
            self.assertFalse(pipeline._should_search_documents("What is AI?"))
            self.assertFalse(pipeline._should_search_documents("How do neural networks work?"))
            self.assertFalse(pipeline._should_search_documents("Explain machine learning"))
    
    def test_query_validation(self):
        """Test query input validation"""
        with patch('agentic_rag.AgenticRAGPipeline._setup_components'):
            pipeline = AgenticRAGPipeline()
            
            # Empty query
            result = pipeline.query("")
            self.assertIn("Please provide", result)
            
            # Whitespace only
            result = pipeline.query("   ")
            self.assertIn("Please provide", result)


class TestUtilityFunctions(unittest.TestCase):
    """Test cases for utility functions"""
    
    def test_validate_query(self):
        """Test query validation function"""
        # Valid queries
        result = validate_query("What is artificial intelligence?")
        self.assertTrue(result['valid'])
        self.assertEqual(result['word_count'], 4)
        self.assertTrue(result['is_question'])
        
        # Invalid queries
        result = validate_query("")
        self.assertFalse(result['valid'])
        
        result = validate_query("Hi")
        self.assertFalse(result['valid'])
        
        result = validate_query("A" * 1001)
        self.assertFalse(result['valid'])
    
    def test_clean_text(self):
        """Test text cleaning function"""
        # Test whitespace normalization
        result = clean_text("  Hello    world  \n\n  ")
        self.assertEqual(result, "Hello world")
        
        # Test special character removal
        result = clean_text("Hello\x00world\ufffd")
        self.assertEqual(result, "Helloworld")
        
        # Test empty input
        result = clean_text("")
        self.assertEqual(result, "")
        
        result = clean_text(None)
        self.assertEqual(result, "")
    
    def test_estimate_tokens(self):
        """Test token estimation function"""
        # Test basic estimation (1 token ≈ 4 characters)
        result = estimate_tokens("Hello world")  # 11 characters
        self.assertEqual(result, 2)  # 11 // 4 = 2
        
        result = estimate_tokens("This is a longer sentence with more words")  # 42 characters
        self.assertEqual(result, 10)  # 42 // 4 = 10
    
    def test_format_time(self):
        """Test time formatting function"""
        # Test milliseconds
        result = format_time(0.5)
        self.assertEqual(result, "500ms")
        
        # Test seconds
        result = format_time(5.5)
        self.assertEqual(result, "5.5s")
        
        # Test minutes
        result = format_time(125.5)
        self.assertEqual(result, "2m 5.5s")


class TestIntegration(unittest.TestCase):
    """Integration tests"""
    
    def setUp(self):
        """Set up integration test environment"""
        self.test_dir = tempfile.mkdtemp()
        self.docs_dir = Path(self.test_dir) / "documents"
        self.db_dir = Path(self.test_dir) / "chroma_db"
        self.docs_dir.mkdir()
    
    def tearDown(self):
        """Clean up integration test environment"""
        shutil.rmtree(self.test_dir, ignore_errors=True)
    
    @patch('agentic_rag.HuggingFaceEmbeddings')
    @patch('agentic_rag.HuggingFacePipeline')
    @patch('agentic_rag.AutoTokenizer')
    @patch('agentic_rag.AutoModelForSeq2SeqLM')
    def test_pipeline_without_documents(self, mock_model, mock_tokenizer, mock_pipeline, mock_embeddings):
        """Test pipeline behavior with no documents"""
        # Mock the components
        mock_tokenizer.from_pretrained.return_value = MagicMock()
        mock_model.from_pretrained.return_value = MagicMock()
        mock_pipeline.return_value = MagicMock()
        mock_embeddings.return_value = MagicMock()
        
        # Create pipeline
        pipeline = AgenticRAGPipeline(
            pdf_folder=str(self.docs_dir),
            persist_directory=str(self.db_dir)
        )
        
        # Test direct answer (should work)
        with patch.object(pipeline, '_direct_answer', return_value="Mocked direct answer"):
            result = pipeline.query("What is AI?")
            self.assertEqual(result, "Mocked direct answer")
        
        # Test document search (should return no documents message)
        result = pipeline.query("Summarize the PDF")
        self.assertIn("No documents available", result)


class TestErrorHandling(unittest.TestCase):
    """Test error handling scenarios"""
    
    def test_model_loading_error(self):
        """Test handling of model loading errors"""
        with patch('agentic_rag.AutoTokenizer.from_pretrained', side_effect=Exception("Model not found")):
            with patch('agentic_rag.AgenticRAGPipeline._load_documents', return_value=[]):
                with self.assertRaises(Exception):
                    AgenticRAGPipeline()
    
    def test_document_loading_error(self):
        """Test handling of document loading errors"""
        test_dir = tempfile.mkdtemp()
        docs_dir = Path(test_dir) / "documents"
        docs_dir.mkdir()
        
        # Create a fake PDF file that will cause loading error
        fake_pdf = docs_dir / "fake.pdf"
        fake_pdf.write_text("This is not a real PDF")
        
        try:
            with patch('agentic_rag.AgenticRAGPipeline._setup_llm'):
                with patch('agentic_rag.AgenticRAGPipeline._create_vector_store'):
                    pipeline = AgenticRAGPipeline(pdf_folder=str(docs_dir))
                    # Should handle the error gracefully
                    self.assertIsNotNone(pipeline)
        finally:
            shutil.rmtree(test_dir, ignore_errors=True)


def run_performance_tests():
    """Run performance benchmarks"""
    print("\n🚀 Running Performance Tests...")
    print("=" * 50)
    
    # Test query processing speed
    test_queries = [
        "What is artificial intelligence?",
        "How does machine learning work?",
        "Explain neural networks",
        "What are the applications of AI?",
        "Define deep learning"
    ]
    
    import time
    
    for query in test_queries:
        start_time = time.time()
        
        # Simulate query processing
        result = validate_query(query)
        cleaned = clean_text(query)
        tokens = estimate_tokens(query)
        
        end_time = time.time()
        duration = end_time - start_time
        
        print(f"Query: {query[:30]}...")
        print(f"  Processing time: {format_time(duration)}")
        print(f"  Tokens: {tokens}")
        print(f"  Valid: {result['valid']}")
        print()


def main():
    """Run all tests"""
    print("🧪 AGENTIC RAG PIPELINE - TEST SUITE")
    print("=" * 60)
    
    # Run unit tests
    print("\n📋 Running Unit Tests...")
    unittest.main(argv=[''], exit=False, verbosity=2)
    
    # Run performance tests
    run_performance_tests()
    
    print("\n✅ All tests completed!")


if __name__ == "__main__":
    main()