# Agentic RAG Pipeline

An intelligent Retrieval-Augmented Generation (RAG) system that decides whether to search documents or answer directly based on query analysis.

## 🌟 Features

- **Intelligent Query Routing**: Automatically decides whether to search documents or provide direct answers
- **Local & Private**: Runs entirely on your machine - no API keys required
- **PDF Document Processing**: Automatically loads and processes PDF files
- **Semantic Search**: Uses vector embeddings for meaningful document retrieval
- **Efficient Chunking**: Smart text splitting with overlap to preserve context
- **Interactive Interface**: Command-line interface for testing and exploration

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- At least 4GB RAM (for model loading)
- Internet connection (for initial model downloads)

### Installation

1. Clone this repository:
```bash
git clone <your-repo-url>
cd "Building an Agentic RAG Pipeline"
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

Or use the automated installer:
```bash
python install.py
```

### Usage

1. **Add PDF Documents** (Optional):
   - Place your PDF files in the `documents/` folder
   - The system works without documents but will only provide direct answers

2. **Run the Pipeline**:
```bash
python run.py
```

3. **Test with Example Queries**:
   - The system will enter interactive mode
   - Try different types of questions to see the intelligent routing in action

## 📝 Example Queries

### Document Search Queries (when PDFs are available):
- "Summarize the PDF document"
- "What does the document say about machine learning?"
- "Find information about artificial intelligence in the files"
- "Extract key points from the document"

### Direct Answer Queries:
- "What is artificial intelligence?"
- "How do I write a resume?"
- "Explain machine learning concepts"
- "What are the benefits of automation?"

## 🏗️ Architecture

The pipeline consists of 6 key components:

1. **Document Loading**: Scans and loads PDF files from a specified folder
2. **Text Chunking**: Splits documents into manageable chunks with semantic overlap
3. **Vector Embeddings**: Converts text to numerical vectors using sentence-transformers
4. **Vector Storage**: Stores embeddings in ChromaDB for fast retrieval
5. **Agent Decision Making**: Analyzes query intent to route appropriately
6. **Response Generation**: Uses Google's Flan-T5 model for answer generation

## 🔧 Configuration

### Customizing the Pipeline

You can modify the configuration in `config.py`:

```python
# Model settings
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "google/flan-t5-base"

# Text processing
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
MAX_CHUNKS_PER_QUERY = 3
```

### Adding Search Keywords

Modify the `search_keywords` list in `config.py` to customize when document search is triggered.

## 🛠️ Technical Details

### Models Used

- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`
  - Lightweight and fast
  - Good semantic understanding
  - Perfect for local development

- **Language Model**: `google/flan-t5-base`
  - Instruction-following model
  - Great for RAG tasks
  - Reasonable size for local deployment

### Vector Database

- **ChromaDB**: Persistent vector storage
- **Similarity Search**: Retrieves top 3 most relevant chunks
- **Automatic Persistence**: Database saved locally for reuse

## 📊 Performance Tips

1. **Memory Usage**: The models require ~2-4GB RAM
2. **First Run**: Initial model downloads may take time
3. **Document Size**: Optimal chunk size is 500 characters with 80-character overlap
4. **Query Optimization**: Use specific keywords to trigger document search

## 🎯 Use Cases

- **Document Q&A**: Query your PDF documents intelligently
- **Research Assistant**: Get answers from your research papers
- **Knowledge Base**: Build a searchable knowledge repository
- **Educational Tool**: Learn about RAG and agentic AI systems

## 🧪 Testing

Run the test suite:
```bash
python test_pipeline.py
```

Run examples:
```bash
python example_usage.py
```

## 🤝 Contributing

Feel free to submit issues, feature requests, or pull requests to improve this implementation.

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

This implementation is based on the article: [Building an Agentic RAG Pipeline](https://github.com/Achyuth69/building-an-agentic-rag-pipeline)
