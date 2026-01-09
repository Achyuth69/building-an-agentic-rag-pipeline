# Contributing to Agentic RAG Pipeline

Thank you for your interest in contributing to the Agentic RAG Pipeline! This document provides guidelines for contributing to the project.

## 🚀 Getting Started

1. Fork the repository
2. Clone your fork locally
3. Install dependencies: `pip install -r requirements.txt`
4. Create a new branch for your feature: `git checkout -b feature-name`

## 🛠️ Development Setup

### Prerequisites
- Python 3.8+
- Git
- 4GB+ RAM for model loading

### Installation
```bash
git clone https://github.com/yourusername/agentic-rag-pipeline.git
cd agentic-rag-pipeline
pip install -r requirements.txt
```

### Running Tests
```bash
python test_pipeline.py
```

## 📝 How to Contribute

### Reporting Bugs
- Use the GitHub issue tracker
- Include Python version, OS, and error messages
- Provide steps to reproduce the issue

### Suggesting Features
- Open an issue with the "enhancement" label
- Describe the feature and its use case
- Explain why it would be valuable

### Code Contributions

#### Areas for Contribution
- **File Format Support**: Add support for Word, TXT, HTML files
- **UI Improvements**: Web interface using Streamlit/Gradio
- **Performance**: Optimization and caching improvements
- **Models**: Support for different LLMs and embeddings
- **Documentation**: Tutorials, examples, and guides

#### Code Style
- Follow PEP 8 Python style guidelines
- Use type hints for function parameters
- Add comprehensive docstrings
- Include error handling for all operations

#### Pull Request Process
1. Update documentation if needed
2. Add tests for new functionality
3. Ensure all tests pass
4. Update README.md if necessary
5. Submit pull request with clear description

## 🧪 Testing Guidelines

- Write unit tests for new functions
- Test both success and error cases
- Include integration tests for major features
- Verify performance doesn't degrade

## 📚 Documentation

- Update docstrings for new functions
- Add examples for new features
- Update README.md for user-facing changes
- Include type hints and parameter descriptions

## 🎯 Project Structure

```
agentic-rag-pipeline/
├── agentic_rag.py          # Core pipeline
├── config.py               # Configuration
├── utils.py                # Utility functions
├── run.py                  # CLI interface
├── test_pipeline.py        # Tests
├── example_usage.py        # Examples
├── documents/              # PDF storage
└── README.md              # Documentation
```

## 🤝 Community Guidelines

- Be respectful and inclusive
- Help others learn and grow
- Share knowledge and best practices
- Provide constructive feedback

## 📄 License

By contributing, you agree that your contributions will be licensed under the MIT License.

## 🙏 Recognition

Contributors will be acknowledged in the project README and release notes.

Thank you for helping make the Agentic RAG Pipeline better! 🎉