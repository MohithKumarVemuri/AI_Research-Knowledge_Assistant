# AI Research & Knowledge Assistant

A production-oriented Retrieval-Augmented Generation (RAG) backend that ingests PDF documents, answers questions with citations, compares and summarizes documents, automatically classifies documents using a **Keras 3 neural network running on the PyTorch backend with TF-IDF features**, and maintains conversational memory across a session. The system is exposed as a REST API using **FastAPI**.

---

# Features

- 📄 PDF upload and processing
- 📑 Text extraction with page-level metadata
- ✂️ Sliding-window intelligent chunking
- 🔍 Google Gemini embeddings
- 🗄️ ChromaDB vector database
- 🧠 Semantic, Keyword & Hybrid Search
- 🤖 Retrieval-Augmented Generation (RAG)
- 📚 Grounded answers with citations
- 💬 Conversation memory using SQLite
- 📊 Multi-document comparison
- 📝 Automatic document summarization
- 🏷️ Document classification using Keras 3 + TF-IDF
- 📈 Analytics dashboard APIs
- 📖 Interactive Swagger Documentation

---

# Project Overview

| Capability | Module |
|------------|--------|
| PDF Upload & Management | `routes/document_routes.py` |
| PDF Parsing | `src/document_processing/pdf_parser.py` |
| Chunking | `src/document_processing/chunker.py` |
| Embeddings & Vector Store | `src/vector_store/manager.py` |
| Search (Semantic / Keyword / Hybrid) | `routes/search_routes.py` |
| Question Answering (RAG) | `src/rag/qa_chain.py` |
| Summarization | `src/rag/summarizer.py` |
| Multi-document Comparison | `src/rag/comparator.py` |
| Document Classification | `src/ml/` |
| Analytics | `src/analytics/metrics.py` |

---

# System Architecture

```
                    PDF Upload
                        │
                        ▼
             PDF Parser (PyMuPDF/pypdf)
                        │
                        ▼
       Keras Document Classifier
      (PyTorch Backend + TF-IDF)
                        │
                        ▼
                 Intelligent Chunker
                        │
                        ▼
              Gemini Embedding Model
                        │
                        ▼
                 ChromaDB Vector DB
                        │
                        ▼
          Semantic / Keyword Retrieval
                        │
                        ▼
             Gemini 2.5 Flash LLM
                        │
                        ▼
        Grounded Response + Citations
```

---

# Technology Stack

| Component | Technology |
|-----------|------------|
| Backend Framework | FastAPI |
| ASGI Server | Uvicorn |
| Programming Language | Python 3.12+ |
| Database | SQLite + SQLAlchemy |
| Vector Database | ChromaDB |
| Embedding Model | Gemini Embedding (`gemini-embedding-001`) |
| LLM | Gemini 2.5 Flash |
| Machine Learning | Keras 3 (PyTorch Backend) |
| Feature Extraction | TF-IDF (scikit-learn) |
| PDF Processing | PyMuPDF / pypdf |
| Testing | Pytest |

---

# Project Structure

```text
ai-research-assistant/
│
├── config/
│   └── settings.py
│
├── data/
│   ├── dataset/
│   ├── raw_documents/
│   └── vector_db/
│
├── models/
│   ├── classifier.keras
│   ├── tfidf_vectorizer.pickle
│   └── labels.json
│
├── routes/
│   ├── analytics_routes.py
│   ├── analysis_routes.py
│   ├── document_routes.py
│   └── search_routes.py
│
├── src/
│   ├── analytics/
│   ├── database/
│   ├── document_processing/
│   ├── ml/
│   ├── rag/
│   └── vector_store/
│
├── tests/
├── main.py
├── requirements.txt
└── README.md
```

---

# Setup Instructions

## 1. Clone Repository

```bash
git clone https://github.com/<your-username>/AI-Research-Assistant.git

cd AI-Research-Assistant
```

---

## 2. Create Virtual Environment

Windows

```bash
python -m venv venv

venv\Scripts\activate
```

Linux / macOS

```bash
python3 -m venv venv

source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Configure Environment Variables

Create a `.env` file.

```env
GEMINI_API_KEY=YOUR_API_KEY

GEMINI_CHAT_MODEL=gemini-2.5-flash

GEMINI_EMBEDDING_MODEL=gemini-embedding-001

MODEL_PATH=./models/classifier.keras

TOKENIZER_PATH=./models/tfidf_vectorizer.pickle

LABELS_PATH=./models/labels.json

DATABASE_URL=sqlite:///./storage/research_assistant.db

RAW_DOCS_DIR=./storage/raw_docs

CHROMA_PERSIST_DIR=./storage/chroma_db

CHUNK_SIZE=1000

CHUNK_OVERLAP=200

TOP_K=5
```

---

## 5. Train the Document Classifier

```bash
python -m src.ml.train_classifier
```

This generates:

- `classifier.keras`
- `tfidf_vectorizer.pickle`
- `labels.json`

---

## 6. Run the Application

```bash
uvicorn main:app --reload
```

Open Swagger documentation:

```
http://localhost:8000/docs
```

---

# API Documentation

## Document Management

| Endpoint | Description |
|-----------|-------------|
| POST `/documents/upload` | Upload and process PDF |
| GET `/documents/` | List uploaded documents |
| GET `/documents/{doc_id}` | Get document metadata |
| DELETE `/documents/{doc_id}` | Delete document |
| POST `/documents/{doc_id}/reprocess` | Reprocess uploaded document |

---

## Search & Question Answering

| Endpoint | Description |
|-----------|-------------|
| POST `/search/query` | Retrieve relevant chunks |
| POST `/search/ask` | Ask questions using RAG |

---

## Analysis APIs

| Endpoint | Description |
|-----------|-------------|
| GET `/analysis/summarize/{doc_id}` | Document summary |
| POST `/analysis/compare` | Compare multiple documents |
| POST `/analysis/classify` | Classify uploaded document |

---

## Analytics APIs

| Endpoint | Description |
|-----------|-------------|
| GET `/analytics` | Overall project analytics |
---

# Machine Learning Pipeline

The document classification module is built using **Keras 3** with the **PyTorch backend** and uses **TF-IDF** features extracted using scikit-learn.

## Workflow

```
Research Document
        │
        ▼
Text Cleaning
        │
        ▼
TF-IDF Vectorizer
        │
        ▼
Keras Neural Network
(PyTorch Backend)
        │
        ▼
Softmax Layer
        │
        ▼
Predicted Category
```

### Dataset

The classifier is trained using a synthetic research-paper dataset covering multiple AI and Computer Science domains.

Example categories include:

- Artificial Intelligence
- Machine Learning
- Computer Vision
- Natural Language Processing
- Robotics
- Cyber Security
- Data Science

### Model Artifacts

After training, the following files are generated:

```
models/
│── classifier.keras
│── tfidf_vectorizer.pickle
└── labels.json
```

The classifier is automatically loaded during document upload and predicts the document category.

---

# Retrieval-Augmented Generation (RAG) Pipeline

The RAG pipeline enables grounded question answering over uploaded research documents.

```
PDF Upload
      │
      ▼
Extract Text
      │
      ▼
Chunk Document
      │
      ▼
Generate Gemini Embeddings
      │
      ▼
Store in ChromaDB
      │
      ▼
Retrieve Top-K Relevant Chunks
      │
      ▼
Gemini 2.5 Flash
      │
      ▼
Grounded Answer
      │
      ▼
Citations Returned
```

Every answer is generated using retrieved document context instead of relying solely on the language model's prior knowledge.

---

# Chunking Strategy

The project uses a sliding-window chunking strategy.

Configuration:

```
Chunk Size      : 1000 Characters
Chunk Overlap   : 200 Characters
```

Each chunk stores:

- Document ID
- File Name
- Page Number
- Chunk Text

This enables accurate page-level citations during question answering.

---

# Search Modes

The system supports three retrieval modes.

### Semantic Search

Uses Gemini embeddings to retrieve semantically similar chunks.

Recommended for:

- Conceptual questions
- Natural language queries

---

### Keyword Search

Uses exact keyword matching.

Recommended for:

- Acronyms
- API names
- Numerical values

---

### Hybrid Search

Combines semantic and keyword retrieval.

Recommended as the default search mode because it balances recall and precision.

---

# Conversation Memory

The assistant maintains conversation history using SQLite.

For every session:

- Previous user questions are stored.
- Assistant responses are stored.
- Recent conversation history is retrieved before generating new answers.

This allows follow-up questions such as:

```
"What are its limitations?"

"What about page 5?"

"Explain that again."
```

without requiring the user to repeat the entire context.

---

# Analytics

The analytics module provides insights into system usage.

Available metrics include:

- Total uploaded documents
- Total document chunks
- Total embeddings
- Questions answered
- Category distribution
- Most queried documents

---

# Testing

The project has been tested end-to-end.

Verified Components:

- PDF Upload
- PDF Parsing
- Text Extraction
- Chunk Generation
- Document Classification
- Gemini Embeddings
- ChromaDB Storage
- Semantic Retrieval
- Hybrid Search
- Question Answering
- Conversation Memory
- Citations
- Analytics
- FastAPI
- Swagger Documentation

---

# Assumptions

- Single-user deployment.
- Documents are processed synchronously during upload.
- Google Gemini is used for both embeddings and answer generation.
- SQLite is sufficient for development and academic demonstration.
- The bundled classifier dataset is intended for demonstrating the pipeline rather than benchmarking classification accuracy.

---

# Limitations

Current limitations include:

- No OCR support for scanned PDFs.
- Processing occurs synchronously and may take longer for large documents.
- SQLite is not intended for large-scale production deployments.
- Keyword search uses a lightweight matching approach rather than BM25.
- The classifier is trained on a synthetic dataset and may not generalize to all research domains.

---

# Future Improvements

Potential enhancements include:

- OCR support for scanned documents
- Background document processing with Celery or RQ
- Docker containerization
- PostgreSQL database support
- User authentication and authorization
- Multi-user document management
- BM25 keyword retrieval
- Cross-encoder reranking
- Streaming LLM responses
- Continuous classifier retraining
- CI/CD integration with GitHub Actions

---

# Technologies Used

- FastAPI
- Python
- SQLAlchemy
- SQLite
- ChromaDB
- Google Gemini
- Keras 3
- PyTorch Backend
- scikit-learn
- TF-IDF
- PyMuPDF / pypdf
- Uvicorn
- Pytest

---

# Author

**Mohith Kumar Vemuri**

Computer Science Engineer (AI Specialization)

This project demonstrates an end-to-end AI-powered Research & Knowledge Assistant that combines Retrieval-Augmented Generation (RAG), semantic search, document intelligence, and machine learning classification. The system integrates FastAPI, Google Gemini, ChromaDB, and a Keras 3 neural network running on the PyTorch backend to provide grounded question answering with citations over uploaded research documents.

---

# License

This project is intended for educational and academic purposes.