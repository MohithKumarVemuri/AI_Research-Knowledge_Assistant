# AI Research & Knowledge Assistant

A production-oriented RAG backend that ingests PDF documents, answers questions
with citations, compares and summarizes across documents, auto-classifies
documents with a TensorFlow model, and keeps conversational memory across a
session — all exposed as a REST API via FastAPI.

Tested end-to-end in this repo: PDF parsing, chunking, TensorFlow training +
inference, database layer, and all API endpoints boot and respond correctly.
The only pieces that require a live `GEMINI_API_KEY` to run are embeddings and
LLM generation (search/QA/summarize/compare) — everything else works offline.

---

## 1. Project Overview

| Capability | Where it lives |
|---|---|
| PDF upload, metadata tracking, delete, reprocess | `routes/document_routes.py` |
| Text extraction with page numbers | `src/document_processing/pdf_parser.py` |
| Chunking (sliding window + boundary snapping) | `src/document_processing/chunker.py` |
| Embeddings + vector indexing (ChromaDB) | `src/vector_store/manager.py` |
| Semantic / Keyword / Hybrid search | `src/vector_store/manager.py`, `routes/search_routes.py` |
| RAG QA with citations + conversation memory | `src/rag/qa_chain.py` |
| Multi-tier summarization | `src/rag/summarizer.py` |
| Multi-document comparison | `src/rag/comparator.py` |
| TensorFlow document classifier (train + infer) | `src/ml/` |
| Analytics (docs, chunks, top-queried, questions answered) | `src/analytics/metrics.py` |

---

## 2. Architecture

```
        ┌────────────────┐
        │   PDF Upload   │
        └───────┬────────┘
                │
                ▼
   ┌────────────────────────┐        ┌──────────────────────────┐
   │  PDF Parser (PyMuPDF)  │──────► │  TensorFlow Classifier    │
   │  page-level text       │        │  (.keras model)           │
   └───────────┬────────────┘        └──────────────────────────┘
               │
               ▼
   ┌────────────────────────┐
   │  Chunker (sliding win.  │
   │  + boundary snapping)   │
   └───────────┬────────────┘
               │
               ▼
   ┌────────────────────────┐        ┌──────────────────────────┐
   │  Gemini Embeddings      │──────► │  ChromaDB Vector Index    │
   └────────────────────────┘        └────────────┬─────────────┘
                                                   │
                                                   ▼
   ┌────────────────────────┐        ┌──────────────────────────┐
   │  Query + Session Memory │──────► │  RAG Prompt + Citations   │──► Answer
   │  (SQLite chat history)  │        │  (Gemini generation)      │
   └────────────────────────┘        └──────────────────────────┘
```

**Request flow for QA:** query → retrieve session history from SQLite →
retrieve top-k chunks (semantic / keyword / hybrid) from ChromaDB → build a
grounded prompt (context + history) → Gemini generates the answer → response
returned with per-chunk citations (`document`, `page`) → turn saved back to
chat history.

---

## 3. Technology Stack

- **API layer**: FastAPI + Uvicorn
- **PDF parsing**: PyMuPDF (`fitz`) — chosen over `pypdf` for reliable page-indexed extraction
- **Vector DB**: ChromaDB (local, persistent, zero external infra)
- **Embeddings + LLM**: Google Gemini via the current `google-genai` SDK
  (`gemini-embedding-001` for embeddings, `gemini-2.5-flash` for generation)
- **ML classification**: TensorFlow / Keras (`TextVectorization` + Dense network)
- **Metadata DB**: SQLite via SQLAlchemy (swap `DATABASE_URL` for Postgres in production)
- **Testing**: pytest

> **Note on the reference brief:** the assignment brief's example code uses
> `google.generativeai` and OpenAI. This project uses the current,
> non-deprecated `google-genai` SDK and Gemini throughout (matching prior
> project work), since `google.generativeai` no longer receives updates.

---

## 4. Setup Instructions

```bash
# 1. Clone and enter the repo
git clone <your-repo-url>
cd ai-research-assistant

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# edit .env and set GEMINI_API_KEY=<your key>  (get one at https://ai.google.dev/gemini-api/docs/api-key)

# 5. Train the TensorFlow classifier (one-time; ~15 seconds on CPU)
python -m src.ml.train_classifier

# 6. Run the API
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000/docs** for interactive Swagger UI.

### Running tests
```bash
pytest tests/ -v
```
`test_parser.py` and `test_ml.py` run fully offline. `test_rag.py` exercises
keyword search only (no API key needed) — semantic/hybrid search and all LLM
calls require `GEMINI_API_KEY` and aren't covered by automated tests here.

---

## 5. Environment Variables

| Variable | Description | Default |
|---|---|---|
| `GEMINI_API_KEY` | Google Gemini API key | *(required)* |
| `GEMINI_CHAT_MODEL` | Generation model | `gemini-2.5-flash` |
| `GEMINI_EMBED_MODEL` | Embedding model | `models/gemini-embedding-001` |
| `RAW_DOCS_DIR` | Uploaded PDF storage path | `./data/raw_documents` |
| `VECTOR_DB_DIR` | ChromaDB persistence path | `./data/vector_db` |
| `DATASET_DIR` | Classifier training data path | `./data/dataset` |
| `MODEL_PATH` | Saved classifier model path | `./models/tf_classifier.keras` |
| `TOKENIZER_PATH` | (reserved for alt. vectorizers) | `./models/tokenizer.pickle` |
| `LABELS_PATH` | Saved category label list | `./models/labels.json` |
| `DATABASE_URL` | SQLAlchemy connection string | `sqlite:///./data/app.db` |
| `CHUNK_SIZE` | Max characters per chunk | `1000` |
| `CHUNK_OVERLAP` | Overlap between adjacent chunks | `150` |
| `TOP_K` | Chunks retrieved per query | `4` |

---

## 6. API Documentation

Full interactive docs at `/docs` (Swagger) once running. Summary:

### Document Management (`/documents`)
- `POST /documents/upload` — upload a PDF (multipart `file`); runs the full pipeline (parse → classify → chunk → embed → index) synchronously and returns the document record.
- `GET /documents/` — list all documents with status/category/chunk counts.
- `GET /documents/{doc_id}` — get one document's metadata.
- `DELETE /documents/{doc_id}` — remove file, DB row, and vector index entries.
- `POST /documents/{doc_id}/reprocess` — re-run the pipeline (e.g. after a chunking-strategy change).

### Search & QA (`/search`)
- `POST /search/query` — raw retrieval only (no LLM). Body: `{query, doc_ids?, mode, top_k}`, `mode` ∈ `semantic|keyword|hybrid`.
- `POST /search/ask` — full RAG QA. Body: `{query, session_id, doc_ids?, mode}`. Returns `{answer, citations, retrieved_context, grounded}`. Uses `session_id` to pull prior turns for pronoun resolution ("its limitations").

### Analysis (`/analysis`)
- `GET /analysis/summarize/{doc_id}` — returns Executive / Technical / Bullet / Key Takeaways sections.
- `POST /analysis/compare` — body `{doc_ids: [...], focus_query?}`; returns a structured comparison (methodologies, pros/cons, similarities, differences, implementation, conclusions).
- `POST /analysis/classify` — body `{doc_id}`; re-runs the TF classifier on an already-indexed document.

### Analytics (`/analytics`)
- `GET /analytics/` — total documents, total chunks/embeddings, questions answered, category distribution, top-5 most-queried documents.

A Postman collection can be generated directly from the live OpenAPI schema at `/openapi.json`.

---

## 7. Chunking Strategy (justification)

- **Chunk size ~1000 characters, overlap ~150** — large enough to hold a
  coherent paragraph/idea, small enough for precise retrieval.
- Chunking is done **per page**, not across the whole document, so every
  chunk carries exactly one correct `page_number` for citation.
- The splitter prefers breaking on a paragraph (`\n\n`) or sentence (`. `)
  boundary near the target chunk size instead of cutting mid-sentence,
  improving both readability and embedding quality.

## 8. Search Modes (when to use each)

- **Semantic** — best for conceptual, natural-language questions where the
  answer may use different wording than the query.
- **Keyword** — best for exact-term lookups (an API name, acronym, specific
  number) where semantic search can drift toward loosely related text.
- **Hybrid** (default) — merges both rankings; recommended as the general
  default because it doesn't lose rare exact terms while still capturing
  conceptual matches.

## 9. TensorFlow Classifier — Design Notes

- **Dataset**: `src/ml/dataset_prep.py` ships a small synthetic dataset (seed
  sentences per category, recombined) so the whole pipeline runs offline out
  of the box. Swap `load_dataset()` for a real labeled CSV (e.g. arXiv
  abstracts) for production-quality accuracy — the training code doesn't care
  where the (text, label) pairs come from.
- **Feature engineering**: a `TextVectorization` layer learns the vocabulary
  directly from training text (no external tokenizer dependency).
- **Architecture**: Embedding → GlobalAveragePooling1D → Dense(128, relu) →
  Dropout(0.3) → Dense(64, relu) → Dropout(0.3) → Dense(softmax).
- **Persistence format**: saved as native Keras `.keras`, **not** `.h5`. This
  deviates from the brief's example, deliberately: saving a model containing
  a `TextVectorization` layer to HDF5 does not reliably restore the learned
  vocabulary lookup table on load (a known Keras/TensorFlow limitation) —
  confirmed while building this project, where `.h5`-loaded models threw
  `Table not initialized` at inference time. `.keras` serializes the
  vocabulary correctly and is Keras's own recommended format going forward.
- **Verified in this repo**: training converges to 100% validation accuracy
  on the synthetic set in ~15 seconds on CPU, and a *freshly loaded* model
  (simulating a real upload-time inference call in a new process) correctly
  classified out-of-sample sentences for Computer Vision, Cyber Security, and
  Robotics with 90–99% confidence.

## 10. Conversation Memory

Implemented as a simple SQL-backed rolling buffer (`ChatMessage` table,
filtered by `session_id`, most recent N turns). This is intentionally simple
rather than a heavier framework-managed memory object, since a flat recent-
turns buffer is sufficient to resolve pronoun references like "its
limitations" in a prompt, and keeps the dependency surface small.

---

## 11. Assumptions

- Single-tenant, no authentication (see Bonus/Future Improvements).
- One Gemini API key configuration for both embeddings and generation.
- Document processing runs synchronously on upload (acceptable for
  moderate-size PDFs and assignment-scale usage); see Future Improvements for
  making this a background task.
- The bundled classifier dataset is synthetic and meant to demonstrate a
  correct, working pipeline — not a benchmark-grade classifier.

## 12. Limitations

- No authentication/authorization or multi-user isolation.
- Upload endpoint blocks on the full pipeline (parse+classify+chunk+embed);
  large PDFs will have a slow request.
- Keyword search is a simple term-overlap scorer, not true BM25.
- No reranking model on top of retrieval.
- No OCR — scanned/image-only PDFs will yield no extractable text.

## 13. Future Improvements

- Move processing to a background task/queue (Celery/RQ) with status polling.
- Add authentication (API keys or OAuth) and per-user document scoping.
- Swap the term-overlap keyword search for real BM25 (e.g. `rank_bm25`).
- Add a cross-encoder reranker after retrieval for higher-precision citations.
- Replace the synthetic classifier dataset with real labeled abstracts and
  add a periodic retraining job.
- Containerize with Docker Compose (API + Postgres) and add CI (pytest + lint)
  on push.
