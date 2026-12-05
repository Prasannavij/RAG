# RAGForge

RAGForge is a local, fully configurable Retrieval-Augmented Generation (RAG) platform. You upload a document,
choose how it is chunked, embedded and stored, build an index for it, and then chat with it. Every answer comes
with citations back to the source passages. Models run locally through [Ollama](https://ollama.com), and the
vector database is your choice, so no provider lock-in and your data stays on your machine.

Each uploaded document gets its own folder, index and chat history, which makes it easy to experiment with
different setups, evaluate them and compare the results side by side.

## Features

- **Upload** PDF, DOCX, TXT, Markdown and HTML documents.
- **Configure** chunk size and overlap, the embedding model, the vector database and retrieval settings
  (top-k, optional cross-encoder reranking), with a live chunk preview.
- **Build** a per-document index in the background with progress reporting.
- **Chat with citations**: streaming answers grounded in the retrieved chunks, with source references and a
  persistent chat history per document.
- **Models page**: see the curated LLM and embedding models (from `config/model_catalog.json`), which are
  installed in Ollama, and pull new ones.
- **Vector DB choice**: ChromaDB (default), FAISS, LanceDB, sqlite-vec or Qdrant (local mode), with install and
  self-test from the UI.
- **Evaluation**: generate a test set of questions from the document (or write your own), then run it against
  one or two setups (A/B) and get retrieval hit rate, MRR, answer word-F1, an optional LLM judge score
  (correctness and relevance) and latency.
- **Compare**: ask the same question across several setups (models, chunking, retrieval) and compare answers.
  Setups that change the index get their own index, so the document's main index is never touched.
- **Monitoring**: query volume, average / p50 / p95 latency, retrieval and first-token time, "not found" rate
  and per-model usage across all documents.

## Architecture

```mermaid
flowchart LR
    UI["React + Vite frontend<br/>(frontend/)"] -- "REST + streaming<br/>http://localhost:8000" --> API["FastAPI backend<br/>(api.py, workspaces/api.py)"]
    API --> LOAD["Loaders + chunker<br/>(workspaces/loaders.py)"]
    API --> IDX["Indexer<br/>(workspaces/indexer.py)"]
    API --> CHAT["Chat + retrieval<br/>(workspaces/chat.py)"]
    API --> EVAL["Evaluation + compare<br/>(workspaces/evaluation.py)"]
    IDX --> VDB[("Vector DB per document<br/>Chroma / FAISS / LanceDB /<br/>sqlite-vec / Qdrant")]
    CHAT --> VDB
    CHAT --> RR["Reranker<br/>(sentence-transformers)"]
    IDX --> OLL["Ollama<br/>embeddings + LLMs"]
    CHAT --> OLL
    EVAL --> OLL
    API --> FS[("documents/uploads/&lt;id&gt;/")]
```

Flow: **upload → configure → build → chat**, with evaluation, compare and monitoring on top of the built index.

## Prerequisites

- **Python 3.10+** (developed on 3.13)
- **Node.js 18+** and npm (developed on Node 24)
- **Ollama** running locally: <https://ollama.com/download>

## Setup

```powershell
# 1. Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1          # macOS/Linux: source venv/bin/activate

# 2. Install the core Python dependencies
pip install -r requirements.txt

# 3. Optional: extra vector databases (ChromaDB is already included)
pip install -r requirements-vectordbs.txt
#   or install and self-test them:
python scripts/setup_vectordbs.py --list      # what is installed
python scripts/setup_vectordbs.py --all       # FAISS, LanceDB, sqlite-vec, Qdrant
python scripts/setup_vectordbs.py faiss qdrant
#   Windows shortcut: .\scripts\setup_vectordbs.ps1

# 4. Pull the Ollama models (Ollama must be running)
python scripts/setup_models.py --list                  # catalog and what is installed
python scripts/setup_models.py --profile minimal       # gemma3:1b + nomic-embed-text, ~1 GB
python scripts/setup_models.py --profile recommended   # ~8.5 GB
python scripts/setup_models.py --only qwen3:4b bge-m3  # pick models
#   Windows shortcut: .\scripts\setup_models.ps1 -Profile recommended

# 5. Install the frontend dependencies
cd frontend
npm install
```

## Running

Start the backend and the frontend in two terminals from the project root.

```powershell
# Backend (FastAPI on http://localhost:8000, API docs at /docs)
uvicorn api:app --reload --port 8000
```

```powershell
# Frontend (Vite on http://localhost:5173)
cd frontend
npm run dev
```

Open <http://localhost:5173/documents>, upload a document, configure it, build it and start chatting.

Configuration through environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `VITE_API_URL` | `http://localhost:8000` | Backend URL used by the frontend |
| `FRONTEND_ORIGINS` | `http://localhost:5173,...` | Allowed CORS origins for the backend |
| `RAG_UPLOAD_DIR` | `documents/uploads` | Where uploaded documents and their indexes live |
| `RAG_DATA_DIR` | `data` | Legacy app data directory |

The original command-line pipeline still works: `python main.py` ingests `documents/` into `chroma_db/` and
answers questions in the terminal.

## Storage layout

Everything about a document lives in its own folder, so it can be backed up, moved or deleted as a unit:

```
documents/uploads/<id>/
├── <original file>      # the uploaded document
├── manifest.json        # name, status, chunking / model / vector DB settings
├── parsed.json          # extracted text units
├── chat.jsonl           # chat history
├── query_log.jsonl      # timings and retrieval stats per question (Monitoring)
├── eval/                # evaluation test set and runs
└── vector_db/           # the index (chroma/, faiss/, lancedb/, sqlite_vec/ or qdrant/)
```

`documents/uploads/`, `data/`, `chroma_db/` and all vector database files are git-ignored, so user documents and
indexes are never committed.

## Tests

Ollama is faked in the tests, so no models are needed. Tests for a vector database whose package is not
installed are skipped with the pip command to install it.

```powershell
python -m unittest tests.test_workspaces tests.test_evaluation tests.test_vector_dbs tests.test_document_management -v
```

## Project structure

```
.
├── api.py                    # FastAPI app (CORS, health, mounts the workspace router)
├── workspaces/               # per-document RAG: upload, index, chat, evaluation, vector DBs, models
│   ├── api.py                # REST routes (/workspaces, /models, /vector-dbs, /monitoring)
│   ├── loaders.py            # PDF / DOCX / TXT / MD / HTML parsing and chunking
│   ├── indexer.py            # background index builds
│   ├── chat.py               # retrieval, reranking, grounded answers with citations
│   ├── evaluation.py         # test sets, runs, metrics, compare
│   ├── vector_dbs.py         # Chroma, FAISS, LanceDB, sqlite-vec, Qdrant adapters
│   ├── models.py, catalog.py # Ollama model catalog and pulls
│   └── settings.py, store.py # paths, defaults and the per-document manifest store
├── config/                   # settings.py (CLI) and model_catalog.json
├── ingestion/ embeddings/ retrieval/ generation/ prompts/ pipeline/ vectorstore/ evaluation/
│                             # the original CLI pipeline modules (main.py)
├── scripts/                  # setup_models.py / .ps1, setup_vectordbs.py / .ps1
├── tests/                    # unittest suites
├── frontend/                 # React + Vite + Tailwind UI
│   └── src/pages/            # Documents, Models, VectorDbs, Evaluation, Compare, Monitoring, Dashboard
├── docs/                     # extra documentation (DOCUMENT_CHAT.md)
├── requirements.txt          # core runtime dependencies
└── requirements-vectordbs.txt# optional vector databases
```

## Roadmap

- Hosted LLM and embedding providers (OpenAI, Anthropic, Gemini, Cohere) alongside Ollama
- Multi-document knowledge bases with cross-document retrieval
- Hybrid search (BM25 + vectors) and more reranking options
- Export and import of a document's index and settings as a single archive
- Re-index prompts when the embedding model or vector DB changes
- Richer evaluation metrics (faithfulness, context precision and recall) and run history charts
- Authentication and multi-user workspaces
- Docker Compose setup for one-command start
