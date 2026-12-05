# RAGForge: document chat

App name and tagline are set in `frontend/src/brand.js` (and `<title>` in `frontend/index.html`).

## Upload → configure → build → chat

Per-document RAG: every uploaded document has its own folder, index and chat.
The old single-collection web pages (Knowledge Base, RAG Playground, Configuration) and their API routes were
removed on 2026-12-05; the CLI (`main.py`, `pipeline/`, `chroma_db/`) still works unchanged.

## Run it

```bash
# 1. Python packages (adds python-docx, beautifulsoup4, python-multipart)
pip install -r requirements.txt

# 2. Models (Ollama must be running: https://ollama.com/download)
python scripts/setup_models.py --list                  # what is installed
python scripts/setup_models.py --profile minimal       # gemma3:1b + nomic-embed-text, ~1 GB
python scripts/setup_models.py --profile recommended   # ~8.5 GB
python scripts/setup_models.py --profile all           # ~17 GB
python scripts/setup_models.py --only qwen3:4b bge-m3  # pick models
#   Windows shortcut: .\scripts\setup_models.ps1 -Profile recommended

# 2b. Vector databases (optional; ChromaDB, the default, is already in requirements.txt)
python scripts/setup_vectordbs.py --list               # what is installed
python scripts/setup_vectordbs.py --all                # FAISS, LanceDB, sqlite-vec, Qdrant + a self test each
python scripts/setup_vectordbs.py faiss qdrant         # pick stores
#   or: pip install -r requirements-vectordbs.txt      Windows: .\scripts\setup_vectordbs.ps1

# 3. Backend
uvicorn api:app --reload --port 8000

# 4. Frontend
cd frontend && npm run dev     # http://localhost:5173/documents

# Tests (Ollama is faked, no models needed)
python -m unittest tests.test_workspaces tests.test_evaluation tests.test_vector_dbs tests.test_document_management -v
# (tests for a vector database whose package is missing are skipped, with the pip command)
```

## The flow

1. **Upload** (`/documents`): drag in a PDF, Word (.docx), text, Markdown or HTML file (50 MB max).
   The backend saves it, extracts text, and rejects empty or scanned files straight away.
2. **Configure** (`/documents/:id/configure`): pick an installed embedding model and LLM, chunk size and
   overlap, then retrieval settings. A live preview shows chunk count and sample chunks. Each control has helper text.

   | Setting | Default | Stage |
   |---|---|---|
   | Chunk size / overlap | 800 / 150 characters | index (rebuild to change) |
   | Top-k (candidates retrieved) | 8 | query |
   | Similarity threshold | 0.5 cosine | query: weaker chunks are dropped; if none pass, the LLM is not called |
   | Rerank on/off | on | query: cross-encoder `ms-marco-MiniLM-L-6-v2` reorders the candidates |
   | Keep after reranking (top-n) | 4 | query: chunks sent to the LLM, at most top-k |
   | Temperature | 0.2 | query |

   Pipeline: retrieve top-k → drop below threshold → rerank and keep top-n → LLM. If reranking fails
   (for example sentence-transformers is missing), the answer still comes back in similarity order with a warning.
3. **Build**: chunks are embedded in batches into the chosen vector database (ChromaDB by default), in an index just for this document, with a progress bar.
   The exact settings are saved with the index (`manifest.json`), plus a history of past builds.
4. **Chat** (`/documents/:id/chat`): streamed answers with numbered citations. Clicking `[2]` highlights the passage,
   with its page or section and similarity score. History is saved per document.
   LLM, top-k, threshold, reranking, top-n and temperature can change at any time from Answer settings; changing the embedding model or chunking needs a rebuild.

`/models` lists installed Ollama models (classified as LLM or embedder from Ollama's own capability data)
and the recommended ones that are missing, with a Download button that streams `ollama pull` progress.

## Where things live

| Path | What it does |
|---|---|
| `workspaces/loaders.py` | PDF (per page), DOCX (headings + tables), Markdown and HTML (split by heading), TXT (encoding fallback) |
| `workspaces/indexer.py` | Chunking (reuses `ingestion/text_splitter.py`, never across pages/sections), batched embedding, background build |
| `workspaces/chat.py` | Retrieval, optional cross-encoder rerank, citation prompt, streaming, `<think>` stripping |
| `workspaces/models.py` | Installed model discovery and LLM/embedding classification |
| `workspaces/store.py` | Per-document folder: source file, parsed text, manifest, chat history |
| `workspaces/api.py` | FastAPI routes, mounted in `api.py` |
| `config/model_catalog.json` | Curated small models, shared by the setup script and the API |
| `documents/uploads/<id>/` | One folder per uploaded document: the original file, `vector_db/<store>/` (its own index in the chosen vector database, collection `ws_<id>`; documents indexed before 2026-12-05 keep ChromaDB directly in `vector_db/`), `manifest.json`, `parsed.json`, `chat.jsonl` (git-ignored) |

Documents uploaded with the first version (in `data/workspaces/`) are moved into `documents/uploads/` on the next
backend start, and their vectors are copied into their own `vector_db/`. The old CLI pipeline only reads PDFs at the
top level of `documents/`, so it never picks up these uploads.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/models` | Installed LLMs and embedders, plus catalog with install status |
| POST | `/api/models/pull` | Stream `ollama pull` progress (NDJSON) |
| GET | `/api/workspaces/options` | Formats, limits, defaults |
| GET | `/api/workspaces` | All uploaded documents |
| POST | `/api/workspaces/upload` | Upload one file (multipart) |
| GET / DELETE | `/api/workspaces/{id}` | Read or delete a document, its index and history |
| GET | `/api/workspaces/{id}/source` | Download the original file |
| POST | `/api/workspaces/{id}/chunk-preview` | Chunk stats for a size/overlap |
| POST | `/api/workspaces/{id}/build` | Start indexing (202, poll the workspace for progress) |
| PUT | `/api/workspaces/{id}/chat-settings` | Change LLM, top-k, temperature, rerank |
| POST | `/api/workspaces/{id}/chat` | Answer as JSON |
| POST | `/api/workspaces/{id}/chat/stream` | Answer as NDJSON events: `sources`, `token`..., `done` |
| GET / DELETE | `/api/workspaces/{id}/messages` | Chat history |

## Design decisions worth explaining in an interview

- **Index-time vs query-time settings.** Embedding model and chunking are baked into the vectors, so they are recorded
  on the index and changing them forces a rebuild. LLM, top-k, temperature and reranking are query-time and switch freely.
  The query is always embedded with the same model that built the index, and a vector-size mismatch is caught.
- **One collection per document** keeps experiments isolated and makes rebuilds and deletes clean.
- **Model-specific embedding prefixes** (`search_document:` / `search_query:` for nomic, query instructions for mxbai,
  arctic and EmbeddingGemma) are applied automatically from the catalog.
- **Structure-aware chunks**: a chunk never spans two pages or sections, so every citation points to one place.
- **Thinking models** (qwen3) run with thinking off, and any `<think>` text is removed even while streaming.

## Not done yet (good next steps)

- Evaluation: a small question/answer set per document, with hit rate, MRR and an LLM-judge faithfulness score.
- More chunkers (sentence, token, semantic) and retrievers (BM25, hybrid, MMR) behind the same interface.
- Export/import of a document's index (zip of manifest + vectors) and side-by-side comparison of two builds.
- OCR for scanned PDFs, and query logging for the Monitoring page.


## Evaluation, Compare and Monitoring (added 2026-12-05)

**Evaluation** (`/evaluation?doc=<id>`)
1. *Test questions*: the LLM reads evenly spaced ~700-character passages of the document and writes one question per
   passage, with the expected answer and an exact quote. You can also write questions yourself, delete them, or add more.
2. *Settings to test*: setup A starts as the document's current settings; turn on B to change anything
   (embedding model, chunk size/overlap, LLM, top-k, threshold, rerank, keep-n, temperature). Changed fields are highlighted.
3. *Run*: every question is answered with A (and B). Scores:
   | Metric | How |
   |---|---|
   | Retrieval hit rate | a chunk sent to the LLM contains the quote (or 70% of its words) |
   | MRR | 1 / rank of that chunk |
   | Correctness, relevance (1–5) | optional LLM judge, compares the answer to the expected answer |
   | Answer word overlap (F1) | word overlap with the expected answer, no judge needed |
   | “Not found” rate, average time | from the normal retrieval pipeline |
   Runs go in the background with progress and are kept as history (last 50).

Setups with different index settings get their own extra index in the same `vector_db/`
(collection `ws_<id>_v<hash>`), built once and reused; the document's own index is never touched.

**Compare** (`/compare?doc=<id>`): one question, two setups, answers and cited sources side by side. Not added to the
chat; saved in `eval/compare_history.json` (last 50).

**Monitoring** (`/monitoring`): every question asked in chat or Compare is logged to `query_log.jsonl` with retrieval,
first-token and total time, chunks retrieved / passed threshold / kept, best similarity and models. Clearing a chat
keeps the log. Older chat history is included automatically. Evaluation runs are not logged here.

New files in each document folder:

```
documents/uploads/<id>/
    query_log.jsonl               Monitoring
    eval/testset.json             test questions
    eval/run_<id>.json            one file per evaluation run
    eval/compare_history.json     Compare history
    eval/variants.json            extra indexes built for evaluation/compare
```

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/workspaces/{id}/eval` | Test set, runs, current settings |
| POST | `/api/workspaces/{id}/eval/questions/generate` | `{count, llm_model?, append?}` (background) |
| POST / DELETE | `/api/workspaces/{id}/eval/questions[/{qid}]` | Add one / delete one / clear |
| POST | `/api/workspaces/{id}/eval/runs` | `{setups: [A, B?], judge_model?}` (background) |
| GET / DELETE | `/api/workspaces/{id}/eval/runs/{run_id}` | Full results / delete |
| POST / GET | `/api/workspaces/{id}/compare` | Ask both setups / history |
| GET | `/api/monitoring` | Logged questions and latency summary |

Code: `workspaces/evaluation.py`, `indexer.ensure_index`, `store.py` (query log, eval files), pages
`frontend/src/pages/Evaluation`, `Compare`, `Monitoring`, shared `components/SetupEditor.jsx`, `styles/evaluation.css`.
Tests: `tests/test_evaluation.py` (Ollama faked).


## Selectable vector databases (added 2026-12-05)

Like models, the vector database is a choice. Five local stores sit behind one small interface in
`workspaces/vector_dbs.py` (`create_index`, `add`, `query` → text, metadata and cosine similarity,
`count`, `delete_index`, `release`):

| Store | Package | Kept in `documents/uploads/<id>/vector_db/` | Notes |
| --- | --- | --- | --- |
| ChromaDB (default) | `chromadb` | `chroma/` | HNSW, cosine |
| FAISS | `faiss-cpu` | `faiss/<collection>.faiss` + `.json` | exact inner product on normalised vectors; text and metadata kept by us in the JSON file |
| LanceDB | `lancedb` | `lancedb/<collection>.lance/` | brute-force cosine; metadata as a JSON column |
| SQLite + sqlite-vec | `sqlite-vec` | `sqlite_vec/index.db` | one file; `vec0` table with cosine distance + a table for text and metadata |
| Qdrant (local mode) | `qdrant-client` | `qdrant/` | no server; one process per folder; app keeps one client per folder |

- **Index-time setting.** Pick the store on the Configure page; it is saved in `manifest.json`
  (`index.vector_db`, `index.vector_store`, `index.vector_store_path`). Changing it needs a rebuild. The old
  index is removed only after the new one is complete; if the new build fails, the old one stays in use.
- **Old documents** have no `vector_db` in their manifest and are read as ChromaDB from `vector_db/`. Nothing is moved.
- **Missing packages fail gracefully**: the store shows "not installed" (disabled in dropdowns), and an API call
  that needs it returns 422 with the `pip install` command. Packages are only imported when a store is used.
- **Vector DBs page** (`/vector-dbs`): each store's package, installed version, needs, where it stores data, an
  **Install** button (runs `pip install <package>` in the backend's own Python, streams the output, then runs a
  self test) and a **Test** button (builds, queries and deletes a 3-vector index in a temp folder). Same thing from
  the command line: `scripts/setup_vectordbs.py`. Restart the backend after installing if the test says so.
- **Evaluation and Compare** have a "Vector database" field per setup. A different store builds an extra index for
  that setup (`ws_<id>_v<hash>` in `vector_db/<store>/`), once, then reuses it. The main index is not touched.
- **Monitoring** records the store and the vector search time (`search_ms`, without the query embedding) for every
  question, shows a "By vector database" panel and can filter by store.
- API: `GET /api/vector-dbs`, `POST /api/vector-dbs/{store}/install` (NDJSON stream), `POST /api/vector-dbs/{store}/test`;
  `vector_db` is accepted by `POST /workspaces/{id}/build` and in Evaluation/Compare setups.
