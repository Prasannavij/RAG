import os
from pathlib import Path

from config.settings import BASE_DIR

# Every uploaded document gets its own folder here, holding the original file, its own
# vector database (vector_db/), the extracted text, its settings and its chat history:
#   documents/uploads/<id>/<original file>, manifest.json, parsed.json, chat.jsonl, vector_db/
# The old CLI pipeline only reads PDFs at the top of documents/, so it never picks these up.
WORKSPACE_DIR = Path(os.getenv("RAG_UPLOAD_DIR", BASE_DIR / "documents" / "uploads"))
VECTOR_DB_DIRNAME = "vector_db"

# Where the first version kept them; moved into WORKSPACE_DIR automatically on startup.
DATA_DIR = Path(os.getenv("RAG_DATA_DIR", BASE_DIR / "data"))
LEGACY_WORKSPACE_DIR = DATA_DIR / "workspaces"
LEGACY_CHROMA_DIR = DATA_DIR / "workspace_chroma"
CATALOG_PATH = BASE_DIR / "config" / "model_catalog.json"

MAX_UPLOAD_BYTES = int(os.getenv("RAG_MAX_UPLOAD_MB", "50")) * 1024 * 1024

SUPPORTED_FORMATS = {
    ".pdf": "PDF",
    ".docx": "Word",
    ".txt": "Text",
    ".md": "Markdown",
    ".markdown": "Markdown",
    ".html": "HTML",
    ".htm": "HTML",
}

# Defaults offered on the configure step.
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 8               # candidates fetched from the vector store
DEFAULT_RERANK = True
DEFAULT_RERANK_TOP_N = 4        # chunks kept after reranking (sent to the LLM)
DEFAULT_SIMILARITY_THRESHOLD = 0.5  # drop chunks with cosine similarity below this
DEFAULT_TEMPERATURE = 0.2
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CHUNK_SIZE_RANGE = (100, 4000)
TOP_K_RANGE = (1, 20)
EMBED_BATCH_SIZE = 16
CHAT_HISTORY_TURNS = 3  # earlier question/answer pairs sent to the LLM for follow-ups
