import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from workspaces import store
from workspaces.api import router as workspace_router, workspace_lifespan


app = FastAPI(title="RAGForge API", lifespan=workspace_lifespan)
cors_origins = os.getenv(
    "FRONTEND_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,"
    "http://localhost:4173,http://127.0.0.1:4173",
).split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in cors_origins if origin.strip()],
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Content-Type"],
)

# Upload -> configure -> build -> chat, evaluation, compare and monitoring (one index per document).
# The old single-collection routes (/api/query, /api/ingest, /api/knowledge-base, /api/configuration)
# were removed with the Knowledge Base, RAG Playground and Configuration pages. The CLI (main.py) still works.
app.include_router(workspace_router)


@app.get("/api/health")
def health():
    documents = store.list_all()
    return {
        "status": "ok",
        "documents": len(documents),
        "ready": sum(1 for item in documents if item.get("status") == "ready"),
    }
