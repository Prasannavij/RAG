"""FastAPI routes for the upload -> configure -> build -> chat flow."""
import json
import shutil
import subprocess
import threading
import time
from contextlib import asynccontextmanager

import ollama
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field, model_validator

from workspaces import chat, evaluation, indexer, store, vector_dbs
from workspaces.loaders import EmptyDocument, UnsupportedFormat, format_for, load_document
from workspaces.models import is_installed, list_installed, models_overview, OllamaUnavailable
from workspaces.settings import (
    CHUNK_SIZE_RANGE, DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, DEFAULT_RERANK,
    DEFAULT_RERANK_TOP_N, DEFAULT_SIMILARITY_THRESHOLD, DEFAULT_TEMPERATURE, DEFAULT_TOP_K,
    MAX_UPLOAD_BYTES, RERANKER_MODEL, SUPPORTED_FORMATS, TOP_K_RANGE,
)

router = APIRouter(prefix="/api")


@asynccontextmanager
async def workspace_lifespan(app):
    indexer.migrate_first_version()
    indexer.mark_interrupted_builds()
    evaluation.mark_interrupted()
    yield
    vector_dbs.release_all()  # Qdrant local mode keeps its folder locked until closed


class ChunkSettings(BaseModel):
    chunk_size: int = Field(DEFAULT_CHUNK_SIZE, ge=CHUNK_SIZE_RANGE[0], le=CHUNK_SIZE_RANGE[1])
    chunk_overlap: int = Field(DEFAULT_CHUNK_OVERLAP, ge=0)

    @model_validator(mode="after")
    def overlap_below_half(self):
        if self.chunk_overlap > self.chunk_size // 2:
            raise ValueError("Chunk overlap must be at most half of the chunk size.")
        return self


def _valid_store(value):
    if value is not None and value not in vector_dbs.STORES:
        raise ValueError(f"Unknown vector database '{value}'. Choose one of: {', '.join(vector_dbs.STORES)}.")
    return value


class BuildRequest(ChunkSettings):
    embedding_model: str = Field(min_length=1, max_length=200)
    vector_db: str = vector_dbs.DEFAULT_STORE  # index-time: changing it needs a rebuild
    llm_model: str = Field(min_length=1, max_length=200)
    top_k: int = Field(DEFAULT_TOP_K, ge=TOP_K_RANGE[0], le=TOP_K_RANGE[1])
    temperature: float = Field(DEFAULT_TEMPERATURE, ge=0, le=1.5)
    rerank: bool = DEFAULT_RERANK
    rerank_top_n: int = Field(DEFAULT_RERANK_TOP_N, ge=TOP_K_RANGE[0], le=TOP_K_RANGE[1])
    similarity_threshold: float = Field(DEFAULT_SIMILARITY_THRESHOLD, ge=0, le=1)

    @model_validator(mode="after")
    def rerank_keeps_at_most_top_k(self):
        if self.rerank and self.rerank_top_n > self.top_k:
            raise ValueError("Chunks kept after reranking cannot be more than top-k.")
        _valid_store(self.vector_db)
        return self


class ChatSettings(BaseModel):
    # Reject unknown fields so a frontend/backend version mismatch fails loudly instead of being ignored.
    model_config = {"extra": "forbid"}

    llm_model: str | None = Field(None, min_length=1, max_length=200)
    top_k: int | None = Field(None, ge=TOP_K_RANGE[0], le=TOP_K_RANGE[1])
    temperature: float | None = Field(None, ge=0, le=1.5)
    rerank: bool | None = None
    rerank_top_n: int | None = Field(None, ge=TOP_K_RANGE[0], le=TOP_K_RANGE[1])
    similarity_threshold: float | None = Field(None, ge=0, le=1)


class ChatRequest(ChatSettings):
    question: str = Field(min_length=1, max_length=4000)


class PullRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200, pattern=r"^[\w.\-/:]+$")


def _load(workspace_id):
    try:
        manifest = store.load(workspace_id)
    except store.WorkspaceNotFound as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    manifest["building"] = indexer.is_building(workspace_id)
    return manifest


def _check_models(checks):
    """checks: (label, model name, 'embedding' | 'llm'). Raise 422 if a model is missing or the wrong kind."""
    checks = [check for check in checks if check[1]]
    if not checks:
        return
    try:
        installed = list_installed()
    except OllamaUnavailable as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    for label, name, kind in checks:
        if not is_installed(name, installed):
            raise HTTPException(status_code=422, detail=f"{label} '{name}' is not installed in Ollama.")
        match = next((m for m in installed if name in (m["name"], m["display_name"])), None)
        if match and match["kind"] != kind:
            raise HTTPException(status_code=422, detail=f"'{name}' is not an {'embedding model' if kind == 'embedding' else 'LLM'}.")


def _check_stores(stores):
    """422 with the install command when a chosen vector database cannot be used."""
    for name in {s for s in stores if s}:
        try:
            vector_dbs.require(name)
        except vector_dbs.UnknownStore as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except vector_dbs.StoreUnavailable as error:
            raise HTTPException(status_code=422, detail=str(error)) from error


def _ollama_error(error):
    return HTTPException(status_code=502, detail=f"Ollama request failed: {error}. Is Ollama running?")


# ---------- models ----------

@router.get("/models")
def get_models():
    return models_overview()


@router.post("/models/pull")
def pull_model(request: PullRequest):
    """Stream `ollama pull` progress as newline-delimited JSON."""
    def events():
        try:
            for progress in ollama.pull(request.name, stream=True):
                yield json.dumps({
                    "status": progress.get("status"),
                    "completed": progress.get("completed") or 0,
                    "total": progress.get("total") or 0,
                }) + "\n"
            yield json.dumps({"status": "success", "done": True}) + "\n"
        except Exception as error:
            yield json.dumps({"status": "error", "error": str(error), "done": True}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


# ---------- workspaces ----------

@router.get("/workspaces/options")
def workspace_options():
    return {
        "supported_formats": sorted(set(SUPPORTED_FORMATS.values())),
        "extensions": sorted(SUPPORTED_FORMATS),
        "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
        "defaults": {
            "chunk_size": DEFAULT_CHUNK_SIZE, "chunk_overlap": DEFAULT_CHUNK_OVERLAP,
            "top_k": DEFAULT_TOP_K, "temperature": DEFAULT_TEMPERATURE, "rerank": DEFAULT_RERANK,
            "rerank_top_n": DEFAULT_RERANK_TOP_N, "similarity_threshold": DEFAULT_SIMILARITY_THRESHOLD,
        },
        "reranker_model": RERANKER_MODEL,
        "api_version": 5,
        "default_vector_db": vector_dbs.DEFAULT_STORE,
        "vector_dbs": [{k: s[k] for k in ("key", "name", "installed", "summary", "package")} for s in vector_dbs.overview()],
        "storage_dir": str(store.storage_root()),
        "limits": {"chunk_size": CHUNK_SIZE_RANGE, "top_k": TOP_K_RANGE},
        "chunking_strategies": [indexer.CHUNKING_STRATEGY],
    }


@router.get("/workspaces")
def list_workspaces():
    return [{**item, "building": indexer.is_building(item["id"])} for item in store.list_all()]


@router.post("/workspaces/upload", status_code=201)
def upload(file: UploadFile = File(...)):
    file_name = store.safe_file_name(file.filename or "")
    try:
        kind = format_for(file_name)
    except UnsupportedFormat as error:
        raise HTTPException(status_code=415, detail=str(error)) from error

    workspace_id = store.new_id()
    folder = store.workspace_path(workspace_id)
    source_path = folder / file_name
    source_path.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    try:
        with open(source_path, "wb") as target:
            while block := file.file.read(1024 * 1024):
                size += len(block)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail=f"File is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
                target.write(block)
        if size == 0:
            raise HTTPException(status_code=422, detail="The file is empty.")

        started = time.perf_counter()
        try:
            kind, units = load_document(source_path, file_name)
        except EmptyDocument as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except Exception as error:
            raise HTTPException(status_code=422, detail=f"Could not read this {kind} file: {error}") from error

        text_chars = sum(len(unit["text"]) for unit in units)
        manifest = {
            "id": workspace_id,
            "file_name": file_name,
            "format": kind,
            "size_bytes": size,
            "status": "uploaded",
            "error": None,
            "created_at": store.now_iso(),
            "updated_at": store.now_iso(),
            "document": {
                "units": len(units),
                "unit_label": "pages" if kind == "PDF" else "sections",
                "characters": text_chars,
                "words": sum(len(unit["text"].split()) for unit in units),
                "parse_seconds": round(time.perf_counter() - started, 3),
                "preview": units[0]["text"][:600],
            },
            "index": None,
            "chat_settings": None,
            "progress": None,
        }
        return store.create(workspace_id, manifest, units)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    finally:
        file.file.close()


@router.get("/workspaces/{workspace_id}")
def get_workspace(workspace_id: str):
    return _load(workspace_id)


@router.delete("/workspaces/{workspace_id}")
def delete_workspace(workspace_id: str):
    manifest = _load(workspace_id)
    if manifest["building"]:
        raise HTTPException(status_code=409, detail="Wait for indexing to finish before deleting.")
    if evaluation.is_busy(workspace_id):
        raise HTTPException(status_code=409, detail="Wait for the evaluation to finish before deleting.")
    index = manifest.get("index") or {}
    db_path = index.get("vector_store_path")
    if not db_path:  # first-version index in the shared database, outside the document's folder
        vector_dbs.delete_index("chroma", None, store.collection_name(workspace_id))
    vector_dbs.release(store.workspace_path(workspace_id))  # close every store's files so the folder can be deleted
    store.remove(workspace_id)
    return {"deleted": workspace_id}


@router.get("/workspaces/{workspace_id}/source")
def download_source(workspace_id: str):
    manifest = _load(workspace_id)
    path = store.source_file(workspace_id, manifest["file_name"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Source file is missing.")
    return FileResponse(path, filename=manifest["file_name"])


@router.post("/workspaces/{workspace_id}/chunk-preview")
def chunk_preview(workspace_id: str, settings: ChunkSettings):
    _load(workspace_id)
    return indexer.chunk_preview(store.load_units(workspace_id), settings.chunk_size, settings.chunk_overlap)


@router.post("/workspaces/{workspace_id}/build", status_code=202)
def build(workspace_id: str, request: BuildRequest):
    _load(workspace_id)
    _check_models([("Embedding model", request.embedding_model, "embedding"), ("LLM", request.llm_model, "llm")])
    _check_stores([request.vector_db])
    try:
        indexer.start_build(workspace_id, request.model_dump())
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return _load(workspace_id)


@router.put("/workspaces/{workspace_id}/chat-settings")
def update_chat_settings(workspace_id: str, settings: ChatSettings):
    """Query-time settings can change freely; changing the embedding model needs a rebuild."""
    manifest = _load(workspace_id)
    if not manifest.get("chat_settings"):
        raise HTTPException(status_code=409, detail="Build the index first.")
    merged = chat.resolve_settings(manifest, settings.model_dump())
    if merged["rerank"] and merged["rerank_top_n"] > merged["top_k"]:
        raise HTTPException(status_code=422, detail="Chunks kept after reranking cannot be more than top-k.")
    return store.update(workspace_id, chat_settings=merged)


@router.get("/workspaces/{workspace_id}/messages")
def get_messages(workspace_id: str):
    _load(workspace_id)
    return store.read_messages(workspace_id)


@router.delete("/workspaces/{workspace_id}/messages")
def clear_messages(workspace_id: str):
    _load(workspace_id)
    store.clear_messages(workspace_id)
    return {"cleared": True}


def _overrides(request):
    return request.model_dump(exclude={"question"})


@router.post("/workspaces/{workspace_id}/chat")
def ask(workspace_id: str, request: ChatRequest):
    _load(workspace_id)
    try:
        return chat.answer(workspace_id, request.question.strip(), _overrides(request))
    except chat.IndexNotReady as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except (ollama.ResponseError, ConnectionError, TimeoutError) as error:
        raise _ollama_error(error) from error


@router.post("/workspaces/{workspace_id}/chat/stream")
def ask_stream(workspace_id: str, request: ChatRequest):
    manifest = _load(workspace_id)
    if manifest.get("status") != "ready":
        raise HTTPException(status_code=409, detail="This document has not been indexed yet. Build it first.")

    def events():
        try:
            for event in chat.answer_stream(workspace_id, request.question.strip(), _overrides(request)):
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except chat.IndexNotReady as error:
            yield json.dumps({"type": "error", "detail": str(error)}) + "\n"
        except Exception as error:
            yield json.dumps({"type": "error", "detail": f"Ollama request failed: {error}"}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


# ---------- evaluation, compare, monitoring ----------

class Setup(BaseModel):
    """One set of RAG settings to try. Anything left out uses the document's current settings."""
    model_config = {"extra": "forbid"}

    embedding_model: str | None = Field(None, min_length=1, max_length=200)
    chunk_size: int | None = Field(None, ge=CHUNK_SIZE_RANGE[0], le=CHUNK_SIZE_RANGE[1])
    chunk_overlap: int | None = Field(None, ge=0)
    vector_db: str | None = None
    llm_model: str | None = Field(None, min_length=1, max_length=200)
    top_k: int | None = Field(None, ge=TOP_K_RANGE[0], le=TOP_K_RANGE[1])
    temperature: float | None = Field(None, ge=0, le=1.5)
    rerank: bool | None = None
    rerank_top_n: int | None = Field(None, ge=TOP_K_RANGE[0], le=TOP_K_RANGE[1])
    similarity_threshold: float | None = Field(None, ge=0, le=1)


class GenerateRequest(BaseModel):
    count: int = Field(10, ge=1, le=evaluation.MAX_QUESTIONS)
    llm_model: str | None = Field(None, min_length=1, max_length=200)
    append: bool = False


class QuestionRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    expected_answer: str = Field(min_length=1, max_length=4000)


class RunRequest(BaseModel):
    setups: list[Setup] = Field(min_length=1, max_length=2)
    judge_model: str | None = Field(None, min_length=1, max_length=200)
    question_ids: list[str] | None = None


class CompareRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    setups: list[Setup] = Field(min_length=2, max_length=2)


def _ready_for_eval(workspace_id):
    manifest = _load(workspace_id)
    if manifest.get("status") != "ready":
        raise HTTPException(status_code=409, detail="This document has not been indexed yet. Build it first.")
    return manifest


def _check_setups(setups, judge_model=None):
    checks = []
    for setup in setups:
        checks.append(("Embedding model", setup.embedding_model, "embedding"))
        checks.append(("LLM", setup.llm_model, "llm"))
    checks.append(("Judge model", judge_model, "llm"))
    _check_models(checks)
    _check_stores([setup.vector_db for setup in setups])


def _eval_errors(call):
    try:
        return call()
    except evaluation.EvaluationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except chat.IndexNotReady as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except (ollama.ResponseError, ConnectionError, TimeoutError) as error:
        raise _ollama_error(error) from error


@router.get("/workspaces/{workspace_id}/eval")
def evaluation_overview(workspace_id: str):
    manifest = _load(workspace_id)
    ready = manifest.get("status") == "ready"
    return {
        "ready": ready,
        "base": evaluation.base_config(manifest) if ready else None,
        "testset": evaluation.get_testset(workspace_id),
        "generating": evaluation.is_generating(workspace_id),
        "running": evaluation.is_running(workspace_id),
        "runs": evaluation.list_runs(workspace_id),
        "extra_indexes": list(indexer.list_variants(workspace_id).values()),
    }


@router.post("/workspaces/{workspace_id}/eval/questions/generate", status_code=202)
def generate_questions(workspace_id: str, request: GenerateRequest):
    manifest = _ready_for_eval(workspace_id)
    model = request.llm_model or manifest["chat_settings"]["llm_model"]
    _check_models([("LLM", model, "llm")])
    return _eval_errors(lambda: evaluation.start_generation(workspace_id, request.count, model, request.append))


@router.post("/workspaces/{workspace_id}/eval/questions", status_code=201)
def add_question(workspace_id: str, request: QuestionRequest):
    _load(workspace_id)
    return evaluation.add_question(workspace_id, request.question.strip(), request.expected_answer.strip())


@router.delete("/workspaces/{workspace_id}/eval/questions/{question_id}")
def delete_question(workspace_id: str, question_id: str):
    _load(workspace_id)
    return _eval_errors(lambda: evaluation.delete_question(workspace_id, question_id))


@router.delete("/workspaces/{workspace_id}/eval/questions")
def clear_questions(workspace_id: str):
    _load(workspace_id)
    if evaluation.is_generating(workspace_id):
        raise HTTPException(status_code=409, detail="Questions are being generated. Wait for it to finish.")
    return evaluation.clear_questions(workspace_id)


@router.post("/workspaces/{workspace_id}/eval/runs", status_code=202)
def start_run(workspace_id: str, request: RunRequest):
    _ready_for_eval(workspace_id)
    _check_setups(request.setups, request.judge_model)
    setups = [setup.model_dump() for setup in request.setups]
    return _eval_errors(lambda: evaluation.start_run(workspace_id, setups, request.judge_model, request.question_ids))


@router.get("/workspaces/{workspace_id}/eval/runs/{run_id}")
def get_run(workspace_id: str, run_id: str):
    _load(workspace_id)
    return _eval_errors(lambda: evaluation.get_run(workspace_id, run_id))


@router.delete("/workspaces/{workspace_id}/eval/runs/{run_id}")
def delete_run(workspace_id: str, run_id: str):
    _load(workspace_id)
    run = _eval_errors(lambda: evaluation.get_run(workspace_id, run_id))
    if run.get("status") == "running":
        raise HTTPException(status_code=409, detail="This run is still in progress.")
    evaluation.delete_run(workspace_id, run_id)
    return {"deleted": run_id}


@router.post("/workspaces/{workspace_id}/compare")
def compare(workspace_id: str, request: CompareRequest):
    _ready_for_eval(workspace_id)
    _check_setups(request.setups)
    setups = [setup.model_dump() for setup in request.setups]
    return _eval_errors(lambda: evaluation.compare(workspace_id, request.question.strip(), setups))


@router.get("/workspaces/{workspace_id}/compare")
def compare_history(workspace_id: str):
    _load(workspace_id)
    return evaluation.compare_history(workspace_id)


# ---------- vector databases ----------

_installing = set()
_installing_lock = threading.Lock()


def _store_or_404(name):
    if name not in vector_dbs.STORES:
        raise HTTPException(status_code=404, detail=f"Unknown vector database '{name}'.")
    return name


@router.get("/vector-dbs")
def get_vector_dbs():
    return {"default": vector_dbs.DEFAULT_STORE, "stores": vector_dbs.overview()}


@router.post("/vector-dbs/{name}/test")
def test_vector_db(name: str):
    return vector_dbs.self_test(_store_or_404(name))


@router.post("/vector-dbs/{name}/install")
def install_vector_db(name: str):
    """pip install the store's package into the backend's own Python, then run the self test.
    Streams newline-delimited JSON: {"line"} for pip output, then {"done", "ok", "test"}."""
    _store_or_404(name)
    with _installing_lock:
        if name in _installing:
            raise HTTPException(status_code=409, detail="This package is already being installed.")
        _installing.add(name)

    def events():
        try:
            command = vector_dbs.pip_command(name)
            yield json.dumps({"line": "$ " + " ".join(command[2:])}) + "\n"
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                       encoding="utf-8", errors="replace")
            for line in process.stdout:
                if line.strip():
                    yield json.dumps({"line": line.rstrip()}) + "\n"
            code = process.wait()
            if code != 0:
                yield json.dumps({"done": True, "ok": False,
                                  "error": f"pip exited with code {code}. See the output above."}) + "\n"
                return
            test = vector_dbs.self_test(name)
            note = None if test["ok"] else "Installed, but the test failed. Restart the backend and press Test again."
            yield json.dumps({"done": True, "ok": test["ok"], "test": test, "error": note}) + "\n"
        except Exception as error:
            yield json.dumps({"done": True, "ok": False, "error": f"Install failed: {error}"}) + "\n"
        finally:
            with _installing_lock:
                _installing.discard(name)

    return StreamingResponse(events(), media_type="application/x-ndjson")


@router.get("/monitoring")
def monitoring(limit: int = 300):
    return evaluation.monitoring(max(1, min(limit, 2000)))
