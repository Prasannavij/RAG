"""One folder per uploaded document, everything about it kept together.

documents/uploads/<id>/
    <original file>  the uploaded document, unchanged
    vector_db/<store>/ this document's own index in the chosen vector database (chroma, faiss, lancedb,
                     sqlite_vec, qdrant; collection ws_<id>). Older documents: ChromaDB directly in vector_db/
    parsed.json      text units from the loader
    manifest.json    status, document stats, index settings, chat settings
    chat.jsonl       chat history, one message per line
    query_log.jsonl  timings and retrieval stats of every question (kept when chat is cleared; Monitoring)
    eval/            evaluation test set, runs, compare history and extra indexes (see workspaces/evaluation.py)
"""
import json
import os
import re
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from workspaces.settings import LEGACY_WORKSPACE_DIR, VECTOR_DB_DIRNAME, WORKSPACE_DIR

_ID = re.compile(r"^[a-f0-9]{12}$")
_lock = threading.RLock()


class WorkspaceNotFound(LookupError):
    pass


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id():
    return uuid.uuid4().hex[:12]


def collection_name(workspace_id):
    return f"ws_{workspace_id}"


def safe_file_name(name):
    name = Path(name.replace("\\", "/")).name
    name = re.sub(r"[^\w.\- ()]+", "_", name).strip(" .")
    return name[:150] or "document"


def workspace_path(workspace_id):
    if not isinstance(workspace_id, str) or not _ID.fullmatch(workspace_id):
        raise WorkspaceNotFound("Unknown document workspace.")
    return WORKSPACE_DIR / workspace_id


def vector_db_path(workspace_id):
    return workspace_path(workspace_id) / VECTOR_DB_DIRNAME


def source_file(workspace_id, file_name):
    folder = workspace_path(workspace_id)
    path = folder / file_name
    return path if path.exists() else folder / "source" / file_name  # first-version layout


def storage_root():
    return WORKSPACE_DIR.resolve()


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def create(workspace_id, manifest, units):
    folder = workspace_path(workspace_id)
    with _lock:
        _write_json(folder / "parsed.json", units)
        _write_json(folder / "manifest.json", manifest)
    return load(workspace_id)


def load(workspace_id):
    path = workspace_path(workspace_id) / "manifest.json"
    if not path.exists():
        raise WorkspaceNotFound("Unknown document workspace.")
    with _lock, open(path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    folder = path.parent.resolve()
    manifest["folder"] = str(folder)
    manifest["source_path"] = str(source_file(workspace_id, manifest.get("file_name", "")).resolve())
    return manifest


def update(workspace_id, **changes):
    with _lock:
        manifest = load(workspace_id)
        manifest.pop("folder", None)
        manifest.pop("source_path", None)
        manifest.update(changes)
        manifest["updated_at"] = now_iso()
        _write_json(workspace_path(workspace_id) / "manifest.json", manifest)
    return load(workspace_id)


def load_units(workspace_id):
    path = workspace_path(workspace_id) / "parsed.json"
    if not path.exists():
        raise WorkspaceNotFound("Parsed text for this document is missing.")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def list_all():
    if not WORKSPACE_DIR.exists():
        return []
    manifests = []
    for folder in WORKSPACE_DIR.iterdir():
        if folder.is_dir() and _ID.fullmatch(folder.name) and (folder / "manifest.json").exists():
            try:
                manifests.append(load(folder.name))
            except (OSError, json.JSONDecodeError):
                continue
    manifests.sort(key=lambda item: item.get("created_at", ""), reverse=True)
    return manifests


def remove(workspace_id):
    folder = workspace_path(workspace_id)
    if not folder.exists():
        raise WorkspaceNotFound("Unknown document workspace.")
    with _lock:
        (folder / "manifest.json").unlink()  # the document disappears from lists even if a file stays locked
        shutil.rmtree(folder, ignore_errors=True)


def append_message(workspace_id, message):
    path = workspace_path(workspace_id) / "chat.jsonl"
    with _lock, open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(message, ensure_ascii=False) + "\n")


def read_messages(workspace_id):
    path = workspace_path(workspace_id) / "chat.jsonl"
    if not path.exists():
        return []
    messages = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                try:
                    messages.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return messages


def clear_messages(workspace_id):
    path = workspace_path(workspace_id) / "chat.jsonl"
    with _lock:
        if path.exists():
            path.unlink()


def migrate_legacy_folders():
    """Move documents uploaded with the first version (data/workspaces/<id>) into documents/uploads/<id>.

    Returns the ids that were moved. Their vectors are copied separately (see indexer.migrate_vectors).
    """
    moved = []
    if not LEGACY_WORKSPACE_DIR.exists():
        return moved
    for old in LEGACY_WORKSPACE_DIR.iterdir():
        if not (old.is_dir() and _ID.fullmatch(old.name) and (old / "manifest.json").exists()):
            continue
        new = WORKSPACE_DIR / old.name
        if new.exists():
            continue
        try:
            WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
            shutil.move(str(old), str(new))
            source_dir = new / "source"
            if source_dir.is_dir():
                for item in source_dir.iterdir():
                    shutil.move(str(item), str(new / item.name))
                source_dir.rmdir()
            moved.append(old.name)
        except OSError:
            continue  # e.g. a file is open in another program; try again next start
    return moved


# ---------- query log (Monitoring) ----------

def _seed_query_log(workspace_id, path):
    """The first time the log is written, copy in questions already in the chat history."""
    entries = []
    question = None
    for message in read_messages(workspace_id):
        if message.get("role") == "user":
            question = message.get("content")
        elif message.get("role") == "assistant":
            entries.append(query_log_entry("chat", question, message))
    with open(path, "w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def query_log_entry(kind, question, message, label=None):
    sources = message.get("sources") or []
    settings = message.get("settings") or {}
    info = message.get("retrieval") or {}
    return {
        "kind": kind,
        "label": label,
        "question": question,
        "created_at": message.get("created_at") or now_iso(),
        "llm_model": settings.get("llm_model"),
        "embedding_model": settings.get("embedding_model"),
        "vector_db": settings.get("vector_db") or info.get("vector_db") or "chroma",
        "top_k": settings.get("top_k"),
        "rerank": settings.get("rerank"),
        "timings": message.get("timings") or {},
        "retrieved": info.get("retrieved"),
        "above_threshold": info.get("above_threshold"),
        "kept": info.get("kept", len(sources)),
        "reranked": info.get("reranked"),
        "search_ms": info.get("search_ms"),
        "top_similarity": max((s.get("similarity", 0) for s in sources), default=None),
        "cited": sum(1 for s in sources if s.get("cited")),
        "not_found": not sources,
        "answer_chars": len(message.get("content") or ""),
    }


def append_query_log(workspace_id, entry):
    path = workspace_path(workspace_id) / "query_log.jsonl"
    with _lock:
        if not path.exists():
            _seed_query_log(workspace_id, path)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_query_log(workspace_id):
    path = workspace_path(workspace_id) / "query_log.jsonl"
    if not path.exists():
        return [query_log_entry("chat", None, m) for m in read_messages(workspace_id) if m.get("role") == "assistant"]
    entries = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return entries


# ---------- evaluation files (documents/uploads/<id>/eval/) ----------

def eval_dir(workspace_id):
    return workspace_path(workspace_id) / "eval"


def read_eval_json(workspace_id, name, default):
    path = eval_dir(workspace_id) / name
    if not path.exists():
        return default
    try:
        with _lock, open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return default


def write_eval_json(workspace_id, name, data):
    with _lock:
        _write_json(eval_dir(workspace_id) / name, data)


def delete_eval_file(workspace_id, name):
    path = eval_dir(workspace_id) / name
    with _lock:
        if path.exists():
            path.unlink()


def list_eval_files(workspace_id, prefix):
    folder = eval_dir(workspace_id)
    if not folder.exists():
        return []
    return sorted(p.name for p in folder.iterdir() if p.name.startswith(prefix) and p.suffix == ".json")
