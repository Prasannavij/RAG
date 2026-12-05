"""Each document has its own Chroma database inside its folder (documents/uploads/<id>/vector_db).

Indexes built by the first version live in one shared database (data/workspace_chroma);
passing persist_dir=None reads from there.
"""
import threading
from pathlib import Path

import chromadb

from workspaces.settings import LEGACY_CHROMA_DIR

_clients = {}
_lock = threading.Lock()


def client(persist_dir=None):
    path = Path(persist_dir) if persist_dir else LEGACY_CHROMA_DIR
    key = str(path)
    with _lock:
        if key not in _clients:
            path.mkdir(parents=True, exist_ok=True)
            _clients[key] = chromadb.PersistentClient(path=key)
        return _clients[key]


def release(persist_dir=None):
    """Close a database so its files can be deleted (Windows keeps open files locked)."""
    key = str(Path(persist_dir) if persist_dir else LEGACY_CHROMA_DIR)
    with _lock:
        existing = _clients.pop(key, None)
    close = getattr(existing, "close", None)
    if close:
        try:
            close()
        except Exception:
            pass


def reset_client():
    """Close every open database (used by tests)."""
    for key in list(_clients):
        release(key)


def recreate_collection(name, metadata, persist_dir=None):
    delete_collection(name, persist_dir)
    return client(persist_dir).create_collection(name=name, metadata={"hnsw:space": "cosine", **metadata})


def get_collection(name, persist_dir=None):
    return client(persist_dir).get_collection(name=name)


def delete_collection(name, persist_dir=None):
    try:
        client(persist_dir).delete_collection(name=name)
    except Exception:
        pass  # did not exist
