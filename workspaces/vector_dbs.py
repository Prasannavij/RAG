"""Swappable local vector databases behind one small interface.

Each document keeps its own index per store, in its own folder:
    documents/uploads/<id>/vector_db/<store>/     e.g. vector_db/faiss/, vector_db/qdrant/
(Indexes built before stores were selectable stay where they are: ChromaDB directly in vector_db/.)

Every store works the same way for the rest of the app:
    index = create_index(store, folder, name, metadata)   # empty index, replaces an old one
    index.add(ids, documents, embeddings, metadatas)
    index.flush()                                         # write to disk (FAISS); a no-op elsewhere
    index = open_index(store, folder, name)
    index.query(vector, n)  -> [{"id", "text", "metadata", "similarity"}], best first (cosine similarity)
    index.count()
    delete_index(store, folder, name)
    release(folder)                                       # close files so the folder can be deleted

The optional packages are only imported when a store is used, so a missing package never breaks the
app; using that store raises StoreUnavailable with the pip command to fix it.
"""
import importlib
import importlib.metadata
import importlib.util
import json
import re
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path

DEFAULT_STORE = "chroma"

# Shown on the Vector DBs page and used by scripts/setup_vectordbs.py.
STORES = {
    "chroma": {
        "key": "chroma", "name": "ChromaDB", "package": "chromadb", "module": "chromadb",
        "summary": "The default. Simplest option; stores everything in a folder.",
        "notes": "Metadata, documents and vectors kept together. HNSW index with cosine distance.",
        "requirements": "Already in requirements.txt. Pure pip install on Windows, macOS and Linux.",
        "storage": "vector_db/chroma/ (folder with chroma.sqlite3)",
        "metadata_filtering": True,
    },
    "faiss": {
        "key": "faiss", "name": "FAISS", "package": "faiss-cpu", "module": "faiss",
        "summary": "Very fast similarity search library from Meta. Exact search, saved as a file.",
        "notes": "FAISS only stores vectors, so this app keeps the text and metadata in a JSON file beside it. "
                 "Exact (flat) inner-product search on normalised vectors = cosine similarity.",
        "requirements": "pip install faiss-cpu. Wheels exist for Python 3.9 to 3.13 on Windows, macOS and Linux (64-bit).",
        "storage": "vector_db/faiss/<collection>.faiss + <collection>.json",
        "metadata_filtering": False,
    },
    "lancedb": {
        "key": "lancedb", "name": "LanceDB", "package": "lancedb", "module": "lancedb",
        "summary": "Embedded, file-based columnar store. Handles larger data and metadata filtering well.",
        "notes": "Stored in the Lance format (one folder per table). Brute-force cosine search; fine for one document.",
        "requirements": "pip install lancedb (pulls in pyarrow, about 100 MB). 64-bit Python 3.9+.",
        "storage": "vector_db/lancedb/<collection>.lance/",
        "metadata_filtering": True,
    },
    "sqlite_vec": {
        "key": "sqlite_vec", "name": "SQLite + sqlite-vec", "package": "sqlite-vec", "module": "sqlite_vec",
        "summary": "A single .db file: easy to export, copy and back up.",
        "notes": "Uses a vec0 virtual table with cosine distance and a normal table for text and metadata. "
                 "Needs a Python whose sqlite3 can load extensions (python.org builds on Windows can).",
        "requirements": "pip install sqlite-vec. Tiny (under 1 MB).",
        "storage": "vector_db/sqlite_vec/index.db",
        "metadata_filtering": True,
    },
    "qdrant": {
        "key": "qdrant", "name": "Qdrant (local mode)", "package": "qdrant-client", "module": "qdrant_client",
        "summary": "Same API as the Qdrant server, running from a folder with no server.",
        "notes": "Local mode is meant for small to medium collections (tens of thousands of vectors). "
                 "Only one process can open a folder at a time. Move to a Qdrant server later without code changes.",
        "requirements": "pip install qdrant-client.",
        "storage": "vector_db/qdrant/ (folder)",
        "metadata_filtering": True,
    },
}

_SAFE_NAME = re.compile(r"^[A-Za-z0-9_\-]{1,120}$")


class StoreUnavailable(RuntimeError):
    """The store's Python package is missing or broken."""


class UnknownStore(ValueError):
    pass


# ---------- status and installation ----------

def info(store):
    if store not in STORES:
        raise UnknownStore(f"Unknown vector database '{store}'. Choose one of: {', '.join(STORES)}.")
    return STORES[store]


def display_name(store):
    return STORES.get(store, {}).get("name", store)


def package_version(store):
    try:
        return importlib.metadata.version(info(store)["package"])
    except importlib.metadata.PackageNotFoundError:
        return None


def is_installed(store):
    importlib.invalidate_caches()
    try:
        return importlib.util.find_spec(info(store)["module"]) is not None
    except (ImportError, ValueError):  # e.g. a half-installed or broken package
        return False


def install_hint(store):
    entry = info(store)
    return (f"{entry['name']} is not installed. Install it on the Vector DBs page, or run "
            f"`pip install {entry['package']}` (or `python scripts/setup_vectordbs.py {store}`) "
            "in the project's venv, then restart the backend.")


def _import(store):
    entry = info(store)
    try:
        return importlib.import_module(entry["module"])
    except ImportError as error:
        if is_installed(store):
            raise StoreUnavailable(f"{entry['name']} is installed but failed to load: {error}. "
                                   "Restart the backend; if it still fails, reinstall the package.") from error
        raise StoreUnavailable(install_hint(store)) from error


def require(store):
    """Raise StoreUnavailable (with a fix) unless the store can be used."""
    _import(store)
    if store == "sqlite_vec":
        _sqlite_connect(None).close()


def status(store):
    entry = info(store)
    installed = is_installed(store)
    return {**entry, "installed": installed, "version": package_version(store) if installed else None,
            "default": store == DEFAULT_STORE}


def overview():
    return [status(key) for key in STORES]


def pip_command(store):
    import sys

    # no --upgrade: on Windows, upgrading a library the running backend has loaded (numpy, ...) fails
    return [sys.executable, "-m", "pip", "install", info(store)["package"]]


def self_test(store):
    """Build a tiny index in a temporary folder, query it, delete it. Returns a result dict."""
    started = time.perf_counter()
    folder = Path(tempfile.mkdtemp(prefix=f"ragforge-{store}-"))
    try:
        require(store)
        index = create_index(store, folder, "selftest", {"purpose": "self test"})
        index.add(ids=["a", "b", "c"], documents=["alpha", "beta", "gamma"],
                  embeddings=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                  metadatas=[{"page": 1}, {"page": 2}, {"page": 3}])
        index.flush()
        hits = open_index(store, folder, "selftest").query([0.9, 0.1, 0.0], 2)
        count = open_index(store, folder, "selftest").count()
        ok = count == 3 and hits and hits[0]["id"] == "a" and hits[0]["metadata"].get("page") == 1 \
            and hits[0]["text"] == "alpha" and hits[0]["similarity"] > hits[1]["similarity"]
        delete_index(store, folder, "selftest")
        if not ok:
            raise RuntimeError(f"unexpected result: count={count}, hits={hits}")
        return {"store": store, "ok": True, "version": package_version(store),
                "ms": round((time.perf_counter() - started) * 1000), "error": None}
    except Exception as error:
        return {"store": store, "ok": False, "version": package_version(store),
                "ms": round((time.perf_counter() - started) * 1000), "error": str(error)}
    finally:
        release(folder)
        shutil.rmtree(folder, ignore_errors=True)


# ---------- common interface ----------

def _check_name(name):
    if not _SAFE_NAME.fullmatch(name or ""):
        raise ValueError(f"Invalid collection name: {name!r}")
    return name


def _normalize(vector):
    import numpy as np

    array = np.asarray(vector, dtype="float32")
    norm = float(np.linalg.norm(array))
    return array / norm if norm else array


def store_folder(vector_db_root, store):
    """Where a store keeps a document's indexes: documents/uploads/<id>/vector_db/<store>."""
    info(store)
    return Path(vector_db_root) / store


def create_index(store, folder, name, metadata=None):
    """Return a new empty index (an existing index with this name is deleted first)."""
    _check_name(name)
    backend = _BACKENDS[info(store)["key"]]
    require(store)
    Path(folder).mkdir(parents=True, exist_ok=True)
    backend.delete(Path(folder), name)
    return backend.create(Path(folder), name, metadata or {})


def open_index(store, folder, name):
    _check_name(name)
    require(store)
    if folder is None and store == "chroma":
        return _BACKENDS["chroma"].open(None, name)  # first-version shared database
    return _BACKENDS[info(store)["key"]].open(Path(folder), name)


def delete_index(store, folder, name):
    """Delete an index if it exists. Never raises for a missing index or package."""
    try:
        _check_name(name)
        backend = _BACKENDS[info(store)["key"]]
        _import(store)
    except Exception:
        return False
    try:
        backend.delete(Path(folder) if folder else None, name)
        return True
    except Exception:
        return False


def release(folder):
    """Close every open handle under this folder (Windows cannot delete open files)."""
    for backend in _BACKENDS.values():
        try:
            backend.release(Path(folder) if folder else None)
        except Exception:
            pass


def release_all():
    for backend in _BACKENDS.values():
        try:
            backend.release(None, everything=True)
        except Exception:
            pass


def _under(path, folder):
    try:
        Path(path).resolve().relative_to(Path(folder).resolve())
        return True
    except ValueError:
        return False


# ---------- ChromaDB ----------

class _ChromaIndex:
    def __init__(self, collection):
        self.collection = collection

    def add(self, ids, documents, embeddings, metadatas):
        self.collection.add(ids=list(ids), documents=list(documents),
                            embeddings=[list(map(float, v)) for v in embeddings], metadatas=list(metadatas))

    def flush(self):
        pass

    def count(self):
        return self.collection.count()

    def query(self, vector, n):
        result = self.collection.query(query_embeddings=[list(map(float, vector))], n_results=max(1, n),
                                       include=["documents", "metadatas", "distances"])
        return [{"id": i, "text": t, "metadata": m or {}, "similarity": round(1 - float(d), 6)}
                for i, t, m, d in zip(result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0])]


class _Chroma:
    @staticmethod
    def create(folder, name, metadata):
        from workspaces import vector_store

        clean = {k: v for k, v in metadata.items() if isinstance(v, (str, int, float, bool))}
        return _ChromaIndex(vector_store.recreate_collection(name, clean, folder))

    @staticmethod
    def open(folder, name):
        from workspaces import vector_store

        return _ChromaIndex(vector_store.get_collection(name, folder))

    @staticmethod
    def delete(folder, name):
        from workspaces import vector_store

        vector_store.delete_collection(name, folder)

    @staticmethod
    def release(folder, everything=False):
        from workspaces import vector_store

        if everything:
            vector_store.reset_client()
            return
        for key in list(vector_store._clients):
            if folder is None or _under(key, folder):
                vector_store.release(key)


# ---------- FAISS (vectors in <name>.faiss, text and metadata in <name>.json) ----------

class _FaissIndex:
    def __init__(self, folder, name, metadata=None, data=None, index=None):
        self.folder, self.name = folder, name
        self.data = data or {"metadata": metadata or {}, "ids": [], "documents": [], "metadatas": [], "dimension": None}
        self.index = index
        self.dirty = data is None

    def add(self, ids, documents, embeddings, metadatas):
        import faiss
        import numpy as np

        vectors = np.vstack([_normalize(v) for v in embeddings]).astype("float32")
        if self.index is None:
            self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.data["dimension"] = int(vectors.shape[1])
        if vectors.shape[1] != self.index.d:
            raise ValueError(f"Vector size {vectors.shape[1]} does not match the index ({self.index.d}).")
        self.index.add(vectors)
        self.data["ids"].extend(ids)
        self.data["documents"].extend(documents)
        self.data["metadatas"].extend(metadatas)
        self.dirty = True

    def flush(self):
        if not self.dirty:
            return
        import faiss

        self.folder.mkdir(parents=True, exist_ok=True)
        vectors_path, data_path = _Faiss.paths(self.folder, self.name)
        if self.index is not None:
            # serialize_index + our own write: faiss.write_index cannot open non-ASCII paths on Windows.
            tmp = vectors_path.with_suffix(".faiss.tmp")
            tmp.write_bytes(faiss.serialize_index(self.index).tobytes())
            tmp.replace(vectors_path)
        tmp = data_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(data_path)
        self.dirty = False
        with _Faiss.lock:
            _Faiss.cache[_Faiss.key(self.folder, self.name)] = (_Faiss.stamp(self.folder, self.name), self)

    def count(self):
        return len(self.data["ids"])

    def query(self, vector, n):
        if self.index is None or not self.data["ids"]:
            return []
        import numpy as np

        query = _normalize(vector).reshape(1, -1).astype("float32")
        if query.shape[1] != self.index.d:
            raise ValueError(f"Query vector size {query.shape[1]} does not match the index ({self.index.d}).")
        scores, rows = self.index.search(query, min(max(1, n), self.index.ntotal))
        hits = []
        for score, row in zip(scores[0], rows[0]):
            if row < 0:
                continue
            hits.append({"id": self.data["ids"][row], "text": self.data["documents"][row],
                         "metadata": self.data["metadatas"][row] or {}, "similarity": round(float(np.clip(score, -1, 1)), 6)})
        return hits


class _Faiss:
    cache = {}
    lock = threading.Lock()

    @staticmethod
    def paths(folder, name):
        return folder / f"{name}.faiss", folder / f"{name}.json"

    @staticmethod
    def key(folder, name):
        return str((folder / name).resolve())

    @staticmethod
    def stamp(folder, name):
        return tuple(p.stat().st_mtime_ns if p.exists() else 0 for p in _Faiss.paths(folder, name))

    @staticmethod
    def create(folder, name, metadata):
        index = _FaissIndex(folder, name, metadata)
        index.flush()  # an empty index exists on disk straight away
        return index

    @staticmethod
    def open(folder, name):
        import faiss
        import numpy as np

        vectors_path, data_path = _Faiss.paths(folder, name)
        if not data_path.exists():
            raise LookupError(f"FAISS index {name} not found in {folder}.")
        key, stamp = _Faiss.key(folder, name), _Faiss.stamp(folder, name)
        with _Faiss.lock:
            cached = _Faiss.cache.get(key)
            if cached and cached[0] == stamp:
                return cached[1]
        data = json.loads(data_path.read_text(encoding="utf-8"))
        index = None
        if vectors_path.exists() and data["ids"]:
            index = faiss.deserialize_index(np.frombuffer(vectors_path.read_bytes(), dtype="uint8"))
        loaded = _FaissIndex(folder, name, data=data, index=index)
        with _Faiss.lock:
            _Faiss.cache[key] = (stamp, loaded)
        return loaded

    @staticmethod
    def delete(folder, name):
        with _Faiss.lock:
            _Faiss.cache.pop(_Faiss.key(folder, name), None)
        for path in _Faiss.paths(folder, name):
            if path.exists():
                path.unlink()

    @staticmethod
    def release(folder, everything=False):
        with _Faiss.lock:
            for key in list(_Faiss.cache):
                if everything or folder is None or _under(key, folder):
                    _Faiss.cache.pop(key, None)


# ---------- LanceDB ----------

class _LanceIndex:
    def __init__(self, folder, name, metadata=None):
        self.folder, self.name, self.metadata = folder, name, metadata or {}

    def _db(self):
        import lancedb

        return lancedb.connect(str(self.folder))

    def _table(self):
        try:
            return self._db().open_table(self.name)
        except Exception:
            return None

    def add(self, ids, documents, embeddings, metadatas):
        rows = [{"id": i, "text": t, "vector": [float(x) for x in v], "metadata": json.dumps(m or {}, ensure_ascii=False)}
                for i, t, v, m in zip(ids, documents, embeddings, metadatas)]
        table = self._table()
        if table is None:
            self._db().create_table(self.name, data=rows)
        else:
            table.add(rows)

    def flush(self):
        pass

    def count(self):
        table = self._table()
        return table.count_rows() if table is not None else 0

    def query(self, vector, n):
        table = self._table()
        if table is None:
            return []
        search = table.search([float(x) for x in vector])
        search = search.distance_type("cosine") if hasattr(search, "distance_type") else search.metric("cosine")
        return [{"id": row["id"], "text": row["text"], "metadata": json.loads(row["metadata"] or "{}"),
                 "similarity": round(1 - float(row["_distance"]), 6)} for row in search.limit(max(1, n)).to_list()]


class _Lance:
    @staticmethod
    def create(folder, name, metadata):
        return _LanceIndex(folder, name, metadata)  # the table is created with the first rows

    @staticmethod
    def open(folder, name):
        index = _LanceIndex(folder, name)
        if index._table() is None:
            raise LookupError(f"LanceDB table {name} not found in {folder}.")
        return index

    @staticmethod
    def delete(folder, name):
        index = _LanceIndex(folder, name)
        if index._table() is not None:
            index._db().drop_table(name)
        shutil.rmtree(folder / f"{name}.lance", ignore_errors=True)

    @staticmethod
    def release(folder, everything=False):
        pass  # LanceDB opens files per call


# ---------- SQLite + sqlite-vec (one index.db per document) ----------

def _sqlite_connect(path):
    import sqlite3

    import sqlite_vec

    connection = sqlite3.connect(str(path) if path else ":memory:", timeout=30)
    if not hasattr(connection, "enable_load_extension"):
        connection.close()
        raise StoreUnavailable("This Python's sqlite3 cannot load extensions, which sqlite-vec needs. "
                               "Use the python.org installer (Windows/macOS) or a Python built with extension loading.")
    try:
        connection.enable_load_extension(True)
        sqlite_vec.load(connection)
        connection.enable_load_extension(False)
    except Exception as error:
        connection.close()
        raise StoreUnavailable(f"sqlite-vec could not be loaded into SQLite: {error}") from error
    return connection


class _SqliteIndex:
    def __init__(self, folder, name, metadata=None):
        self.folder, self.name, self.metadata = folder, name, metadata or {}
        self.path = folder / "index.db"

    def _items(self):
        return f'"{self.name}__items"'

    def _vec(self):
        return f'"{self.name}__vec"'

    def _exists(self, connection):
        return connection.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (f"{self.name}__items",)).fetchone() is not None

    def _vec_exists(self, connection):
        return connection.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (f"{self.name}__vec",)).fetchone() is not None

    def add(self, ids, documents, embeddings, metadatas):
        import sqlite_vec

        dimension = len(embeddings[0])
        connection = _sqlite_connect(self.path)
        try:
            with connection:
                if not self._exists(connection):
                    _Sqlite.create_tables(connection, self.name, self.metadata)
                if not self._vec_exists(connection):
                    connection.execute(f"CREATE VIRTUAL TABLE {self._vec()} USING vec0("
                                       f"embedding float[{dimension}] distance_metric=cosine)")
                for item_id, text, vector, meta in zip(ids, documents, embeddings, metadatas):
                    cursor = connection.execute(f"INSERT INTO {self._items()} (item_id, text, metadata) VALUES (?, ?, ?)",
                                                (item_id, text, json.dumps(meta or {}, ensure_ascii=False)))
                    connection.execute(f"INSERT INTO {self._vec()} (rowid, embedding) VALUES (?, ?)",
                                       (cursor.lastrowid, sqlite_vec.serialize_float32([float(x) for x in vector])))
        finally:
            connection.close()

    def flush(self):
        pass

    def count(self):
        connection = _sqlite_connect(self.path)
        try:
            if not self._exists(connection):
                return 0
            return connection.execute(f"SELECT COUNT(*) FROM {self._items()}").fetchone()[0]
        finally:
            connection.close()

    def query(self, vector, n):
        import sqlite_vec

        connection = _sqlite_connect(self.path)
        try:
            if not self._vec_exists(connection):
                return []
            rows = connection.execute(
                f"SELECT i.item_id, i.text, i.metadata, v.distance FROM "
                f"(SELECT rowid, distance FROM {self._vec()} WHERE embedding MATCH ? AND k = ? ORDER BY distance) v "
                f"JOIN {self._items()} i ON i.rowid = v.rowid ORDER BY v.distance",
                (sqlite_vec.serialize_float32([float(x) for x in vector]), max(1, n)),
            ).fetchall()
        finally:
            connection.close()
        return [{"id": r[0], "text": r[1], "metadata": json.loads(r[2] or "{}"), "similarity": round(1 - float(r[3]), 6)}
                for r in rows]


class _Sqlite:
    @staticmethod
    def create_tables(connection, name, metadata):
        connection.execute(f'CREATE TABLE IF NOT EXISTS "{name}__items" (rowid INTEGER PRIMARY KEY, '
                           "item_id TEXT UNIQUE NOT NULL, text TEXT NOT NULL, metadata TEXT)")
        connection.execute('CREATE TABLE IF NOT EXISTS collections (name TEXT PRIMARY KEY, metadata TEXT, created_at TEXT)')
        connection.execute("INSERT OR REPLACE INTO collections VALUES (?, ?, datetime('now'))",
                           (name, json.dumps(metadata, ensure_ascii=False)))

    @staticmethod
    def create(folder, name, metadata):
        index = _SqliteIndex(folder, name, metadata)
        connection = _sqlite_connect(index.path)
        try:
            with connection:
                _Sqlite.create_tables(connection, name, metadata)
        finally:
            connection.close()
        return index

    @staticmethod
    def open(folder, name):
        index = _SqliteIndex(folder, name)
        if not index.path.exists():
            raise LookupError(f"sqlite-vec database not found in {folder}.")
        connection = _sqlite_connect(index.path)
        try:
            if not index._exists(connection):
                raise LookupError(f"sqlite-vec table {name} not found.")
        finally:
            connection.close()
        return index

    @staticmethod
    def delete(folder, name):
        index = _SqliteIndex(folder, name)
        if not index.path.exists():
            return
        connection = _sqlite_connect(index.path)
        try:
            with connection:
                connection.execute(f"DROP TABLE IF EXISTS {index._vec()}")
                connection.execute(f"DROP TABLE IF EXISTS {index._items()}")
                connection.execute("DELETE FROM collections WHERE name = ?", (name,))
            connection.execute("VACUUM")
        finally:
            connection.close()

    @staticmethod
    def release(folder, everything=False):
        pass  # connections are opened per call


# ---------- Qdrant, local (embedded) mode ----------

class _QdrantIndex:
    def __init__(self, folder, name, metadata=None):
        self.folder, self.name, self.metadata = folder, name, metadata or {}

    def add(self, ids, documents, embeddings, metadatas):
        from qdrant_client import models

        with _Qdrant.client(self.folder) as client:
            if not client.collection_exists(self.name):
                client.create_collection(self.name, vectors_config=models.VectorParams(
                    size=len(embeddings[0]), distance=models.Distance.COSINE))
            client.upsert(self.name, points=[
                models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{self.name}/{item_id}")),
                                   vector=[float(x) for x in vector],
                                   payload={"item_id": item_id, "text": text, "metadata": meta or {}})
                for item_id, text, vector, meta in zip(ids, documents, embeddings, metadatas)
            ])

    def flush(self):
        pass

    def count(self):
        with _Qdrant.client(self.folder) as client:
            if not client.collection_exists(self.name):
                return 0
            return client.count(self.name, exact=True).count

    def query(self, vector, n):
        with _Qdrant.client(self.folder) as client:
            if not client.collection_exists(self.name):
                return []
            points = client.query_points(self.name, query=[float(x) for x in vector], limit=max(1, n),
                                         with_payload=True).points
        return [{"id": p.payload.get("item_id"), "text": p.payload.get("text", ""),
                 "metadata": p.payload.get("metadata") or {}, "similarity": round(float(p.score), 6)} for p in points]


class _Qdrant:
    """Local mode locks its folder, so the app keeps one client per folder and serialises calls."""
    clients = {}
    guard = threading.Lock()

    class _Lease:
        def __init__(self, folder):
            from qdrant_client import QdrantClient

            key = str(Path(folder).resolve())
            with _Qdrant.guard:
                if key not in _Qdrant.clients:
                    Path(folder).mkdir(parents=True, exist_ok=True)
                    _Qdrant.clients[key] = (QdrantClient(path=key), threading.RLock())
                self.client, self.lock = _Qdrant.clients[key]

        def __enter__(self):
            self.lock.acquire()
            return self.client

        def __exit__(self, *exc):
            self.lock.release()

    @staticmethod
    def client(folder):
        return _Qdrant._Lease(folder)

    @staticmethod
    def create(folder, name, metadata):
        return _QdrantIndex(folder, name, metadata)  # collection created with the first vectors (needs the size)

    @staticmethod
    def open(folder, name):
        if not Path(folder).exists():
            raise LookupError(f"Qdrant folder not found: {folder}.")
        with _Qdrant.client(folder) as client:
            if not client.collection_exists(name):
                raise LookupError(f"Qdrant collection {name} not found.")
        return _QdrantIndex(folder, name)

    @staticmethod
    def delete(folder, name):
        if not Path(folder).exists():
            return
        with _Qdrant.client(folder) as client:
            if client.collection_exists(name):
                # qdrant-client's local delete leaves the collection's SQLite file open until garbage
                # collection, and Windows cannot delete an open file: close it first.
                local = getattr(getattr(client, "_client", None), "collections", {}).get(name)
                if local is not None and hasattr(local, "close"):
                    local.close()
                client.delete_collection(name)

    @staticmethod
    def release(folder, everything=False):
        with _Qdrant.guard:
            for key in list(_Qdrant.clients):
                if everything or folder is None or _under(key, folder):
                    client, _ = _Qdrant.clients.pop(key)
                    try:
                        client.close()
                    except Exception:
                        pass


_BACKENDS = {"chroma": _Chroma, "faiss": _Faiss, "lancedb": _Lance, "sqlite_vec": _Sqlite, "qdrant": _Qdrant}
