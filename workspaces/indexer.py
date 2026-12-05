"""Chunk a parsed document, embed the chunks with the chosen model, and store them."""
import threading
import time

import ollama

from ingestion.text_splitter import split_text
from workspaces import store, vector_dbs, vector_store
from workspaces.catalog import embedding_prefixes
from workspaces.settings import EMBED_BATCH_SIZE

_active_builds = set()
_active_lock = threading.Lock()

CHUNKING_STRATEGY = "recursive-character"


def make_chunks(units, chunk_size, chunk_overlap):
    """Split each unit separately so a chunk never spans two pages or sections."""
    chunks = []
    for unit in units:
        for piece in split_text(unit["text"], chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            piece = piece.strip()
            if piece:
                chunks.append({
                    "text": piece,
                    "page": unit.get("page", 0),
                    "location": unit.get("location", ""),
                    "chunk_index": len(chunks),
                })
    return chunks


def chunk_preview(units, chunk_size, chunk_overlap, samples=3):
    chunks = make_chunks(units, chunk_size, chunk_overlap)
    lengths = [len(chunk["text"]) for chunk in chunks] or [0]
    return {
        "chunk_count": len(chunks),
        "avg_chars": round(sum(lengths) / len(lengths)),
        "min_chars": min(lengths),
        "max_chars": max(lengths),
        "samples": chunks[:samples],
    }


def embed_texts(model, texts):
    response = ollama.embed(model=model, input=texts)
    return [list(vector) for vector in response["embeddings"]]


def index_backend(index):
    """Indexes built before stores were selectable have no vector_db key: they are ChromaDB."""
    return (index or {}).get("vector_db") or vector_dbs.DEFAULT_STORE


def is_building(workspace_id):
    with _active_lock:
        return workspace_id in _active_builds


def build_index(workspace_id, options):
    """Run the whole build. Progress and the final settings are written to the manifest."""
    started = time.perf_counter()
    manifest = store.load(workspace_id)
    embedding_model = options["embedding_model"]
    chunk_size = options["chunk_size"]
    chunk_overlap = options["chunk_overlap"]
    name = store.collection_name(workspace_id)
    backend = options.get("vector_db") or vector_dbs.DEFAULT_STORE
    db_path = vector_dbs.store_folder(store.vector_db_path(workspace_id), backend)
    previous = manifest.get("index") or {}
    previous_place = (index_backend(previous), previous.get("vector_store_path"))

    try:
        store.update(workspace_id, status="building", error=None,
                     progress={"stage": "chunking", "done": 0, "total": 0})
        chunks = make_chunks(store.load_units(workspace_id), chunk_size, chunk_overlap)
        if not chunks:
            raise ValueError("The document produced no chunks.")

        doc_prefix, query_prefix = embedding_prefixes(embedding_model)
        collection = vector_dbs.create_index(backend, db_path, name, {
            "workspace_id": workspace_id,
            "embedding_model": embedding_model,
        })

        total = len(chunks)
        dimension = None
        store.update(workspace_id, progress={"stage": "embedding", "done": 0, "total": total})
        embed_started = time.perf_counter()
        for start in range(0, total, EMBED_BATCH_SIZE):
            batch = chunks[start:start + EMBED_BATCH_SIZE]
            vectors = embed_texts(embedding_model, [doc_prefix + chunk["text"] for chunk in batch])
            if len(vectors) != len(batch):
                raise RuntimeError("The embedding model returned the wrong number of vectors.")
            dimension = dimension or len(vectors[0])
            collection.add(
                ids=[f"{workspace_id}-{chunk['chunk_index']}" for chunk in batch],
                documents=[chunk["text"] for chunk in batch],
                embeddings=vectors,
                metadatas=[{
                    "workspace_id": workspace_id,
                    "file_name": manifest["file_name"],
                    "page": int(chunk["page"]),
                    "location": chunk["location"],
                    "chunk_index": chunk["chunk_index"],
                } for chunk in batch],
            )
            store.update(workspace_id, progress={
                "stage": "embedding", "done": min(start + len(batch), total), "total": total,
            })
        collection.flush()
        if collection.count() != total:
            raise RuntimeError(f"{vector_dbs.display_name(backend)} stored {collection.count()} of {total} chunks.")
        embed_seconds = time.perf_counter() - embed_started

        index = {
            "collection": name,
            "vector_db": backend,
            "vector_store": vector_dbs.display_name(backend),
            "vector_store_path": str(db_path.resolve()),
            "distance": "cosine",
            "embedding_provider": "Ollama",
            "embedding_model": embedding_model,
            "embedding_dimension": dimension,
            "document_prefix": doc_prefix,
            "query_prefix": query_prefix,
            "chunking_strategy": CHUNKING_STRATEGY,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "chunk_count": total,
            "built_at": store.now_iso(),
            "build_seconds": round(time.perf_counter() - started, 2),
            "embed_seconds": round(embed_seconds, 2),
        }
        chat_settings = {
            "llm_model": options["llm_model"],
            "top_k": options["top_k"],
            "temperature": options["temperature"],
            "rerank": options.get("rerank", False),
            "rerank_top_n": options.get("rerank_top_n", options["top_k"]),
            "similarity_threshold": options.get("similarity_threshold", 0.0),
        }
        if previous and previous_place != (backend, index["vector_store_path"]):
            # the old index was in another store or folder: remove it now the new one is ready
            vector_dbs.delete_index(index_backend(previous), previous.get("vector_store_path"), name)
        store.update(workspace_id, status="ready", index=index, chat_settings=chat_settings,
                     progress={"stage": "done", "done": total, "total": total},
                     build_history=[*manifest.get("build_history", []), index][-10:])
    except Exception as error:  # report any failure on the workspace instead of crashing the thread
        vector_dbs.delete_index(backend, db_path, name)
        if previous and previous_place != (backend, str(db_path.resolve())):
            # switching stores failed, but the previous index elsewhere is untouched: keep using it
            store.update(workspace_id, status="ready", index=previous, progress=None,
                         error=f"Build with {vector_dbs.display_name(backend)} failed: {error} "
                               f"The previous {previous.get('vector_store', 'ChromaDB')} index is still in use.")
        else:
            store.update(workspace_id, status="failed", error=f"Build failed: {error}",
                         index=None, progress=None)
    finally:
        with _active_lock:
            _active_builds.discard(workspace_id)


def start_build(workspace_id, options, background=True):
    with _active_lock:
        if workspace_id in _active_builds:
            raise RuntimeError("This document is already being indexed.")
        _active_builds.add(workspace_id)
    store.update(workspace_id, status="building", error=None,
                 progress={"stage": "queued", "done": 0, "total": 0},
                 pending_settings=options)
    if not background:
        build_index(workspace_id, options)
        return
    thread = threading.Thread(target=build_index, args=(workspace_id, options), daemon=True)
    thread.start()


def mark_interrupted_builds():
    """A server restart kills running builds; mark them failed so the UI can offer a retry."""
    for manifest in store.list_all():
        if manifest.get("status") == "building" and not is_building(manifest["id"]):
            store.update(manifest["id"], status="failed", progress=None,
                         error="Indexing was interrupted (the server restarted). Build again.")


def migrate_vectors(workspace_id):
    """Copy a first-version index from the shared database into the document's own vector_db."""
    manifest = store.load(workspace_id)
    index = manifest.get("index")
    if not index or index.get("vector_store_path"):
        return False
    name = index["collection"]
    db_path = store.vector_db_path(workspace_id)
    try:
        old = vector_store.get_collection(name, None)
        data = old.get(include=["documents", "metadatas", "embeddings"])
        new = vector_store.recreate_collection(name, {
            "workspace_id": workspace_id, "embedding_model": index["embedding_model"],
        }, db_path)
        ids = data["ids"]
        for start in range(0, len(ids), 500):
            end = start + 500
            new.add(ids=ids[start:end], documents=data["documents"][start:end],
                    metadatas=data["metadatas"][start:end],
                    embeddings=[list(v) for v in data["embeddings"][start:end]])
        if new.count() != len(ids):
            raise RuntimeError("vector count mismatch")
    except Exception:
        vector_store.delete_collection(name, db_path)
        return False  # keep reading from the shared database
    store.update(workspace_id, index={**index, "vector_store_path": str(db_path.resolve())})
    vector_store.delete_collection(name, None)
    return True


def migrate_first_version():
    moved = store.migrate_legacy_folders()
    for manifest in store.list_all():
        migrate_vectors(manifest["id"])
    return moved


# ---------- extra indexes for evaluation and compare ----------
# Evaluation and Compare can try a different embedding model or chunking without touching the
# document's main index. Each such "variant" is a separate collection in the same vector_db/,
# built once and reused. They are listed in eval/variants.json and removed with the document.

_variant_locks = {}
_variant_locks_guard = threading.Lock()


def _variant_lock(workspace_id):
    with _variant_locks_guard:
        return _variant_locks.setdefault(workspace_id, threading.Lock())


def index_matches(index, embedding_model, chunk_size, chunk_overlap, vector_db=None):
    return bool(index) and index.get("embedding_model") == embedding_model \
        and index.get("chunk_size") == chunk_size and index.get("chunk_overlap") == chunk_overlap \
        and index_backend(index) == (vector_db or vector_dbs.DEFAULT_STORE)


def variant_key(embedding_model, chunk_size, chunk_overlap, vector_db=None):
    import hashlib

    raw = f"{embedding_model}|{chunk_size}|{chunk_overlap}"
    if vector_db and vector_db != vector_dbs.DEFAULT_STORE:
        raw += f"|{vector_db}"  # ChromaDB keeps the old key so earlier extra indexes are reused
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]


def list_variants(workspace_id):
    return store.read_eval_json(workspace_id, "variants.json", {})


def ensure_index(workspace_id, embedding_model, chunk_size, chunk_overlap, on_progress=None, vector_db=None):
    """Return an index (same shape as manifest["index"]) for these index-time settings.

    Uses the document's main index when it matches; otherwise builds or reuses a variant collection.
    """
    manifest = store.load(workspace_id)
    main = manifest.get("index")
    vector_db = vector_db or vector_dbs.DEFAULT_STORE
    if manifest.get("status") == "ready" and index_matches(main, embedding_model, chunk_size, chunk_overlap, vector_db):
        return main
    with _variant_lock(workspace_id):
        key = variant_key(embedding_model, chunk_size, chunk_overlap, vector_db)
        variants = list_variants(workspace_id)
        existing = variants.get(key)
        if existing:
            try:
                count = vector_dbs.open_index(index_backend(existing), existing["vector_store_path"],
                                              existing["collection"]).count()
                if count == existing["chunk_count"]:
                    return existing
            except Exception:
                pass  # missing or damaged: build again

        started = time.perf_counter()
        chunks = make_chunks(store.load_units(workspace_id), chunk_size, chunk_overlap)
        if not chunks:
            raise ValueError("The document produced no chunks with these settings.")
        name = f"{store.collection_name(workspace_id)}_v{key}"
        db_path = vector_dbs.store_folder(store.vector_db_path(workspace_id), vector_db)
        doc_prefix, query_prefix = embedding_prefixes(embedding_model)
        collection = vector_dbs.create_index(vector_db, db_path, name, {
            "workspace_id": workspace_id, "embedding_model": embedding_model, "variant": key,
        })
        dimension = None
        try:
            for start in range(0, len(chunks), EMBED_BATCH_SIZE):
                batch = chunks[start:start + EMBED_BATCH_SIZE]
                vectors = embed_texts(embedding_model, [doc_prefix + chunk["text"] for chunk in batch])
                if len(vectors) != len(batch):
                    raise RuntimeError("The embedding model returned the wrong number of vectors.")
                dimension = dimension or len(vectors[0])
                collection.add(
                    ids=[f"{workspace_id}-{key}-{chunk['chunk_index']}" for chunk in batch],
                    documents=[chunk["text"] for chunk in batch],
                    embeddings=vectors,
                    metadatas=[{"page": int(chunk["page"]), "location": chunk["location"],
                                "chunk_index": chunk["chunk_index"]} for chunk in batch],
                )
                if on_progress:
                    on_progress(min(start + len(batch), len(chunks)), len(chunks))
            collection.flush()
        except Exception:
            vector_dbs.delete_index(vector_db, db_path, name)
            raise
        index = {
            "collection": name,
            "vector_db": vector_db,
            "vector_store": vector_dbs.display_name(vector_db),
            "vector_store_path": str(db_path.resolve()),
            "distance": "cosine",
            "embedding_provider": "Ollama",
            "embedding_model": embedding_model,
            "embedding_dimension": dimension,
            "document_prefix": doc_prefix,
            "query_prefix": query_prefix,
            "chunking_strategy": CHUNKING_STRATEGY,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "chunk_count": len(chunks),
            "built_at": store.now_iso(),
            "build_seconds": round(time.perf_counter() - started, 2),
            "variant": key,
        }
        variants = list_variants(workspace_id)
        variants[key] = index
        store.write_eval_json(workspace_id, "variants.json", variants)
        return index
