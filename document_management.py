from collections import defaultdict
from pathlib import Path

from document_identity import (
    document_id_for,
    is_document_id,
    legacy_document_id,
    safe_pdf_name,
    sha256_file,
)


class DocumentManagementError(Exception):
    pass


class InvalidDocumentId(DocumentManagementError):
    pass


class DocumentNotFound(DocumentManagementError):
    pass


class SourceChanged(DocumentManagementError):
    pass


class IndexDeletionFailed(DocumentManagementError):
    def __init__(self, message, deleted_chunks):
        super().__init__(message)
        self.deleted_chunks = deleted_chunks


class SourceDeletionFailed(DocumentManagementError):
    pass


def _collection_records(collection):
    return collection.get(include=["metadatas"])


def _index_groups(records):
    grouped = defaultdict(
        lambda: {
            "ids": [],
            "pages": set(),
            "file_names": set(),
            "legacy": True,
        }
    )
    unidentified = 0

    for record_id, metadata in zip(
        records.get("ids") or [],
        records.get("metadatas") or [],
    ):
        metadata = metadata or {}
        file_name = metadata.get("file_name") or metadata.get("source")
        if not safe_pdf_name(file_name):
            unidentified += 1
            continue

        candidate_id = metadata.get("document_id")
        if is_document_id(candidate_id) and not candidate_id.startswith("legacy-"):
            document_id = candidate_id
            legacy = False
        else:
            document_id = legacy_document_id(file_name)
            legacy = True

        document = grouped[document_id]
        document["ids"].append(record_id)
        document["file_names"].add(file_name)
        document["legacy"] = document["legacy"] and legacy
        if metadata.get("page") is not None:
            document["pages"].add(metadata["page"])
    return grouped, unidentified


def _source_files(documents_dir):
    root = Path(documents_dir).resolve()
    files = {}
    if not root.is_dir():
        return files

    for candidate in root.glob("*.pdf"):
        if candidate.is_symlink():
            continue
        resolved = candidate.resolve()
        if resolved.parent != root or not resolved.is_file():
            continue
        file_hash = sha256_file(resolved)
        files[candidate.name] = {
            "name": candidate.name,
            "document_id": document_id_for(file_hash, candidate.name),
            "file_hash": file_hash,
            "size_bytes": resolved.stat().st_size,
        }
    return files


def list_documents(collection, documents_dir):
    records = _collection_records(collection)
    groups, unidentified_chunks = _index_groups(records)
    source_files = _source_files(documents_dir)
    source_names_used_by_legacy = set()
    documents = []

    for document_id, indexed in groups.items():
        file_names = sorted(indexed["file_names"])
        file_name = file_names[0] if file_names else None
        ambiguous = len(file_names) != 1
        source_file = source_files.get(file_name) if not ambiguous else None
        source_matches_index = bool(
            source_file
            and (
                indexed["legacy"]
                or source_file["document_id"] == document_id
            )
        )
        if indexed["legacy"] and source_file:
            source_names_used_by_legacy.add(file_name)

        if source_matches_index:
            status = "Indexed"
        elif source_file:
            status = "Indexed; source file changed"
        else:
            status = "Source missing – still indexed"

        documents.append({
            "document_id": document_id,
            "name": file_name or "Unknown source",
            "format": Path(file_name).suffix.lstrip(".").upper() if file_name else None,
            "pages": len(indexed["pages"]) if indexed["pages"] else None,
            "chunks": len(indexed["ids"]),
            "size_bytes": (
                source_file["size_bytes"]
                if source_file and source_matches_index
                else None
            ),
            "source_exists": source_file is not None,
            "source_matches_index": source_matches_index,
            "indexed": True,
            "legacy_metadata": indexed["legacy"],
            "ambiguous_source": ambiguous,
            "status": status,
        })

    for file_name, source_file in source_files.items():
        if source_file["document_id"] in groups or file_name in source_names_used_by_legacy:
            continue
        documents.append({
            "document_id": source_file["document_id"],
            "name": file_name,
            "format": Path(file_name).suffix.lstrip(".").upper(),
            "pages": None,
            "chunks": 0,
            "size_bytes": source_file["size_bytes"],
            "source_exists": True,
            "source_matches_index": False,
            "indexed": False,
            "legacy_metadata": False,
            "ambiguous_source": False,
            "status": "Source file exists but is not indexed",
        })

    documents.sort(key=lambda item: (item["name"].casefold(), item["document_id"]))
    return {
        "documents": documents,
        "indexed_documents": len(groups),
        "chunks": collection.count(),
        "source_files": len(source_files),
        "unidentified_chunks": unidentified_chunks,
    }


def _validate_id(document_id):
    if not is_document_id(document_id):
        raise InvalidDocumentId("Invalid document identifier.")


def _find_document(collection, documents_dir, document_id):
    _validate_id(document_id)
    listing = list_documents(collection, documents_dir)
    for document in listing["documents"]:
        if document["document_id"] == document_id:
            return document
    raise DocumentNotFound("Document was not found.")


def _safe_source_path(documents_dir, file_name):
    if not safe_pdf_name(file_name):
        raise SourceDeletionFailed("The indexed source name is not a safe PDF filename.")
    root = Path(documents_dir).resolve()
    candidate = root / file_name
    if candidate.is_symlink():
        raise SourceDeletionFailed("Symbolic-link source files cannot be deleted through this endpoint.")
    resolved = candidate.resolve()
    if resolved.parent != root:
        raise SourceDeletionFailed("The source path is outside the configured documents directory.")
    return candidate, resolved


def _delete_source(documents_dir, document):
    if document["ambiguous_source"]:
        raise SourceDeletionFailed("Source deletion is disabled because indexed ownership is ambiguous.")
    file_name = document["name"]
    candidate, resolved = _safe_source_path(documents_dir, file_name)
    if not resolved.is_file():
        return {"source_deleted": False, "source_already_missing": True}

    if not document["legacy_metadata"]:
        current_hash = sha256_file(resolved)
        current_id = document_id_for(current_hash, file_name)
        if current_id != document["document_id"]:
            raise SourceChanged(
                "The PDF has changed since indexing; refusing to delete the different source file."
            )

    try:
        candidate.unlink()
    except OSError as error:
        raise SourceDeletionFailed(f"Could not delete the source PDF: {error}") from error

    if resolved.exists():
        raise SourceDeletionFailed("The source PDF still exists after deletion.")
    return {"source_deleted": True, "source_already_missing": False}


def delete_source(collection, documents_dir, document_id):
    document = _find_document(collection, documents_dir, document_id)
    result = _delete_source(documents_dir, document)
    return {
        "success": True,
        "document_id": document_id,
        **result,
        "index_untouched": True,
    }


def delete_index(collection, documents_dir, document_id):
    _find_document(collection, documents_dir, document_id)
    records = _collection_records(collection)
    groups, _ = _index_groups(records)
    indexed = groups.get(document_id)
    ids = indexed["ids"] if indexed else []
    deleted_chunks = 0

    if ids:
        try:
            collection.delete(ids=ids)
        except Exception as error:
            remaining = collection.get(ids=ids, include=["metadatas"]).get("ids") or []
            deleted_chunks = len(ids) - len(remaining)
            raise IndexDeletionFailed(
                f"ChromaDB index deletion failed: {error}",
                deleted_chunks,
            ) from error

        remaining = collection.get(ids=ids, include=["metadatas"]).get("ids") or []
        deleted_chunks = len(ids) - len(remaining)
        if remaining:
            raise IndexDeletionFailed(
                f"{len(remaining)} indexed chunks remain after the deletion attempt.",
                deleted_chunks,
            )

    return {
        "success": True,
        "document_id": document_id,
        "deleted_chunks": deleted_chunks,
        "index_verified_empty": True,
        "source_untouched": True,
    }


def delete_permanently(collection, documents_dir, document_id):
    document = _find_document(collection, documents_dir, document_id)
    try:
        index_result = delete_index(collection, documents_dir, document_id)
    except IndexDeletionFailed as error:
        return {
            "success": False,
            "partial": True,
            "document_id": document_id,
            "deleted_chunks": error.deleted_chunks,
            "source_deleted": False,
            "source_already_missing": False,
            "message": str(error),
        }

    try:
        source_result = _delete_source(documents_dir, document)
    except (SourceChanged, SourceDeletionFailed) as error:
        return {
            "success": False,
            "partial": True,
            "document_id": document_id,
            "deleted_chunks": index_result["deleted_chunks"],
            "source_deleted": False,
            "source_already_missing": False,
            "message": str(error),
        }

    return {
        "success": True,
        "partial": False,
        "document_id": document_id,
        "deleted_chunks": index_result["deleted_chunks"],
        **source_result,
    }
