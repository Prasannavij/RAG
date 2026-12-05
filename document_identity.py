import hashlib
import re
from pathlib import Path


_DOCUMENT_ID_PATTERN = re.compile(r"^(?:[a-f0-9]{64}|legacy-[a-f0-9]{64})$")


def sha256_file(file_path):
    digest = hashlib.sha256()
    with open(file_path, "rb") as source_file:
        for block in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def document_id_for(file_hash, file_name):
    identity = f"{file_name.casefold()}|{file_hash}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def legacy_document_id(file_name):
    return "legacy-" + hashlib.sha256(
        file_name.casefold().encode("utf-8")
    ).hexdigest()


def is_document_id(value):
    return isinstance(value, str) and _DOCUMENT_ID_PATTERN.fullmatch(value) is not None


def safe_pdf_name(value):
    return (
        isinstance(value, str)
        and value not in ("", ".", "..")
        and "/" not in value
        and "\\" not in value
        and Path(value).name == value
        and Path(value).suffix.casefold() == ".pdf"
    )
