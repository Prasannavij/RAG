"""Discover which Ollama models are installed and whether each is an LLM or an embedder."""
import threading

import ollama

from workspaces.catalog import base_name, catalog_entry, load_catalog

_EMBED_FAMILIES = {"bert", "nomic-bert", "xlm-roberta", "nomic-bert-moe"}
_capability_cache = {}
_cache_lock = threading.Lock()


class OllamaUnavailable(RuntimeError):
    pass


def _field(obj, key, default=None):
    if obj is None:
        return default
    try:
        value = obj[key]
    except (KeyError, TypeError, AttributeError):
        value = getattr(obj, key, default)
    return default if value is None else value


def _capabilities(name, digest):
    key = (name, digest)
    with _cache_lock:
        if key in _capability_cache:
            return _capability_cache[key]
    try:
        caps = list(_field(ollama.show(name), "capabilities", []) or [])
    except Exception:
        caps = []
    with _cache_lock:
        _capability_cache[key] = caps
    return caps


def classify(name, family, families, capabilities):
    if "embedding" in capabilities:
        return "embedding"
    if "completion" in capabilities:
        return "llm"
    entry = catalog_entry(name)
    if entry:
        return entry["kind"]
    if "embed" in name.lower() or family in _EMBED_FAMILIES or set(families or []) & _EMBED_FAMILIES:
        return "embedding"
    return "llm"


def list_installed():
    try:
        response = ollama.list()
    except Exception as error:
        raise OllamaUnavailable(f"Cannot reach Ollama: {error}") from error

    models = []
    for item in _field(response, "models", []):
        name = _field(item, "model") or _field(item, "name")
        if not name:
            continue
        details = _field(item, "details", {})
        family = _field(details, "family", "")
        families = _field(details, "families", []) or []
        digest = _field(item, "digest", "")
        caps = _capabilities(name, digest)
        kind = classify(name, family, families, caps)
        entry = catalog_entry(name)
        models.append({
            "name": name,
            "display_name": base_name(name),
            "kind": kind,
            "size_bytes": int(_field(item, "size", 0) or 0),
            "family": family,
            "parameter_size": _field(details, "parameter_size", ""),
            "quantization": _field(details, "quantization_level", ""),
            "capabilities": caps,
            "thinking": "thinking" in caps,
            "in_catalog": bool(entry),
            "notes": entry.get("notes", "") if entry else "",
            "dimensions": entry.get("dimensions") if entry else None,
            "context_tokens": entry.get("context_tokens") if entry else None,
        })
    models.sort(key=lambda model: (model["kind"], model["display_name"]))
    return models


def is_installed(model_name, installed):
    names = {model["name"] for model in installed} | {model["display_name"] for model in installed}
    return model_name in names or base_name(model_name) in names


def models_overview():
    try:
        installed = list_installed()
        error = None
    except OllamaUnavailable as exc:
        installed, error = [], str(exc)

    catalog = load_catalog()
    recommended = {
        kind: [
            {**item, "installed": is_installed(item["name"], installed)}
            for item in catalog[kind]
        ]
        for kind in ("llm", "embedding")
    }
    return {
        "ollama_available": error is None,
        "error": error,
        "llms": [model for model in installed if model["kind"] == "llm"],
        "embeddings": [model for model in installed if model["kind"] == "embedding"],
        "catalog": recommended,
        "setup_command": "python scripts/setup_models.py --profile recommended",
    }


def supports_thinking(model_name):
    try:
        for model in list_installed():
            if model["name"] == model_name or model["display_name"] == base_name(model_name):
                return model["thinking"]
    except OllamaUnavailable:
        pass
    return False
