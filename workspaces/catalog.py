import json
from functools import lru_cache

from workspaces.settings import CATALOG_PATH


@lru_cache(maxsize=1)
def load_catalog():
    with open(CATALOG_PATH, encoding="utf-8") as handle:
        data = json.load(handle)
    return {"llm": data.get("llm", []), "embedding": data.get("embedding", [])}


def base_name(model_name):
    """'nomic-embed-text:latest' -> 'nomic-embed-text'; 'gemma3:1b' stays as is."""
    if model_name.endswith(":latest"):
        return model_name[: -len(":latest")]
    return model_name


def catalog_entry(model_name):
    name = base_name(model_name)
    family = name.split(":")[0]
    for kind in ("llm", "embedding"):
        for item in load_catalog()[kind]:
            if item["name"] == name:
                return {**item, "kind": kind}
    for kind in ("llm", "embedding"):
        for item in load_catalog()[kind]:
            if item["name"].split(":")[0] == family:
                return {**item, "kind": kind}
    return None


def embedding_prefixes(model_name):
    """Some embedding models are trained with task prefixes; using them improves retrieval."""
    entry = catalog_entry(model_name)
    if not entry or entry["kind"] != "embedding":
        return "", ""
    return entry.get("document_prefix", ""), entry.get("query_prefix", "")
