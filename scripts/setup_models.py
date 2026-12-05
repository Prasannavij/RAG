"""Download the curated Ollama models used by the document chat flow.

Usage (from the project root, with Ollama running):

    python scripts/setup_models.py                  # recommended set
    python scripts/setup_models.py --profile minimal
    python scripts/setup_models.py --profile all
    python scripts/setup_models.py --only gemma3:1b nomic-embed-text
    python scripts/setup_models.py --list           # show catalog and what is installed
    python scripts/setup_models.py --dry-run        # show what would be pulled

The catalog lives in config/model_catalog.json, the same file the API reads,
so the script and the Models page always agree.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT / "config" / "model_catalog.json"


def load_catalog():
    with open(CATALOG_PATH, encoding="utf-8") as handle:
        data = json.load(handle)
    entries = []
    for kind in ("llm", "embedding"):
        for item in data.get(kind, []):
            entries.append({**item, "kind": kind})
    return entries


def installed_names(client):
    response = client.list()
    names = set()
    for model in response["models"]:
        name = model.get("model") or model.get("name")
        if name:
            names.add(name)
            if name.endswith(":latest"):
                names.add(name[: -len(":latest")])
    return names


def is_installed(name, installed):
    return name in installed or f"{name}:latest" in installed


def pull(client, name):
    last_status = None
    for progress in client.pull(name, stream=True):
        status = progress.get("status") or ""
        total = progress.get("total") or 0
        completed = progress.get("completed") or 0
        if total:
            percent = completed * 100 // total
            line = f"  {status:<28} {percent:3d}%  {completed / 1e9:5.2f}/{total / 1e9:5.2f} GB"
            print("\r" + line, end="", flush=True)
            last_status = status
        elif status != last_status:
            print(("\n" if last_status else "") + f"  {status}", end="", flush=True)
            last_status = status
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", choices=["minimal", "recommended", "all"], default="recommended")
    parser.add_argument("--only", nargs="+", metavar="MODEL", help="Pull just these model names")
    parser.add_argument("--list", action="store_true", help="List the catalog and exit")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be pulled")
    parser.add_argument("--host", default=None, help="Ollama host, default http://localhost:11434")
    args = parser.parse_args()

    try:
        import ollama
    except ImportError:
        print("The 'ollama' Python package is missing. Run: pip install -r requirements.txt")
        return 1

    client = ollama.Client(host=args.host) if args.host else ollama.Client()
    catalog = load_catalog()

    try:
        installed = installed_names(client)
    except Exception as error:  # connection refused, etc.
        print(f"Cannot reach Ollama ({error}).")
        print("Install it from https://ollama.com/download and make sure it is running (ollama serve).")
        return 1

    if args.list:
        for kind in ("llm", "embedding"):
            print("\nLLMs" if kind == "llm" else "\nEmbedding models")
            for item in (entry for entry in catalog if entry["kind"] == kind):
                mark = "installed" if is_installed(item["name"], installed) else "missing  "
                print(f"  [{mark}] {item['name']:<24} ~{item['approx_size_gb']:.2f} GB  {', '.join(item['profiles'])}")
        return 0

    if args.only:
        known = {entry["name"]: entry for entry in catalog}
        targets = [known.get(name, {"name": name, "kind": "custom", "approx_size_gb": 0}) for name in args.only]
    else:
        targets = [entry for entry in catalog if args.profile in entry["profiles"]]

    todo = [entry for entry in targets if not is_installed(entry["name"], installed)]
    skipped = [entry for entry in targets if entry not in todo]
    total_gb = sum(entry.get("approx_size_gb", 0) for entry in todo)

    for entry in skipped:
        print(f"Already installed: {entry['name']}")
    if not todo:
        print("Nothing to download.")
        return 0

    print(f"\nWill download {len(todo)} model(s), about {total_gb:.1f} GB:")
    for entry in todo:
        print(f"  - {entry['name']} ({entry['kind']}, ~{entry.get('approx_size_gb', 0):.2f} GB)")
    if args.dry_run:
        return 0

    failures = []
    for index, entry in enumerate(todo, start=1):
        print(f"\n[{index}/{len(todo)}] Pulling {entry['name']}")
        try:
            pull(client, entry["name"])
        except Exception as error:
            print(f"  Failed: {error}")
            failures.append(entry["name"])

    print("\nDone." if not failures else f"\nFinished with {len(failures)} failure(s): {', '.join(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
