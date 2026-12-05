"""Install and check the local vector databases the app can use.

Usage (from the project root, with the project's venv active):

    python scripts/setup_vectordbs.py --list            # what is installed (default when no store is named)
    python scripts/setup_vectordbs.py --all             # install all five and test each
    python scripts/setup_vectordbs.py faiss lancedb     # install only these
    python scripts/setup_vectordbs.py --check           # test the installed ones without installing
    python scripts/setup_vectordbs.py --all --dry-run   # show the pip commands only

Stores: chroma, faiss, lancedb, sqlite_vec, qdrant. The list comes from workspaces/vector_dbs.py,
the same module the API and the Vector DBs page use, so they always agree.
After installing, restart the backend (uvicorn) so it picks the new packages up.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from workspaces import vector_dbs  # noqa: E402


def show(stores):
    print(f"{'store':<12}{'package':<16}{'installed':<12}name")
    for key in stores:
        status = vector_dbs.status(key)
        installed = status["version"] or ("yes" if status["installed"] else "no")
        default = "  (default)" if status["default"] else ""
        print(f"{key:<12}{status['package']:<16}{installed:<12}{status['name']}{default}")


def test(key):
    result = vector_dbs.self_test(key)
    if result["ok"]:
        print(f"  OK   {key}: {vector_dbs.display_name(key)} {result['version']} built, queried and deleted a test index ({result['ms']} ms)")
    else:
        print(f"  FAIL {key}: {result['error']}")
    return result["ok"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stores", nargs="*", help=f"stores to install: {', '.join(vector_dbs.STORES)}")
    parser.add_argument("--all", action="store_true", help="install every store")
    parser.add_argument("--list", action="store_true", help="show what is installed and exit")
    parser.add_argument("--check", action="store_true", help="test the installed stores, install nothing")
    parser.add_argument("--dry-run", action="store_true", help="print the pip commands only")
    args = parser.parse_args()

    unknown = [s for s in args.stores if s not in vector_dbs.STORES]
    if unknown:
        parser.error(f"unknown store(s): {', '.join(unknown)}. Choose from: {', '.join(vector_dbs.STORES)}")
    wanted = list(vector_dbs.STORES) if args.all else args.stores

    if args.list or (not wanted and not args.check):
        show(vector_dbs.STORES)
        if not args.list:
            print("\nName stores to install (e.g. `faiss qdrant`), or use --all. --check tests the installed ones.")
        return 0

    if args.check:
        targets = wanted or [k for k in vector_dbs.STORES if vector_dbs.is_installed(k)]
        print("Testing:", ", ".join(targets))
        return 0 if all([test(k) for k in targets]) else 1

    failed = []
    for key in wanted:
        command = vector_dbs.pip_command(key)
        print(f"\n== {vector_dbs.display_name(key)}: {' '.join(command[2:])}")
        if args.dry_run:
            continue
        if subprocess.call(command) != 0:
            print(f"  FAIL {key}: pip install failed (see above).")
            failed.append(key)
            continue
        if not test(key):
            failed.append(key)

    if args.dry_run:
        return 0
    print()
    show(vector_dbs.STORES)
    if failed:
        print(f"\nProblems with: {', '.join(failed)}. The app keeps working with the other stores.")
        return 1
    print("\nDone. Restart the backend (uvicorn) so it loads the new packages.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
