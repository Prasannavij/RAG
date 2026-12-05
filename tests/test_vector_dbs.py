"""Tests for the selectable vector databases, with Ollama faked out.

Every store that is installed is tested the same way; a store whose package is missing is skipped
(with the pip command in the skip reason), so this file passes on a machine with only ChromaDB.

Run from the project root:  python -m unittest tests.test_vector_dbs -v
"""
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.test_evaluation import LONG_DOC, eval_chat, run_inline
from tests.test_workspaces import SAMPLES, fake_vector, ollama_patches  # sets the temporary test folders
from workspaces import evaluation, indexer, store, vector_dbs, vector_store
from workspaces.api import router

STORES = list(vector_dbs.STORES)


def skip_unless_installed(test, name):
    if not vector_dbs.is_installed(name):
        test.skipTest(f"{name} not installed (pip install {vector_dbs.STORES[name]['package']})")
    try:
        vector_dbs.require(name)
    except vector_dbs.StoreUnavailable as error:
        test.skipTest(str(error))


class StoreInterfaceTests(unittest.TestCase):
    """The same checks against every store: add, query with scores and metadata, count, persist, delete."""

    def setUp(self):
        # a non-ASCII folder name, like a Windows user folder with an accent
        self.root = Path(tempfile.mkdtemp(prefix="vdb-tést-"))

    def tearDown(self):
        vector_dbs.release(self.root)
        shutil.rmtree(self.root, ignore_errors=True)

    def check_store(self, name):
        folder = self.root / "vector_db" / name
        texts = ["The warranty lasts two years.", "The battery charges in three hours.",
                 "Café opening hours are nine to five.", "Returns are accepted within thirty days."]
        index = vector_dbs.create_index(name, folder, "ws_test", {"embedding_model": "fake"})
        index.add(ids=[f"c-{i}" for i in range(2)], documents=texts[:2],
                  embeddings=[fake_vector(t) for t in texts[:2]],
                  metadatas=[{"page": i + 1, "location": f"Page {i + 1}", "chunk_index": i} for i in range(2)])
        index.add(ids=[f"c-{i}" for i in range(2, 4)], documents=texts[2:],
                  embeddings=[fake_vector(t) for t in texts[2:]],
                  metadatas=[{"page": i + 1, "location": f"Page {i + 1}", "chunk_index": i} for i in range(2, 4)])
        index.flush()

        vector_dbs.release(self.root)  # reopen from disk, as after a backend restart
        reopened = vector_dbs.open_index(name, folder, "ws_test")
        self.assertEqual(reopened.count(), 4)
        hits = reopened.query(fake_vector("when the battery charges"), 3)
        self.assertEqual(len(hits), 3)
        self.assertEqual(hits[0]["id"], "c-1")
        self.assertEqual(hits[0]["text"], texts[1])
        self.assertEqual(hits[0]["metadata"], {"page": 2, "location": "Page 2", "chunk_index": 1})
        similarities = [hit["similarity"] for hit in hits]
        self.assertEqual(similarities, sorted(similarities, reverse=True))
        self.assertTrue(all(-1.0001 <= s <= 1.0001 for s in similarities))
        exact = reopened.query(fake_vector(texts[2]), 1)[0]
        self.assertEqual(exact["id"], "c-2")
        self.assertAlmostEqual(exact["similarity"], 1.0, places=3)
        self.assertEqual(len(reopened.query(fake_vector("x"), 50)), 4)  # asking for more than exist

        # a second collection in the same folder (evaluation variants) stays separate
        other = vector_dbs.create_index(name, folder, "ws_test_vabc", {})
        other.add(ids=["v-0"], documents=["other"], embeddings=[fake_vector("other")], metadatas=[{"page": 0}])
        other.flush()
        self.assertEqual(vector_dbs.open_index(name, folder, "ws_test").count(), 4)
        self.assertEqual(vector_dbs.open_index(name, folder, "ws_test_vabc").count(), 1)

        # creating again replaces the old index
        fresh = vector_dbs.create_index(name, folder, "ws_test", {})
        fresh.add(ids=["n-0"], documents=["new"], embeddings=[fake_vector("new")], metadatas=[{"page": 9}])
        fresh.flush()
        self.assertEqual(vector_dbs.open_index(name, folder, "ws_test").count(), 1)

        self.assertTrue(vector_dbs.delete_index(name, folder, "ws_test"))
        with self.assertRaises(Exception):
            vector_dbs.open_index(name, folder, "ws_test")
        self.assertEqual(vector_dbs.open_index(name, folder, "ws_test_vabc").count(), 1)
        vector_dbs.delete_index(name, folder, "ws_test_vabc")
        vector_dbs.delete_index(name, folder, "never-existed")  # no error

        vector_dbs.release(self.root)
        shutil.rmtree(folder)  # files are closed: the folder can be deleted (matters on Windows)
        self.assertFalse(folder.exists())

    def test_self_test_reports_ok(self):
        for name in STORES:
            with self.subTest(store=name):
                skip_unless_installed(self, name)
                result = vector_dbs.self_test(name)
                self.assertTrue(result["ok"], result["error"])


for _name in STORES:
    def _test(self, name=_name):
        skip_unless_installed(self, name)
        self.check_store(name)
    setattr(StoreInterfaceTests, f"test_store_{_name}", _test)


class MissingPackageTests(unittest.TestCase):
    def test_missing_package_gives_install_command(self):
        real_import = vector_dbs.importlib.import_module

        def fake_import(module, *args):
            if module == "faiss":
                raise ModuleNotFoundError("No module named 'faiss'")
            return real_import(module, *args)

        with patch.object(vector_dbs.importlib, "import_module", side_effect=fake_import), \
                patch.object(vector_dbs, "is_installed", side_effect=lambda s: s != "faiss"):
            with self.assertRaises(vector_dbs.StoreUnavailable) as caught:
                vector_dbs.create_index("faiss", tempfile.mkdtemp(), "ws_x", {})
            self.assertIn("pip install faiss-cpu", str(caught.exception))
            self.assertIn("setup_vectordbs.py faiss", str(caught.exception))
            result = vector_dbs.self_test("faiss")
            self.assertFalse(result["ok"])
            self.assertFalse(vector_dbs.delete_index("faiss", tempfile.mkdtemp(), "ws_x"))  # quiet, no crash

    def test_unknown_store_and_bad_names(self):
        with self.assertRaises(vector_dbs.UnknownStore):
            vector_dbs.info("pinecone")
        with self.assertRaises(ValueError):
            vector_dbs.create_index("chroma", tempfile.mkdtemp(), "../escape", {})

    def test_overview_lists_every_store(self):
        overview = vector_dbs.overview()
        self.assertEqual([s["key"] for s in overview], STORES)
        self.assertEqual([s["key"] for s in overview if s["default"]], ["chroma"])
        for item in overview:
            self.assertTrue(item["package"] and item["requirements"] and item["notes"])


class VectorDbWorkflowTests(unittest.TestCase):
    """Build, chat, switch store, evaluate and compare through the API."""

    @classmethod
    def setUpClass(cls):
        app = FastAPI()
        app.include_router(router)
        cls.client = TestClient(app)

    def setUp(self):
        self.patches = ollama_patches()[:3] + [
            patch("ollama.chat", side_effect=eval_chat),
            patch.object(evaluation, "_spawn", side_effect=lambda target, *args: target(*args)),
        ]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in self.patches:
            item.stop()

    def upload(self, name="guide.md", data=LONG_DOC):
        return self.client.post("/api/workspaces/upload", files={"file": (name, data)}).json()["id"]

    def build(self, wid, **overrides):
        body = {"embedding_model": "nomic-embed-text", "llm_model": "gemma3:1b", "chunk_size": 300,
                "chunk_overlap": 30, "top_k": 3, "rerank": False, "similarity_threshold": 0.0, **overrides}
        with patch.object(indexer.threading, "Thread", side_effect=run_inline):
            return self.client.post(f"/api/workspaces/{wid}/build", json=body)

    def ask(self, wid, question="How long does the warranty last?"):
        return self.client.post(f"/api/workspaces/{wid}/chat", json={"question": question})

    def test_build_and_chat_with_each_store(self):
        reference = None
        for name in STORES:
            with self.subTest(store=name):
                skip_unless_installed(self, name)
                wid = self.upload()
                response = self.build(wid, vector_db=name)
                self.assertEqual(response.status_code, 202, response.text)
                manifest = self.client.get(f"/api/workspaces/{wid}").json()
                self.assertEqual(manifest["status"], "ready", manifest.get("error"))
                index = manifest["index"]
                self.assertEqual(index["vector_db"], name)
                self.assertEqual(index["vector_store"], vector_dbs.display_name(name))
                self.assertEqual(index["vector_store_path"], os.path.join(manifest["folder"], "vector_db", name))
                self.assertEqual(vector_dbs.open_index(name, index["vector_store_path"], index["collection"]).count(),
                                 index["chunk_count"])
                answer = self.ask(wid)
                self.assertEqual(answer.status_code, 200, answer.text)
                found = [(s["location"], s["similarity"]) for s in answer.json()["sources"]]
                self.assertEqual(len(found), 3)
                self.assertEqual(answer.json()["retrieval"]["vector_db"], name)
                if reference is None:
                    reference = found
                else:  # every store finds the same chunks with the same scores
                    self.assertEqual([f[0] for f in found], [r[0] for r in reference])
                    for (_, got), (_, want) in zip(found, reference):
                        self.assertAlmostEqual(got, want, places=3)
                log = store.read_query_log(wid)
                self.assertEqual(log[-1]["vector_db"], name)
                self.assertEqual(self.client.delete(f"/api/workspaces/{wid}").status_code, 200)
                self.assertFalse(os.path.exists(manifest["folder"]))

    def test_switching_store_needs_rebuild_and_removes_the_old_index(self):
        other = next((s for s in STORES[1:] if vector_dbs.is_installed(s)), None)
        if not other:
            self.skipTest("no second vector database installed")
        wid = self.upload()
        self.build(wid)
        first = self.client.get(f"/api/workspaces/{wid}").json()["index"]
        self.assertEqual(first["vector_db"], "chroma")
        self.build(wid, vector_db=other)
        manifest = self.client.get(f"/api/workspaces/{wid}").json()
        self.assertEqual(manifest["index"]["vector_db"], other)
        self.assertEqual(manifest["build_history"][-2]["vector_db"], "chroma")
        with self.assertRaises(Exception):
            vector_store.get_collection(first["collection"], first["vector_store_path"])  # old index deleted
        self.assertEqual(self.ask(wid).status_code, 200)

    def test_failed_switch_keeps_the_previous_index(self):
        other = next((s for s in STORES[1:] if vector_dbs.is_installed(s)), None)
        if not other:
            self.skipTest("no second vector database installed")
        wid = self.upload()
        self.build(wid)
        with patch.object(indexer, "embed_texts", side_effect=RuntimeError("model crashed")):
            self.build(wid, vector_db=other)
        manifest = self.client.get(f"/api/workspaces/{wid}").json()
        self.assertEqual(manifest["status"], "ready")
        self.assertEqual(manifest["index"]["vector_db"], "chroma")
        self.assertIn("still in use", manifest["error"])
        self.assertEqual(self.ask(wid).status_code, 200)

    def test_documents_indexed_before_this_change_keep_working(self):
        """Older manifests have no vector_db and keep ChromaDB directly in vector_db/."""
        wid = self.upload()
        self.build(wid)
        manifest = store.load(wid)
        index = manifest["index"]
        old_path = str(store.vector_db_path(wid).resolve())
        old_index = vector_store.recreate_collection(index["collection"], {}, old_path)
        data = vector_store.get_collection(index["collection"], index["vector_store_path"]).get(
            include=["documents", "metadatas", "embeddings"])
        old_index.add(ids=data["ids"], documents=data["documents"], metadatas=data["metadatas"],
                      embeddings=[list(v) for v in data["embeddings"]])
        legacy = {k: v for k, v in index.items() if k != "vector_db"}
        legacy.update(vector_store="ChromaDB", vector_store_path=old_path)
        store.update(wid, index=legacy)
        answer = self.ask(wid)
        self.assertEqual(answer.status_code, 200, answer.text)
        self.assertEqual(answer.json()["retrieval"]["vector_db"], "chroma")
        self.assertEqual(self.client.get(f"/api/workspaces/{wid}/eval").json()["base"]["vector_db"], "chroma")

    def test_evaluation_and_compare_can_use_another_store(self):
        other = next((s for s in STORES[1:] if vector_dbs.is_installed(s)), None)
        if not other:
            self.skipTest("no second vector database installed")
        wid = self.upload()
        self.build(wid)
        result = self.client.post(f"/api/workspaces/{wid}/compare", json={
            "question": "How long does the warranty last?", "setups": [{}, {"vector_db": other}]}).json()
        a, b = result["results"]
        self.assertEqual(a["message"]["settings"]["vector_db"], "chroma")
        self.assertEqual(b["message"]["settings"]["vector_db"], other)
        self.assertIn(f"store {vector_dbs.display_name(other)}", b["label"])
        self.assertEqual([s["location"] for s in a["message"]["sources"]], [s["location"] for s in b["message"]["sources"]])
        variants = list(indexer.list_variants(wid).values())
        self.assertEqual([v["vector_db"] for v in variants], [other])
        self.assertTrue(variants[0]["vector_store_path"].endswith(os.path.join("vector_db", other)))
        self.assertEqual(store.load(wid)["index"]["vector_db"], "chroma")  # main index untouched

        self.client.post(f"/api/workspaces/{wid}/eval/questions/generate", json={"count": 2})
        run = self.client.post(f"/api/workspaces/{wid}/eval/runs", json={"setups": [{}, {"vector_db": other}]})
        self.assertEqual(run.status_code, 202, run.text)
        runs = self.client.get(f"/api/workspaces/{wid}/eval").json()["runs"]
        detail = self.client.get(f"/api/workspaces/{wid}/eval/runs/{runs[0]['id']}").json()
        self.assertEqual(detail["status"], "done", detail.get("error"))
        self.assertEqual([s["index"]["vector_db"] for s in detail["setups"]], ["chroma", other])
        self.assertEqual(detail["setups"][0]["summary"]["hit_rate"], detail["setups"][1]["summary"]["hit_rate"])
        self.assertEqual(len(indexer.list_variants(wid)), 1)  # variant reused, not rebuilt

        monitoring = self.client.get("/api/monitoring").json()
        stores = {row["store"] for row in monitoring["by_store"]}
        self.assertTrue({"chroma", other} <= stores)
        self.assertTrue(any(q.get("vector_db") == other for q in monitoring["queries"]))

    def test_api_rejects_unknown_or_missing_store(self):
        wid = self.upload()
        response = self.build(wid, vector_db="pinecone")
        self.assertEqual(response.status_code, 422)
        with patch.object(vector_dbs, "require", side_effect=vector_dbs.StoreUnavailable("FAISS is not installed. pip install faiss-cpu")):
            response = self.build(wid, vector_db="faiss")
        self.assertEqual(response.status_code, 422)
        self.assertIn("pip install faiss-cpu", response.json()["detail"])
        self.assertEqual(store.load(wid)["status"], "uploaded")  # nothing started
        self.build(wid)
        bad = self.client.post(f"/api/workspaces/{wid}/compare", json={"question": "q", "setups": [{}, {"vector_db": "pinecone"}]})
        self.assertEqual(bad.status_code, 422)

    def test_vector_db_endpoints(self):
        data = self.client.get("/api/vector-dbs").json()
        self.assertEqual(data["default"], "chroma")
        self.assertEqual([s["key"] for s in data["stores"]], STORES)
        options = self.client.get("/api/workspaces/options").json()
        self.assertEqual(options["default_vector_db"], "chroma")
        self.assertEqual(len(options["vector_dbs"]), len(STORES))
        self.assertTrue(self.client.post("/api/vector-dbs/chroma/test").json()["ok"])
        self.assertEqual(self.client.post("/api/vector-dbs/pinecone/test").status_code, 404)

        # install: pip is replaced by a harmless command so the test never touches the network
        with patch.object(vector_dbs, "pip_command", return_value=[sys.executable, "-c", "print('Successfully installed chromadb')"]):
            lines = [line for line in self.client.post("/api/vector-dbs/chroma/install").text.splitlines() if line]
        self.assertIn("Successfully installed", lines[1])
        self.assertIn('"ok": true', lines[-1])
        with patch.object(vector_dbs, "pip_command", return_value=[sys.executable, "-c", "import sys; sys.exit(3)"]):
            last = self.client.post("/api/vector-dbs/chroma/install").text.splitlines()[-1]
        self.assertIn("code 3", last)


class SetupScriptTests(unittest.TestCase):
    def test_list_and_dry_run(self):
        import subprocess

        root = Path(__file__).resolve().parent.parent
        script = str(root / "scripts" / "setup_vectordbs.py")
        listed = subprocess.run([sys.executable, script, "--list"], capture_output=True, text=True, cwd=root)
        self.assertEqual(listed.returncode, 0, listed.stderr)
        for name in STORES:
            self.assertIn(name, listed.stdout)
        dry = subprocess.run([sys.executable, script, "--all", "--dry-run"], capture_output=True, text=True, cwd=root)
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn("pip install faiss-cpu", dry.stdout)
        bad = subprocess.run([sys.executable, script, "pinecone"], capture_output=True, text=True, cwd=root)
        self.assertNotEqual(bad.returncode, 0)


def tearDownModule():
    vector_dbs.release_all()


if __name__ == "__main__":
    unittest.main()
