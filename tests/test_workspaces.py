"""Tests for the upload -> configure -> build -> chat flow, with Ollama faked out.

Run from the project root:  python -m unittest tests.test_workspaces -v
"""
import hashlib
import io
import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

_DATA_DIR = tempfile.mkdtemp(prefix="rag-workspaces-test-")
os.environ["RAG_DATA_DIR"] = _DATA_DIR
os.environ["RAG_UPLOAD_DIR"] = os.path.join(_DATA_DIR, "documents", "uploads")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from workspaces import chat, indexer, store, vector_store  # noqa: E402
from workspaces.api import router  # noqa: E402
from workspaces.loaders import EmptyDocument, load_document  # noqa: E402

DIM = 64


def fake_vector(text):
    vector = [0.0] * DIM
    for word in text.lower().split():
        word = "".join(ch for ch in word if ch.isalnum())
        if word:
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
    vector[0] += 0.01
    return vector


def fake_embed(model, input, **kwargs):
    texts = [input] if isinstance(input, str) else input
    return {"embeddings": [fake_vector(text) for text in texts]}


INSTALLED = {
    "models": [
        {"model": "gemma3:1b", "size": 815_000_000, "digest": "a", "details": {"family": "gemma3", "parameter_size": "1B", "quantization_level": "Q4_K_M"}},
        {"model": "qwen3:1.7b", "size": 1_400_000_000, "digest": "b", "details": {"family": "qwen3", "parameter_size": "1.7B"}},
        {"model": "nomic-embed-text:latest", "size": 274_000_000, "digest": "c", "details": {"family": "nomic-bert", "parameter_size": "137M"}},
    ]
}
CAPS = {"gemma3:1b": ["completion"], "qwen3:1.7b": ["completion", "thinking"], "nomic-embed-text:latest": ["embedding"]}


def fake_show(name):
    return {"capabilities": CAPS.get(name, [])}


def fake_chat(model, messages, stream=False, **kwargs):
    fake_chat.calls.append({"model": model, "messages": messages, "kwargs": kwargs})
    text = "<think>planning</think>\n\nThe warranty lasts two years [1]."
    if not stream:
        return {"message": {"content": text}}
    return iter({"message": {"content": text[i:i + 7]}} for i in range(0, len(text), 7))


fake_chat.calls = []


def ollama_patches():
    return [
        patch("ollama.list", return_value=INSTALLED),
        patch("ollama.show", side_effect=fake_show),
        patch("ollama.embed", side_effect=fake_embed),
        patch("ollama.chat", side_effect=fake_chat),
    ]


def make_docx():
    import docx

    document = docx.Document()
    document.add_heading("Product guide", level=1)
    document.add_paragraph("This guide explains the gadget.")
    document.add_heading("Warranty", level=2)
    document.add_paragraph("The warranty lasts two years from purchase.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Plan"
    table.cell(0, 1).text = "Price"
    table.cell(1, 0).text = "Basic"
    table.cell(1, 1).text = "10 USD"
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def make_pdf():
    import fitz

    pdf = fitz.open()
    for text in ("Page one talks about setup.", "Page two: the warranty lasts two years."):
        page = pdf.new_page()
        page.insert_text((72, 72), text)
    data = pdf.tobytes()
    pdf.close()
    return data


SAMPLES = {
    "guide.md": b"# Guide\n\nIntro text here.\n\n## Warranty\n\nThe warranty lasts two years.\n\n```\n# not a heading\n```\n",
    "notes.txt": "Plain notes. The warranty lasts two years. Café menu.".encode("utf-8"),
    "page.html": b"<html><head><style>p{}</style><script>alert(1)</script></head><body><nav>menu</nav><h1>Guide</h1><p>Intro.</p><h2>Warranty</h2><p>The warranty lasts <b>two</b> years.</p><ul><li>One</li><li>Two</li></ul></body></html>",
}


class LoaderTests(unittest.TestCase):
    def _load(self, name, data):
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder, True)
        path = os.path.join(folder, name)
        with open(path, "wb") as handle:
            handle.write(data)
        return load_document(path, name)

    def test_markdown_splits_by_heading_and_ignores_code_fences(self):
        kind, units = self._load("guide.md", SAMPLES["guide.md"])
        self.assertEqual(kind, "Markdown")
        self.assertEqual([u["location"] for u in units], ["Section: Guide", "Section: Warranty"])
        self.assertIn("# not a heading", units[1]["text"])

    def test_html_drops_scripts_and_navigation(self):
        kind, units = self._load("page.html", SAMPLES["page.html"])
        text = " ".join(u["text"] for u in units)
        self.assertEqual(kind, "HTML")
        self.assertNotIn("alert", text)
        self.assertNotIn("menu", text)
        self.assertIn("two years", " ".join(text.split()))
        self.assertIn("Section: Warranty", [u["location"] for u in units])

    def test_docx_keeps_headings_and_tables(self):
        kind, units = self._load("guide.docx", make_docx())
        self.assertEqual(kind, "Word")
        warranty = next(u for u in units if u["location"] == "Section: Warranty")
        self.assertIn("two years", warranty["text"])
        self.assertIn("Basic | 10 USD", warranty["text"])

    def test_pdf_one_unit_per_page(self):
        kind, units = self._load("guide.pdf", make_pdf())
        self.assertEqual(kind, "PDF")
        self.assertEqual([(u["page"], u["location"]) for u in units], [(1, "Page 1"), (2, "Page 2")])

    def test_text_handles_windows_encoding(self):
        kind, units = self._load("old.txt", "Café notes".encode("cp1252"))
        self.assertEqual(units[0]["text"], "Café notes")

    def test_empty_document_is_rejected(self):
        with self.assertRaises(EmptyDocument):
            self._load("blank.txt", b"   \n\n ")


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app = FastAPI()
        app.include_router(router)
        cls.client = TestClient(app)

    def setUp(self):
        self.patches = ollama_patches()
        for item in self.patches:
            item.start()
        fake_chat.calls.clear()

    def tearDown(self):
        for item in self.patches:
            item.stop()

    def upload(self, name, data):
        return self.client.post("/api/workspaces/upload", files={"file": (name, data)})

    def build(self, workspace_id, **overrides):
        body = {"embedding_model": "nomic-embed-text", "llm_model": "gemma3:1b",
                "chunk_size": 200, "chunk_overlap": 20, "top_k": 2, "rerank": False,
                "similarity_threshold": 0.0, **overrides}
        with patch.object(indexer.threading, "Thread") as thread:
            thread.side_effect = lambda target, args, daemon: type("T", (), {"start": lambda self: target(*args)})()
            return self.client.post(f"/api/workspaces/{workspace_id}/build", json=body)

    def test_models_are_classified(self):
        data = self.client.get("/api/models").json()
        self.assertTrue(data["ollama_available"])
        self.assertEqual([m["name"] for m in data["llms"]], ["gemma3:1b", "qwen3:1.7b"])
        self.assertEqual([m["display_name"] for m in data["embeddings"]], ["nomic-embed-text"])
        nomic = next(m for m in data["catalog"]["embedding"] if m["name"] == "nomic-embed-text")
        self.assertTrue(nomic["installed"])
        bge = next(m for m in data["catalog"]["embedding"] if m["name"] == "bge-m3")
        self.assertFalse(bge["installed"])

    def test_models_when_ollama_is_down(self):
        with patch("ollama.list", side_effect=ConnectionError("refused")):
            data = self.client.get("/api/models").json()
        self.assertFalse(data["ollama_available"])
        self.assertIn("refused", data["error"])

    def test_rejects_unsupported_and_empty_files(self):
        self.assertEqual(self.upload("virus.exe", b"MZ").status_code, 415)
        self.assertEqual(self.upload("empty.txt", b"").status_code, 422)
        self.assertEqual(self.upload("blank.md", b"   ").status_code, 422)

    def test_full_flow_upload_build_chat(self):
        response = self.upload("guide.docx", make_docx())
        self.assertEqual(response.status_code, 201, response.text)
        workspace = response.json()
        self.assertEqual(workspace["status"], "uploaded")
        self.assertEqual(workspace["format"], "Word")
        wid = workspace["id"]

        preview = self.client.post(f"/api/workspaces/{wid}/chunk-preview", json={"chunk_size": 200, "chunk_overlap": 20}).json()
        self.assertGreaterEqual(preview["chunk_count"], 2)

        bad = self.client.post(f"/api/workspaces/{wid}/chunk-preview", json={"chunk_size": 200, "chunk_overlap": 150})
        self.assertEqual(bad.status_code, 422)

        self.assertEqual(self.build(wid, embedding_model="gemma3:1b").status_code, 422)  # not an embedder
        self.assertEqual(self.build(wid, llm_model="llama9:70b").status_code, 422)  # not installed

        built = self.build(wid)
        self.assertEqual(built.status_code, 202, built.text)
        manifest = self.client.get(f"/api/workspaces/{wid}").json()
        self.assertEqual(manifest["status"], "ready", manifest.get("error"))
        index = manifest["index"]
        self.assertEqual(index["embedding_model"], "nomic-embed-text")
        self.assertEqual(index["embedding_dimension"], DIM)
        self.assertEqual(index["chunk_size"], 200)
        self.assertEqual(index["document_prefix"], "search_document: ")
        self.assertEqual(manifest["chat_settings"]["llm_model"], "gemma3:1b")

        answer = self.client.post(f"/api/workspaces/{wid}/chat", json={"question": "How long is the warranty?"}).json()
        self.assertEqual(answer["content"], "The warranty lasts two years [1].")
        self.assertEqual(answer["sources"][0]["number"], 1)
        self.assertTrue(answer["sources"][0]["cited"])
        self.assertIn("Warranty", answer["sources"][0]["location"])
        self.assertNotIn("think", fake_chat.calls[-1]["kwargs"])  # gemma3 has no thinking mode

        lines = self.client.post(f"/api/workspaces/{wid}/chat/stream",
                                 json={"question": "And the price?", "llm_model": "qwen3:1.7b"}).text.splitlines()
        events = [json.loads(line) for line in lines]
        self.assertEqual(events[0]["type"], "sources")
        streamed = "".join(e["content"] for e in events if e["type"] == "token")
        self.assertEqual(streamed.strip(), "The warranty lasts two years [1].")
        self.assertEqual(events[-1]["type"], "done")
        self.assertIs(fake_chat.calls[-1]["kwargs"].get("think"), False)  # qwen3 thinking turned off
        sent = fake_chat.calls[-1]["messages"]
        self.assertEqual([m["role"] for m in sent], ["system", "user", "assistant", "user"])  # history included

        history = self.client.get(f"/api/workspaces/{wid}/messages").json()
        self.assertEqual(len(history), 4)

        updated = self.client.put(f"/api/workspaces/{wid}/chat-settings", json={"top_k": 5}).json()
        self.assertEqual(updated["chat_settings"]["top_k"], 5)
        self.assertEqual(updated["chat_settings"]["llm_model"], "gemma3:1b")

        self.assertEqual(self.client.delete(f"/api/workspaces/{wid}/messages").status_code, 200)
        self.assertEqual(self.client.get(f"/api/workspaces/{wid}/messages").json(), [])

        self.assertEqual(self.client.delete(f"/api/workspaces/{wid}").status_code, 200)
        self.assertEqual(self.client.get(f"/api/workspaces/{wid}").status_code, 404)
        self.assertFalse(os.path.exists(index["vector_store_path"]))

    def test_chat_before_build_is_refused(self):
        wid = self.upload("notes.txt", SAMPLES["notes.txt"]).json()["id"]
        response = self.client.post(f"/api/workspaces/{wid}/chat", json={"question": "hi"})
        self.assertEqual(response.status_code, 409)

    def test_failed_build_is_reported(self):
        wid = self.upload("notes.txt", SAMPLES["notes.txt"]).json()["id"]
        with patch("ollama.embed", side_effect=RuntimeError("model crashed")):
            self.build(wid)
        manifest = self.client.get(f"/api/workspaces/{wid}").json()
        self.assertEqual(manifest["status"], "failed")
        self.assertIn("model crashed", manifest["error"])

    def test_rebuild_with_new_settings_replaces_index(self):
        wid = self.upload("guide.md", SAMPLES["guide.md"]).json()["id"]
        self.build(wid, chunk_size=200, chunk_overlap=0)
        self.build(wid, chunk_size=100, chunk_overlap=10)
        manifest = self.client.get(f"/api/workspaces/{wid}").json()
        self.assertEqual(manifest["index"]["chunk_size"], 100)
        self.assertEqual(len(manifest["build_history"]), 2)
        count = vector_store.get_collection(manifest["index"]["collection"], manifest["index"]["vector_store_path"]).count()
        self.assertEqual(count, manifest["index"]["chunk_count"])

    def test_defaults_match_the_agreed_settings(self):
        defaults = self.client.get("/api/workspaces/options").json()["defaults"]
        self.assertEqual(defaults, {"chunk_size": 800, "chunk_overlap": 150, "top_k": 8, "temperature": 0.2,
                                    "rerank": True, "rerank_top_n": 4, "similarity_threshold": 0.5})

    def test_rerank_cannot_keep_more_than_top_k(self):
        wid = self.upload("guide.md", SAMPLES["guide.md"]).json()["id"]
        response = self.build(wid, top_k=3, rerank=True, rerank_top_n=5)
        self.assertEqual(response.status_code, 422)
        self.assertIn("cannot be more than top-k", response.text)

    def test_similarity_threshold_drops_weak_chunks_and_skips_llm(self):
        wid = self.upload("guide.md", SAMPLES["guide.md"]).json()["id"]
        self.build(wid, similarity_threshold=0.99)
        answer = self.client.post(f"/api/workspaces/{wid}/chat", json={"question": "zebra quantum"}).json()
        self.assertEqual(answer["sources"], [])
        self.assertIn("could not find", answer["content"])
        self.assertEqual(answer["retrieval"]["above_threshold"], 0)
        self.assertEqual(fake_chat.calls, [])  # no LLM call when nothing passes
        lowered = self.client.post(f"/api/workspaces/{wid}/chat",
                                   json={"question": "warranty", "similarity_threshold": 0.0}).json()
        self.assertGreater(len(lowered["sources"]), 0)

    def test_rerank_keeps_top_n_in_reranked_order(self):
        wid = self.upload("guide.docx", make_docx()).json()["id"]
        self.build(wid, chunk_size=100, chunk_overlap=0, top_k=4, rerank=True, rerank_top_n=1)

        class FakeReranker:
            def rerank(self, question, documents, top_n):
                ranked = [{**d, "rerank_score": float(i)} for i, d in enumerate(documents)]
                return sorted(ranked, key=lambda d: d["rerank_score"], reverse=True)[:top_n]

        with patch.object(chat, "_reranker", FakeReranker()):
            answer = self.client.post(f"/api/workspaces/{wid}/chat", json={"question": "warranty"}).json()
        self.assertEqual(len(answer["sources"]), 1)
        self.assertTrue(answer["retrieval"]["reranked"])
        self.assertGreaterEqual(answer["retrieval"]["retrieved"], 2)
        self.assertIn("rerank_score", answer["sources"][0])

    def test_rerank_failure_falls_back_to_similarity_order(self):
        wid = self.upload("guide.docx", make_docx()).json()["id"]
        self.build(wid, chunk_size=100, chunk_overlap=0, top_k=4, rerank=True, rerank_top_n=2)
        with patch.object(chat, "_rerank", side_effect=ImportError("no sentence_transformers")):
            answer = self.client.post(f"/api/workspaces/{wid}/chat", json={"question": "warranty"}).json()
        self.assertEqual(len(answer["sources"]), 2)
        self.assertFalse(answer["retrieval"]["reranked"])
        self.assertIn("Reranking skipped", answer["retrieval"]["rerank_error"])

    def test_each_document_has_its_own_folder_and_database(self):
        wid = self.upload("guide.md", SAMPLES["guide.md"]).json()["id"]
        self.build(wid)
        manifest = self.client.get(f"/api/workspaces/{wid}").json()
        folder = manifest["folder"]
        self.assertTrue(folder.endswith(os.path.join("documents", "uploads", wid)))
        self.assertTrue(os.path.isfile(os.path.join(folder, "guide.md")))
        self.assertEqual(manifest["source_path"], os.path.join(folder, "guide.md"))
        self.assertEqual(manifest["index"]["vector_store_path"], os.path.join(folder, "vector_db", "chroma"))
        self.assertEqual(manifest["index"]["vector_db"], "chroma")
        self.assertTrue(os.path.isdir(os.path.join(folder, "vector_db")))
        self.assertEqual(self.client.get(f"/api/workspaces/{wid}/source").content, SAMPLES["guide.md"])
        options = self.client.get("/api/workspaces/options").json()
        self.assertEqual(options["storage_dir"], os.path.dirname(folder))
        self.client.delete(f"/api/workspaces/{wid}")
        self.assertFalse(os.path.exists(folder))

    def test_first_version_documents_are_moved_with_their_vectors(self):
        from workspaces import settings

        wid = store.new_id()
        old = settings.LEGACY_WORKSPACE_DIR / wid
        (old / "source").mkdir(parents=True)
        (old / "source" / "notes.txt").write_bytes(SAMPLES["notes.txt"])
        name = store.collection_name(wid)
        legacy = vector_store.recreate_collection(name, {"embedding_model": "nomic-embed-text"}, None)
        legacy.add(ids=[f"{wid}-0"], documents=["The warranty lasts two years."],
                   embeddings=[fake_vector("The warranty lasts two years.")],
                   metadatas=[{"page": 0, "location": "Full text", "chunk_index": 0}])
        manifest = {"id": wid, "file_name": "notes.txt", "format": "Text", "size_bytes": 10, "status": "ready",
                    "created_at": store.now_iso(), "document": {"units": 1, "unit_label": "sections"},
                    "index": {"collection": name, "embedding_model": "nomic-embed-text", "embedding_dimension": DIM,
                              "chunk_count": 1, "query_prefix": ""},
                    "chat_settings": {"llm_model": "gemma3:1b", "top_k": 2, "temperature": 0.2}}
        (old / "manifest.json").write_text(json.dumps(manifest))
        (old / "parsed.json").write_text("[]")

        self.assertIn(wid, indexer.migrate_first_version())
        self.assertFalse(old.exists())
        moved = self.client.get(f"/api/workspaces/{wid}").json()
        self.assertTrue(os.path.isfile(os.path.join(moved["folder"], "notes.txt")))
        self.assertEqual(moved["index"]["vector_store_path"], os.path.join(moved["folder"], "vector_db"))
        answer = self.client.post(f"/api/workspaces/{wid}/chat", json={"question": "warranty"}).json()
        self.assertEqual(len(answer["sources"]), 1)
        with self.assertRaises(Exception):
            vector_store.get_collection(name, None)  # removed from the shared database

    def test_bad_workspace_id(self):
        self.assertEqual(self.client.get("/api/workspaces/..%2F..%2Fetc").status_code, 404)
        self.assertEqual(self.client.get("/api/workspaces/abc").status_code, 404)


class ThinkingTests(unittest.TestCase):
    def test_strip_thinking(self):
        self.assertEqual(chat.strip_thinking("<think>x</think>\n\nHi"), "Hi")
        self.assertEqual(chat.strip_thinking("Hi <think>partial"), "Hi ")
        self.assertEqual(chat.cited_numbers("a [1] b [3][9]", 3), [1, 3])


def tearDownModule():
    vector_store.reset_client()
    shutil.rmtree(_DATA_DIR, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
