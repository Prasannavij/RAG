"""Tests for evaluation, compare and monitoring, with Ollama faked out.

Run from the project root:  python -m unittest tests.test_evaluation -v
"""
import json
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.test_workspaces import SAMPLES, fake_chat, ollama_patches  # sets the temporary test folders
from workspaces.api import router
from workspaces import evaluation, indexer, store, vector_store
from workspaces.evaluation import QUESTION_PROMPT, JUDGE_PROMPT, chunk_contains, token_f1

LONG_DOC = (
    "# Product guide\n\n" + "The gadget is a small device for the kitchen. " * 8 +
    "\n\n## Warranty\n\nThe warranty lasts two years from the date of purchase and covers parts and labour. " * 1 +
    "Keep the receipt to claim it. " * 6 +
    "\n\n## Battery\n\nThe battery charges fully in three hours with the included cable. " +
    "Do not leave it charging overnight. " * 6
).encode()


def eval_chat(model, messages, stream=False, **kwargs):
    system = messages[0]["content"]
    eval_chat.calls.append({"model": model, "system": system, "kwargs": kwargs})
    if system == QUESTION_PROMPT:
        passage = messages[1]["content"].split("\n", 1)[1]
        if "warranty" in passage.lower():
            data = {"question": "How long does the warranty last?", "answer": "Two years from the date of purchase.",
                    "quote": "The warranty lasts two years from the date of purchase"}
        elif "battery" in passage.lower():
            data = {"question": "How long does the battery take to charge?", "answer": "Three hours.",
                    "quote": "The battery charges fully in three hours"}
        else:
            data = {"question": "What is the gadget?", "answer": "A small kitchen device.",
                    "quote": "The gadget is a small device for the kitchen"}
        return {"message": {"content": json.dumps(data)}}
    if system == JUDGE_PROMPT:
        return {"message": {"content": '{"correctness": 4, "relevance": 5, "reason": "Mostly right."}'}}
    return fake_chat(model, messages, stream=stream, **kwargs)


eval_chat.calls = []


def run_inline(target, args, daemon):
    return type("T", (), {"start": lambda self: target(*args)})()


class EvaluationTests(unittest.TestCase):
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
        eval_chat.calls.clear()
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
        with patch.object(indexer.threading, "Thread", side_effect=run_inline):
            return self.client.post(f"/api/workspaces/{workspace_id}/build", json=body)

    def ready_document(self, **build):
        wid = self.upload("guide.md", LONG_DOC).json()["id"]
        response = self.build(wid, **{"chunk_size": 300, "chunk_overlap": 30, "top_k": 3, **build})
        self.assertEqual(response.status_code, 202, response.text)
        return wid

    def test_generate_questions_from_passages(self):
        wid = self.ready_document()
        response = self.client.post(f"/api/workspaces/{wid}/eval/questions/generate", json={"count": 3})
        self.assertEqual(response.status_code, 202, response.text)
        data = self.client.get(f"/api/workspaces/{wid}/eval").json()
        testset = data["testset"]
        self.assertEqual(testset["generation"]["status"], "done")
        self.assertEqual(len(testset["questions"]), 3)
        for item in testset["questions"]:
            self.assertTrue(item["quote"], item)  # quote was found in its passage
            self.assertIn(evaluation.normalize(item["quote"]), evaluation.normalize(item["passage"]))
        self.assertTrue(all(c["kwargs"].get("format") == "json" for c in eval_chat.calls))
        self.assertFalse(data["generating"])

        more = self.client.post(f"/api/workspaces/{wid}/eval/questions/generate", json={"count": 1, "append": True})
        self.assertEqual(more.status_code, 202)
        testset = self.client.get(f"/api/workspaces/{wid}/eval").json()["testset"]
        self.assertEqual(len(testset["questions"]), 3)  # this short document has only 3 passages
        self.assertIn("already has a question", testset["generation"]["note"])
        questions = testset["questions"]

        removed = self.client.delete(f"/api/workspaces/{wid}/eval/questions/{questions[0]['id']}").json()
        self.assertEqual(len(removed["questions"]), 2)
        self.client.post(f"/api/workspaces/{wid}/eval/questions/generate", json={"count": 5, "append": True})
        testset = self.client.get(f"/api/workspaces/{wid}/eval").json()["testset"]
        self.assertEqual(len(testset["questions"]), 3)  # the freed passage was used again
        self.assertIn("only has 1 unused", testset["generation"]["note"])
        self.assertEqual(self.client.delete(f"/api/workspaces/{wid}/eval/questions/nope").status_code, 404)

    def test_run_compares_two_setups_and_keeps_history(self):
        wid = self.ready_document()
        self.client.post(f"/api/workspaces/{wid}/eval/questions/generate", json={"count": 3})
        self.client.post(f"/api/workspaces/{wid}/eval/questions",
                         json={"question": "What should I keep?", "expected_answer": "The receipt."})
        body = {"setups": [{}, {"chunk_size": 120, "chunk_overlap": 0, "top_k": 1}], "judge_model": "gemma3:1b"}
        response = self.client.post(f"/api/workspaces/{wid}/eval/runs", json=body)
        self.assertEqual(response.status_code, 202, response.text)
        run_id = response.json()["id"]

        run = self.client.get(f"/api/workspaces/{wid}/eval/runs/{run_id}").json()
        self.assertEqual(run["status"], "done", run.get("error"))
        self.assertEqual(run["progress"]["done"], 8)
        a, b = run["setups"]
        self.assertEqual(a["label"], "current settings")
        self.assertEqual(b["label"], "chunk 120, overlap 0, top-k 1")
        self.assertEqual(a["summary"]["questions"], 4)
        self.assertEqual(a["summary"]["errors"], 0)
        self.assertGreater(a["summary"]["hit_rate"], 0)
        self.assertEqual(a["summary"]["correctness"], 4)
        self.assertEqual(a["summary"]["relevance"], 5)
        self.assertIsNotNone(a["summary"]["answer_f1"])
        self.assertTrue(all(len(row["sources"]) <= 1 for row in b["rows"]))

        manifest = self.client.get(f"/api/workspaces/{wid}").json()
        self.assertEqual(a["index"]["collection"], manifest["index"]["collection"])  # A used the main index
        self.assertNotEqual(b["index"]["collection"], manifest["index"]["collection"])  # B got its own
        self.assertEqual(manifest["index"]["chunk_size"], 300)  # main index untouched
        self.assertEqual(self.client.get(f"/api/workspaces/{wid}/messages").json(), [])  # chat untouched

        overview = self.client.get(f"/api/workspaces/{wid}/eval").json()
        self.assertEqual([r["id"] for r in overview["runs"]], [run_id])
        self.assertEqual(len(overview["extra_indexes"]), 1)

        # The second run reuses the extra index instead of building it again.
        with patch.object(indexer, "embed_texts", wraps=indexer.embed_texts) as embed:
            self.client.post(f"/api/workspaces/{wid}/eval/runs", json={"setups": [{"chunk_size": 120, "chunk_overlap": 0}]})
            embed.assert_not_called()
        self.assertEqual(len(self.client.get(f"/api/workspaces/{wid}/eval").json()["runs"]), 2)

        self.assertEqual(self.client.delete(f"/api/workspaces/{wid}/eval/runs/{run_id}").status_code, 200)
        self.assertEqual(self.client.get(f"/api/workspaces/{wid}/eval/runs/{run_id}").status_code, 404)

        folder = manifest["folder"]
        self.assertEqual(self.client.delete(f"/api/workspaces/{wid}").status_code, 200)
        import os
        self.assertFalse(os.path.exists(folder))

    def test_run_errors(self):
        wid = self.ready_document()
        none = self.client.post(f"/api/workspaces/{wid}/eval/runs", json={"setups": [{}]})
        self.assertEqual(none.status_code, 422)
        self.assertIn("no test questions", none.text)
        self.client.post(f"/api/workspaces/{wid}/eval/questions", json={"question": "Warranty?", "expected_answer": "Two years."})
        missing = self.client.post(f"/api/workspaces/{wid}/eval/runs", json={"setups": [{"llm_model": "llama9:70b"}]})
        self.assertEqual(missing.status_code, 422)
        wrong_kind = self.client.post(f"/api/workspaces/{wid}/eval/runs", json={"setups": [{"embedding_model": "gemma3:1b"}]})
        self.assertEqual(wrong_kind.status_code, 422)
        too_many = self.client.post(f"/api/workspaces/{wid}/eval/runs", json={"setups": [{"rerank": True, "top_k": 2, "rerank_top_n": 5}]})
        self.assertEqual(too_many.status_code, 422)
        unknown = self.client.post(f"/api/workspaces/{wid}/eval/runs", json={"setups": [{"colour": "red"}]})
        self.assertEqual(unknown.status_code, 422)
        three = self.client.post(f"/api/workspaces/{wid}/eval/runs", json={"setups": [{}, {}, {}]})
        self.assertEqual(three.status_code, 422)

        fresh = self.upload("notes.txt", SAMPLES["notes.txt"]).json()["id"]
        self.assertEqual(self.client.post(f"/api/workspaces/{fresh}/eval/questions/generate", json={}).status_code, 409)
        self.assertEqual(self.client.post(f"/api/workspaces/{fresh}/compare",
                                          json={"question": "x", "setups": [{}, {}]}).status_code, 409)

    def test_failed_run_keeps_partial_results(self):
        wid = self.ready_document()
        self.client.post(f"/api/workspaces/{wid}/eval/questions", json={"question": "Warranty?", "expected_answer": "Two years."})
        with patch("ollama.embed", side_effect=ConnectionError("refused")):
            run_id = self.client.post(f"/api/workspaces/{wid}/eval/runs", json={"setups": [{}]}).json()["id"]
        run = self.client.get(f"/api/workspaces/{wid}/eval/runs/{run_id}").json()
        self.assertEqual(run["status"], "failed")
        self.assertIn("refused", run["error"])
        self.assertFalse(evaluation.is_running(wid))

    def test_compare_two_setups_side_by_side(self):
        wid = self.ready_document()
        body = {"question": "How long is the warranty?",
                "setups": [{}, {"llm_model": "qwen3:1.7b", "chunk_size": 150, "chunk_overlap": 10, "rerank": False}]}
        response = self.client.post(f"/api/workspaces/{wid}/compare", json=body)
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        a, b = result["results"]
        self.assertEqual(a["message"]["settings"]["llm_model"], "gemma3:1b")
        self.assertEqual(b["message"]["settings"]["llm_model"], "qwen3:1.7b")
        self.assertEqual(b["message"]["settings"]["chunk_size"], 150)
        self.assertIn("LLM qwen3:1.7b", b["label"])
        for side in (a, b):
            self.assertEqual(side["message"]["content"], "The warranty lasts two years [1].")
            self.assertTrue(side["message"]["sources"][0]["cited"])
            self.assertIn("total_ms", side["message"]["timings"])
        self.assertEqual(self.client.get(f"/api/workspaces/{wid}/messages").json(), [])  # not in chat
        history = self.client.get(f"/api/workspaces/{wid}/compare").json()
        self.assertEqual(history[0]["id"], result["id"])

    def test_monitoring_records_chat_and_compare(self):
        wid = self.ready_document()
        self.client.post(f"/api/workspaces/{wid}/chat", json={"question": "warranty?"})
        self.client.post(f"/api/workspaces/{wid}/chat", json={"question": "zebra quantum", "similarity_threshold": 0.99})
        self.client.post(f"/api/workspaces/{wid}/compare", json={"question": "battery?", "setups": [{}, {"top_k": 1}]})
        self.client.delete(f"/api/workspaces/{wid}/messages")  # clearing chat keeps the log

        data = self.client.get("/api/monitoring").json()
        mine = [q for q in data["queries"] if q["workspace_id"] == wid]
        self.assertEqual(sorted(q["kind"] for q in mine), ["chat", "chat", "compare", "compare"])
        chat_entry = next(q for q in mine if q["question"] == "warranty?")
        self.assertEqual(chat_entry["llm_model"], "gemma3:1b")
        self.assertEqual(chat_entry["embedding_model"], "nomic-embed-text")
        self.assertIn("total_ms", chat_entry["timings"])
        self.assertGreater(chat_entry["kept"], 0)
        self.assertTrue(next(q for q in mine if q["question"] == "zebra quantum")["not_found"])
        self.assertGreaterEqual(data["summary"]["queries"], 4)
        self.assertIsNotNone(data["summary"]["p95_total_ms"])
        self.assertTrue(any(m["model"] == "gemma3:1b" for m in data["by_model"]))

    def test_monitoring_includes_chats_from_before_the_log(self):
        wid = self.ready_document()
        store.append_message(wid, {"role": "user", "content": "old question"})
        store.append_message(wid, {"role": "assistant", "content": "old answer", "sources": [],
                                   "settings": {"llm_model": "gemma3:1b"}, "timings": {"total_ms": 900}})
        self.assertEqual(store.read_query_log(wid)[0]["timings"]["total_ms"], 900)
        self.client.post(f"/api/workspaces/{wid}/chat", json={"question": "warranty?"})
        log = store.read_query_log(wid)
        self.assertEqual([e["question"] for e in log], ["old question", "warranty?"])

    def test_interrupted_jobs_are_marked_after_restart(self):
        wid = self.ready_document()
        store.write_eval_json(wid, "run_20260101-000000-abcd.json", {"id": "20260101-000000-abcd", "status": "running",
                                                                    "progress": {"done": 1, "total": 4}, "setups": []})
        store.write_eval_json(wid, "testset.json", {"questions": [], "generation": {"status": "running"}})
        evaluation.mark_interrupted()
        self.assertEqual(evaluation.get_run(wid, "20260101-000000-abcd")["status"], "failed")
        self.assertEqual(evaluation.get_testset(wid)["generation"]["status"], "failed")


class ScoringTests(unittest.TestCase):
    def test_chunk_contains_quote_or_most_words(self):
        quote = "The warranty lasts two years from the date of purchase"
        self.assertTrue(chunk_contains("Intro. The warranty   lasts two years from the date of purchase, and more.", quote))
        self.assertTrue(chunk_contains("lasts two years from the date of purchase", quote))  # split chunk, most words
        self.assertFalse(chunk_contains("The battery charges in three hours.", quote))
        self.assertTrue(chunk_contains("Keep the receipt safe.", "", "The receipt"))  # manual question, no quote

    def test_token_f1(self):
        self.assertEqual(token_f1("Two years.", "two years"), 1.0)
        self.assertEqual(token_f1("", "two years"), 0.0)
        self.assertTrue(0 < token_f1("It lasts two years [1].", "Two years from purchase.") < 1)

    def test_parse_json_object_ignores_thinking_and_text(self):
        self.assertEqual(evaluation.parse_json_object('<think>{"a":0}</think>Sure: {"a": 1}'), {"a": 1})
        self.assertIsNone(evaluation.parse_json_object("no json here"))

    def test_pick_passages_spreads_across_document(self):
        units = [{"text": f"Section {i}. " + "word " * 60, "location": f"Section {i}"} for i in range(10)]
        picked = evaluation.pick_passages(units, 3)
        self.assertEqual([p["location"] for p in picked], ["Section 0", "Section 3", "Section 6"])


def tearDownModule():
    vector_store.reset_client()


if __name__ == "__main__":
    unittest.main()
