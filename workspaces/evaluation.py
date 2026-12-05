"""Evaluate and compare RAG settings on one document.

Test set: the LLM reads evenly spaced passages of the document and writes one question per passage,
with the expected answer and a short exact quote that contains it. Saved in eval/testset.json.

Run: every question is answered with one or two settings ("A" and "B"). For each answer we record
  - retrieval hit: did a chunk sent to the LLM contain the quote (or most of its words)? and at what rank (MRR)
  - answer overlap: word-level F1 between the answer and the expected answer (no LLM needed)
  - optional LLM judge: correctness and relevance from 1 to 5
  - latency (retrieval, generation, total) and whether the app said it could not find the answer.
Runs are saved in eval/run_<id>.json and listed as history.

Settings that change the index (embedding model, chunk size, overlap) use a separate index built once
for that combination (indexer.ensure_index); the document's main index is never changed.
"""
import json
import re
import threading
import time
import uuid

import ollama

from ingestion.text_splitter import split_text
from workspaces import chat, indexer, store, vector_dbs
from workspaces.models import supports_thinking

MAX_QUESTIONS = 30
PASSAGE_SIZE = 700
MIN_PASSAGE_CHARS = 200
COMPARE_HISTORY_LIMIT = 50
RUN_HISTORY_LIMIT = 50
INDEX_KEYS = ("embedding_model", "chunk_size", "chunk_overlap", "vector_db")
QUERY_KEYS = ("llm_model", "top_k", "temperature", "rerank", "rerank_top_n", "similarity_threshold")

QUESTION_PROMPT = """You write test questions for a search system over one document.
Read the passage and write ONE question that a reader could ask and that this passage answers.
The question must make sense without seeing the passage (do not say "the passage" or "this text").
Return only JSON with these keys:
  "question": the question,
  "answer": the correct answer in one or two sentences, using only the passage,
  "quote": a short phrase of 5 to 20 words copied exactly from the passage that contains the answer."""

JUDGE_PROMPT = """You grade answers from a document question-answering system.
Compare the system answer to the expected answer.
Return only JSON with these keys:
  "correctness": 1 to 5 (5 = says the same facts as the expected answer, 1 = wrong or no answer),
  "relevance": 1 to 5 (5 = directly answers the question, 1 = off topic or a refusal),
  "reason": one short sentence."""

_jobs = set()
_jobs_lock = threading.Lock()


class EvaluationError(ValueError):
    pass


def _spawn(target, *args):
    """Run a job in the background (tests replace this to run inline)."""
    threading.Thread(target=target, args=args, daemon=True).start()


# ---------- helpers ----------

def _now_id():
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]


def normalize(text):
    return " ".join(re.sub(r"[^\w]+", " ", (text or "").lower()).split())


def _words(text):
    return [word for word in normalize(text).split() if len(word) > 2]


def token_f1(answer, expected):
    a, b = _words(answer), _words(expected)
    if not a or not b:
        return 0.0
    common = {}
    for word in set(a) & set(b):
        common[word] = min(a.count(word), b.count(word))
    same = sum(common.values())
    if not same:
        return 0.0
    precision, recall = same / len(a), same / len(b)
    return round(2 * precision * recall / (precision + recall), 4)


def chunk_contains(chunk_text, quote, expected_answer=""):
    """True when the chunk holds the quote exactly, or at least 70% of the quote's words
    (or of the expected answer's words when there is no usable quote)."""
    quote_n = normalize(quote)
    chunk_n = normalize(chunk_text)
    if len(quote_n) >= 12 and quote_n in chunk_n:
        return True
    target = _words(quote) if len(quote_n) >= 12 else _words(expected_answer)
    if not target:
        return False
    chunk_words = set(chunk_n.split())
    return sum(1 for word in target if word in chunk_words) / len(target) >= 0.7


def parse_json_object(text):
    text = chat.strip_thinking(text or "")
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _llm_json(model, system, user, temperature=0.0):
    kwargs = {"model": model, "format": "json", "options": {"temperature": temperature}}
    if supports_thinking(model):
        kwargs["think"] = False
    response = ollama.chat(messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **kwargs)
    return parse_json_object(response["message"]["content"])


def _ready(workspace_id):
    manifest = store.load(workspace_id)
    if manifest.get("status") != "ready" or not manifest.get("index"):
        raise chat.IndexNotReady("This document has not been indexed yet. Build it first.")
    return manifest


# ---------- settings ----------

def base_config(manifest):
    index = manifest.get("index") or {}
    settings = chat.resolve_settings(manifest, {})
    return {
        "embedding_model": index.get("embedding_model"),
        "chunk_size": index.get("chunk_size"),
        "chunk_overlap": index.get("chunk_overlap"),
        "vector_db": indexer.index_backend(index),
        **{key: settings.get(key) for key in QUERY_KEYS},
    }


def resolve_config(manifest, overrides):
    config = base_config(manifest)
    config.update({key: value for key, value in (overrides or {}).items()
                   if value is not None and key in INDEX_KEYS + QUERY_KEYS})
    if config["rerank"] and config["rerank_top_n"] > config["top_k"]:
        raise EvaluationError("Chunks kept after reranking cannot be more than top-k.")
    if config["chunk_overlap"] > config["chunk_size"] // 2:
        raise EvaluationError("Chunk overlap must be at most half of the chunk size.")
    return config


_SHORT = {"embedding_model": "embedder", "vector_db": "store", "chunk_size": "chunk", "chunk_overlap": "overlap", "llm_model": "LLM",
          "top_k": "top-k", "temperature": "temp", "rerank": "rerank", "rerank_top_n": "keep",
          "similarity_threshold": "threshold"}


def describe(config, base):
    """'chunk 400, top-k 12' — what differs from the document's current settings."""
    parts = []
    for key in INDEX_KEYS + QUERY_KEYS:
        if config.get(key) != base.get(key):
            value = config[key]
            if key == "vector_db":
                value = vector_dbs.display_name(value)
            elif isinstance(value, bool):
                value = "on" if value else "off"
            elif isinstance(value, str):
                value = value.replace(":latest", "")
            parts.append(f"{_SHORT[key]} {value}")
    return ", ".join(parts) or "current settings"


def index_for(workspace_id, config, on_progress=None):
    return indexer.ensure_index(workspace_id, config["embedding_model"], config["chunk_size"],
                                config["chunk_overlap"], on_progress, config.get("vector_db"))


def answer_once(workspace_id, question, config, index=None):
    """Retrieve and answer without touching the chat history. Returns a message-shaped dict."""
    index = index or index_for(workspace_id, config)
    settings = {key: config[key] for key in QUERY_KEYS}
    sources, retrieval_ms, info = chat.retrieve({"status": "ready", "index": index}, question, settings)
    started = time.perf_counter()
    if sources:
        response = ollama.chat(messages=chat.build_messages(question, sources, []), **chat._chat_kwargs(settings))
        text = chat.strip_thinking(response["message"]["content"]).strip()
    else:
        text = chat.NOT_FOUND
    generation_ms = (time.perf_counter() - started) * 1000
    cited = chat.cited_numbers(text, len(sources))
    for source in sources:
        source["cited"] = source["number"] in cited
    return {
        "content": text,
        "sources": sources,
        "settings": config,
        "retrieval": info,
        "created_at": store.now_iso(),
        "timings": {"retrieval_ms": round(retrieval_ms), "generation_ms": round(generation_ms),
                    "total_ms": round(retrieval_ms + generation_ms)},
    }


# ---------- compare ----------

def compare(workspace_id, question, setups):
    manifest = _ready(workspace_id)
    base = base_config(manifest)
    configs = [resolve_config(manifest, setup) for setup in setups]
    results = []
    for letter, config in zip("AB", configs):
        message = answer_once(workspace_id, question, config)
        label = describe(config, base)
        results.append({"setup": letter, "label": label, "message": message})
        try:
            store.append_query_log(workspace_id, store.query_log_entry("compare", question, message, f"{letter}: {label}"))
        except Exception:
            pass
    entry = {"id": _now_id(), "question": question, "created_at": store.now_iso(), "results": results}
    history = store.read_eval_json(workspace_id, "compare_history.json", [])
    store.write_eval_json(workspace_id, "compare_history.json", [entry, *history][:COMPARE_HISTORY_LIMIT])
    return entry


def compare_history(workspace_id):
    return store.read_eval_json(workspace_id, "compare_history.json", [])


# ---------- test set ----------

def get_testset(workspace_id):
    data = store.read_eval_json(workspace_id, "testset.json", {"questions": [], "generation": None})
    data.setdefault("questions", [])
    data.setdefault("generation", None)
    return data


def _save_testset(workspace_id, data):
    data["updated_at"] = store.now_iso()
    store.write_eval_json(workspace_id, "testset.json", data)


def pick_passages(units, count):
    passages = []
    for unit in units:
        for piece in split_text(unit["text"], chunk_size=PASSAGE_SIZE, chunk_overlap=0):
            piece = piece.strip()
            if len(piece) >= MIN_PASSAGE_CHARS:
                passages.append({"text": piece, "location": unit.get("location", ""), "page": unit.get("page", 0)})
    if not passages:  # very short document: use whatever there is
        passages = [{"text": u["text"].strip(), "location": u.get("location", ""), "page": u.get("page", 0)}
                    for u in units if u["text"].strip()]
    if len(passages) <= count:
        return passages
    step = len(passages) / count
    return [passages[int(i * step)] for i in range(count)]


def _claim(job):
    with _jobs_lock:
        if job in _jobs:
            return False
        _jobs.add(job)
        return True


def _release(job):
    with _jobs_lock:
        _jobs.discard(job)


def is_generating(workspace_id):
    with _jobs_lock:
        return ("generate", workspace_id) in _jobs


def is_running(workspace_id):
    with _jobs_lock:
        return ("run", workspace_id) in _jobs


def is_busy(workspace_id):
    return is_generating(workspace_id) or is_running(workspace_id)


def generate_questions(workspace_id, count, llm_model, append=False):
    """Write one question per sampled passage. Progress is saved in testset.json["generation"]."""
    data = get_testset(workspace_id)
    questions = list(data["questions"]) if append else []
    used = {q.get("passage") for q in questions}
    passages = [p for p in pick_passages(store.load_units(workspace_id), count + len(used)) if p["text"] not in used][:count]
    note = None
    if len(passages) < count:
        note = (f"The document only has {len(passages)} unused passage(s) of about {PASSAGE_SIZE} characters, "
                "so fewer questions were written." if passages else "Every passage of this document already has a question.")
    data.update(questions=questions, generation={"status": "running", "done": 0, "total": len(passages),
                                                  "model": llm_model, "skipped": 0, "error": None, "note": note})
    _save_testset(workspace_id, data)
    skipped = 0
    try:
        for number, passage in enumerate(passages, start=1):
            try:
                result = _llm_json(llm_model, QUESTION_PROMPT, f"PASSAGE ({passage['location'] or 'Document'}):\n{passage['text']}", 0.3)
            except (ollama.ResponseError, ConnectionError, TimeoutError):
                raise
            except Exception:
                result = None
            question = str((result or {}).get("question") or "").strip()
            answer = str((result or {}).get("answer") or "").strip()
            quote = str((result or {}).get("quote") or "").strip()
            if not question or not answer:
                skipped += 1
            else:
                questions.append({
                    "id": uuid.uuid4().hex[:8], "question": question, "expected_answer": answer,
                    "quote": quote if normalize(quote) and normalize(quote) in normalize(passage["text"]) else "",
                    "passage": passage["text"], "location": passage["location"], "source": "generated",
                    "model": llm_model, "created_at": store.now_iso(),
                })
            data.update(questions=questions, generation={**data["generation"], "done": number, "skipped": skipped})
            _save_testset(workspace_id, data)
        data["generation"] = {**data["generation"], "status": "done"}
    except Exception as error:
        data["generation"] = {**data["generation"], "status": "failed", "error": f"Question generation failed: {error}"}
    finally:
        _save_testset(workspace_id, data)
        _release(("generate", workspace_id))
    return data


def start_generation(workspace_id, count, llm_model, append=False, background=True):
    _ready(workspace_id)
    if not _claim(("generate", workspace_id)):
        raise RuntimeError("Questions are already being generated for this document.")
    if not background:
        return generate_questions(workspace_id, count, llm_model, append)
    _spawn(generate_questions, workspace_id, count, llm_model, append)
    data = get_testset(workspace_id)
    data["generation"] = {"status": "running", "done": 0, "total": count, "model": llm_model, "skipped": 0, "error": None}
    return data


def add_question(workspace_id, question, expected_answer):
    data = get_testset(workspace_id)
    item = {"id": uuid.uuid4().hex[:8], "question": question, "expected_answer": expected_answer, "quote": "",
            "passage": "", "location": "", "source": "manual", "created_at": store.now_iso()}
    data["questions"].append(item)
    _save_testset(workspace_id, data)
    return data


def delete_question(workspace_id, question_id):
    data = get_testset(workspace_id)
    before = len(data["questions"])
    data["questions"] = [q for q in data["questions"] if q["id"] != question_id]
    if len(data["questions"]) == before:
        raise LookupError("Unknown question.")
    _save_testset(workspace_id, data)
    return data


def clear_questions(workspace_id):
    data = get_testset(workspace_id)
    data["questions"] = []
    data["generation"] = None
    _save_testset(workspace_id, data)
    return data


# ---------- runs ----------

def _judge(model, question, expected, answer):
    try:
        result = _llm_json(model, JUDGE_PROMPT,
                           f"QUESTION: {question}\n\nEXPECTED ANSWER: {expected}\n\nSYSTEM ANSWER: {answer}")
    except (ollama.ResponseError, ConnectionError, TimeoutError):
        raise
    except Exception:
        return None
    if not result:
        return None

    def score(key):
        try:
            return min(5, max(1, int(round(float(result.get(key))))))
        except (TypeError, ValueError):
            return None

    return {"correctness": score("correctness"), "relevance": score("relevance"),
            "reason": str(result.get("reason") or "")[:300]}


def score_answer(item, message):
    rank = None
    for position, source in enumerate(message["sources"], start=1):
        if chunk_contains(source["text"], item.get("quote", ""), item.get("expected_answer", "")):
            rank = position
            break
    return {"hit": rank is not None, "rank": rank, "f1": token_f1(message["content"], item["expected_answer"]),
            "not_found": not message["sources"]}


def _mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 4) if values else None


def summarize(rows):
    ok = [row for row in rows if not row.get("error")]
    judged = [row["judge"] for row in ok if row.get("judge")]
    return {
        "questions": len(rows),
        "answered": len(ok),
        "errors": len(rows) - len(ok),
        "hit_rate": _mean([1.0 if row["hit"] else 0.0 for row in ok]),
        "mrr": _mean([1.0 / row["rank"] if row["rank"] else 0.0 for row in ok]),
        "answer_f1": _mean([row["f1"] for row in ok]),
        "correctness": _mean([j.get("correctness") for j in judged]),
        "relevance": _mean([j.get("relevance") for j in judged]),
        "judged": len(judged),
        "not_found_rate": _mean([1.0 if row["not_found"] else 0.0 for row in ok]),
        "avg_retrieval_ms": _mean([row["timings"]["retrieval_ms"] for row in ok]),
        "avg_generation_ms": _mean([row["timings"]["generation_ms"] for row in ok]),
        "avg_total_ms": _mean([row["timings"]["total_ms"] for row in ok]),
    }


def _run_file(run_id):
    if not re.fullmatch(r"[\w\-]{6,40}", run_id or ""):
        raise LookupError("Unknown run.")
    return f"run_{run_id}.json"


def get_run(workspace_id, run_id):
    run = store.read_eval_json(workspace_id, _run_file(run_id), None)
    if run is None:
        raise LookupError("Unknown run.")
    return run


def list_runs(workspace_id):
    runs = []
    for name in reversed(store.list_eval_files(workspace_id, "run_")):
        run = store.read_eval_json(workspace_id, name, None)
        if run:
            runs.append({key: run.get(key) for key in
                         ("id", "created_at", "finished_at", "status", "progress", "error", "judge_model", "question_count")}
                        | {"setups": [{k: s[k] for k in ("setup", "label", "settings", "summary")} for s in run.get("setups", [])]})
    return runs


def delete_run(workspace_id, run_id):
    get_run(workspace_id, run_id)
    store.delete_eval_file(workspace_id, _run_file(run_id))


def _save_run(workspace_id, run):
    store.write_eval_json(workspace_id, _run_file(run["id"]), run)


def execute_run(workspace_id, run):
    questions = run.pop("_questions")
    try:
        for setup in run["setups"]:
            config = setup["settings"]

            def progress(done, total, letter=setup["setup"]):
                run["progress"] = {**run["progress"], "stage": f"Building index for {letter}", "index_done": done, "index_total": total}
                _save_run(workspace_id, run)

            index = index_for(workspace_id, config, progress)
            setup["index"] = {"collection": index["collection"], "chunk_count": index["chunk_count"],
                              "vector_db": indexer.index_backend(index), "vector_store": index.get("vector_store", "ChromaDB")}
            for item in questions:
                run["progress"] = {**run["progress"], "stage": f"Answering with {setup['setup']}"}
                row = {"question_id": item["id"], "question": item["question"], "expected_answer": item["expected_answer"]}
                try:
                    message = answer_once(workspace_id, item["question"], config, index)
                    row.update(score_answer(item, message))
                    row.update(answer=message["content"], timings=message["timings"], retrieval=message["retrieval"],
                               sources=[{k: s.get(k) for k in ("number", "location", "similarity", "rerank_score", "cited", "text")}
                                        for s in message["sources"]])
                    if run["judge_model"]:
                        row["judge"] = _judge(run["judge_model"], item["question"], item["expected_answer"], message["content"])
                except (ollama.ResponseError, ConnectionError, TimeoutError):
                    raise
                except Exception as error:
                    row["error"] = str(error)
                setup["rows"].append(row)
                setup["summary"] = summarize(setup["rows"])
                run["progress"] = {**run["progress"], "done": run["progress"]["done"] + 1}
                _save_run(workspace_id, run)
        run["status"] = "done"
    except Exception as error:
        run["status"] = "failed"
        run["error"] = f"Evaluation stopped: {error}"
    finally:
        run["finished_at"] = store.now_iso()
        run["progress"] = {**run["progress"], "stage": run["status"]}
        _save_run(workspace_id, run)
        _release(("run", workspace_id))
        _trim_runs(workspace_id)
    return run


def _trim_runs(workspace_id):
    for name in store.list_eval_files(workspace_id, "run_")[:-RUN_HISTORY_LIMIT]:
        store.delete_eval_file(workspace_id, name)


def start_run(workspace_id, setups, judge_model=None, question_ids=None, background=True):
    manifest = _ready(workspace_id)
    questions = get_testset(workspace_id)["questions"]
    if question_ids:
        wanted = set(question_ids)
        questions = [q for q in questions if q["id"] in wanted]
    if not questions:
        raise EvaluationError("There are no test questions yet. Generate or add some first.")
    base = base_config(manifest)
    configs = [resolve_config(manifest, setup) for setup in setups]
    if not _claim(("run", workspace_id)):
        raise RuntimeError("An evaluation is already running for this document.")
    run = {
        "id": _now_id(), "created_at": store.now_iso(), "finished_at": None, "status": "running", "error": None,
        "judge_model": judge_model or None, "question_count": len(questions),
        "progress": {"stage": "Starting", "done": 0, "total": len(questions) * len(configs)},
        "setups": [{"setup": letter, "label": describe(config, base), "settings": config, "summary": None, "rows": []}
                   for letter, config in zip("AB", configs)],
        "_questions": questions,
    }
    _save_run(workspace_id, {k: v for k, v in run.items() if k != "_questions"})
    if not background:
        return execute_run(workspace_id, run)
    _spawn(execute_run, workspace_id, run)
    return {k: v for k, v in run.items() if k != "_questions"}


def mark_interrupted():
    """After a restart, runs and question generation that were in progress are marked stopped."""
    for manifest in store.list_all():
        wid = manifest["id"]
        data = get_testset(wid)
        if (data.get("generation") or {}).get("status") == "running":
            data["generation"] = {**data["generation"], "status": "failed", "error": "Stopped because the server restarted."}
            _save_testset(wid, data)
        for name in store.list_eval_files(wid, "run_"):
            run = store.read_eval_json(wid, name, None)
            if run and run.get("status") == "running":
                run.update(status="failed", error="Stopped because the server restarted. Partial results are kept.",
                           finished_at=store.now_iso())
                store.write_eval_json(wid, name, run)


# ---------- monitoring ----------

def _by_store(entries):
    """Retrieval speed per vector database. search_ms is the vector search alone (no embedding call)."""
    buckets = {}
    for entry in entries:
        key = entry.get("vector_db") or vector_dbs.DEFAULT_STORE
        bucket = buckets.setdefault(key, {"store": key, "name": vector_dbs.display_name(key), "queries": 0,
                                           "retrieval_ms": [], "search_ms": []})
        bucket["queries"] += 1
        bucket["retrieval_ms"].append((entry.get("timings") or {}).get("retrieval_ms"))
        bucket["search_ms"].append(entry.get("search_ms"))
    return sorted(({"store": b["store"], "name": b["name"], "queries": b["queries"],
                    "avg_retrieval_ms": _mean(b["retrieval_ms"]), "avg_search_ms": _mean(b["search_ms"])}
                   for b in buckets.values()), key=lambda b: -b["queries"])


def monitoring(limit=300):
    entries = []
    for manifest in store.list_all():
        for entry in store.read_query_log(manifest["id"]):
            entries.append({**entry, "workspace_id": manifest["id"], "file_name": manifest.get("file_name")})
    entries.sort(key=lambda e: e.get("created_at") or "", reverse=True)
    totals = sorted(e["timings"].get("total_ms") for e in entries if (e.get("timings") or {}).get("total_ms") is not None)

    def pct(p):
        return totals[min(len(totals) - 1, int(round(p * (len(totals) - 1))))] if totals else None

    by_model = {}
    for entry in entries:
        model = entry.get("llm_model") or "unknown"
        bucket = by_model.setdefault(model, {"model": model, "queries": 0, "total_ms": []})
        bucket["queries"] += 1
        if (entry.get("timings") or {}).get("total_ms") is not None:
            bucket["total_ms"].append(entry["timings"]["total_ms"])
    return {
        "summary": {
            "queries": len(entries),
            "documents": len({e["workspace_id"] for e in entries}),
            "avg_total_ms": _mean(totals),
            "p50_total_ms": pct(0.5),
            "p95_total_ms": pct(0.95),
            "avg_retrieval_ms": _mean([(e.get("timings") or {}).get("retrieval_ms") for e in entries]),
            "avg_first_token_ms": _mean([(e.get("timings") or {}).get("first_token_ms") for e in entries]),
            "not_found_rate": _mean([1.0 if e.get("not_found") else 0.0 for e in entries]),
            "avg_kept": _mean([e.get("kept") for e in entries]),
        },
        "by_model": sorted(({"model": b["model"], "queries": b["queries"], "avg_total_ms": _mean(b["total_ms"])}
                            for b in by_model.values()), key=lambda b: -b["queries"]),
        "by_store": _by_store(entries),
        "queries": entries[:limit],
    }
