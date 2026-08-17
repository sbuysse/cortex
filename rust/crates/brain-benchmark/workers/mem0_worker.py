#!/usr/bin/env python3
"""Benchmark worker driving the real `mem0` library.

This runs actual mem0, not a reimplementation of it. A Rust approximation of
someone else's semantics would produce numbers attributable to my guess at their
design rather than to their design, which is worse than publishing no number.

# Fidelity modes

mem0 has two layers: a vector memory store, and an LLM layer that extracts facts
from natural language and decides ADD / UPDATE / DELETE against existing memories.
The second layer needs a working LLM endpoint.

* `MEM0_INFER=1` — full fidelity. Requires `OPENAI_API_KEY`, or `MEM0_LLM=ollama`
  with `OLLAMA_BASE_URL` reachable. Exercises mem0's conflict resolution, which is
  what its contradiction handling actually is.
* default (`infer=False`) — vector store only. Facts are stored as given and no
  LLM is consulted. Scores from this mode **understate mem0 on contradiction**,
  because the layer that would resolve contradictions is switched off.

The mode is reported on stderr and in the `hello` response so a run can never be
mistaken for the other. Never present degraded-mode numbers as "mem0's score"
without the qualifier.
"""

import json
import os
import sys
import uuid


def log(msg):
    print(f"[mem0_worker] {msg}", file=sys.stderr, flush=True)


def _leading_date(text):
    """ISO date from a transcript's opening `[...]` header, if parseable.

    LoCoMo writes `[8 May, 2023]`; BEAM uses non-date labels, which simply
    return None rather than being forced into a timestamp.
    """
    import re
    from datetime import datetime

    m = re.match(r"\s*\[([^\]]{4,40})\]", text or "")
    if not m:
        return None
    raw = m.group(1).strip().replace(",", "")
    for fmt in ("%d %B %Y", "%d %b %Y", "%B %d %Y", "%b %d %Y", "%Y-%m-%d", "%d %B %Y %I:%M %p"):
        try:
            return datetime.strptime(raw, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def build_memory():
    """Construct a mem0 Memory with a fully local embedder where possible."""
    from mem0 import Memory

    infer = os.environ.get("MEM0_INFER") == "1"

    # mem0's published LoCoMo 92.5 is not reproducible on a local 384-dim
    # MiniLM: its own default is OpenAI text-embedding-3-small at 1536 dims, and
    # retrieval quality depends heavily on it. Running mem0 below its documented
    # configuration would understate it exactly the way the missing BM25 arm did.
    # MEM0_EMBEDDER=openai gives it its real stack.
    if os.environ.get("MEM0_EMBEDDER") == "openai":
        embedder_model = os.environ.get("MEM0_EMBEDDER_MODEL", "text-embedding-3-small")
        embedder = {"provider": "openai", "config": {"model": embedder_model}}
        dims = int(os.environ.get("MEM0_EMBED_DIMS", "1536"))
    else:
        embedder_model = os.environ.get(
            "MEM0_EMBEDDER_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
        embedder = {"provider": "huggingface", "config": {"model": embedder_model}}
        dims = int(os.environ.get("MEM0_EMBED_DIMS", "384"))
    config = {
        "embedder": embedder,
        "vector_store": {
            "provider": "qdrant",
            "config": {
                # In-memory: each benchmark run must start from an empty store,
                # or scenario order silently changes the results.
                "on_disk": False,
                "collection_name": f"bench_{uuid.uuid4().hex[:8]}",
                "embedding_model_dims": dims,
            },
        },
    }

    llm_provider = os.environ.get("MEM0_LLM", "openai")
    if llm_provider == "ollama":
        config["llm"] = {
            "provider": "ollama",
            "config": {
                "model": os.environ.get("MEM0_LLM_MODEL", "qwen2.5:1.5b"),
                "ollama_base_url": os.environ.get(
                    "OLLAMA_BASE_URL", "http://localhost:11434"
                ),
            },
        }
    else:
        # Load the real key from a file if one was pointed at, so mem0 runs on the
        # same model as Cortex. Falls back to a placeholder only when no key
        # exists, which keeps degraded (vector-only) mode constructible.
        if not os.environ.get("OPENAI_API_KEY"):
            kf = os.environ.get("OPENAI_API_KEY_FILE")
            if kf and os.path.exists(kf):
                os.environ["OPENAI_API_KEY"] = open(kf).read().strip()
        if not os.environ.get("OPENAI_API_KEY"):
            os.environ.setdefault("OPENAI_API_KEY", "unused-in-degraded-mode")
        model = os.environ.get("MEM0_LLM_MODEL")
        if model:
            config["llm"] = {"provider": "openai", "config": {"model": model}}

    return Memory.from_config(config), infer


class Mem0Store:
    USER = "benchmark"

    def __init__(self):
        self.memory, self.infer = build_memory()
        mode = "full (LLM inference on)" if self.infer else "degraded (vector store only)"
        log(f"mode: {mode}")
        if not self.infer:
            log(
                "contradiction scores from this mode understate mem0 — its LLM "
                "conflict-resolution layer is switched off"
            )

    # -- protocol ops ----------------------------------------------------

    def hello(self, _req):
        return {
            "ok": True,
            "system": "mem0",
            "mode": "full" if self.infer else "degraded",
        }

    def learn(self, req):
        text = f"{req['subject']} {req['relation']} {req['object']}"
        self.memory.add(
            text,
            user_id=self.USER,
            metadata={
                "topic": req.get("topic", ""),
                "salience": req.get("salience", 0.0),
                "subject": req["subject"],
                "object": req["object"],
            },
            infer=self.infer,
        )
        return {"ok": True}

    def learn_text(self, req):
        """Ingest raw text, letting mem0 do its own extraction.

        This is where mem0's LLM layer earns its keep: with infer=True it decides
        what facts a passage contains and how they reconcile with what is already
        stored. Forcing infer=False here would measure the vector store alone and
        understate it, so raw-text ingestion always infers.
        """
        before = len(self._all())
        text = req["text"]
        # No `timestamp=` here: the OSS Memory SDK rejects it outright with
        # "The timestamp parameter is not supported by the OSS Memory SDK", which
        # makes `add` raise and stores nothing. An earlier attempt to pass it was
        # inert only by accident -- the date parser did not match LoCoMo's
        # "1:56 pm on 8 May, 2023" format, so it never fired. Had it matched, every
        # ingest call would have failed and mem0's store would have been empty.
        #
        # The date is not withheld from mem0: it is the first line of the text
        # ingested here, exactly as Cortex receives it. Cortex retains that anchor
        # per passage and mem0's extraction discards it -- an architectural
        # difference, not a handicap imposed by this harness. It is the whole of
        # mem0's low temporal score, so state it as such rather than as a defect
        # in the comparison.
        self.memory.add(
            text,
            user_id=self.USER,
            metadata={"topic": req.get("topic", ""), "date": _leading_date(text) or ""},
            infer=True,
        )
        return {"ok": True, "stored": max(0, len(self._all()) - before)}

    def dump(self, _req):
        """Every stored memory, for loss attribution."""
        return {"ok": True, "items": [(i.get("memory") or "") for i in self._all()]}

    def reset(self, _req):
        """Drop every memory, so independent episodes cannot leak into each other."""
        removed = 0
        for item in self._all():
            try:
                self.memory.delete(memory_id=item["id"])
                removed += 1
            except Exception as e:  # noqa: BLE001
                log(f"reset delete failed: {e}")
        return {"ok": True, "removed": removed}

    def recall(self, req):
        # mem0 2.x moved entity scoping into `filters`, and the result cap is
        # `top_k`, not `limit`. Passing `limit` silently lands in **kwargs and is
        # ignored, leaving the default of 20 — which quietly changes every
        # rank-sensitive score in the suite.
        res = self.memory.search(
            req["query"], filters={"user_id": self.USER}, top_k=req.get("limit", 5)
        )
        items = res.get("results", res) if isinstance(res, dict) else res
        return {"ok": True, "results": [i.get("memory", "") for i in items]}

    def advance_time(self, _req):
        # mem0 has no temporal decay model. Reported honestly rather than
        # simulated, since simulating it here would be scoring my code.
        return {"ok": True}

    def maintain(self, _req):
        # No consolidation or eviction pass exists to call.
        return {"ok": True}

    # `get_all` defaults to top_k=20. Left at the default, `size`, `retains`,
    # `forget` and `residue` all see only the first twenty memories, which makes
    # the store look tiny, erasure look incomplete, and retention look random.
    ALL_LIMIT = 1_000_000

    def _all(self):
        res = self.memory.get_all(
            filters={"user_id": self.USER}, top_k=self.ALL_LIMIT
        )
        return res.get("results", res) if isinstance(res, dict) else res

    def size(self, _req):
        return {"ok": True, "size": len(self._all())}

    def retains(self, req):
        subject = req["subject"].lower()
        obj = req["object"].lower()
        for item in self._all():
            text = (item.get("memory") or "").lower()
            if subject in text and obj in text:
                return {"ok": True, "retains": True}
        return {"ok": True, "retains": False}

    def forget(self, req):
        needle = req["concept"].lower()
        removed = 0
        for item in self._all():
            text = (item.get("memory") or "").lower()
            if needle in text:
                try:
                    self.memory.delete(memory_id=item["id"])
                    removed += 1
                except Exception as e:  # noqa: BLE001
                    log(f"delete failed for {item.get('id')}: {e}")
        return {"ok": True, "claims_clean": True, "items_removed": removed}

    def residue(self, req):
        needle = req["concept"].lower()
        found = any(needle in (i.get("memory") or "").lower() for i in self._all())
        return {"ok": True, "residue": found}


def main():
    try:
        store = Mem0Store()
    except Exception as e:  # noqa: BLE001
        # Fail loudly on the protocol stream: the Rust side marks the adapter
        # failed and reports it, rather than emitting zeros that look like a
        # real result.
        log(f"initialisation failed: {e}")
        for _ in sys.stdin:
            print(json.dumps({"ok": False, "error": f"init failed: {e}"}), flush=True)
        return

    handlers = {
        "hello": store.hello,
        "learn": store.learn,
        "learn_text": store.learn_text,
        "reset": store.reset,
        "dump": store.dump,
        "recall": store.recall,
        "advance_time": store.advance_time,
        "maintain": store.maintain,
        "size": store.size,
        "retains": store.retains,
        "forget": store.forget,
        "residue": store.residue,
    }

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            print(json.dumps({"ok": False, "error": f"bad json: {e}"}), flush=True)
            continue

        op = req.get("op")
        if op == "shutdown":
            print(json.dumps({"ok": True}), flush=True)
            return
        handler = handlers.get(op)
        if handler is None:
            print(json.dumps({"ok": False, "error": f"unknown op {op}"}), flush=True)
            continue
        try:
            print(json.dumps(handler(req)), flush=True)
        except Exception as e:  # noqa: BLE001
            log(f"{op} failed: {e}")
            print(json.dumps({"ok": False, "error": str(e)}), flush=True)


if __name__ == "__main__":
    main()
