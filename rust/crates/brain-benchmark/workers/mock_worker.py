#!/usr/bin/env python3
"""Reference worker for the benchmark bridge protocol.

Implements the protocol with a trivial in-memory store, so the Rust side of the
bridge can be tested without depending on any third-party memory system being
installed. It deliberately behaves like the hoarder baseline: it stores
everything, has no temporal model, and does no maintenance.

Run standalone to sanity-check:
    echo '{"op":"size"}' | python3 mock_worker.py
"""

import json
import sys


class MockStore:
    def __init__(self, page_size=None):
        self.facts = []
        # Optional artificial pagination, used by the bridge tests to reproduce
        # the class of adapter bug where a default page size hides most of the
        # store and every downstream score silently describes the adapter.
        self.page_size = page_size

    def _visible(self):
        return self.facts if self.page_size is None else self.facts[: self.page_size]

    def learn(self, req):
        self.facts.append(
            (req["subject"], req["relation"], req["object"], req.get("topic", ""))
        )
        return {"ok": True}

    def recall(self, req):
        q = req["query"].lower()
        limit = req.get("limit", 5)
        hits = [
            obj
            for (subj, _rel, obj, _topic) in reversed(self.facts)
            if q in subj.lower() or subj.lower() in q
        ]
        return {"ok": True, "results": hits[:limit]}

    def advance_time(self, _req):
        # No temporal model. Declared honestly rather than faked.
        return {"ok": True}

    def maintain(self, _req):
        return {"ok": True}

    def size(self, _req):
        return {"ok": True, "size": len(self._visible())}

    def retains(self, req):
        return {
            "ok": True,
            "retains": any(
                s == req["subject"] and o == req["object"]
                for (s, _r, o, _t) in self._visible()
            ),
        }

    def forget(self, req):
        needle = req["concept"].lower()
        before = len(self.facts)
        self.facts = [
            f for f in self.facts if f[0].lower() != needle and f[2].lower() != needle
        ]
        return {
            "ok": True,
            "claims_clean": True,
            "items_removed": before - len(self.facts),
        }

    def residue(self, req):
        needle = req["concept"].lower()
        return {
            "ok": True,
            "residue": any(
                f[0].lower() == needle or f[2].lower() == needle for f in self.facts
            ),
        }


def main():
    page_size = None
    for arg in sys.argv[1:]:
        if arg.startswith("--page-size="):
            page_size = int(arg.split("=", 1)[1])
    store = MockStore(page_size=page_size)
    handlers = {
        "learn": store.learn,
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
        except Exception as e:  # noqa: BLE001 - a worker crash must not hang the bridge
            print(json.dumps({"ok": False, "error": str(e)}), flush=True)


if __name__ == "__main__":
    main()
