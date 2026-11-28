"""Tiny fake Ollama server for offline end-to-end tests (no GPU, no models)."""
import json, re, sys, threading
from http.server import BaseHTTPRequestHandler, HTTPServer

LOADED = set()
CALLS = {"n": 0}
FAIL_ONCE = {"done": False}          # first judge call returns garbage -> exercises retry


def reply(task, user, payload):
    nums = re.findall(r"^\[(\d+)\] ?(.*)$", user, re.M)
    if task == "glossary":
        return json.dumps({"entries": [
            {"ja": "田中くん", "reading": "tanaka", "en": "Tanaka", "category": "name", "notes": "student"},
            {"ja": "星野ミナ", "reading": "hoshino mina", "en": "Mina Hoshino", "category": "name", "notes": "transfer student"},
            {"ja": "ユイ", "reading": "yui", "en": "Yui", "category": "name", "notes": "childhood friend"},
            {"ja": "幻覚", "reading": "x", "en": "Hallucination", "category": "term", "notes": "not in text"}]})
    if task == "translate":
        return "\n".join(f'[{n}] He quietly said something about thing number {n}, and then looked away.' for n, _ in nums)
    if task == "judge":
        if not FAIL_ONCE["done"]:
            FAIL_ONCE["done"] = True
            return "this is not json"
        blocks = re.split(r"\n\n(?=\[\d+\]\n)", user.split("SENTENCES:\n\n", 1)[1])
        items = []
        for b in blocks:
            n = int(re.match(r"\[(\d+)\]", b).group(1))
            a = re.search(r"^A: (.*)$", b, re.M).group(1)
            items.append({"n": n, "choice": "A", "text": a, "flags": ["stiff"] if n % 3 == 0 else []})
        return json.dumps({"sentences": items})
    if task == "edit":
        return "\n".join(f"[{n}] {t}" for n, t in nums)
    if task == "titles":
        return "\n".join(f"[{n}] Chapter {n}: A Title" for n, _ in nums)
    return "ok"


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _send(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path == "/api/tags":
            return self._send({"models": [{"name": n} for n in
                               ("qwen3:8b", "qwen3:14b", "translategemma:12b", "gemma3:12b")]})
        if self.path == "/api/ps":
            return self._send({"models": [{"name": m, "size": 9_000_000_000, "size_vram": 9_000_000_000} for m in LOADED]})
        self._send({}, 404)

    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/generate":
            LOADED.discard(d["model"]); return self._send({"done": True})
        CALLS["n"] += 1
        LOADED.add(d["model"])
        user = d["messages"][-1]["content"]
        task = re.search(r"TASK: (\w+)", user).group(1)
        text = reply(task, user, d)
        self._send({"message": {"role": "assistant", "content": text}, "done_reason": "stop",
                    "eval_count": 100, "eval_duration": 2_000_000_000, "prompt_eval_count": 50,
                    "total_duration": 2_500_000_000})


def serve(port=11999):
    srv = HTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


if __name__ == "__main__":
    serve(); threading.Event().wait()
