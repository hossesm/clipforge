"""Tiny stand-in for the Ollama HTTP API, used by tests (no model download needed)."""
from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    calls: list[dict] = []

    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/api/tags":
            self._send({"models": [{"name": "fake:latest"}]})
        else:
            self._send({}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.calls.append(body)
        msgs = body["messages"]
        user = msgs[-1]["content"]
        if msgs[-1].get("images"):
            content = {"visual_score": 7, "category": "hype", "title": "Big moment",
                       "what_happens": "Something visibly happens"}
        else:
            # pick lines mentioning 'joke' or 'scream' as moments
            moments = []
            for m in re.finditer(r"\[(\d+)\] \([^)]*\) ([^\n]*)", user):
                i, text = int(m.group(1)), m.group(2).lower()
                if "joke" in text:
                    moments.append({"start_line": max(0, i - 1), "end_line": i, "category": "funny",
                                    "score": 9, "title": "The joke", "reason": "punchline lands"})
                elif "scream" in text:
                    moments.append({"start_line": i, "end_line": i, "category": "scary",
                                    "score": 7, "title": "Scream", "reason": "jump scare"})
            content = {"moments": moments}
        self._send({"message": {"role": "assistant", "content": json.dumps(content)}, "done": True})


def start(port: int = 0):
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"
