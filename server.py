#!/usr/bin/env python3
"""Minimal local self-hosted HTTP API for notes-memory.

Binds to 127.0.0.1 only. No authentication: do not expose it to a network.
All memory data stays in $HERMES_HOME/notes-memory/memory.db; only model calls
go to the configured OpenAI-compatible API.
"""
from __future__ import annotations

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from engine import Engine

HOME = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
E = Engine(HOME)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _send(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        try:
            return json.loads(self.rfile.read(n))
        except json.JSONDecodeError:
            return {}

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path == "/health":
                return self._send({"ok": True, "provider": "notes-memory",
                                   "schema_version": E.framework()["schema_version_live"],
                                   "data": str(E.db_path)})
            if u.path == "/framework":
                return self._send(E.framework())
            if u.path == "/stats":
                return self._send(E.stats())
            if u.path == "/recall":
                return self._send(E.recall(q.get("q", [""])[0], q.get("scope", ["default"])[0],
                                           int(q.get("k", ["8"])[0])))
            if u.path == "/observations":
                return self._send(E.observations(q.get("scope", ["default"])[0]))
            if u.path == "/queue":
                return self._send({"depth": E.queue_depth()})
            return self._send({"ok": False, "error": "not found"}, 404)
        except Exception as e:
            return self._send({"ok": False, "error": f"{type(e).__name__}: {e}"}, 500)

    def do_POST(self):
        u = urlparse(self.path)
        b = self._body()
        try:
            if u.path == "/recall":
                return self._send(E.recall(b.get("query", ""), b.get("scope", "default"), int(b.get("k", 8))))
            if u.path == "/retain":
                return self._send(E.enqueue_retain(b.get("text", ""), b.get("scope", "default"), "http"))
            if u.path == "/reflect":
                return self._send(E.reflect(b.get("question", ""), b.get("scope", "default"),
                                            bool(b.get("persist", False)), bool(b.get("deep", False))))
            if u.path == "/embed":
                return self._send({"embedded": len(E.embed_batch(b.get("texts", [])))})
            if u.path == "/calibrate":
                return self._send(E.calibrate(b.get("scope", "default"), b.get("ids")))
            return self._send({"ok": False, "error": "not found"}, 404)
        except Exception as e:
            return self._send({"ok": False, "error": f"{type(e).__name__}: {e}"}, 500)


if __name__ == "__main__":
    port = int(os.environ.get("NOTES_MEMORY_PORT", "8765"))
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"notes-memory listening on http://127.0.0.1:{port} (local only)", flush=True)
    try:
        srv.serve_forever()
    finally:
        E.close()