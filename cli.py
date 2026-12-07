#!/usr/bin/env python3
"""Standalone CLI for notes-memory (not the Hermes tool interface)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from engine import Engine

HOME = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
E = Engine(HOME)


def doctor():
    cfg_path = HOME / "notes-memory" / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    key_env = cfg.get("key_env") or "OPENAI_API_KEY"
    return {
        "plugin_home": str(E.dir),
        "database": str(E.db_path),
        "db_exists": E.db_path.exists(),
        "schema_version": E.framework()["schema_version_live"],
        "configured_model": E.model,
        "configured_embed_model": E.embed_model or None,
        "credential_env": key_env,
        "credential_present": bool(E.key),
        "queue_depth": E.queue_depth(),
        "tools": 21,
        "http_api": "127.0.0.1:8765 (python server.py)",
    }


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "doctor"
    try:
        if cmd == "stats":
            out = E.stats()
        elif cmd == "framework":
            out = E.framework()
        elif cmd == "doctor":
            out = doctor()
        elif cmd == "eval":
            from eval import run
            out = run("--semantic" in sys.argv)
        elif cmd == "recall":
            out = E.recall(" ".join(sys.argv[2:]), "default", 8)
        elif cmd == "retain":
            out = E.retain(" ".join(sys.argv[2:]), "default", "cli")
        elif cmd == "queue":
            out = {"depth": E.queue_depth(), **E.flush_queue()} if "--flush" in sys.argv else {"depth": E.queue_depth()}
        else:
            out = {"error": f"unknown command: {cmd}",
                   "commands": ["stats", "framework", "doctor", "eval", "recall", "retain", "queue"]}
        print(json.dumps(out, ensure_ascii=False, indent=2))
    finally:
        E.close()


if __name__ == "__main__":
    main()