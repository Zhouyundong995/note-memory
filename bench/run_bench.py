#!/usr/bin/env python3
"""Run the 100-case local benchmark against notes-memory.

Creates a throwaway engine, seeds memories, backfills real embeddings when the
configured API is reachable, then reports hit@1/3/5, MRR and abstention quality.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine import Engine  # noqa: E402
from bench.dataset import SEEDS, QUERIES  # noqa: E402

OUT = Path("/root/.hermes/cache/scratch/bench-results.json")


def load_embed_cfg(home: Path):
    real = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
    cfg = {}
    try:
        src = json.loads((real / "notes-memory" / "config.json").read_text())
        cfg = {k: src[k] for k in ("api", "model", "key_env", "embed_api", "embed_model") if k in src}
        key_env = cfg.get("key_env") or "OPENAI_API_KEY"
        for line in (real / ".env").read_text().splitlines():
            if line.strip().startswith(key_env + "="):
                os.environ.setdefault(key_env, line.split("=", 1)[1].strip().strip('"').strip("'"))
    except Exception:
        pass
    return cfg


def inject_key(cfg):
    key_env = cfg.get("key_env") or "OPENAI_API_KEY"
    real = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
    try:
        for line in (real / ".env").read_text().splitlines():
            if line.strip().startswith(key_env + "="):
                os.environ.setdefault(key_env, line.split("=", 1)[1].strip().strip('"').strip("'"))
    except OSError:
        pass


def main(use_semantic=True, use_expand=False):
    home = Path(tempfile.mkdtemp(prefix="notes-bench-"))
    try:
        (home / "notes-memory").mkdir(parents=True, exist_ok=True)
        cfg = load_embed_cfg(home) if use_semantic else {}
        if os.environ.get("BENCH_MODEL"):
            cfg["model"] = os.environ["BENCH_MODEL"]
            if not cfg.get("api"):
                real = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
                src = json.loads((real / "notes-memory" / "config.json").read_text())
                for k in ("api", "key_env"):
                    if src.get(k):
                        cfg[k] = src[k]
        inject_key(cfg)
        (home / "notes-memory" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        e = Engine(home)
        ids = []
        for s, p, o, kind in SEEDS:
            ids.append(e.insert_item({"kind": kind, "subject": s, "predicate": p,
                                      "object": o, "confidence": 0.9, "entities": []}, "bench", "bench"))
        e.mark_superseded("bench")
        e.c.commit()
        lex_info = e.enrich_lexicon()
        coverage = "0/0"
        if use_semantic:
            e.backfill_embeddings()
            coverage = e.stats().get("embed_coverage", "0/0")

        rows = []
        for case in QUERIES:
            rs = (e.expanded_recall(case["q"], "bench", 5) if use_expand
                  else e.smart_recall(case["q"], "bench", 5))
            got = [x["id"] for x in rs]
            exp = [ids[i] for i in case["expected"]]
            rank = next((i + 1 for i, g in enumerate(got) if g in exp), 0)
            rows.append({"q": case["q"], "cat": case["cat"],
                         "expected": case["expected"], "expected_ids": exp, "got_ids": got,
                         "rank": rank,
                         "top5": [x["text"] for x in rs],
                         "top5_detail": [{"text": x["text"], "arms": x.get("arms", {}), "rrf": x.get("rrf")} for x in rs],
                         "top_score": rs[0]["score"] if rs else 0.0,
                         "top_id": got[0] if got else None,
                         "superseded_expected": bool(case["expected"]) and any(
                             e.c.execute("SELECT state FROM items WHERE id=?", (ids[i],)).fetchone()[0] == "superseded"
                             for i in case["expected"])})
        e.close()

        def agg(sel):
            n = len(sel)
            if not n:
                return {}
            h1 = sum(1 for r in sel if r["rank"] == 1) / n
            h3 = sum(1 for r in sel if 1 <= r["rank"] <= 3) / n
            h5 = sum(1 for r in sel if 1 <= r["rank"] <= 5) / n
            mrr = sum(1.0 / r["rank"] for r in sel if r["rank"]) / n
            return {"n": n, "hit@1": round(h1, 3), "hit@3": round(h3, 3),
                    "hit@5": round(h5, 3), "mrr": round(mrr, 3)}

        answered = [r for r in rows if r["cat"] != "abstain"]
        abstain = [r for r in rows if r["cat"] == "abstain"]
        scores = sorted(r["top_score"] for r in abstain)
        summary = {"all": agg(answered)}
        for cat in ("direct", "paraphrase", "multihop", "temporal"):
            summary[cat] = agg([r for r in answered if r["cat"] == cat])
        summary["abstain"] = {
            "n": len(abstain),
            "top_score_min": round(scores[0], 3) if scores else 0,
            "top_score_median": round(scores[len(scores) // 2], 3) if scores else 0,
            "top_score_max": round(scores[-1], 3) if scores else 0,
        }
        failures = [r for r in rows if (r["cat"] != "abstain" and not r["rank"])
                    or (r["cat"] == "abstain" and r["top_score"] >= 0.2)]
        result = {"semantic": bool(use_semantic), "expand": bool(use_expand),
                  "lexicon": lex_info, "embed_coverage": coverage,
                  "last_embed_error": e.last_embed_error, "summary": summary,
                  "failure_count": len(failures), "failures": failures, "rows": rows}
        OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"semantic": use_semantic, "expand": use_expand,
                          "lexicon": lex_info, "embed_coverage": coverage,
                          "last_embed_error": e.last_embed_error, "summary": summary,
                          "failure_count": len(failures), "out": str(OUT)}, ensure_ascii=False, indent=2))
    finally:
        shutil.rmtree(home, ignore_errors=True)


if __name__ == "__main__":
    main("--no-semantic" not in sys.argv, "--expand" in sys.argv)