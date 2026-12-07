#!/usr/bin/env python3
"""Run a public benchmark subset: LoCoMo (snap-research/locomo) turn-level recall + optional QA.

LoCoMo is not the same metric as Mem0's reported QA accuracy; this harness reports
retrieval recall (evidence turn in top-k) and, optionally, answer accuracy with the
retrieved turns as context.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine import Engine  # noqa: E402

DATA = Path("/root/.hermes/cache/scratch/locomo10.json")
OUT = Path("/root/.hermes/cache/scratch/locomo-results.json")


def load_cfg():
    real = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
    src = json.loads((real / "notes-memory" / "config.json").read_text())
    cfg = {k: src[k] for k in ("api", "model", "key_env", "embed_api", "embed_model") if k in src}
    if os.environ.get("BENCH_MODEL"):
        cfg["model"] = os.environ["BENCH_MODEL"]
    key_env = cfg.get("key_env") or "OPENAI_API_KEY"
    for line in (real / ".env").read_text().splitlines():
        if line.strip().startswith(key_env + "="):
            os.environ.setdefault(key_env, line.split("=", 1)[1].strip().strip('"').strip("'"))
    return cfg


def norm(s):
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", str(s or "").lower()).strip()


def main(samples=1, max_q=0, qa_n=0):
    data = json.loads(DATA.read_text())
    cfg = load_cfg()
    rows = []
    for si in range(min(samples, len(data))):
        sample = data[si]
        conv = sample["conversation"]
        home = Path(tempfile.mkdtemp(prefix=f"locomo-{si}-"))
        (home / "notes-memory").mkdir(parents=True, exist_ok=True)
        (home / "notes-memory" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        e = Engine(home)
        scope = "locomo"
        n_turns = 0
        for key, val in conv.items():
            if not (key.startswith("session_") and isinstance(val, list)):
                continue
            date = conv.get(key + "_date_time", "")
            for t in val:
                text = str(t.get("text", ""))
                if not text:
                    continue
                e.insert_item({"kind": "episode", "subject": t.get("speaker", ""),
                               "predicate": f"said ({date})", "object": text,
                               "confidence": 1.0, "entities": [], "source_ref": t.get("dia_id", "")},
                              scope, "locomo", trust=1.0)
                n_turns += 1
        e.c.commit()
        e.backfill_embeddings()
        coverage = e.stats()["embed_coverage"]

        qas = sample["qa"][:max_q] if max_q else sample["qa"]
        hits1 = hits3 = hits5 = 0
        rr = 0.0
        qa_done = 0
        qa_ok = 0
        for qa in qas:
            q = qa["question"]
            rs = e.recall(q, scope, 5)
            refs = [r.get("source_ref") for r in rs]
            # recall() omits source_ref in output; look it up
            ids = [r["id"] for r in rs]
            got = []
            for iid in ids:
                row = e.c.execute("SELECT source_ref FROM items WHERE id=?", (iid,)).fetchone()
                got.append(row["source_ref"] if row else None)
            exp = set(qa.get("evidence") or [])
            rank = next((i + 1 for i, g in enumerate(got) if g in exp), 0)
            hits1 += rank == 1
            hits3 += 1 <= rank <= 3
            hits5 += 1 <= rank <= 5
            rr += 1.0 / rank if rank else 0.0
            if qa_n and qa_done < qa_n:
                context = "\n".join(f"- {r['text']}" for r in rs)
                try:
                    ans = e.llm(f"只根据下面记忆回答问题，不要编造；答案尽量简短。\n记忆:\n{context}\n问题: {q}\n答案:", 120)
                except Exception:
                    ans = ""
                gold = str(qa.get("answer", ""))
                if norm(gold) and norm(gold) in norm(ans):
                    qa_ok += 1
                qa_done += 1
        n = len(qas)
        rows.append({"sample": si, "turns": n_turns, "questions": n,
                     "embed_coverage": coverage,
                     "r@1": round(hits1 / n, 3), "r@3": round(hits3 / n, 3),
                     "r@5": round(hits5 / n, 3), "mrr": round(rr / n, 3),
                     "qa_accuracy": round(qa_ok / qa_done, 3) if qa_done else None,
                     "qa_n": qa_done})
        e.close()
        shutil.rmtree(home, ignore_errors=True)
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main(samples=int(os.environ.get("LOCOMO_SAMPLES", "1")),
         max_q=int(os.environ.get("LOCOMO_MAX_Q", "0")),
         qa_n=int(os.environ.get("LOCOMO_QA_N", "0")))
