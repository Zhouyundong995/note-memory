#!/usr/bin/env python3
"""Local, dependency-free evaluation harness for notes-memory retrieval.

Seeds a temporary engine, asks paraphrased questions, and reports recall@k / MRR.
No paid service and no network: uses the trigram-vector fallback path.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import sys
from pathlib import Path

from engine import Engine

SEED = [
    ("用户", "交流语言", "中文"),
    ("用户", "回答风格", "直接给一个明确推荐,不喜欢罗列选项"),
    ("用户", "立场", "审批提示不是限制产出的原因"),
    ("notes-memory", "数据存储", "本地 SQLite WAL"),
    ("notes-memory", "推理端点", "OpenAI 兼容 chat 与 embeddings API"),
    ("插件", "遗忘机制", "tombstone 可逆遗忘与审计日志"),
    ("插件", "检索融合", "多臂 RRF 与真实语义向量"),
]

CASES = [
    ("用户平时想看什么语言", "用户"),
    ("这个 agent 该怎么回答问题", "用户"),
    ("审批确认会不会拖慢产出", "用户"),
    ("记忆文件放在哪里", "notes-memory"),
    ("向量是怎么算的", "插件"),
    ("删掉的记忆还能找回来吗", "插件"),
]


def run(use_semantic=False):
    home = Path(tempfile.mkdtemp(prefix="notes-memory-eval-"))
    try:
        (home / "notes-memory").mkdir(parents=True, exist_ok=True)
        cfg = {}
        if use_semantic:
            real = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
            src = json.loads((real / "notes-memory" / "config.json").read_text())
            cfg = {k: src[k] for k in ("embed_api", "embed_model", "key_env") if k in src}
            key_env = cfg.get("key_env") or "OPENAI_API_KEY"
            for line in (real / ".env").read_text().splitlines():
                if line.strip().startswith(key_env + "="):
                    os.environ.setdefault(key_env, line.split("=", 1)[1].strip().strip('"').strip("'"))
        (home / "notes-memory" / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        e = Engine(home)
        ids = []
        for s, p, o in SEED:
            iid = e.insert_item({"kind": "semantic", "subject": s, "predicate": p,
                                 "object": o, "confidence": 0.95, "entities": []}, "eval", "eval")
            ids.append(iid)
        # 手工补 trigram 向量（正常 retain 会自动做）
        from engine import vectorize, packvec
        for iid, (s, p, o) in zip(ids, SEED):
            e.c.execute("UPDATE items SET vector=? WHERE id=?", (packvec(vectorize(f"{s} {p} {o}")), iid))
        e.c.commit()
        if use_semantic:
            e.backfill_embeddings()
        hits, rr, detail = 0, 0.0, []
        for q, expected_subject in CASES:
            rs = e.recall(q, "eval", k=3)
            got = [r["id"] for r in rs]
            exp = [iid for iid, (s, _, _) in zip(ids, SEED) if s == expected_subject]
            first = next((i + 1 for i, x in enumerate(got) if x in exp), 0)
            if first:
                hits += 1
                rr += 1.0 / first
            detail.append({"query": q, "expected_subject": expected_subject,
                           "top3": [r["text"] for r in rs], "rank": first})
        e.close()
        n = len(CASES)
        return {"cases": n, "hit_at_3": round(hits / n, 3), "mrr": round(rr / n, 3),
                "detail": detail, "note": "semantic arm enabled via configured embedding API" if use_semantic else "trigram-only; semantic arm not used in this harness"}
    finally:
        shutil.rmtree(home, ignore_errors=True)


if __name__ == "__main__":
    print(json.dumps(run("--semantic" in sys.argv), ensure_ascii=False, indent=2))