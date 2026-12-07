"""notes-memory: 本地存储 + 云端 LLM 的顶尖笔记记忆插件。"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from agent.memory_provider import MemoryProvider

from .engine import Engine, KEY_ENV, jdump


def _key_env(hermes_home) -> str:
    try:
        cfg = json.loads((Path(hermes_home) / "notes-memory" / "config.json").read_text()) or {}
        return str(cfg.get("key_env") or KEY_ENV)
    except Exception:
        return KEY_ENV


def _hermes_home():
    return os.environ.get("HERMES_HOME") or str(Path.home() / ".hermes")


def _schema(name, desc, props, required):
    return {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}}


TOOLS = [
    _schema("notes_retain", "把文本抽取成结构化长期记忆(事实/信念/实体/因果/意向/图式)",
            {"text": {"type": "string"}, "scope": {"type": "string"}}, ["text"]),
    _schema("notes_recall", "混合检索:关键词+向量+实体图,返回带置信度与时效的 top-k",
            {"query": {"type": "string"}, "k": {"type": "integer"}, "expand": {"type": "boolean"}}, ["query"]),
    _schema("notes_reflect", "跨记忆反思综合;deep=true 先用云端 LLM 拆查询再多路召回,persist=true 写回有证据的观察",
            {"question": {"type": "string"}, "persist": {"type": "boolean"}, "deep": {"type": "boolean"}}, ["question"]),
    _schema("notes_deep_recall", "云端 LLM 查询分解 + 多路召回 + RRF 合并",
            {"question": {"type": "string"}}, ["question"]),
    _schema("notes_calibrate", "云端元记忆校准:重估置信度与 veracity 并写回审计",
            {"ids": {"type": "array", "items": {"type": "integer"}}}, []),
    _schema("notes_procedural", "抽取可复用操作流程/工具规则存入程序记忆",
            {"text": {"type": "string"}}, ["text"]),
    _schema("notes_bootstrap", "把已有 markdown 笔记幂等导入记忆引擎",
            {"path": {"type": "string"}}, []),
    _schema("notes_embed", "为存量记忆补算真实语义向量(走 embedding API)",
            {"limit": {"type": "integer"}}, []),
    _schema("notes_queue", "查看异步写入队列深度/刷盘",
            {"flush": {"type": "boolean"}}, []),
    _schema("notes_framework", "查看记忆架构:版本化 schema、流水线阶段、生命周期、检索臂注册表",
            {}, []),
    _schema("notes_eval", "本地无网络检索评测:hits@3 与 MRR",
            {}, []),
    _schema("notes_history", "查看某个 subject/predicate 的全部版本与双时态区间",
            {"subject": {"type": "string"}, "predicate": {"type": "string"}}, ["subject"]),
    _schema("notes_lexicon", "为存量记忆批量生成检索关键词/同义词",
            {"limit": {"type": "integer"}}, []),
    _schema("notes_observations", "查看反思沉淀出的观察及其证据/趋势",
            {"limit": {"type": "integer"}}, []),
    _schema("notes_rerank", "云端 LLM 对候选记忆逐条打分并剪枝(显式调用,不进自动路径)",
            {"query": {"type": "string"}, "ids": {"type": "array", "items": {"type": "integer"}}}, ["query", "ids"]),
    _schema("notes_resolve_entities", "本地实体消歧:相似度+共现聚类后合并实体与边",
            {"threshold": {"type": "number"}}, []),
    _schema("notes_consolidate", "巩固:衰减分层/低价值遗忘,可选 LLM 图式压缩",
            {"llm_summary": {"type": "boolean"}}, []),
    _schema("notes_forget", "可逆遗忘:移入 tombstone,可 restore",
            {"item_id": {"type": "integer"}, "reason": {"type": "string"}}, ["item_id"]),
    _schema("notes_restore", "恢复一条被遗忘的记忆",
            {"item_id": {"type": "integer"}}, ["item_id"]),
    _schema("notes_intent", "登记前瞻意图/待办",
            {"content": {"type": "string"}, "due": {"type": "string"}}, ["content"]),
    _schema("notes_intent_done", "完成一个前瞻意图",
            {"intent_id": {"type": "integer"}}, ["intent_id"]),
    _schema("notes_share", "把一条记忆标记为跨 scope 共享",
            {"item_id": {"type": "integer"}}, ["item_id"]),
    _schema("notes_profile", "查看用户画像演化快照", {}, []),
    _schema("notes_audit", "查看审计日志(安全治理/可追溯)",
            {"limit": {"type": "integer"}, "item_id": {"type": "integer"}}, []),
    _schema("notes_stats", "记忆库状态:条数、层级、隔离域、隔离区",
            {}, []),
]


class NotesMemoryProvider(MemoryProvider):
    def __init__(self):
        self.engine = None
        self.session_id = ""
        self.scope = "default"
        self.read_only = False
        self.auto_retain = os.environ.get("NOTES_MEMORY_AUTO_RETAIN", "1") != "0"
        self._threads: list[threading.Thread] = []

    @property
    def name(self) -> str:
        return "notes-memory"

    def is_available(self) -> bool:
        key_env = _key_env(_hermes_home())
        if os.environ.get(key_env):
            return True
        for base in (os.environ.get("HERMES_HOME"), str(Path.home() / ".hermes")):
            if not base:
                continue
            try:
                if (Path(base) / ".env").exists():
                    return True
            except OSError:
                pass
        return False

    def unavailable_reason(self) -> str:
        return f"notes-memory 需要 {_key_env(_hermes_home())}（写在 $HERMES_HOME/.env）"

    def system_prompt_block(self) -> str:
        return ("Notes memory: all durable facts live in a local indexed store; "
                "recall is auto-injected before each turn. Use notes_reflect for cross-memory "
                "synthesis, notes_retain to record durable facts, notes_forget/notes_restore "
                "for reversible forgetting, notes_audit for provenance.")

    def initialize(self, session_id: str, **kwargs) -> None:
        base = kwargs.get("hermes_home") or os.environ.get("HERMES_HOME") or str(Path.home() / ".hermes")
        self.engine = Engine(Path(base))
        self.session_id = session_id
        ctx = kwargs.get("agent_context", "primary")
        self.read_only = ctx not in ("primary", "", None)
        ident = kwargs.get("agent_identity")
        if isinstance(ident, dict):
            ident = ident.get("id") or ident.get("name")
        self.scope = str(ident or kwargs.get("user_id") or "default")

    def _bg(self, fn):
        t = threading.Thread(target=fn, daemon=True)
        self._threads.append(t)
        t.start()

    # -- 检索与注入 --
    def prefetch(self, query: str, *, session_id: str = "") -> str:
        if not self.engine or not query:
            return ""
        try:
            return self.engine.context(query, self.scope)
        except Exception:
            return ""

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        if self.engine and query:
            try:
                self.engine.context(query, self.scope)
            except Exception:
                pass

    # -- 写入 --
    def sync_turn(self, user_content, assistant_content, *, session_id="", messages=None, turn_author=None) -> None:
        if not self.engine or self.read_only or not self.auto_retain:
            return
        text = f"User: {str(user_content)[:4000]}\nAssistant: {str(assistant_content)[:4000]}"
        self.engine.add_turn("user", str(user_content), session_id, self.scope)
        self.engine.add_turn("assistant", str(assistant_content), session_id, self.scope)
        self.engine.enqueue_retain(text, self.scope, "turn-sync", session_id)

    def on_delegation(self, task, result, *, child_session_id="", **kwargs) -> None:
        if not self.engine or self.read_only:
            return
        scope = f"agent:{child_session_id or 'child'}"
        self._bg(lambda: self.engine.retain(
            f"Delegation task: {task}\nResult: {str(result)[:3000]}", scope, "delegation", verify=False))

    def on_memory_write(self, action, target, content, metadata=None) -> None:
        if not self.engine or self.read_only:
            return
        try:
            self.engine.insert_item(
                {"kind": "semantic", "subject": f"builtin-{target}", "predicate": action,
                 "object": str(content)[:2000], "confidence": 0.95, "entities": []},
                self.scope, "builtin-memory", trust=1.0)
            self.engine.c.commit()
        except Exception:
            pass

    def on_session_end(self, messages) -> None:
        if not self.engine:
            return
        try:
            if not self.read_only:
                self.engine.consolidate(self.scope)
        except Exception:
            pass
        self.engine.flush_working()

    def on_pre_compress(self, messages) -> str:
        if not self.engine:
            return ""
        try:
            return self.engine.context(" ".join(str(m.get("content", ""))[:300] for m in messages[-8:]),
                                       self.scope)[:600]
        except Exception:
            return ""

    # -- 工具 --
    def get_tool_schemas(self):
        return TOOLS

    def handle_tool_call(self, tool_name: str, args: dict, **kwargs) -> str:
        if not self.engine:
            return jdump({"ok": False, "error": "provider not initialized"})
        e = self.engine
        try:
            if tool_name == "notes_retain":
                return jdump(e.retain(args["text"], args.get("scope", self.scope), "tool"))
            if tool_name == "notes_recall":
                if args.get("expand"):
                    return jdump(e.expanded_recall(args["query"], self.scope, int(args.get("k", 8))))
                return jdump(e.smart_recall(args["query"], self.scope, int(args.get("k", 8))))
            if tool_name == "notes_reflect":
                return jdump(e.reflect(args["question"], self.scope,
                                       bool(args.get("persist", False)), bool(args.get("deep", False))))
            if tool_name == "notes_deep_recall":
                return jdump(e.deep_recall(args["question"], self.scope))
            if tool_name == "notes_calibrate":
                return jdump(e.calibrate(self.scope, args.get("ids")))
            if tool_name == "notes_procedural":
                return jdump(e.procedural(args["text"], self.scope))
            if tool_name == "notes_bootstrap":
                return jdump(e.bootstrap(args.get("path", "/root/notes/memory.md"), self.scope))
            if tool_name == "notes_embed":
                return jdump(e.backfill_embeddings(int(args.get("limit", 500))))
            if tool_name == "notes_queue":
                depth = e.queue_depth()
                if args.get("flush"):
                    return jdump({"before": depth, **e.flush_queue()})
                return jdump({"depth": depth})
            if tool_name == "notes_framework":
                return jdump(e.framework())
            if tool_name == "notes_history":
                return jdump(e.history(args["subject"], args.get("predicate"), self.scope))
            if tool_name == "notes_lexicon":
                return jdump(e.enrich_lexicon(int(args.get("limit", 60))))
            if tool_name == "notes_eval":
                from .eval import run as eval_run
                return jdump(eval_run())
            if tool_name == "notes_observations":
                return jdump(e.observations(self.scope, int(args.get("limit", 20))))
            if tool_name == "notes_rerank":
                return jdump(e.rerank(args["query"], [int(x) for x in args.get("ids", [])], self.scope))
            if tool_name == "notes_resolve_entities":
                return jdump(e.resolve_entities(float(args.get("threshold", 0.82))))
            if tool_name == "notes_consolidate":
                return jdump(e.consolidate(self.scope, bool(args.get("llm_summary", False))))
            if tool_name == "notes_forget":
                return jdump(e.forget(int(args["item_id"]), args.get("reason", "user"), self.scope))
            if tool_name == "notes_restore":
                return jdump(e.restore(int(args["item_id"])))
            if tool_name == "notes_intent":
                e.c.execute("INSERT INTO intents(content,due,scope,created) VALUES(?,?,?,?)",
                            (args["content"], args.get("due") or None, self.scope, __import__("datetime").datetime.now().isoformat()))
                e.audit("intent_add", None, args["content"][:200], "tool")
                e.c.commit()
                return jdump({"ok": True})
            if tool_name == "notes_intent_done":
                return jdump(e.complete_intent(int(args["intent_id"])))
            if tool_name == "notes_share":
                e.c.execute("UPDATE items SET shared=1 WHERE id=?", (int(args["item_id"]),))
                e.audit("share", int(args["item_id"]), "", "tool")
                e.c.commit()
                return jdump({"ok": True})
            if tool_name == "notes_profile":
                return jdump(e.profile_history())
            if tool_name == "notes_audit":
                return jdump(e.audit_log(int(args.get("limit", 20)),
                                         args.get("item_id") and int(args["item_id"])))
            if tool_name == "notes_stats":
                return jdump(e.stats())
        except Exception as ex:
            return jdump({"ok": False, "error": f"{type(ex).__name__}: {ex}"})
        return jdump({"ok": False, "error": f"unknown tool {tool_name}"})

    def shutdown(self) -> None:
        if self.engine:
            self.engine.close()
            self.engine = None


def register(ctx):
    ctx.register_memory_provider(NotesMemoryProvider())