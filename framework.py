"""Framework layer for notes-memory: versioned schema, lifecycle and strategy registry.

Keeping these definitions in one place makes the architecture inspectable at runtime
(``notes_framework`` tool and ``/health``) instead of being implicit in engine code.
"""
from __future__ import annotations

SCHEMA_VERSION = 3

BASE_DDL = """
CREATE TABLE IF NOT EXISTS items(
  id INTEGER PRIMARY KEY, kind TEXT, subject TEXT, predicate TEXT, object TEXT,
  content TEXT, scope TEXT DEFAULT 'default', shared INTEGER DEFAULT 0,
  tier TEXT DEFAULT 'hot', state TEXT DEFAULT 'active',
  confidence REAL DEFAULT 0.7, stability REAL DEFAULT 0.5,
  support TEXT DEFAULT '[]', validity TEXT DEFAULT '{}',
  valid_from TEXT, valid_to TEXT, recorded_at TEXT, recorded_to TEXT,
  source_ref TEXT, source_hash TEXT, provenance TEXT DEFAULT '{}',
  modality TEXT DEFAULT 'text', embodied TEXT DEFAULT '{}',
  vector BLOB, semvec BLOB, schema_id INTEGER, access_count INTEGER DEFAULT 0,
  last_accessed TEXT, trust REAL DEFAULT 1.0, quarantine INTEGER DEFAULT 0,
  veracity TEXT DEFAULT 'unknown', lex TEXT, superseded_by INTEGER);
CREATE VIRTUAL TABLE IF NOT EXISTS items_fts USING fts5(
  subject, predicate, object, content, content='items', content_rowid='id',
  tokenize='trigram');
CREATE TABLE IF NOT EXISTS entities(
  id INTEGER PRIMARY KEY, canonical TEXT UNIQUE, etype TEXT,
  aliases TEXT DEFAULT '[]', profile TEXT DEFAULT 'default', created TEXT);
CREATE TABLE IF NOT EXISTS entity_links(item_id INTEGER, entity_id INTEGER, role TEXT,
  PRIMARY KEY(item_id,entity_id,role));
CREATE TABLE IF NOT EXISTS edges(
  id INTEGER PRIMARY KEY, src INTEGER, dst INTEGER, relation TEXT,
  item_id INTEGER, confidence REAL, valid_from TEXT, valid_to TEXT);
CREATE TABLE IF NOT EXISTS schemas(id INTEGER PRIMARY KEY, name TEXT UNIQUE,
  definition TEXT, created TEXT);
CREATE TABLE IF NOT EXISTS intents(id INTEGER PRIMARY KEY, content TEXT,
  due TEXT, status TEXT DEFAULT 'open', scope TEXT DEFAULT 'default', created TEXT);
CREATE TABLE IF NOT EXISTS episodes(id INTEGER PRIMARY KEY, session_id TEXT,
  role TEXT, content TEXT, scope TEXT, created TEXT);
CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY, ts TEXT, action TEXT,
  item_id INTEGER, actor TEXT, detail TEXT, reason TEXT);
CREATE TABLE IF NOT EXISTS tombstones(id INTEGER PRIMARY KEY, item_id INTEGER,
  payload TEXT, reason TEXT, ts TEXT, restored INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS profiles(id INTEGER PRIMARY KEY, name TEXT,
  snapshot TEXT, ts TEXT);
CREATE TABLE IF NOT EXISTS observations(
  id INTEGER PRIMARY KEY, title TEXT, content TEXT, evidence TEXT,
  trend TEXT, confidence REAL, scope TEXT DEFAULT 'default',
  source_ids TEXT, created TEXT);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
"""

# 写入/巩固流水线的显式阶段
PIPELINE_STAGES = [
    ("ingest", "保留原始 turn 与来源"),
    ("extract", "云端 LLM 抽增量事实/信念/实体/边/意向"),
    ("intake", "批量信誉评分与注入/密钥隔离"),
    ("dedupe", "同 subject+predicate 封口旧记录"),
    ("embed", "批量算真实语义向量,失败退回 trigram"),
    ("index", "写 SQLite + FTS5 索引"),
    ("consolidate", "衰减分层 hot/warm/cold,低价值遗忘"),
    ("retrieve", "多臂召回 + RRF 融合"),
    ("synthesize", "云端反思,证据引用写回观察"),
    ("calibrate", "元记忆重估置信度与 veracity"),
]

# 记忆生命周期状态机
LIFECYCLE = {
    "active": ["warm", "cold", "superseded", "deleted"],
    "superseded": ["deleted"],
    "warm": ["active", "cold", "deleted"],
    "cold": ["warm", "deleted"],
    "deleted": ["active"],  # 通过 tombstone restore
}

# 检索臂注册表：可按配置启停/加权
ARM_REGISTRY = {
    "keyword": {"source": "fts5_trigram + bigram", "enabled": True, "weight": 1.0},
    "vector": {"source": "local_trigram_hash", "enabled": True, "weight": 1.0},
    "semantic": {"source": "cloud_embedding_api", "enabled": "conditional", "weight": 1.0},
    "graph": {"source": "entity_links + causal_edges", "enabled": True, "weight": 1.0},
    "temporal": {"source": "query_time_constraint + recency", "enabled": True, "weight": 1.0},
}

MEMORY_KINDS = ["fact", "belief", "episode", "semantic", "procedural",
                "preference", "skill", "intention", "suspect"]


def migrate(c):
    """幂等 schema 迁移。已有库缺列时补齐，并写入版本标记。"""
    c.execute("CREATE TABLE IF NOT EXISTS schema_meta(version INTEGER)")
    row = c.execute("SELECT version FROM schema_meta ORDER BY version DESC LIMIT 1").fetchone()
    version = int(row[0]) if row else 0
    c.executescript(BASE_DDL)
    cols = {r["name"] for r in c.execute("PRAGMA table_info(items)")}
    if "veracity" not in cols:
        c.execute("ALTER TABLE items ADD COLUMN veracity TEXT DEFAULT 'unknown'")
    if "semvec" not in cols:
        c.execute("ALTER TABLE items ADD COLUMN semvec BLOB")
    if "lex" not in cols:
        c.execute("ALTER TABLE items ADD COLUMN lex TEXT")
    if "superseded_by" not in cols:
        c.execute("ALTER TABLE items ADD COLUMN superseded_by INTEGER")
    if version < SCHEMA_VERSION:
        c.execute("DELETE FROM schema_meta")
        c.execute("INSERT INTO schema_meta(version) VALUES(?)", (SCHEMA_VERSION,))
    return version, SCHEMA_VERSION


def describe():
    return {
        "schema_version": SCHEMA_VERSION,
        "pipeline": [{"name": n, "role": r} for n, r in PIPELINE_STAGES],
        "lifecycle": LIFECYCLE,
        "retrieval_arms": ARM_REGISTRY,
        "memory_kinds": MEMORY_KINDS,
        "storage": "local SQLite (WAL) + FTS5",
        "intelligence": "OpenAI-compatible chat + embeddings API",
    }