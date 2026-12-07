# notes-memory

A local-first structured memory provider for [Hermes Agent](https://github.com/NousResearch/hermes-agent). All memory data stays on your machine (SQLite); only the language-model calls go to whatever OpenAI-compatible endpoint **you** configure.

## Install

```bash
git clone https://github.com/Zhouyundong995/note-memory.git \
  "${HERMES_HOME:-$HOME/.hermes}/plugins/notes-memory"
hermes config set memory.provider notes-memory
```

The provider ships no model, no API key and no hosted service. You choose the endpoint, model and credential.

## Configure

Create `$HERMES_HOME/notes-memory/config.json`:

```json
{
  "api": "https://api.openai.com/v1/chat/completions",
  "model": "gpt-4o-mini",
  "key_env": "OPENAI_API_KEY",
  "embed_api": "https://api.openai.com/v1/embeddings",
  "embed_model": "text-embedding-3-small"
}
```

| key | meaning |
| --- | --- |
| `api` | Any OpenAI-compatible `/chat/completions` URL |
| `model` | Any chat model id your endpoint accepts |
| `key_env` | Name of the environment variable holding the API key; the value is read from `$HERMES_HOME/.env` or the process environment |

The key itself is never written to the database, config file, or logs. If no config file exists, the provider falls back to `NOTES_MEMORY_API`, `NOTES_MEMORY_MODEL`, `NOTES_MEMORY_KEY_ENV`, whose built-in defaults are the OpenAI endpoint, `gpt-4o-mini` and `OPENAI_API_KEY`.

Examples of `api` values (all just OpenAI-compatible endpoints):

- a hosted provider's OpenAI-compatible gateway
- a self-hosted server exposing `/v1/chat/completions` (llama.cpp, vLLM, Ollama-compatible proxies)
- a local model proxy

Other environment overrides: `NOTES_MEMORY_TOPK` (default 8), `NOTES_MEMORY_PROMPT_CHARS` (default 1800), `NOTES_MEMORY_AUTO_RETAIN` (default 1). Environment variables win over `config.json`.

## Where data lives

`$HERMES_HOME/notes-memory/memory.db` — SQLite in WAL mode. The database is created on first use and is never uploaded anywhere.

## What it covers

- **Working memory**: per-session turn buffer, cleared at session end.
- **Long-term memory**: `items` table with kinds `fact`, `belief`, `episode`, `semantic`, `procedural`, `preference`, `skill`, `intention`.
- **Fact vs belief**: separate kinds; beliefs carry a `support` evidence array. A veracity label (`verified` / `observed` / `stated` / `inferred` / `claimed` / `unknown`) is assigned at intake and weights recall.
- **Confidence & provenance**: `confidence`, `trust`, `source_hash`, provenance metadata.
- **Temporal knowledge graph**: entities, edges (`causes`, `part_of`, `before`, `after`, `supports`).
- **Bitemporal data**: `valid_from/to` (when true in the world) and `recorded_at/to` (when the system learned it). Updates close the old row instead of overwriting it.
- **Write pipeline**: additive LLM extraction into structured items, schemas, intentions and profile snapshots. Existing memories are shown to the extractor with integer ids (anti-hallucination), so it only proposes genuinely new facts; same `subject`+`predicate` deterministically marks older rows `superseded`. Raw turns are kept even when extraction yields nothing. Causal edges are normalized to `caused_by`.
- **Consolidation**: decay scoring at session end, hot/warm/cold tiers, low-value archiving.
- **Hybrid retrieval**: four independent arms (keyword FTS5 + bigram fallback, local character-trigram vector cosine, entity/causal graph expansion, temporal/recency) merged by Reciprocal Rank Fusion with per-arm raw scores kept for explainability. BM25 scores are sigmoid-normalized with query-length-adaptive parameters; top-k is injected within a character budget. Query time constraints (today / yesterday / 2026-12 / last week ...) are parsed fail-open.
- **Reflection**: cross-memory LLM synthesis with numbered citations.
- **Forgetting**: reversible `forget` / `restore` through tombstones, plus a full audit log.
- **Meta-memory**: `notes_stats`, `notes_audit`, confidence and score on every recalled item.
- **Safety**: batch intake trust scoring, injection/secret pattern quarantine, provenance.
- **Multi-agent**: `scope` isolation plus explicit `shared` marking.
- **Multimodal / embodied / parametric / latent**: schema fields only (`modality`, `embodied`, `vector`); no fabricated capabilities.

## Tools

`notes_retain`, `notes_recall`, `notes_reflect`, `notes_forget`, `notes_restore`, `notes_intent`, `notes_intent_done`, `notes_share`, `notes_profile`, `notes_audit`, `notes_stats`.

## Honest limits

The "vector" is a deterministic local character-trigram hash, not semantic embeddings. Entity resolution is string normalization, not probabilistic. Short one-shot processes may exit before a background retain finishes. These are known boundaries, not implemented features.

## License

MIT

- **Evidence-grounded observations** (Hindsight mental models): `notes_reflect(..., persist=true)` writes back observations whose evidence cites exact fact ids and quotes; each observation carries a computed trend (`rising` / `stable` / `falling` / `unknown`) from evidence timestamps.
- **LLM reranking** (Hindsight decision-model reranker): explicit `notes_rerank` scores/prunes candidates with one cloud call; not on the automatic path.
- **Local entity resolution** (Hindsight entity_resolver): trigram + sequence similarity with co-occurrence signals and union-find clustering, canonical chosen by mention count then length; merges links and edges.
- **LLM schema consolidation**: `notes_consolidate(llm_summary=true)` compresses clusters of 3+ same-schema items into one summary and cools the originals.


- **Deep recall**: an LLM decomposes the question into up to three independent sub-queries; each is recalled locally and merged by RRF. Cloud model plans, local index retrieves (Hindsight "think" style).
- **Meta-memory calibration**: `notes_calibrate` asks the cloud model to re-estimate confidence and veracity for a batch of items; updates are audited.
- **Procedural memory**: a dedicated extraction prompt stores reusable workflows/tool rules as `procedural` items (mem0-style separate pipeline).
- **Markdown bootstrap**: `notes_bootstrap` imports an existing notes file into the engine, idempotent by content hash.


- **Real semantic vectors**: if the configured endpoint exposes `/embeddings`, the engine stores true semantic vectors locally (bge-m3, text-embedding-3-small, etc.) and adds a `semantic` retrieval arm. Without it, the trigram-hash vector remains the fallback.
- **Durable async writes**: turn extraction goes to a local `queue.jsonl` spool and a single worker thread, so a slow LLM call or process exit cannot silently lose a turn; `notes_queue` inspects/flushes it.
- **Self-hosted HTTP API**: `python server.py` exposes `127.0.0.1:8765` with `/health`, `/stats`, `/recall`, `/retain`, `/reflect`, `/embed`, `/calibrate`, `/observations`, `/queue`. Binds loopback only, no auth — do not expose it to a network.


## Architecture (v2)

`framework.py` is the single source of truth for the memory architecture and is inspectable at runtime via `notes_framework` or `GET /framework`:

- versioned schema (`schema_meta`, currently v2) with idempotent migrations
- explicit 10-stage write/consolidation pipeline: ingest → extract → intake → dedupe → embed → index → consolidate → retrieve → synthesize → calibrate
- lifecycle state machine: active / superseded / warm / cold / deleted, with tombstone restore
- retrieval arm registry with weights (keyword 1.4, semantic 1.6, vector 1.0, graph 0.6, temporal 0.5) feeding weighted RRF
- `memory_kinds` taxonomy

Operations: `python cli.py doctor|stats|framework|eval|recall|retain|queue`. `eval` is a local, network-free benchmark; `eval --semantic` re-runs it through the configured embedding API.

Measured on the 6-case local benchmark: trigram-only hit@3 = 0.667, MRR = 0.556; with the real embedding arm hit@3 = 1.0, MRR = 0.917.


## 100-case benchmark

`bench/` contains a 100-question harness (40 direct, 30 paraphrased, 10 multi-hop, 10 temporal/update, 10 abstention). It seeds a throwaway engine, backfills embeddings and lexicons, then reports hit@1/3/5, MRR and abstention behaviour.

| version | hit@1 | hit@3 | hit@5 | MRR | failures |
| --- | --- | --- | --- | --- | --- |
| v2.0.0 | 0.522 | 0.756 | 0.833 | 0.638 | 25 |
| v2.1.0 | 0.622 | 0.856 | 0.922 | 0.743 | 8 |
| v2.2.0 | 0.767 | 0.922 | 0.956 | 0.845 | 5 |

v2.2.0 changes driven by independent source review and the failure clusters: IDF-weighted keyword coverage replacing a whole-query FTS phrase that never matched (0/100 hits), dense-rank ties plus per-arm min-max fusion, flat-arm suppression (graph/temporal no longer vote when they score every candidate identically), relevance-only scoring with priors as a bounded multiplier, entity keys preserving hyphens so note-memory ≠ notes-memory, supersession now closing valid_to/recorded_to/superseded_by per subject+predicate+kind+scope, microsecond timestamps, and a history/as-of API.

v2.1.0 changes driven by the failures: evidence gate separating retrieval evidence from confidence priors (abstention 9/10), history mode for "之前/上一版" queries (historical 10/10), LLM-generated per-item lexicon arm, smart recall with query expansion only when the base search is empty, LLM answerability check only for low-overlap ambiguous cases, embedding disk cache and circuit breaker, LLM throttling with 429 retry.

## Changelog

- 2.2.0: IDF keyword arm, dense-rank/per-arm fusion, flat-arm suppression, relevance-only scoring, entity key fix, closed supersession chain, history API.
- 2.1.0: evidence gate, history mode, lexicon arm, smart recall/query expansion, LLM answerability check, embedding cache/circuit breaker, 100-case benchmark.
- 2.0.0: framework layer (versioned schema, explicit pipeline/lifecycle/arm registry), weighted RRF, standalone CLI, local eval harness with semantic/trigram comparison.
- 1.4.0: real semantic embeddings via `/embeddings`, durable async write queue, local HTTP API server, embedding backfill tool.
- 1.3.0: LLM query decomposition + deep recall, meta-memory calibration, procedural memory, idempotent markdown bootstrap.
- 1.2.0: evidence-grounded observations, explicit LLM rerank, local entity resolution, optional LLM schema consolidation.
- 1.1.0: four-arm RRF retrieval with per-arm scores, veracity weighting, fail-open query temporal constraints, existing-memory-aware additive extraction, canonical `caused_by` edges, BM25 sigmoid normalization. Inspired by source review of mem0, Hindsight, Mnemosyne and MemPalace.
- 1.0.0: initial release.

## 升级

插件目录就是仓库的工作副本,记忆数据(数据库、config.json)放在 `$HERMES_HOME/notes-memory/`,不在仓库里,所以升级不会碰到已有记忆:

```bash
git -C "${HERMES_HOME:-$HOME/.hermes}/plugins/notes-memory" pull --ff-only
```

升级后新开一个会话(或重启 gateway)才会加载新代码。出问题就 `git reset --hard <旧提交>` 回到上一版,再用 `hermes plugins doctor notes-memory` 看状态。
