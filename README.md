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
  "key_env": "OPENAI_API_KEY"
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
- **Fact vs belief**: separate kinds; beliefs carry a `support` evidence array.
- **Confidence & provenance**: `confidence`, `trust`, `source_hash`, provenance metadata.
- **Temporal knowledge graph**: entities, edges (`causes`, `part_of`, `before`, `after`, `supports`).
- **Bitemporal data**: `valid_from/to` (when true in the world) and `recorded_at/to` (when the system learned it). Updates close the old row instead of overwriting it.
- **Write pipeline**: LLM extraction into structured items, schemas, intentions and profile snapshots; same `subject`+`predicate` marks older rows `superseded`.
- **Consolidation**: decay scoring at session end, hot/warm/cold tiers, low-value archiving.
- **Hybrid retrieval**: trigram FTS5 + local character-trigram vector cosine + bigram fallback + entity/graph expansion + confidence and recency scoring; top-k injected within a character budget.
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
