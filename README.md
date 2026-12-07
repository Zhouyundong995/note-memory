# notes-memory

## Install

```bash
git clone https://github.com/Zhouyundong995/note-memory.git \
  "${HERMES_HOME:-$HOME/.hermes}/plugins/notes-memory"
hermes config set memory.provider notes-memory
```

Requires a Hermes installation and an OpenAI-compatible LLM endpoint credential (default: WorkBuddy local proxy + `WORKBUDDY_API_KEY`).

数据全部在 `$HERMES_HOME/notes-memory/memory.db`（SQLite，WAL），推理走云端 OpenAI 兼容 API（默认 WorkBuddy `127.0.0.1:7864`，模型 `cn:hy4flash-free`）。

## 启用

```bash
hermes config set memory.provider notes-memory
```

`WORKBUDDY_API_KEY` 从 `~/.hermes/.env` 读取，不写库、不打印。

## 覆盖的能力

- 工作记忆：本会话 turn 缓冲，会话结束清空
- 长期记忆：`items` 表，kind 区分 fact / belief / episode / semantic / procedural / preference / skill / intention
- 事实 vs 信念：kind 分离，belief 带 support 证据数组
- 置信度与来源：confidence / trust / provenance / source_hash
- 时序知识图谱：entities + edges（causal / part_of / before / after / supports）
- 双时态：valid_from/to（世界时间）与 recorded_at/to（系统时间），更新封口旧记录
- 写入抽取：LLM 抽结构化项 + 图式 + 意向 + 画像演化
- 去重合并：同 subject+predicate 的旧项标记 superseded
- 摘要压缩 / 巩固：会话结束按衰减评分分层 hot/warm/cold，低价值归档
- 混合检索：trigram FTS5 + 字符 trigram 向量余弦 + bigram LIKE + 实体图/因果边扩展 + 置信/新鲜度打分，top-k 在字符预算内注入
- 反思：跨记忆 LLM 综合，带编号依据
- 遗忘淘汰 / 冷热分层 / 可逆遗忘：state + tombstone + restore
- 元记忆：工具层暴露 stats / audit / 置信度，检索结果带分数和时效
- 安全治理：intake LLM 信誉评分 + 注入/密钥正则隔离 + 全量审计日志
- 多 Agent 隔离与共享：scope + shared 标记
- 多模态 / 具身 / 参数化 / 潜在：数据字段预留（modality / embodied / vector），不伪造实际能力

## 环境变量

`NOTES_MEMORY_API`、`NOTES_MEMORY_MODEL`、`NOTES_MEMORY_KEY_ENV`、`NOTES_MEMORY_TOPK`（默认 8）、`NOTES_MEMORY_PROMPT_CHARS`（默认 1800）、`NOTES_MEMORY_AUTO_RETAIN`（默认 1）。