<p align="center">
  <img src="assets/Loci-logo.png" alt="Loci" width="200" />
</p>

<h1 align="center">Loci</h1>

<p align="center">
  <i>/ˈloʊ.saɪ/</i> — Cognitive memory for AI agents
</p>

<p align="center">
  Persistent, structured, cross-session memory via MCP.<br/>
  Single binary. Local-first. Zero cloud dependencies.
</p>

<p align="center">
  <a href="https://crates.io/crates/loci-mcp"><img src="https://img.shields.io/crates/v/loci-mcp?style=flat-square&color=7c3aed" alt="crates.io" /></a>
  <a href="https://crates.io/crates/loci-mcp"><img src="https://img.shields.io/crates/l/loci-mcp?style=flat-square&color=7c3aed" alt="license" /></a>
  <img src="https://img.shields.io/badge/rust-1.75+-7c3aed?style=flat-square&logo=rust&logoColor=white" alt="rust" />
  <img src="https://img.shields.io/badge/MCP-compatible-7c3aed?style=flat-square" alt="MCP" />
</p>

<p align="center">
  <a href="#install">Install</a> · <a href="#quickstart">Quickstart</a> · <a href="docs/architecture.md">Architecture</a> · <a href="docs/cheatsheet.md">Cheatsheet</a> · <a href="docs/why.md">Why Loci?</a>
</p>

---

## The Problem

AI agents forget everything between sessions. Common workarounds — growing markdown files, flat vector stores, conversation logs — treat memories as a uniform blob of text. They lose the structure that matters for retrieval, aging, and relevance.

## The Solution

Loci implements a **four-type memory taxonomy** inspired by cognitive science:

| Type | Stores | Example |
|------|--------|---------|
| **Episodic** | Events, decisions, sessions | *"We deployed v2.3 on Friday"* |
| **Semantic** | Facts, preferences, knowledge | *"User prefers Rust over Go"* |
| **Procedural** | Workflows, patterns, sequences | *"How to run the deploy pipeline"* |
| **Entity** | People, projects, systems | *"Who John Smith is"* |

Each type has different scoping, decay rates, and lifecycle behaviors — episodic memories fade and compact into summaries, semantic knowledge persists and strengthens with use, procedural memories version via supersession, and entities form a relationship graph.

> For a deeper look at the design philosophy, see [Why Loci?](docs/why.md)

---

## Features

- **Hybrid search** — vector similarity (KNN) + keyword (BM25), merged with Reciprocal Rank Fusion
- **Local embeddings** — all-MiniLM-L6-v2 via ONNX Runtime, ~5ms per query, no API key needed
- **Deduplication gate** — near-duplicate memories (cosine > 0.92) are merged, not accumulated
- **Confidence decay** — wall-clock half-lives per type: unused memories fade, and each recall restarts a memory's clock
- **Automatic compaction** — old episodic memories summarize into weekly digests
- **Progressive disclosure** — summary-first retrieval respects token budgets
- **Entity graph** — lightweight triple store for relationships between entities
- **Single file storage** — SQLite + FTS5 + sqlite-vec, all in `~/.loci/memory.db`
- **Dual transport** — stdio for local clients, Streamable HTTP (SSE) for remote deployment
- **MCP protocol** — works with Claude Code, Cowork, Agent SDK, and any MCP-compatible client

---

## Install

```bash
cargo install loci-mcp
```

Or from source:

```bash
cargo install --path .
```

Download the embedding model (~30MB, one-time):

```bash
loci model download
```

---

## Quickstart

### 1. Connect to Claude Code

```bash
claude mcp add loci -- loci serve
```

Or add manually to your `.mcp.json` (project or global `~/.claude/.mcp.json`):

```json
{
  "mcpServers": {
    "loci": {
      "command": "loci",
      "args": ["serve"],
      "env": {
        "LOCI_GROUP": "${workspaceFolder}"
      }
    }
  }
}
```

### 2. Teach your agent to use memory

Add to your `CLAUDE.md`:

```markdown
## Memory

You have access to persistent memory via `loci` MCP tools. Use it proactively.

### When to store:
- User states a preference → store_memory type: semantic
- You learn about a person/project/system → store_memory type: entity
- You learn a multi-step workflow → store_memory type: procedural
- A significant event occurs → store_memory type: episodic

### When to recall:
- At session start: recall_memory(query: "<topic>", summary_only: true)
- Before making assumptions about user preferences
- When the user references something from a past session

### Updating facts (conflict resolution):
When a fact changes (e.g., preference, status, version), supersede the old memory:
1. recall_memory(query: "user theme preference", summary_only: true)
2. store_memory(content: "User prefers light mode", type: "semantic", supersedes: "<old_memory_id>")

Do NOT store contradictory facts side-by-side. Always supersede the outdated one.

### Progressive disclosure:
1. recall_memory(query: "...", summary_only: true, max_results: 10)
2. Scan summaries, identify relevant IDs
3. recall_memory(ids: ["relevant_id_1", "relevant_id_2"])
```

### 3. Verify

```bash
loci stats
loci search "deployment workflow"
```

> For the full setup guide, see [Getting Started](docs/getting-started.md).

---

## MCP Tools

| Tool | Description |
|------|-------------|
| `store_memory` | Store a new memory (with automatic deduplication) |
| `recall_memory` | Hybrid search by query or hydrate by ID |
| `forget_memory` | Soft-delete or hard-delete a memory |
| `memory_stats` | Counts by type, scope, DB size, timestamps |
| `memory_inspect` | Full details: content, metadata, relations, audit log |
| `store_relation` | Link two entity memories with a predicate |
| `list_memories` | Browse newest first with filters and pagination (no model needed) |
| `consolidate_memories` | Commit a summary the agent wrote from existing memories |
| `delete_relation` | Delete an entity relation (replicates; stays deleted) |
| `memory_context` | Bounded working-set block: pins, then top facts and procedures |

> For full parameter references, see the [Cheatsheet](docs/cheatsheet.md).

---

## CLI

```
loci serve [--transport stdio|sse] Start MCP server
loci model download               Pre-download embedding model
loci model status                 Check model download & config status
loci search <query>               Hybrid search from terminal (--explain, --no-track-access, --mode lexical, --min-similarity)
loci list                         Browse memories newest first (filters, --cursor pagination)
loci relation rm <id>             Delete a relation (replicates)
loci context                      Working-set block for a session-start hook
loci pin add|rm|ls <id>           Local pins for the context block
loci stats [--group GROUP]        Memory statistics
loci inspect <id>                 Full memory details
loci export > backup.json         Export all memories (JSON)
loci import backup.json           Import memories (ID-preserving, idempotent)
loci sync [DIR]                   Replicate with other machines via a shared directory
loci compact                      Run maintenance (compact + promote; decay is computed at read time)
loci compact --dry-run            Preview compaction and promotion without changing anything
loci eval <fixture>               Replay an evaluation fixture; report Recall@k, MRR and more
loci cleanup [--dry-run]          Preview or delete stale memories
loci doctor                       Database health check + diagnostics
loci re-embed                     Re-embed all memories (after model change)
loci reset                        Delete all memories
```

---

## How It Works

```
MCP Client (Claude Code, etc.)
  ↕ stdio or SSE (JSON-RPC)
Loci MCP Server
  ├─ 10 MCP Tools
  ├─ Memory Engine
  │   ├─ Write: embed → dedup → store → FTS sync → vec insert → audit
  │   └─ Read:  embed → KNN + BM25 → RRF merge → filter → confidence rank → token budget
  ├─ Maintenance: compact → promote → cleanup (decay computed at read time)
  ├─ Storage: SQLite + FTS5 + sqlite-vec (single file)
  └─ Embeddings: ONNX Runtime + all-MiniLM-L6-v2 (local, 384-dim)
```

> For the full architecture with diagrams, see [Architecture](docs/architecture.md).

---

## Configuration

Optional. Create `~/.loci/config.toml` — all values have sensible defaults:

```toml
[retrieval]
default_max_results = 5
recall_token_budget = 4000
rrf_k = 60
dedup_threshold = 0.92

[sync]
# dir = "~/loci-sync"
# machine_id = "laptop"

[maintenance]
episodic_half_life_days = 95
semantic_half_life_days = 480
compaction_age_days = 30
cleanup_confidence_floor = 0.05
cleanup_no_access_days = 90
```

Environment variable overrides:

| Variable | Overrides |
|----------|-----------|
| `LOCI_DB` | Database path |
| `LOCI_GROUP` | Default memory group |
| `LOCI_LOG_LEVEL` | Log level |

---

## Syncing between machines

Use Loci from several machines without a server: each keeps its own database and
`loci sync <dir>` exchanges small JSON-lines op files (`<dir>/<machine_id>.jsonl`) that
any file-copying tool (rsync, unison) can carry. IDs are preserved, applying is
idempotent, hard deletes remove content everywhere, and conflicting supersessions are
recorded as forks instead of being silently overwritten. Do not use a git repo as the
transport (history would keep hard-deleted content). Full model, op format, conflict
rules and what is not replicated: [docs/sync.md](docs/sync.md).

---

## Documentation

| Doc | Description |
|-----|-------------|
| [Why Loci?](docs/why.md) | Design philosophy, trade-offs, and what Loci is not |
| [Getting Started](docs/getting-started.md) | Full setup guide, MCP config, agent instructions, maintenance |
| [Architecture](docs/architecture.md) | System diagrams, storage schema, search pipeline, module map |
| [Cheatsheet](docs/cheatsheet.md) | Quick reference for all tools, CLI commands, and config |
| [Sync](docs/sync.md) | Replicating memories between machines |

---

## The Name

Named for the *method of loci* — the ancient mnemonic technique where information is stored by associating it with specific locations in a mental palace. Loci builds a structured palace for your AI agents: episodic rooms for what happened, semantic halls for what's known, procedural corridors for how things work, and entity chambers for who and what matters.

---

## License

MIT
