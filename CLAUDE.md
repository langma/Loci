# Loci — Build Context

## What This Is

Loci is a cognitive memory MCP server built in Rust. It gives AI agents persistent, structured, cross-session memory using a four-type taxonomy (episodic, semantic, procedural, entity) inspired by cognitive science. Named for the "method of loci" (memory palace technique).

**Read `loci-prd.md` (repo root) before starting any work.** It is the single source of truth for architecture, schema, tools, and milestones.

## Key Design Decisions

- **Single Rust binary** — no runtime dependencies, no Docker, no Node.js
- **MCP server via stdio transport** — clients connect via `.mcp.json` config
- **SQLite + FTS5 + sqlite-vec** — all storage in `~/.loci/memory.db`
- **Local ONNX embeddings** — `all-MiniLM-L6-v2` via `ort` crate, 384-dim, cached at `~/.loci/models/`
- **Hybrid search** — vector similarity + BM25 keyword, merged with Reciprocal Rank Fusion (k=60)
- **Progressive disclosure** — summary-only mode for token-efficient scanning, then hydrate by ID
- **Config** — TOML at `~/.loci/config.toml`, overridable via env vars (`LOCI_DB`, `LOCI_GROUP`, `LOCI_LOG_LEVEL`)

## Architecture at a Glance

```
MCP Client (Claude Code, etc.)
  ↕ stdio
Loci MCP Server
  ├── Tools: store_memory, recall_memory, forget_memory, memory_stats, memory_inspect, store_relation, list_memories, consolidate_memories, split_memory, delete_relation, memory_context, memory_review
  ├── Memory Engine: write path (embed → dedup → store), read path (hybrid search → RRF → budget)
  ├── Storage: rusqlite (SQLite + FTS5 + sqlite-vec)
  └── Embeddings: ort (ONNX Runtime) + all-MiniLM-L6-v2
```

## Build Order (from PRD milestones)

Follow this sequence — each milestone builds on the previous:

1. **M0 Foundation** ✅ — Cargo scaffold, clap CLI, config loading, SQLite schema init, sqlite-vec extension loading, MCP server with stub tools
2. **M1 Embedding Engine** ✅ — `ort` integration, model download/caching, `embed(text) -> Vec<f32>`
3. **M2 Write Path** ✅ — `store_memory` tool: UUID v7, embedding, SQLite insert, FTS5 sync, vec0 insert, dedup gate (cosine ≥ 0.92), supersession, audit log
4. **M3 Read Path** ✅ — `recall_memory` tool: vector KNN, BM25 FTS, RRF merge, post-filters, token budgeting, summary_only mode, ID hydration, access tracking
5. **M4 Entity Graph** ✅ — `store_relation` tool, `memory_inspect` with relation traversal, cascade on delete
6. **M5 Management** ✅ — `memory_stats`, `forget_memory`, CLI commands (search, stats, inspect, export, import, reset)
7. **M6 Maintenance** ✅ — confidence decay, compaction, episodic-to-semantic promotion, cleanup
8. **M7 Resilience** ✅ — schema migrations, corrupt DB handling, busy_timeout, model version tracking, HTTP transport, `doctor`/`re-embed` CLI, comprehensive integration tests

## Critical Implementation Details

### sqlite-vec in Rust
Load as a SQLite extension via `rusqlite::Connection::load_extension`. The `sqlite-vec` crate provides the extension binary. You may need to use the `sqlite_vec::sqlite3_vec_init` function pointer approach with `rusqlite`'s `db.load_extension_enable()` / `db.load_extension()`. Test this early in M0 — if it doesn't work cleanly, fall back to bundling the C extension.

### MCP Protocol in Rust
Evaluate these options at M0:
- `rmcp` crate — most active Rust MCP SDK
- `mcp-rust-sdk` — alternative
- Raw implementation — MCP stdio is JSON-RPC over stdin/stdout, simple enough to implement directly if SDKs are immature

The protocol is: read JSON-RPC from stdin, write JSON-RPC to stdout. Tools are registered with name, description, inputSchema (JSON Schema). Tool calls receive params, return content blocks.

### Embedding Pipeline
```
text → HuggingFace tokenizer (tokenizers crate) → token IDs → ONNX model (ort crate) → 384-dim f32 vector → normalize → store in sqlite-vec
```
The model file is `model.onnx` (~90MB) from the `sentence-transformers/all-MiniLM-L6-v2` repo. Download it from HuggingFace with `loci model download`, which caches it to `~/.loci/models/`. The tokenizer JSON file ships alongside the ONNX model.

### Deduplication Gate
Before storing any memory, embed the content and check the 20 nearest existing memories (any group) of the same type for cosine similarity ≥ 0.92. If a match is found, update the existing memory (bump `updated_at` and `last_accessed`, boost confidence by 0.1, increment `access_count`) instead of creating a duplicate. The gate is skipped when `supersedes` is set: an explicit replacement is always stored.

### Token Budget
Token estimation uses `chars / 4` — no tokenizer dependency needed. The ~20% error margin is managed by budgeting conservatively. `recall_memory` stops adding results once the estimated token count exceeds the configured budget.

### RRF Merge
```
score(doc) = Σ 1/(k + rank_in_list)  where k = 60
```
Run vector search and FTS search (one after the other), each returns a ranked list, merge scores across lists, sort descending.

### UUID v7
Use the `uuid` crate with v7 support — these are time-sortable, which makes chronological queries efficient.

## Project Structure

```
loci/
├── Cargo.toml
├── CLAUDE.md                      ← you are here
├── loci-prd.md                    ← the full PRD (source of truth)
├── README.md
├── LICENSE
├── config.example.toml
├── docs/
│   ├── sync.md                    # Op-log sync model (`loci sync`)
│   └── ...                        # architecture, getting-started, cheatsheet, why
├── src/
│   ├── main.rs                    # clap CLI entry point
│   ├── lib.rs                     # Library crate root (modules below)
│   ├── server.rs                  # MCP server setup (stdio + Streamable HTTP, IP and token admission)
│   ├── config.rs                  # TOML config + env var loading
│   ├── clock.rs                   # Clock/ID seam (pinned by loci eval)
│   ├── eval.rs                    # loci eval harness
│   ├── db/
│   │   ├── mod.rs                 # DB init, sqlite-vec loading, health check
│   │   ├── schema.rs              # SQL CREATE statements (v1 base schema)
│   │   └── migrations.rs          # Schema versioning (v2–v9: model, sync tables, decay epoch, lookup index, pins, push log, about and catalog-key indexes)
│   ├── memory/
│   │   ├── mod.rs                 # Public API, shared helpers
│   │   ├── types.rs               # MemoryType, Memory, Scope enums/structs
│   │   ├── store.rs               # Write path + dedup + supersession
│   │   ├── search.rs              # Hybrid search + RRF, hydration, inspect
│   │   ├── forget.rs              # Soft and hard forget
│   │   ├── relations.rs           # Entity relation CRUD, batches
│   │   ├── about.rs               # `about` links: deterministic IDs, rejection, linked sets
│   │   ├── entities.rs            # Entity names, kinds, handle resolution, key identity (resolve_chain, lineage)
│   │   ├── catalog.rs             # Catalog rows: write rules, shape, edge carry on supersession
│   │   ├── seed.rs                # `loci map seed`: catalog rows from source snapshots
│   │   ├── map.rs                 # Anchors for a directory, the session-start map
│   │   ├── visibility.rs          # wall / rank visibility policy
│   │   ├── review.rs              # memory_review queues
│   │   ├── stats.rs               # memory_stats aggregation
│   │   ├── decay.rs               # Wall-clock decay (effective confidence)
│   │   ├── consolidate.rs         # Caller-written consolidation
│   │   ├── context.rs             # Pins and the working-set context
│   │   ├── push.rs                # Push context for client hooks (novelty, abstention, follow-up)
│   │   ├── metadata.rs            # source/event_at/tags/aliases conventions
│   │   ├── filters.rs             # Date and metadata filters
│   │   ├── lexical.rs             # Rare-term overlap for similar warnings and the duplicates queue
│   │   ├── list.rs                # Keyset-paginated browsing
│   │   ├── terms.rs               # Alias/tag FTS index
│   │   └── maintenance.rs         # Compaction, promotion, cleanup
│   ├── embedding/
│   │   ├── mod.rs                 # Trait + provider dispatch
│   │   └── local.rs               # ONNX Runtime pipeline (only provider)
│   ├── sync/
│   │   ├── mod.rs                 # `loci sync` run
│   │   ├── ops.rs                 # Op wire format (v1)
│   │   ├── log.rs                 # op_log emission, tombstones, scrubbing
│   │   ├── apply.rs               # Applying remote ops, forks
│   │   ├── files.rs               # Per-machine JSONL files
│   │   ├── backfill.rs            # First-sync backfill of pre-sync data
│   │   └── status.rs              # Replication status for memory_stats
│   ├── tools/
│   │   ├── mod.rs                 # Tool registration + handlers
│   │   ├── store_memory.rs        # Parameter structs, one per tool
│   │   ├── recall_memory.rs
│   │   ├── forget_memory.rs
│   │   ├── memory_stats.rs
│   │   ├── memory_inspect.rs
│   │   ├── store_relation.rs
│   │   ├── list_memories.rs
│   │   ├── consolidate_memories.rs
│   │   ├── split_memory.rs
│   │   ├── delete_relation.rs
│   │   ├── memory_context.rs
│   │   ├── memory_review.rs
│   │   ├── instructions.md        # Server instructions sent to agents at connect (no CLAUDE.md snippet needed)
│   │   └── filter_params.rs       # Filters shared by recall and list
│   └── cli/
│       ├── mod.rs                 # Model download
│       ├── search.rs
│       ├── list.rs
│       ├── eval.rs
│       ├── hook.rs                # `loci hook`: push for Claude Code / opencode / pi hooks
│       ├── stats.rs
│       ├── inspect.rs
│       ├── export.rs
│       ├── import.rs
│       ├── reset.rs
│       ├── review.rs              # `loci review`
│       ├── map.rs                 # `loci map seed`
│       ├── maintenance.rs         # compact, cleanup
│       ├── sync.rs
│       ├── doctor.rs
│       ├── re_embed.rs
│       └── model_status.rs
├── examples/                      # Supported client setups: claude-code/, opencode/, pi/ (pull + push)
└── tests/                         # Integration tests, one file per area (tests/adapters/: Node harnesses)
    └── helpers/                   # Shared test helpers
```

## Coding Conventions

- Use `anyhow` for error handling in the binary, `thiserror` for library errors
- Use `tracing` for structured logging (not `log` or `println!`)
- Use `serde` + `serde_json` for all serialization
- Use `clap` derive API for CLI args
- Write integration tests that create temp databases — never test against `~/.loci/`
- Keep modules focused — one file per MCP tool handler
- SQL queries as `const &str` in the module that uses them, not a separate queries file

## Versioning

Loci follows semver. The version in `Cargo.toml` must be bumped as part of any change.

**Pre-1.0 rules** (current: 0.x.y):
- **0.MINOR bump** (e.g., 0.1.0 → 0.2.0): Breaking changes — MCP tool schema changes (renamed/removed params, changed response shape), DB schema changes requiring migration, config format changes, CLI arg changes
- **0.x.PATCH bump** (e.g., 0.1.0 → 0.1.1): Non-breaking changes — bug fixes, new features with additive-only API changes, internal refactors, new CLI commands, performance improvements, documentation

When making a change, bump the version in `Cargo.toml` and note the classification in the commit message (e.g., `[patch]` or `[minor]`).

## M0 Priority: sqlite-vec Spike

Before building anything else in M0, validate that sqlite-vec loads and works in Rust. This is the highest-risk integration point. Write a throwaway test that:

1. Opens a rusqlite connection
2. Loads the sqlite-vec extension
3. Creates a `vec0` virtual table with `FLOAT[384]`
4. Inserts a test vector
5. Runs a KNN query with `MATCH`
6. Returns results

If this fails, investigate these fallback approaches in order:
- Use `sqlite_vec::sqlite3_vec_init` as a function pointer with `rusqlite::ffi`
- Bundle the sqlite-vec `.so`/`.dylib`/`.dll` and load via `db.load_extension()`
- Use the `sqlite-vec` crate's `load` function if it provides one for rusqlite

Do not proceed to M1 until vector search works end-to-end in a test.

## What NOT to Do

- Don't add a web UI yet — that's M8 at earliest
- Don't add cloud sync — this is local-first by design
- Don't add multi-user support — personal memory only
- Don't use a separate vector database (Qdrant, Chroma, etc.) — sqlite-vec handles this
- Don't add a crypto token — this is a tool, not a platform
- Don't over-engineer the MCP transport — stdio is the primary target, HTTP is M7
