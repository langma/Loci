# Loci — Product Requirements Document

> **A memory palace for AI agents.**
>
> Cognitive memory MCP server. Single binary. Local-first. Built in Rust.

---

## Vision

A standalone MCP server that gives any AI agent — Claude Code, Cowork, custom Agent SDK agents, or any MCP-compatible client — persistent, structured, cross-session memory inspired by cognitive science. One memory system, accessible from every surface, owned entirely by the user.

Named for the *method of loci* — the ancient memory palace technique where information is stored by associating it with specific locations in a mental space. Loci builds a structured palace for your AI agents: episodic rooms for what happened, semantic halls for what's known, procedural corridors for how things work, and entity chambers for who and what matters.

The core insight: not all memories are the same kind of thing. Treating them uniformly (flat vector store, growing markdown file) loses structure that matters for retrieval, aging, and relevance. Loci implements a four-type taxonomy — episodic, semantic, procedural, entity — with type-appropriate storage, retrieval, and lifecycle behaviors.

---

## Principles

1. **Simple codebase, real capability.** Single Rust binary. No runtime dependencies. No cloud services required.
2. **Local-first.** All data stays on machines the user controls. SQLite for storage, ONNX Runtime for embeddings. No API calls at runtime (the only network access is `loci model download`). Optional replication between the user's own machines goes through a directory the user syncs themselves (see [Sync Between Machines](#sync-between-machines)); there is no cloud service.
3. **Progressive disclosure.** Never dump all memories into context. Summaries first, hydrate on demand, respect token budgets.
4. **Anthropic-aligned architecture.** MCP for connectivity. Skills-compatible. Works within Claude Code's security model — no blanket system access.
5. **Portable.** Not locked to Claude Code. Any MCP-compatible client can connect. Memory survives tool changes.

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────┐
│                    MCP Clients                        │
│  ┌────────────┐ ┌────────┐ ┌──────┐ ┌────────────┐  │
│  │ Claude Code │ │ Cowork │ │ Custom │ │ Agent SDK  │  │
│  └─────┬──────┘ └───┬────┘ └──┬───┘ └─────┬──────┘  │
│        └────────────┼─────────┼────────────┘         │
│                     │  stdio / HTTP                    │
├─────────────────────┼────────────────────────────────┤
│              loci server                       │
│  ┌─────────────────────────────────────────────────┐ │
│  │  MCP Tool Interface                             │ │
│  │  store_memory · recall_memory · forget_memory   │ │
│  │  memory_stats · memory_inspect · store_relation │ │
│  │  list_memories · consolidate_memories           │ │
│  │  split_memory · delete_relation · memory_context │ │
│  ├─────────────────────────────────────────────────┤ │
│  │  Memory Engine                                  │ │
│  │  ┌────────────┐ ┌───────────┐ ┌──────────────┐ │ │
│  │  │ Write Path │ │ Read Path │ │ Maintenance  │ │ │
│  │  │ - validate │ │ - hybrid  │ │ - compaction │ │ │
│  │  │ - dedup    │ │   search  │ │ - decay      │ │ │
│  │  │ - embed    │ │ - RRF     │ │ - promotion  │ │ │
│  │  │ - store    │ │ - budget  │ │ - cleanup    │ │ │
│  │  └────────────┘ └───────────┘ └──────────────┘ │ │
│  ├─────────────────────────────────────────────────┤ │
│  │  Storage Layer                                  │ │
│  │  ┌──────────┐ ┌───────────┐ ┌────────────────┐ │ │
│  │  │ SQLite   │ │ FTS5      │ │ sqlite-vec     │ │ │
│  │  │ memories │ │ keyword / │ │ vector / cosine│ │ │
│  │  │ entities │ │ BM25      │ │ 384-dim        │ │ │
│  │  │ log      │ │           │ │                │ │ │
│  │  │ op_log   │ │           │ │                │ │ │
│  │  └──────────┘ └───────────┘ └────────────────┘ │ │
│  ├─────────────────────────────────────────────────┤ │
│  │  Embedding Engine                               │ │
│  │  ONNX Runtime + all-MiniLM-L6-v2 (384-dim)     │ │
│  │  Local-first · Cached at ~/.loci/models/        │ │
│  └─────────────────────────────────────────────────┘ │
│                                                      │
│  Data: ~/.loci/memory.db                             │
│  Config: ~/.loci/config.toml                         │
└──────────────────────────────────────────────────────┘
```

The same binary is also the management CLI (`loci search`, `loci compact`, `loci sync`, …; see [CLI Interface](#cli-interface)). Maintenance and sync run only from the CLI, never inside the MCP server.

---

## Memory Taxonomy

### Type Definitions

| Type | Human Analogy | What It Stores | Default Scope | Lifecycle |
|------|--------------|----------------|---------------|-----------|
| **Episodic** | "I remember that session" | Past interactions, events, decisions | group | Decays over time; compacts into summaries; may promote to semantic |
| **Semantic** | "I know that X is true" | Facts, knowledge, preferences | global | Long-lived; reinforced when stored again (dedup boost); updated via supersession |
| **Procedural** | "I know how to do X" | Workflows, action patterns, sequences | global | Stable; versioned via supersession when process changes |
| **Entity** | "I know who/what X is" | People, projects, systems, tools | global | Stable; relationships tracked in entity_relations graph |

### Scope Model

| Scope | Visibility | Use Case |
|-------|-----------|----------|
| **global** | All sessions, all projects | Preferences, entities, workflows |
| **group** | Sessions within a specific project/context | Project-specific decisions, session history |

Group identity is passed via environment variable (`LOCI_GROUP`) or tool parameter. When unset, defaults to `"default"`.

**Visibility policy** (`storage.group_visibility`, `storage.isolated_groups`). In `wall` mode (the default) the table above holds. In `rank` mode groups only rank, except isolated groups, which stay walled in both directions. For memory M (scope s, source group G; NULL counts as non-isolated) seen by caller C:

| Mode | G isolated | C isolated | s | Visible |
|---|---|---|---|---|
| wall | any | any | global | yes |
| wall | any | any | group | G = C |
| rank | yes | any | any | G = C |
| rank | no | yes | global | yes |
| rank | no | yes | group | G = C |
| rank | no | no | any | yes |

One Rust predicate and its SQL form implement the table (`src/memory/visibility.rs`), and every read surface uses it: recall, hydration previews, list, context, push, review, resolution and dedup. Administrative reads are unchanged: hydration by ID, `memory_inspect`, `export`, stats and cleanup. In `rank` mode an isolated caller cannot consolidate another group's sources.

**Entities, names and `about` links.** An entity carries `metadata.name`, `metadata.aliases` and `metadata.kind` (`org`, `product`, `repo`, `service`, `system`, `person`, `tool` or `other`). Names compare after NFKC, lowercase, trimming and whitespace collapse. A handle is an entity ID, name or alias; it resolves by scanning the active visible entities (never the text index) and an ID resolves forward along the winning `superseded_by` chain (at most 64 hops) to an active visible entity. The reserved predicate `about` links any memory to an entity; all other predicates stay entity → entity. A memory is placed by its links, not by its group: links change without moving it, and `recall_memory(query, about=[handle])` pulls only memories linked to the handle.

---

## Data Model

### Core Schema

```sql
CREATE TABLE memories (
  id TEXT PRIMARY KEY,                     -- UUID v7 (time-sortable)
  type TEXT NOT NULL                       -- 'episodic' | 'semantic' | 'procedural' | 'entity'
    CHECK(type IN ('episodic','semantic','procedural','entity')),
  content TEXT NOT NULL,                   -- Natural language memory content
  source_group TEXT,                       -- Group/project where memory originated
  scope TEXT NOT NULL DEFAULT 'global'     -- 'global' | 'group'
    CHECK(scope IN ('global','group')),
  confidence REAL NOT NULL DEFAULT 1.0     -- 0.0-1.0; base value: raised by dedup hits, never written by decay
    CHECK(confidence >= 0.0 AND confidence <= 1.0),
  access_count INTEGER NOT NULL DEFAULT 0,
  last_accessed TEXT,                      -- ISO 8601; last local touch (recall, dedup hit, or arrival via import/sync)
  created_at TEXT NOT NULL,                -- ISO 8601
  updated_at TEXT NOT NULL,                -- ISO 8601
  superseded_by TEXT,                      -- ID of memory that replaces this one, or 'forgotten'
  metadata TEXT                            -- JSON blob for type-specific data
);

CREATE INDEX idx_memories_type ON memories(type);
CREATE INDEX idx_memories_scope ON memories(scope);
CREATE INDEX idx_memories_group ON memories(source_group);
CREATE INDEX idx_memories_confidence ON memories(confidence);
CREATE INDEX idx_memories_superseded ON memories(superseded_by);

-- Full-text search (keyword / BM25)
CREATE VIRTUAL TABLE memories_fts USING fts5(
  content,
  id UNINDEXED,
  type UNINDEXED,
  content='memories',
  content_rowid='rowid'
);

-- Vector similarity search (384-dim). vec0's default L2 distance on
-- L2-normalized vectors; cosine thresholds are converted to L2 distances.
CREATE VIRTUAL TABLE memories_vec USING vec0(
  id TEXT PRIMARY KEY,
  embedding FLOAT[384]
);

-- Entity relationship graph (lightweight triples)
CREATE TABLE entity_relations (
  id TEXT PRIMARY KEY,                     -- UUID v7
  subject_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
  predicate TEXT NOT NULL,                 -- e.g. 'works_at', 'manages', 'part_of'
  object_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
  created_at TEXT NOT NULL
);

CREATE INDEX idx_relations_subject ON entity_relations(subject_id);
CREATE INDEX idx_relations_object ON entity_relations(object_id);
CREATE INDEX idx_relations_predicate ON entity_relations(predicate);

-- Audit log
CREATE TABLE memory_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  operation TEXT NOT NULL                  -- 'create' | 'update' | 'supersede' | 'decay' | 'compact' | 'delete'
    CHECK(operation IN ('create','update','supersede','decay','compact','delete')),
  memory_id TEXT NOT NULL,
  details TEXT,                            -- JSON (reasons, IDs, counts; never memory content)
  created_at TEXT NOT NULL
);

-- Key/value metadata: schema_version, embedding_model (v2), machine_id (v3),
-- decay_epoch (v5), sync_backfill (set by the first `loci sync`)
CREATE TABLE schema_meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
```

`memory_log` has no `promote` operation: promotion is logged as `compact` with `details.action = "promote"`. Before 0.5, the decay pass wrote one `decay` row per affected memory type with `memory_id = 'batch:<type>'`; such rows remain in old databases, and the CHECK value stays, but nothing writes them any more.

### Schema Versions and Replication Tables

The base schema above is schema v1 (`src/db/schema.rs`). Forward-only migrations (`src/db/migrations.rs`) bring a database to the current **v9**, each step in order on open. Each step commits in one transaction together with its `schema_version` update:

| Version | Change |
|---------|--------|
| v2 | `schema_meta.embedding_model` (defaults to `all-MiniLM-L6-v2`) for model version tracking |
| v3 | Replication tables below, and a stable per-database `schema_meta.machine_id` (a generated UUID v7) |
| v4 | `supersessions` table |
| v5 | `schema_meta.decay_epoch` for wall-clock decay: the migration time if the database already holds memories (their stored confidences already include the old per-run decay), `0` (none) if it is empty, which includes every fresh database. Local; never replicated. |
| v6 | Local lookup structures, derived from replicated columns and never replicated themselves. `memories.created_utc` and `memories.event_utc` are virtual generated columns: `created_at` and `metadata.event_at` normalized to UTC (`YYYY-MM-DDTHH:MM:SS.SSSZ`, `''`/NULL if SQLite can't parse them), indexed `(created_utc DESC, id DESC)` for browsing; stored timestamps are never rewritten. Both keys are computed only for date-shaped text (`YYYY-MM-DD…`), so a legacy value such as `now` never breaks an insert, a migration or a sync; it is simply not filterable. `memory_terms` is a content-storing FTS5 table of each memory's entity name (`metadata.name` on entities), `metadata.aliases` and `metadata.tags` (string members of arrays only), keyed by the memory's rowid. Triggers on `memories` maintain it on every insert, delete and metadata update, whatever the path (local store, compaction, import, sync apply, hard forget, cleanup, reset); the migration backfills it once, and `loci doctor --rebuild-index` rebuilds it for repair. |
| v7 | `pins (memory_id, pinned_at)`: local pins for the working-set context (`memory_context`, `loci context`, `loci pin`). Never replicated; no foreign key, since a pinned memory may later be superseded, forgotten or deleted. |
| v8 | Push-hook state (`loci hook`): `push_log (session_key, memory_id, event, pushed_at, followed_up_at)` records which memories were pushed into which client session (novelty, and the follow-up rate), and `hook_state (session_key, stop_failures, updated_at)` holds the stop gate's counter. IDs only, local, never replicated or exported; pruned after 30 days; cleared by `loci reset`. |
| v9 | Indexes `entity_relations(object_id, predicate)` and `(subject_id, predicate)` for `about` lookups. No data changes: names, kinds and links live in existing columns and relation rows, and the op log, sync cursors and files are kept as they are. A binary refuses a database whose schema is newer than it knows, before any write. Running a 0.9.0 binary against a v9 database is unsupported: stop every Loci process on every machine (agents, MCP servers, sync timers, CLI), upgrade all of them, then start and sync. A 0.9.0 process that applies an `about` op records it as an invalid relation and never retries it. |

**One SQLite build writes the database.** The v6 generated columns are evaluated by whichever SQLite reads or writes the row, and builds round `strftime('%f')` differently for timestamps with more than millisecond precision. An external `sqlite3` CLI may therefore report `row N missing from index idx_memories_created_utc` on a healthy database; check integrity with `loci doctor`, which uses Loci's bundled SQLite. Writes from another SQLite build (an older Loci still running after an upgrade, or the CLI) can make that index inconsistent, so restart every `loci serve` after upgrading.

```sql
-- v3: locally originated ops, exported to <sync_dir>/<machine_id>.jsonl by `loci sync`.
-- `body` is the full op as JSON; hard-forgetting a memory rewrites its memory.put rows
-- into content-free no-ops (scrub_pending marks lines to overwrite in the sync file).
CREATE TABLE op_log (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  op_id TEXT NOT NULL UNIQUE,              -- UUID v7
  ts TEXT NOT NULL,
  origin TEXT NOT NULL,                    -- machine_id
  kind TEXT NOT NULL,                      -- e.g. 'memory.put', 'memory.supersede'
  memory_id TEXT,
  body TEXT NOT NULL,
  exported INTEGER NOT NULL DEFAULT 0,
  file_offset INTEGER,
  file_len INTEGER,
  scrub_pending INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX idx_op_log_memory ON op_log(memory_id);
CREATE INDEX idx_op_log_exported ON op_log(exported);

-- v3: per-remote read cursor (byte offset into <sync_dir>/<remote>.jsonl)
CREATE TABLE sync_state (
  remote TEXT PRIMARY KEY,
  byte_offset INTEGER NOT NULL DEFAULT 0,
  last_op_id TEXT,
  last_sync_at TEXT
);

-- v3: remote ops already applied (idempotency, echo suppression)
CREATE TABLE applied_ops (
  op_id TEXT PRIMARY KEY,
  origin TEXT NOT NULL,
  applied_at TEXT NOT NULL
);

-- v3: remote ops that cannot be applied yet (e.g. a relation whose endpoint is missing)
CREATE TABLE deferred_ops (
  op_id TEXT PRIMARY KEY,
  ts TEXT NOT NULL,
  origin TEXT NOT NULL,
  body TEXT NOT NULL,
  reason TEXT NOT NULL,
  deferred_at TEXT NOT NULL
);

-- v3: deleted IDs; a tombstone discards any later memory.put for the ID
CREATE TABLE tombstones (
  memory_id TEXT PRIMARY KEY,
  hard INTEGER NOT NULL,                   -- 1 = hard delete, 0 = soft forget
  ts TEXT NOT NULL,
  op_id TEXT,
  origin TEXT
);

-- v3: conflicting supersessions of one memory from different machines (A->B vs A->C)
CREATE TABLE supersede_forks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  old_id TEXT NOT NULL,
  winner_id TEXT NOT NULL,                 -- what superseded_by points at
  other_id TEXT NOT NULL,                  -- the competing successor (stays active)
  detected_at TEXT NOT NULL,
  resolved INTEGER NOT NULL DEFAULT 0,
  UNIQUE(old_id, winner_id, other_id)
);

-- v4: which op set each superseded_by, so forks resolve the same way on every machine
CREATE TABLE supersessions (
  old_id TEXT PRIMARY KEY,
  new_id TEXT NOT NULL,
  ts TEXT NOT NULL,
  op_id TEXT NOT NULL
);
```

`machine_id` can be overridden with `[sync] machine_id`; the override is written to `schema_meta` when `loci sync` runs.

### Type-Specific Metadata

Stored in the `metadata` JSON column. Free-form: the schema does not validate it, and apart from the four conventional keys `source`, `event_at`, `tags` and `aliases` (validated by the MCP store handler, see `store_memory`), the shapes below are conventions for agents, not enforced types. `name`, `aliases` and `tags` feed the alias/tag index. Four keys are set by the system itself: `summary: true` on compaction summaries, `promoted_from: "episodic"` on promoted semantic memories, `derived_from: [ids]` on memories committed by `consolidate_memories` (after it checked the sources; `store_memory` rejects a caller-supplied `derived_from`), and `split_from: id` on atoms committed by `split_memory` (likewise reserved).

**Episodic:**
```json
{
  "event_at": "2026-02-21T14:00:00Z",
  "session_id": "sess_abc123",
  "summary": true
}
```

**Semantic:**
```json
{
  "category": "preference",
  "subject": "programming_language"
}
```

**Procedural:**
```json
{
  "trigger": "deployment",
  "steps": ["test", "build", "deploy", "verify"],
  "version": 2
}
```

**Entity:**
```json
{
  "entity_type": "person",
  "name": "John Smith",
  "aliases": ["John", "JS"],
  "properties": {
    "role": "engineering_manager",
    "team": "platform"
  }
}
```

**Catalog rows** are entities with `metadata.catalog.key = "<source>:<key>"` (source `[a-z][a-z0-9-]*`), written by `loci map seed` from source snapshots. The source owns the whole row (name, kind, content, aliases, `paths`, `extra`, `catalog`, global scope, NULL group) except `metadata.local = {aliases, paths}`, which agents may edit by superseding; `store_memory` rejects any other change, any agent-written `catalog` and any consolidation of a catalog row. `metadata.paths` entries are `<repo>/<relative path>`; the first component resolves to the repository entity, so worktrees and aliased checkouts match. Every version carrying a key is one identity: `current` jumps from the first keyed row on a chain to the key's active head, and `lineage` is every row with the key plus their backward walks, so links, rejections and pins survive any number of versions (at most 257 per identity; a seed past that reports `versions_full`). Every supersession of a catalog row moves its structural edges and outgoing links to the new head.

---

## MCP Tools

Ten tools, defined in `src/tools/` (parameter structs) and registered in `src/tools/mod.rs`. Enums are passed as strings. Errors are returned as tool errors with a message. The tools do not declare MCP tool annotations (`readOnlyHint` etc.).

### `store_memory`

Store a new memory or update an existing one.

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `content` | string | yes | — | Natural language memory content (must not be empty) |
| `type` | enum | yes | — | `episodic`, `semantic`, `procedural`, `entity` |
| `group` | string | no | `storage.default_group` | Group/project the memory belongs to (`source_group`) |
| `scope` | enum | no | by type | `global` or `group`. Defaults: episodic→group, all others→global |
| `confidence` | float | no | 1.0 | Initial confidence, 0.0–1.0 |
| `metadata` | object | no | none | Type-specific structured data (see above) |
| `supersedes` | string | no | — | ID of an active memory this replaces. Old memory's `superseded_by` is set. Bypasses dedup; fails if the target is already superseded or forgotten. Without `scope` and `group`, the replacement keeps the replaced memory's (a NULL group stays NULL). The caller's visibility still comes from `group` or the configured group, never from the replaced memory. |
| `keep_history` | bool | no | false | Re-file without losing history: only with `supersedes` and the target's byte-identical `content` and `type` (otherwise an error naming the mismatch, and nothing is written). The successor takes the target's `created_at` (replicated in `memory.put`; no new op), stored confidence, `access_count` and `last_accessed`, so its age, list position and effective confidence are unchanged; `group`, `scope` and `metadata` may change. Relations and links carry as on any supersession. A replica keeps the original `created_at`, and when it applies the supersession of a row with the same content, type and `created_at` it also copies its own `last_accessed` and `access_count` of the old version, so decay doesn't restart there either (local only). |
| `about` | string[] | no | — | Entities this memory is about (IDs, names or aliases). Resolved before embedding; linked in the store transaction. A bad handle or a link rejected earlier fails the whole store, including a dedup hit's bump. An unknown name's error says when to create the entity: only if it is real and will be referred to again. |

**Metadata conventions.** Four optional `metadata` keys have a defined meaning: `source` (a locator: file path, URL, ticket or commit; never fetched), `event_at` (ISO 8601: when the thing happened, as opposed to `created_at`, when it was stored), `tags` and `aliases` (arrays of strings). They are set at creation and replicate in `memory.put` like any metadata, with no new op; to change one, supersede the memory. The MCP store handler validates them where they are authored: `source` is a string of at most 512 characters that must not look like a credential (URL userinfo with a password, `password=`/`token=`-style pairs, auth headers, private keys, well-known token prefixes); `event_at` parses as ISO 8601 (a date, or a date-time with minutes or seconds and `Z`, `±HH:MM` or no offset, taken as UTC; zero-padded fields, four-digit year); `tags` and `aliases` are arrays of strings. Import and remote apply do not validate, so older or odd shapes still replicate; a value that doesn't parse is simply not used.

**Embedding model availability.** The MCP server loads the model on first use, not at startup. Without the model files it still starts: lexical recall, hydration, inspect, stats, forget and relations work, while store and hybrid recall fail with "model unavailable" until `loci model download` has run (no restart needed). `loci search --mode lexical` likewise needs no model.

**Write path behavior** (embedding first, then one transaction):
1. Embed content using local ONNX model
2. If `supersedes` provided: the target must exist and be active (not already superseded, not forgotten). Otherwise the call fails and nothing is written; the error names the current successor so the agent can supersede that one instead. This matches how sync applies supersessions (the first one wins), so machines converge.
3. **Named entities** (an entity with `metadata.name`, no `supersedes`): inside the transaction, look for active visible entities whose name or alias equals any of the new one's. One match is a dedup hit (its ID is returned; content and metadata are not merged); several are an `ambiguous` error; vector dedup is skipped. With `supersedes`, a name or alias that collides with a different active entity fails the store. An unknown `metadata.kind` fails the store.
   Deduplication check otherwise (skipped when `supersedes` is provided, because a correction is usually very similar to the fact it corrects): take the 20 nearest vectors and pick the closest one that is the same type, active, **visible to the caller under the policy**, and within cosine similarity ≥ `retrieval.dedup_threshold` (0.92)
   - If match found: update existing memory's `updated_at` and `last_accessed` (restarting its decay clock), boost confidence by 0.1 (cap 1.0), increment `access_count`; content is not changed. Log an `update` audit entry. Return existing memory ID with `deduplicated: true`. No replication op is emitted.
   - If no match: insert new memory (UUID v7), FTS entry, and vector embedding
   - Near-duplicate warnings (same KNN window): active memories of the same type, visible to the storing group (global, or group-scoped in it), with cosine in `[retrieval.similar_threshold, retrieval.dedup_threshold)` (default `[0.80, 0.92)`), excluding the `supersedes` target. At most 3, most similar first, returned as `similar`. Best-effort: only the 20 nearest vectors are considered, so many closer ineligible rows can hide a match. Cosine is recovered from L2 distance as `1 − d²/2`. A lexical channel adds paraphrases the embedding misses: a text's terms are its words (3+ characters, not all digits) and adjacent word pairs; a term is rare when 2 to max(3, 1% of the corpus) active memories hold it (the new text counted). Two memories' lexical score is the IDF weight of the rare terms they share over the smaller of their rare-term weights, and needs at least 5 shared rare terms; memories with a score ≥ `retrieval.similar_lexical_score` (default 0.4, 0 = off) are added. Each item carries `via` (`vector`, `lexical` or `both`), `similarity` (cosine, also for lexical matches), `lexical` (the score, when it matched) and `group` (the match's group). Visibility follows the caller's policy, so in rank mode matches in other groups are included. The dedup gate stays vector-only. Import, sync and maintenance inserts skip this.
4. If `supersedes` provided: set old memory's `superseded_by` to new ID and log a `supersede` audit entry
5. Write a `create` audit log entry
6. Append replication ops to `op_log`: `memory.put` for the new memory and, if superseding, `memory.supersede` (see [Sync Between Machines](#sync-between-machines))
6a. If superseding: carry the replaced memory's relations to the new one. Every structural edge with the old ID as an endpoint moves to the new ID (create, then delete, deduplicated on the triple; a replacement that is not an entity fails while the old one still has structural edges, rather than strand them; the far endpoint of a moved edge moves to its own current version), and every effective outgoing `about` link of the old version is linked again from the new one. A pair rejected earlier was already removed from the old version, so it stays gone. The usual `relation.put` / `relation.delete` ops replicate the result; a replica never carries on its own. Reported as `carried: { edges, links }`
7. Write the `about` links given by the caller (unioned with the carried ones) (see [`store_relation`](#store_relation))
8. Return new memory ID and type, plus `similar`, `about` (the links written: entity, relation ID, `created` or `existing`) and `suggested_about` (best-effort: a failure to compute it never fails the committed store; at most 5 active visible entities whose normalized name or alias appears as a whole word in the content and that have no effective or rejected pair with this memory; names under 4 characters need `map.link_allow`, `map.link_deny` never matches) when non-empty. A new group-scoped memory filed in the fallback group (no `group` param, no replaced memory to inherit from, and no `group_paths`, git or `LOCI_GROUP` mapping for the session; an HTTP server serves many directories and never maps one, so there every such store is a fallback) also gets `group_source: "fallback"` and a one-line `hint` to re-file it with `supersedes`, `keep_history` and `group`

**Response:**
```json
{
  "id": "01953a2b-...",
  "type": "semantic",
  "deduplicated": false,
  "superseded": null,
  "similar": [
    { "id": "01953a1f-...", "preview": "User prefers npm for ...", "similarity": 0.86 }
  ]
}
```

`similar` is omitted when empty. It is a hint: the agent decides whether one of them is outdated. The new memory is already stored, so storing it again with `supersedes` would leave two copies; instead, `consolidate_memories` with both IDs, the current text and `supersede_sources: true` leaves one active memory.

---

### `recall_memory`

Search and retrieve memories using hybrid search.

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `query` | string | conditional | — | Natural language search query. Required unless `ids` or `about` provided. |
| `ids` | string[] | conditional | — | Specific memory IDs to hydrate (progressive disclosure step 2). |
| `about` | string[] | conditional | — | Pull: entity handles (union). Not combinable with `ids`. See **Pull** below. |
| `type` | enum | no | — | Filter by memory type (query mode only) |
| `scope` | enum | no | — | Filter by scope (query mode only) |
| `group` | string | no | `storage.default_group` | Caller's group: group-scoped memories are visible only in their own group. Also used for relation previews in `ids` mode. |
| `max_results` | integer | no | `retrieval.default_max_results` (5) | Maximum results to return, clamped to 1–20 (query mode only) |
| `summary_only` | boolean | no | false | Return compact summaries (id, type, a preview of about the first 80 bytes, cut on a character boundary, score) instead of full content. Works in both modes. |
| `token_budget` | integer | no | `retrieval.recall_token_budget` (4000) | Maximum estimated tokens of the returned results as serialized, in full or summary form (query mode only) |
| `min_confidence` | float | no | 0.1 | Minimum *effective* confidence (see [Confidence Decay](#confidence-decay)); query mode only |
| `include_superseded` | boolean | no | false | Also return superseded memories (history); query mode only. Forgotten memories are never returned by a query. |
| `expand_relations` | boolean | no | false | Also return entities one relation away from the top results; query mode only. See step 5 below. |
| `track_access` | boolean | no | true | Update access stats of returned memories (recall step 7 below). `false` makes the read change no row, in either mode. |
| `mode` | string | no | `hybrid` | `hybrid` (vector + keyword) or `lexical` (keyword/BM25 only, no query embedding: for identifiers, paths and numbers, and usable without the embedding model). Query mode only. A hybrid request never falls back to lexical; without the model it fails with "model unavailable". |
| `created_after`, `created_before`, `event_after`, `event_before`, `source`, `tags`, `aliases` | | no | — | Date and metadata filters, as for `list_memories` (query mode). |
| `explain` | boolean | no | false | Ranking diagnostics and cut reasons (query mode; see below). Implies `track_access: false` in both modes. |
| `min_similarity` | float | no | `retrieval.min_similarity` (0.3) | Relevance floor in [0, 1] (query mode): a candidate no keyword channel matched must have vector cosine ≥ this. 0 keeps every candidate. See step 2d below. |

**Pull (`about`).** Every handle must resolve (an unresolved or ambiguous handle, or an empty list, is an error). The *linked set* is the distinct memories with an effective, unrejected `about` link into any handle's lineage, visible under the policy, active (or also superseded with `include_superseded`), never forgotten; above 5,000 it is an error, checked with a `LIMIT 5001` probe. With a query, every channel is restricted to the linked set before its candidate limit: content FTS and the alias/tag index are joined to `memories` and restricted by ID, and the vector channel scores the linked set's stored vectors by brute force (cosine clamped to [−1, 1], converted to the pipeline's L2 distance `sqrt(2(1−cos))`). Relation expansion is intersected with the linked set before its limit, and runs before the single final sort and pack, so `max_results`, `token_budget`, `token_estimate`, `explain` and access tracking describe the packed result. Without a query no model is needed: the linked set is ordered by effective confidence, then creation time (newest first), then ID, with every recall filter, summary mode and packing applied.

`retrieval.preload_token_budget` exists in the config but is not read by any code; summary mode uses the same `token_budget` as full mode.

**Read path behavior:**
1. If `ids` provided: direct lookup, skip search, return full content in input order (hydration mode). Unknown IDs are omitted; `score` is 1.0. The requested memories are returned whatever their state or scope (a superseded or forgotten memory carries `superseded_by`, see below), and `type`, `scope`, `max_results`, `token_budget`, `min_confidence`, `include_superseded` and `expand_relations` are ignored.
2. If `query` provided: run hybrid search
   a. Vector search (hybrid only; `mode: lexical` skips it and never embeds): embed query, KNN against `memories_vec` (top `max(3 × max_results, retrieval.candidate_limit)`, default limit 50, capped at 4096, sqlite-vec's KNN limit; `candidate_limit` must be in [1, 4096])
   b. Keyword search: BM25 against `memories_fts` (same candidate limit; each query word is quoted, so words are ANDed)
   b2. Alias/tag search: BM25 against `memory_terms` (entity names, aliases, tags), same candidate limit; any query word may match (words are ORed, since an alias is usually one word of a longer query); in both modes
   c. Merge with Reciprocal Rank Fusion over all channels: `score(d) = Σ 1/(k + rank)` where k = `retrieval.rrf_k` (60) and rank starts at 0
   d. Relevance floor: a candidate that neither keyword channel (b, b2) matched is kept only if its vector cosine to the query is at least `min_similarity` (default `retrieval.min_similarity`, 0.3; explain reason `below_min_similarity`). `0` turns the floor off entirely (including negative-cosine neighbours). The vector channel always returns its nearest neighbours however unrelated, and RRF scores only encode rank (an unanswerable query's top score looks like an answerable one's), so without the floor every query returns something. Keyword matches always qualify, so `mode: lexical` is unaffected. Expanded neighbours (step 5) are reached from seeds that passed and are not gated themselves; a neighbour that was cut as a direct candidate is then returned via its seed and not listed in `explain.excluded`. Calibrated with all-MiniLM-L6-v2: on the eval fixtures, correct answers scored cosine ≥ 0.46 and results for unanswerable queries ≤ 0.19; on a real 1,357-memory store, relevant top results scored 0.49–0.65, in-domain but unrelated results 0.38–0.48, and off-topic queries (nothing stored) ≤ 0.22. On these samples (in-sample calibration; no held-out real-model set yet), 0.3 makes off-topic queries return nothing without cutting relevant results. It cannot tell an on-topic question whose answer was never stored from one that was: near-topic memories still come back (that needs a reranker, plan step 9). `loci eval --min-similarity` sweeps it. *Added in 0.7.0;* before, the false-positive rate on unanswerable queries was always 1.0.
3. Post-merge filters: exclude forgotten, and superseded unless `include_superseded` is true; apply the date and metadata filters (see `list_memories`); apply scope visibility (global, or group-scoped with `source_group = group`), apply the `scope` and `type` filters, apply `min_confidence` to effective confidence (computed once per row, before this recall's access tracking touches anything). Filtering happens after the candidate cap, so fewer than `max_results` may come back; the candidate limit keeps ineligible hits from crowding out eligible ones. `total_matched` counts the candidates left after filtering, plus expanded neighbours.
4. Rank: `score = rrf × (1 − w + w × effective_confidence)` with `w = retrieval.confidence_weight` (default 0.5, must be in [0, 1]; 0 is pure RRF). Sort by score descending, then newer `created_at`, then `id`, so the order is deterministic. Ranking happens before both `max_results` and the token budget are applied. With `include_superseded`, history rows are ranked the same way as current ones, so an old version can outrank its successor.
5. Relation expansion (only with `expand_relations`): the top 3 ranked results (seeds) expand one hop along `entity_relations` in both directions. Each seed fetches at most 10 neighbours, newest relation first. The limit is in SQL, applied after the lifecycle (active only), visibility, `type` and `scope` filters, so a hub with many edges returns at most 10 rows and hidden memories never take a slot. `min_confidence` is applied to those rows afterwards (it needs the decay clock), so faint neighbours can take slots and a seed may yield fewer than 10. Superseded memories are never expanded to, even with `include_superseded` (history seeds still expand). A neighbour scores `seed score × 0.5`; reached from several seeds or edges, it keeps its best score and that path's provenance (the higher-ranked seed, then the newer edge, on ties). A memory that is already a direct result stays one, and self-edges are skipped. Expanded results carry `via: { id, predicate, direction }`: the seed's ID, the relation's predicate, and `outgoing` (seed → result) or `incoming` (result → seed). Seeds and neighbours are merged and re-sorted before packing, so neighbours count toward `max_results` and the budget. With no relations, the output is identical to `expand_relations: false`.
6. Pack: build each result in its final form (full or summary, with relation previews, `via` and history fields attached), estimate its tokens as serialized JSON bytes / 4 (rounded up), and include results in rank order until the next one would exceed the budget or `max_results` is reached. The first result is always included: if it alone exceeds the budget, its `content` (or summary `preview`) is cut on a character boundary until it fits, or to empty if even that does not fit (a zero budget), and it is marked `truncated: true`. `token_estimate` is the sum of these estimates. *Changed in 0.5.0:* the budget used to count only `content length / 4` of full content and let an oversized first result through whole; summary mode was budgeted on full content too. This is a deliberate fix.
7. Unless `track_access` is false or `explain` is set: update `access_count` and `last_accessed` for returned memories (both modes, including `summary_only`, and history rows returned with `include_superseded`). This restarts their decay clock; stored confidence is not changed by recall. It runs after the response is built, so a recall that fails touches nothing.
8. If `summary_only`: results are a compact index (id, type, `preview` = about the first 80 bytes (cut on a character boundary) plus `...` if cut, score, `state`, `created_at`, `source` when set, and `via`/history fields when present), packed as in step 6. Hydration by `ids` converts its results the same way. Its `token_estimate` (full or summary) uses the same serialized estimate, but no budget is applied.
9. Entity results (full mode, query or `ids`) carry `relations`: outbound relation previews. Previews only show targets that are active and visible to the caller's group (global, or group-scoped in that group). They are capped at `retrieval.relation_preview_limit` (default 10), newest relation first, and are not filtered by `min_confidence`, because they are pointers rather than results. `ids` hydration returns the requested memories whatever their state; only their previews are filtered.

**Response (full):**
```json
{
  "results": [
    {
      "id": "01953a2b-...",
      "type": "semantic",
      "state": "active",
      "source": "notes/preferences.md",
      "content": "User prefers Rust over Go for systems programming",
      "confidence": 0.95,
      "effective_confidence": 0.91,
      "score": 0.034,
      "created_at": "2026-02-10T...",
      "metadata": { "category": "preference" }
    }
  ],
  "total_matched": 12,
  "token_estimate": 847
}
```

Every result (full and summary, query and hydration) carries `state`: `active`, `superseded` or `forgotten` (the last only in hydration by ID, which deliberately returns such rows). *Active* means not replaced or forgotten in Loci, not verified true. Results also carry `created_at`, and `source` when the memory's `metadata.source` is a string. `confidence` is the stored base value, `effective_confidence` the decayed value (also present in hydration). `metadata` is omitted when absent.

A superseded result (with `include_superseded`, or hydrated by ID) adds `superseded_by`, the stored ID of its replacement, and `successor_status`, the replacement's current state on this machine: `active`, `superseded` (follow the chain by hydrating it), `forgotten`, or `missing` (hard-deleted, not yet synced here, or group-scoped in another group, so not visible to the caller). The pointer is kept even when the replacement is gone, so a historical row never looks current. A forgotten memory hydrated by ID shows `superseded_by: "forgotten"` and no `successor_status`. Both fields are omitted for active memories and appear in summary mode too. Expanded results add `via` (see step 5), and an oversized first result adds `truncated: true` (step 6); both are omitted otherwise. Computing `successor_status` reads only the successor's state; it does not count as an access. After a fork, `superseded_by` names the winning successor; the other successor stays active and is returned as an ordinary result. Entity results add `relations: [{ "id": "<relation id>", "predicate": "...", "object": { "id": "...", "type": "entity", "preview": "<about the first 100 bytes>" } }]` when there is at least one visible relation.

**Response (summary_only):**
```json
{
  "results": [
    {
      "id": "01953a2b-...",
      "type": "semantic",
      "preview": "User prefers Rust over Go for systems programming",
      "score": 0.034
    }
  ],
  "total_matched": 12,
  "token_estimate": 120
}
```

**Explain (`explain: true`, query mode).** Each result gets `explain: { vector_rank, vector_distance, fts_rank, term_rank, rrf, effective_confidence, score }`: 1-based positions in each channel's raw candidate list, which counts every candidate the channel returned, including hidden ones (omitted if the channel did not return it; expanded neighbours have no ranks or `rrf`). The response gets `explain: { excluded, hidden_candidates }`. `excluded` lists candidates that were not returned, by ID with a reason: `forgotten`, `superseded`, `below_min_similarity`, `scope_filter`, `type_filter`, `date_filter`, `metadata_filter`, `min_confidence` (in candidate order: RRF descending, then ID), then `max_results` or `token_budget` (in rank order; packing stops at the first that doesn't fit). Its size is bounded by the candidates: at most 2 × max(3 × max_results, retrieval.candidate_limit) + 30 expanded neighbours (130 at the defaults). Only candidates visible to the caller's group are named; the rest are counted in `hidden_candidates`. Explain never includes content and is not counted in the token budget, so it explains the same cut a normal read makes. It is local only: nothing is logged or replicated. `loci search --explain` prints the same.

**Progressive disclosure workflow (taught by the server instructions):**
1. `recall_memory(query: "...", summary_only: true, max_results: 10)` → scan index
2. Agent selects relevant IDs from summaries
3. `recall_memory(ids: ["id1", "id2"])` → hydrate full content for selected memories

---

### `list_memories`

Browse memories deterministically, without a query and without the embedding model.

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `group` | string | no | `storage.default_group` | Caller's group: group-scoped memories of other groups are never listed, even when nothing else matches |
| `type` | enum | no | — | Memory type |
| `scope` | enum | no | — | `global` or `group` |
| `state` | string | no | `active` | `active`, `superseded`, `forgotten` or `any` |
| `created_after` / `created_before` | string | no | — | ISO 8601; after is inclusive, before exclusive; compared on the derived UTC key, so offsets don't matter. The agent resolves phrases like "last week" into dates. |
| `event_after` / `event_before` | string | no | — | Same, on `metadata.event_at`; memories without a parseable `event_at` don't match |
| `source` | string | no | — | Exact `metadata.source` |
| `tags` / `aliases` | string[] | no | — | Matches if `metadata.tags` / `metadata.aliases` (an array) contains any of them |
| `limit` | integer | no | 20 | Page size, clamped to 1–100 |
| `cursor` | string | no | — | `next_cursor` from the previous page |
| `about` | string[] | no | — | Only memories linked to these entities (union), re-resolved on every page, so it pages a live set |

Ordered by creation time (the derived UTC key) descending, then ID descending, with keyset pagination: the cursor encodes the last row's `(created_utc, id)` and a fingerprint of the filters, and a cursor reused with different filters is rejected. Keyset paging never drifts like an offset would, but it is not a frozen snapshot: a row inserted later that sorts after the cursor (for example a backdated import) appears on a later page; rows sorting before it don't. There are no duplicates or skips. Listing does not count as an access. Ordering and paging use the `created_utc` index; the `source`, `tags`, `aliases` and `event_*` filters are evaluated per row (JSON functions), which is fine at personal scale. Response: `{ "items": [{ id, type, state, scope, preview, created_at, source?, event_at?, superseded_by? }], "next_cursor"? }`. `loci list` is the CLI equivalent.

### `consolidate_memories`

Commit a summary or lesson the agent wrote from existing memories. Loci writes no text itself.

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `source_ids` | string[] | yes | — | The memories it is derived from: 1–50, no duplicates |
| `content` | string | yes | — | The text the agent wrote |
| `type` | enum | yes | — | Type of the new memory |
| `group` | string | no | `storage.default_group` | Caller's group; every source must be visible to it |
| `confidence` | float | no | 1.0 | Initial confidence |
| `metadata` | object | no | — | As for `store_memory`; `derived_from` must not be supplied |
| `supersede_sources` | boolean | no | false | Supersede every source with the new memory |

Empty, duplicate or over-long source lists, an empty `content` and a supplied `derived_from` are rejected before embedding or opening a transaction. Then, in one transaction, every source is re-checked: it must exist, be active, and be visible to the caller's group (a source hidden from the caller is reported as not found). The new memory is inserted with dedup disabled, with `metadata.derived_from` set to `source_ids` (immutable, like any metadata). Its scope is the narrowest of the sources': if any source is group-scoped, the result is group-scoped in the caller's group, so a group-scoped source never yields a global memory. With `supersede_sources`, each source is superseded through the same validated path as `store_memory`'s `supersedes`, and the union of the sources' structural edges and `about` links is carried to the new memory as in `store_memory` (de-duplicated; an edge between two sources is dropped rather than turned into a self-edge; a link from one source to another is dropped). Any failure rolls back everything. Replication: one `memory.put`, plus one `memory.supersede` per superseded source and the carried relation ops. Response: `{ id, type, scope, derived_from, superseded, carried }` (`carried` only with `supersede_sources`). `loci compact --candidates` prints, as JSON, the bundles `loci compact` would act on (old episodic weeks and recurring clusters, with each member's full content, scope and group) for an agent to consolidate. A promotion cluster can mix groups, so split it by `source_group` first (global members fit any group). The concatenate/promote path stays the default.

### `split_memory`

Split one long memory into atoms the agent wrote (since 0.13.0). Loci writes no text itself.

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `source_id` | string | yes | — | The active memory to split; not an entity or catalog row |
| `atoms` | object[] | yes | — | 2–12 of `{content, type, about?, metadata?}`; `type` is episodic, semantic or procedural; `about` takes entity IDs, names or aliases |
| `group` | string | no | `storage.default_group` | Caller's group; the source must be visible to it |

Fewer than 2 or more than 12 atoms, empty or repeated content, an entity atom and a supplied `split_from`, `derived_from` or `catalog` are rejected before embedding. Then, in one transaction: the source is re-checked (exists, visible, active, not an entity; an isolated caller splits only its own group's memories); each atom is stored, never deduplicated, with the source's scope, group and confidence, `metadata.split_from` = the source, and the source's `source` and `event_at` unless the atom sets its own (`created_at` is the split's time: an atom is a new memory, `event_at` says when it happened); each atom's `about` entities are linked; every link of the source that no atom names is linked to the first atom, links to entities the caller can't see included, so no group loses a link (visible ones are named in `carried_links`, the rest counted in `hidden_links`); and the source is superseded by the first atom. Hydrating the source by ID still returns its full text. Response: `{source, superseded_by, atoms: [{id, type, about, too_long?}], carried_links, hidden_links?}`.

A later version of an atom stays an atom: a supersede or `keep_history` re-file inherits the target's `split_from`, and a caller may repeat that value but not change or invent it. Review queues: `orphaned` treats a source link as carried when the current version of any of its atoms holds it, atoms of atoms included (a split atom split again); `duplicates` never pairs atoms of one split; `recurring` skips the edge from a source to its first atom, so splitting a procedure doesn't count as learning it again. Limits: atoms take the source's confidence but start a fresh decay clock (a new memory, like any store); a later correction that makes two atoms of one split say the same thing is not flagged by `duplicates`; a pin on the source follows only the first atom; the source names only the first atom as its successor (the others are found by `split_from`); a concurrent supersede of the source on another machine forks as any supersede does, leaving both successors active. Replication uses ordinary `memory.put`, `relation.put` and `memory.supersede` ops, so a replica on 0.12 or older applies a split, but its `orphaned` queue doesn't know atoms and proposes linking the first atom to every link the others hold; upgrade every replica before splitting at scale.

Atoms exist because length costs retrieval: on the author's store (2026-12-16, 120 judged prompts) strict fused push reached 33 of 99 helpful memories of 400–1,000 characters but 4 of 35 of 1,000–2,000, while memories under 400 characters were rarely helpful (2%). Guidance in the server instructions: one claim of about 300–800 characters, entities as `about` links rather than descriptions, where and when in `source`/`event_at`, no workflow state that git or a tracker holds, and a session as one or two sentences of outcome. `store_memory` returns `too_long: {chars, limit, hint}` above 900 characters (entities excepted).

### `memory_context`

A bounded working-set block for session start. A read that changes nothing and needs no embedding model.

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `group` | string | no | `storage.default_group` | Caller's group |
| `budget` | integer | no | 2000 | Token budget (serialized bytes / 4 per entry) |
| `cwd` | string | no | — | Caller's working directory; with it the block starts with the map |

**Map:** anchors for `cwd` come from `[map.anchors]` prefixes and, with `map.anchor_from_git`, the checkout's repository entity and entities whose path entries contain the directory; deepest first (config before git at equal depth, then ID), at most 3; `[]` suppresses everything at or above its depth. For each anchor: kind and linked count, memberships, the owner chain (owner, then each owner's owner or first membership, at most 5 hops; `conflict`/`cycle` noted), contained entities grouped by owner (3 per branch, 9 in all), uses (direct and via contained entities) and calls (5 each). The map takes at most `map.share` of the budget, measured as JSON here and as rendered text in the hook; truncation drops calls, uses, extra contents, then anchors from the last. Memories linked to an anchor rank first in `top`. Empty containers are not charged, and `token_estimate` covers the whole charged payload. Map entities are never recorded as pushed.

**Pins** are a local list of memory IDs (`loci pin add <id>`, `loci pin rm <id>`, `loci pin ls`; never replicated). A pin *resolves* by following `superseded_by` to the current active memory, so a pin keeps pointing at the latest version after supersessions; it is *broken* if the chain reaches a missing or forgotten memory, loops, or exceeds 64 links, and broken pins are listed, never shown as content.

**Block:** first the resolved pins visible to the caller's group (a pin never shows another group's group-scoped memory), in pin order, each with `pinned_as` when it resolved through a chain; then the top active semantic and procedural memories visible to the group, those whose `source_group` is the caller's group first (since 0.9.0; recent global memories of other projects otherwise fill every block), then by effective confidence (ties to the higher, newer ID), excluding the pinned ones. An entry that would exceed the budget is skipped and counted in `omitted` (pinned ones too), and smaller later entries may still fit; once less than the smallest possible entry is left, the remaining candidates are counted without being serialized. Broken pins on memories hidden from the caller's group are counted in `hidden_broken_pins`, not named. Response: `{ pinned: [{ id, type, content, effective_confidence, pinned_as? }], map: [...], top: [...], broken_pins?: [...], token_estimate, omitted }`. `loci context [--group G] [--budget N] [--json]` prints the same.

**Cleanup exemption:** `loci cleanup` never deletes a pinned memory or the active memory a pin resolves to (a pin to A that resolves to C exempts C too), because a no-touch context read never refreshes them.

### `forget_memory`

Mark a memory as superseded or delete it.

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `memory_id` | string | yes | — | ID of memory to forget |
| `reason` | string | no | — | Why this memory is being forgotten |
| `hard_delete` | boolean | no | false | Permanently delete instead of soft-supersede |

**Behavior:** fails if the memory does not exist. Each mode runs in one transaction.
- Default (soft): set `superseded_by` to `"forgotten"` and bump `updated_at`, write a `delete` audit entry with the reason, record a soft tombstone and emit a `memory.forget` op (`hard: false`). Relations stay in place.
- Hard delete: remove from `memories`, `memories_fts` and `memories_vec`; `entity_relations` rows go by foreign-key cascade. Write a `delete` audit entry, record a hard tombstone, scrub the memory's content from `op_log`, and emit a `memory.forget` op (`hard: true`).
- The op never carries the reason; the reason stays in the local `memory_log`.

**Response:** `{ "id": "...", "hard_deleted": false }`

---

### `memory_stats`

Return statistics about the memory store.

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `group` | string | no | — | Restrict counts to memories whose `source_group` is this group, plus all global-scope memories |

**Response:**
```json
{
  "total_memories": 342,
  "active_memories": 298,
  "superseded_memories": 44,
  "by_type": {
    "episodic": 180,
    "semantic": 98,
    "procedural": 28,
    "entity": 36
  },
  "by_scope": {
    "global": 230,
    "group": 112
  },
  "entity_relations": 48,
  "db_size_bytes": 2457600,
  "oldest_memory": "2026-01-15T...",
  "newest_memory": "2026-02-21T...",
  "sync": {
    "machine_id": "0195...",
    "remotes": [
      { "remote": "devspace", "last_sync_at": "2026-02-21T...", "last_op_id": "0195..." }
    ],
    "pending_local_ops": 3,
    "deferred_ops": 0,
    "unresolved_forks": [
      { "old_id": "...", "winner_id": "...", "other_id": "..." }
    ]
  }
}
```

- `superseded_memories` includes forgotten ones. `by_type` and `by_scope` count every row in the filter, active or not (they sum to `total_memories`).
- `entity_relations` and the `sync` block are never filtered by `group`. `db_size_bytes` is the size of the main database file. `oldest_memory` / `newest_memory` use `created_at` and are omitted when there are no memories.
- `sync` is the replication status: this database's `machine_id`; per remote, the last sync time and last op read (from `sync_state`); `pending_local_ops` (rows in `op_log` not yet exported); `deferred_ops` (rows in `deferred_ops`); and `unresolved_forks` (rows in `supersede_forks` with `resolved = 0`). `loci stats` prints the same status, without `last_op_id`.

---

### `memory_inspect`

Inspect a specific memory's full details including relations and audit history.

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `memory_id` | string | yes | — | ID of memory to inspect |
| `include_relations` | boolean | no | true | Include entity relationships. Administrative view: every outbound relation, whatever the target's state or scope (unlike recall's filtered previews). |
| `include_log` | boolean | no | false | Include audit log entries (oldest first) |

Fails if the memory does not exist. Inspect does not count as an access (`access_count` is unchanged).

**Response:**
```json
{
  "memory": {
    "id": "...",
    "type": "entity",
    "content": "John Smith is the engineering manager on the platform team",
    "confidence": 0.95,
    "effective_confidence": 0.93,
    "access_count": 12,
    "last_accessed": "2026-02-20T...",
    "created_at": "2026-02-10T...",
    "updated_at": "2026-02-12T...",
    "metadata": { "entity_type": "person", "name": "John Smith" }
  },
  "relations": [
    { "id": "<relation id>", "predicate": "manages", "object": { "id": "...", "type": "entity", "preview": "Platform team" } },
    { "id": "<relation id>", "predicate": "works_at", "object": { "id": "...", "type": "entity", "preview": "Acme Corp" } }
  ],
  "log": [
    { "operation": "create", "created_at": "2026-02-10T..." }
  ]
}
```

`last_accessed`, `superseded_by` and `metadata` are omitted when unset; `relations` is omitted when there are none or `include_relations` is false; `log` is omitted unless `include_log` is true.

The memory also carries `scope` and `source_group`, so an agent can supersede it faithfully. `about` lists its effective links (entity, name, raw relation IDs), under the default group's policy. For an entity, `inbound` lists the structural relations pointing at it and `linked_memories` counts the active visible memories linked to it. `about` rows never appear in `relations`, in recall's relation previews or in expansion.

---

### `store_relation`

Create structural relations between entities, or `about` links from any memory to an entity.

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `subject_id` | string | conditional | — | Subject: an entity, or any memory for `about` |
| `predicate` | string | conditional | — | Relationship type (e.g. `owns`, `part_of`, `uses`); `about` is reserved |
| `object_id` | string | conditional | — | Object entity ID; for `about`, an entity ID, name or alias |
| `relations` | object[] | conditional | — | Batch form, exclusive with the single fields: at most 100 `{subject_id, predicate, object_id}`, one transaction, all or nothing; an error names the failing index (`relations[3]: ...`) |
| `group` | string | no | `storage.default_group` | Caller's group, for the visibility policy |

**Structural relations:** both IDs must be entity memories (their state is not checked). UUID v7 ID, a `relation.put` op in the same transaction, deduplicated on the (subject, predicate, object) triple (an existing triple returns its ID with `deduplicated: true`). No audit log entry.

**`about` links.** The subject must be active and visible; the object resolves to its current entity, and the link is written to it.
- **Pair identity.** The ID is a UUIDv8: the first 16 bytes of `SHA-256(namespace ‖ subject_id ‖ 0x00 ‖ object_id)` with version and variant bits set; the namespace is a frozen 16-byte constant with test vectors. `created_at` is the later of the two endpoints' `created_at`. Equal pairs are byte-identical rows on every machine.
- **The effective pair.** A raw link `D(M, x)` belongs to the pair `(M, lineage(current(x)))`, where the lineage is the entity plus every memory whose chain reaches it (depth 64; more than 256 ancestors is an error). The pair is **rejected** if any of its raw IDs, or the canonical ID of any lineage member, is tombstoned. Every read treats a rejected pair as absent, even when another raw row exists or arrives later.
- **Authoring** returns `existing` for an effective pair and fails with `rejected earlier` for a rejected one. Rejection is permanent across the retained lineage: the only way back is to supersede the memory (a new subject). Hard-forgetting a superseded entity ancestor drops the rejections recorded against it.
- **Replay** (sync, import) stores raw rows as they come: `about` needs a subject of any type and an entity object; endpoints may be superseded or forgotten; a missing endpoint defers. Nothing is forwarded or canonicalized, and the UUIDv8 rule is not enforced on received rows.
- **Replay keeps raw claims by ID.** Received `about` rows deduplicate by relation ID only, never by triple, so every delivery order keeps the same set; structural edges keep the triple dedup.
- **Import deferral.** An imported relation whose endpoint is missing is published once (`relation.put`) and kept in `deferred_ops` under the same envelope, atomically; importing it again reuses that envelope. At the end of every import, and on sync, deferred relations whose endpoints are now present are applied without emitting again. The import summary reports them as deferred.

**Response:** `{ "id": "...", "deduplicated": false, "entity"? }`, or `{ "results": [...] }` for a batch.

---

### `delete_relation`

Delete relations (`loci relation rm <id>` is the CLI equivalent for one ID).

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `id` | string | conditional | — | Relation ID |
| `subject_id`, `object_id` | string | conditional | — | Instead of `id`: an `about` pair, deleted and rejected whether or not a link exists |
| `relations` | object[] | conditional | — | Batch form, exclusive with the single fields: at most 100 items, each `{id}` or `{subject_id, object_id}`; one transaction, all or nothing |
| `group` | string | no | `storage.default_group` | Caller's group, for resolving the pair's object |

**Structural relation by ID:** in one transaction, delete the row, write the `rel:<id>` hard tombstone and emit `relation.delete`; an unknown ID is an error. The tombstone is honoured wherever a relation can be inserted under an explicit ID. Limitation: two machines that independently create the same structural triple each keep their own copy, which must be deleted on its machine.

**`about` pair (or an `about` row by ID):** takes raw IDs and needs no active endpoint. If the object resolves, its current entity's canonical ID is tombstoned (even with no row) and every raw row of the effective pair is deleted; if it doesn't (forgotten, broken chain, or a raw ID that has not arrived yet), the raw pair `D(M, E)` alone. An unresolved name is an error. One `relation.delete` per tombstoned ID. A received `relation.delete` records `rel:<id>` and deletes that raw ID only; effective rejection is computed by the read layer.

**Response:** `{ "deleted": true, "ids": [...], "id"?, "rejected_about"? }`, or `{ "results": [...] }` for a batch.

---

### `memory_review`

Read-only maintenance queues; fixes go through the ordinary write tools, and a fixed or rejected item leaves its queue on the next call, so an agent session can stop and resume anywhere.

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `queue` | string | no | — | `structure`, `unlinked`, `mentions`, `orphaned`, `duplicates`, `misfiled` or `recurring`. Without it: counts per queue (errors, warnings, to do), `structure_clean` and the effective policy |
| `cursor` | string | no | — | `next_cursor` from the previous page; bound to the queue and policy |
| `group` | string | no | `storage.default_group` | Caller's group |

A page is at most 16 KiB serialized, envelope and cursor included; a lone item too large for a page shrinks to a pointer (details omitted, `memory_inspect` the ID), so a cursor always advances. Each item has a `kind`, a `severity`, the raw ID, `created_at`, a 400-character preview, the fields needed to supersede faithfully (type, scope, source group, metadata; metadata over 2 KiB is replaced by `metadata_omitted`, read it with `memory_inspect`) and kind-specific `details` with a suggested fix. Items are ordered by `(created_at, kind, id)` and cursors are keyset on that triple. Memories of isolated groups other than the caller's never appear.

| Queue | Items |
|---|---|
| `structure` | Errors: `unnamed_entity`, `missing_kind`, `unknown_kind`, `duplicate_name` (two active entities share a normalized name or alias; one item per name), `owner_cycle`, `membership_cycle`, `stale_edge` (a structural edge on a superseded or forgotten endpoint, with the suggested replacement and whether it exists, so create-before-delete resumes). Warnings: `service_without_owner`, `several_owners` (a shared repo may have several maintainers). Catalog: errors `malformed_catalog`, `catalog_row_scope`, `duplicate_catalog_key` (a fork; the next seed merges it); warnings `source_missing`, `many_versions` (over 200), `path_repo_unresolved`, `anchor_unresolved` (a `[map.anchors]` handle, checked from config). Owners are `owns`/`owns_service` subjects and `owned_by` objects; `part_of` is membership (placement), never ownership. |
| `unlinked` | An active fact or procedure with no effective link, with `suggested_about` (name mentions, then provenance: tags equal to a name or alias, and `<repo>/<path>` or GitHub URLs in `metadata.source` or content, the deepest path entity first); done once every entity it names is linked or rejected |
| `mentions` | One item per entity that linked memories name (a whole-word match of its name or an alias of at least 4 characters; `map.link_allow` admits shorter, `map.link_deny` never matches) without a pair (neither linked nor rejected), most memories first: `details` holds `entity`, `name`, `memories` (the count) and `listed` (up to 20 of them, newest first, with previews). Person entities, the configured `[map.anchors]`, orgs with orgs below them and the org-tree ancestors (owners, `part_of` parents) of a memory's linked entities are never suggested. Provenance matches (tags, paths) are left to `suggested_about` and `unlinked`. Since 0.11.0; before, one item per memory |
| `orphaned` | An effective link on a superseded memory whose terminal active successor has neither that link nor its rejection, and that no version in between linked or rejected; one item per pair. Supersessions carry links since 0.10.3, so these mostly come from older data |
| `duplicates` | Active same-type pairs (entities excepted; `structure` checks their names) with cosine ≥ `retrieval.similar_threshold` or a lexical score ≥ `retrieval.similar_lexical_score` (as for `similar`), each pair once under its newer member with `other`, `similarity`, `lexical` and `via`, most similar first (`created_at` is empty: the order is by similarity). A consolidation and its own `derived_from` sources are not a pair. Fix: `consolidate_memories` with both IDs and `supersede_sources: true` when they say the same thing |
| `misfiled` | An active group-scoped memory in group G whose linked entities point at one other group H: at least one linked entity has at least `review.misfiled_min_linked` (5) active group-scoped linked memories with at least `review.misfiled_share` (0.8) of them in H, and every other linked entity agrees or has too few to say (one that points at G, elsewhere or nowhere clear rules it out). Global memories and other isolated groups' memories don't vote, so an isolated group is never suggested, and a memory in an isolated group is never suggested for moving out of it. `details` holds `group`, `suggested_group` and the voting entities. Fix: `store_memory` with `supersedes`, the same content and type, `group: H` and `keep_history: true`. Nothing moves automatically |
| `recurring` | An active procedural memory with at least `review.recurring_min_versions` (4) distinct earlier versions: supersession predecessors and `metadata.derived_from` sources, followed back transitively, each distinct text counted once (a `keep_history` re-file is not a new lesson). `details`: `versions` and the hint "re-learned N times; consider enforcing it outside memory (config, hook, guard)". Informational |
| `long` | Active non-entity memories over 900 characters, most in demand first (push count plus access count; `created_at` is empty: the order is by demand, so reads by other sessions between pages can move an item across the cursor). `details`: `chars`, `limit`, `pushes`, `accesses` and a fix: `split_memory`, or for an episode, a one- or two-sentence `store_memory` supersede. Informational |

`loci review [queue] [--cursor C] [--json]` prints the same pages. `loci doctor` prints the counts and the policy, and exits non-zero when `structure` has errors. Supersession forks are not a queue; `memory_stats` reports them. `duplicates` and `mentions` order items by similarity or count, not by time, so a fix made between two pages can move an item past the cursor: it is skipped or repeated once, and the next pass from the start picks it up.

---

## Embedding Engine

### Model

| Property | Value |
|----------|-------|
| Model | `all-MiniLM-L6-v2` (ONNX format) |
| Dimensions | 384 |
| Runtime | `ort` crate (ONNX Runtime Rust bindings) |
| Model location | `<embedding.cache_dir>/model.onnx` (default `~/.loci/models/model.onnx`) |
| Model size | ~90 MB |
| Tokenizer | HuggingFace `tokenizer.json`, next to the model; inputs truncated to 256 tokens |
| Output | Mean-pooled, L2-normalized 384-dim vector |

### Behavior

- The model and tokenizer are downloaded explicitly with `loci model download` (from the `sentence-transformers/all-MiniLM-L6-v2` HuggingFace repo) and cached in `embedding.cache_dir`. Commands that need embeddings (hybrid `search`, `compact`, `import`, `re-embed`, and `sync` when a remote memory has to be inserted) fail with a hint if the files are missing. `serve` starts anyway and loads the model lazily, so its store and hybrid recall report "model unavailable" until the files exist. `loci model status` reports their state.
- All embedding happens locally — no network calls
- Batch embedding is used by `loci re-embed` (batches of 32)
- The model in use is recorded in `schema_meta.embedding_model`. `loci serve` logs a warning and `loci doctor` reports a mismatch when the configured `embedding.model` differs; `loci re-embed` regenerates all active memories' vectors and updates the stored model.
- Only the `local` provider exists. There is no API fallback (Voyage AI, OpenAI); any other `embedding.provider` value is an error.

### Configuration

```toml
[map]
link_allow = []                                 # Entity names under 4 characters that suggested_about may match
link_deny = []                                  # Entity names suggested_about never matches
anchor_from_git = true                          # Anchor on the cwd's repository entity and its path entries
share = 0.4                                     # Most of the session budget the map may take
# [map.anchors]                                 # cwd prefix -> entity handles; [] suppresses

[embedding]
provider = "local"                              # only "local" is supported
model = "all-MiniLM-L6-v2"
cache_dir = "~/.loci/models"
```

---

## Memory Maintenance

Maintenance only runs when invoked from the CLI. `loci compact` runs two passes in this order: episodic compaction, then episodic-to-semantic promotion. Decay is not a pass: it is computed at read time. `loci compact --dry-run` prints what both passes would do and changes nothing (see below). `loci cleanup [--dry-run]` is a separate command. Nothing is scheduled: `maintenance.enabled` and `maintenance.interval_days` are parsed from the config but no code reads them, so there are no automatic or weekly runs. Run the commands from a timer if periodic maintenance is wanted.

### Confidence Decay

Confidence decays with wall-clock time since a memory was last touched on this machine. Decay is computed when a memory is read and is never written back.

- **Base vs effective:** stored `confidence` is a base value. It is set at creation and raised by a dedup hit on `store_memory` (+0.1, capped at 1.0); nothing else changes it. Effective confidence is derived:
  `effective = confidence * 0.5 ^ (age_days / half_life_days)`
- **Age:** `now - max(last_accessed or created_at, decay_epoch)`, in fractional days, never negative (a future timestamp from clock skew never raises confidence above base).
  - `last_accessed` is the last local touch: a recall returning the memory, a dedup hit on `store_memory`, or its arrival through `loci import` or sync apply. So a memory created long ago elsewhere doesn't arrive pre-aged.
  - `decay_epoch` is set by the v5 migration on databases that already held memories, because their stored confidences already include the old per-run decay. Age is never charged twice.
- **Half-lives:** `maintenance.episodic_half_life_days` (95) for episodic, `maintenance.semantic_half_life_days` (480) for semantic, procedural and entity. The defaults match the old weekly per-run factors (0.95 / 0.99 per week). Both must be finite and > 0; anything else is a config error naming the key. The old `episodic_decay_factor` / `semantic_decay_factor` keys are ignored with a deprecation warning.
- **Unreadable timestamps:** a row whose timestamp doesn't parse is treated as undecayed for ranking (a warning is logged) and is never a cleanup candidate.
- **Where it is used:** recall's `min_confidence` filter, the `effective_confidence` field in recall and `memory_inspect`, and `loci cleanup`.
- **Local:** decay, `last_accessed` and `decay_epoch` are not replicated (see [Sync Between Machines](#sync-between-machines)). Two machines with the same memory and the same last touch compute the same value at the same instant, whatever their maintenance cadence.

### Compaction

Consolidate old episodic memories into roll-up memories.

- **Trigger:** `loci compact`
- **Criteria:** Active episodic memories created more than `maintenance.compaction_age_days` (30) days ago, grouped by `source_group` and calendar week (SQLite `strftime('%Y-W%W')`, weeks starting Monday), at least `maintenance.compaction_min_group_size` (5) per group. Scope is not part of the grouping; the summary takes the scope of the group's first member.
- **Process:**
  1. Group qualifying episodic memories by week and source_group
  2. Concatenate content (separated by `\n---\n`, truncated to 4,000 characters) to form the summary. There is no LLM step.
  3. In one transaction: create a new episodic memory with `metadata.summary: true` and confidence 1.0 (similarity dedup is off, so the summary is always a new memory and can never be one of its own originals), then mark each original as superseded by it and bump its `updated_at`. Each original must still be active; if one was forgotten or superseded after selection, that group is skipped (and retried next run) and compaction continues with the other groups.
  4. Log a `compact` audit entry on the summary
- **Replication:** a `memory.put` for the summary plus one `memory.supersede` per original
- **Order:** groups are processed by source group (ungrouped first), then week; members oldest first.

### Dry run (`loci compact --dry-run`)

Selection is a read-only step shared by the real run and the preview; a real run always selects afresh and never trusts an earlier preview. The dry run prints, in a stable order:

- **Compaction:** each group (source group and week), the IDs that would be superseded, and the summary content that would be created.
- **Promotion:** each cluster, its members, the member whose content would be copied, and whether it would create a new semantic memory or update an existing one through the dedup gate (it embeds the content to check, but stores nothing).

It writes no rows and emits no ops (opening a database that is not yet initialized or on an older schema still applies migrations first, as every command does). It is a **snapshot** of each pass against the current database: promotion is previewed without the summaries compaction would create first, so a full run may differ. Within the promotion pass it does model a later cluster deduplicating into the semantic memory an earlier cluster would create ("would update the semantic memory created by cluster N").

### Episodic-to-Semantic Promotion

Copy facts that recur across episodic memories into semantic memory.

- **Trigger:** `loci compact`, after compaction
- **Criteria:** Among all active episodic memories (any age), a cluster of at least `maintenance.promotion_threshold` (3) active episodic memories within cosine similarity ≥ `maintenance.promotion_similarity` (0.88) of a seed memory, searched among its 50 nearest vectors
- **Process:**
  1. Identify clusters of similar episodic content: seeds are visited in ID order (creation order), each memory joins at most one cluster per run, and **a cluster holds only memories with the seed's `source_group`** (NULL matching NULL). All clusters are selected before any is promoted.
  2. Copy the content of the cluster's most-accessed member verbatim (ties go to the lowest ID, which is the oldest; there is no distillation step) into a new semantic memory: the cluster's `source_group`, global scope unless a member is group-scoped, confidence 1.0, `metadata.promoted_from: "episodic"`. It goes through the normal write path with `promotion_similarity` as the dedup threshold, **restricted to active semantic memories with the same `source_group` and scope**, so a foreign or global memory never absorbs it; if a similar one exists, that one gets the dedup bump instead, which is also what keeps repeated runs from creating duplicates. The dry run applies the same restriction. Isolation is judged at read time from `source_group`, so promotion needs no agreement on `isolated_groups` between machines.
  3. Do NOT supersede the episodic memories (they retain event context)
  4. For a newly created memory, log a `compact` audit entry with `details.action = "promote"`
- **Replication:** a new semantic memory replicates as a normal `memory.put`; a dedup bump emits nothing

### Cleanup

`loci cleanup [--dry-run]`

- **Candidates:** Active memories with no local touch for `maintenance.cleanup_no_access_days` (90) days (`last_accessed` older than that, or never touched and created before then; a SQL prefilter) whose *effective* confidence is below `maintenance.cleanup_confidence_floor` (0.05). Rows whose timestamps don't parse are never candidates; they are reported as skipped. Pinned memories, and the active memory each pin resolves to, are never candidates (see `memory_context`).
- `--dry-run` lists the candidates (ID, type, effective and stored confidence, preview) and the skipped IDs, and changes nothing
- Without it, each candidate is hard-deleted: memory, FTS and vector rows, relations by cascade, plus a `delete` audit entry (`reason: "cleanup"`), a local hard tombstone and an op-log scrub. No `memory.forget` op is emitted, because cleanup depends on local decay and access times.
- Cleanup is manual (via CLI command), never automatic
- Audit log retains deletion records

---

## Sync Between Machines

One user, several machines, one set of memories. Each machine keeps its own `memory.db` and works offline. `loci sync <dir>` exchanges **operations** through a directory that any file-copying tool can carry (rsync, unison; not git, whose history would keep hard-deleted content). Full specification: [`docs/sync.md`](docs/sync.md).

- **Identity:** memory and relation IDs (UUID v7) are preserved across machines. Each database has a stable `machine_id` (v3 migration, overridable with `[sync] machine_id`).
- **Op log:** every replicated local change appends an op to `op_log` in the same transaction as the change (dedup bumps, access tracking and cleanup emit none; decay writes nothing): `memory.put`, `memory.supersede`, `memory.forget` (soft or hard, ID only), `relation.put`, `relation.delete` (from `delete_relation`). `noop` (a scrubbed put) is also part of the v1 format.
- **Files:** `loci sync` applies the other machines' `<machine_id>.jsonl` files first, then rewrites scrubbed lines in its own file, then appends its new ops to `<dir>/<machine_id>.jsonl`. A machine only writes its own file, so there are no write conflicts. A lock file keeps two syncs on one machine apart. Sync files are owner-only (0600; directories Loci creates are 0700).
- **Applying:** remote ops apply in `(ts, op_id)` order in one transaction, idempotently (`applied_ops`), with per-remote byte cursors (`sync_state`). Applying never emits ops and never runs similarity dedup. Ops whose dependency is missing wait in `deferred_ops`.
- **Conflicts:** a delete (tombstone) beats everything for its ID. Two machines superseding the same memory differently is a fork: both successors stay active, `superseded_by` points at the earliest op on every machine (`supersessions`), and the fork is recorded in `supersede_forks` and shown in `memory_stats`.
- **Not replicated:** `access_count`, `last_accessed` (including the arrival time set on import or apply), confidence decay, `decay_epoch`, cleanup, soft-forget reasons, pins and `loci reset`. Confidence replicates only as its value at creation. Compaction and promotion replicate as the ordinary ops they consist of.
- **Hard deletes** remove content everywhere Loci controls: the forget op carries only the ID, `op_log` rows are scrubbed, exported lines are overwritten in place with same-length `noop`s, and `secure_delete` is on.
- **First sync** on a database with pre-sync data backfills ops for it once (`schema_meta.sync_backfill`).
- **`about` links** travel as ordinary `relation.put` and `relation.delete` ops with unchanged bodies; replay accepts any memory as an `about` subject. Rejection converges in every delivery order because a tombstone wins for its ID and reads apply the effective-pair rule.
- `sync` is deliberately not an MCP tool; run it from a timer.

---

## Configuration

### Config File: `~/.loci/config.toml`

```toml
[server]
transport = "stdio"                             # "stdio" | "http" (Streamable HTTP at /mcp)
log_level = "info"                              # "error" | "warn" | "info" | "debug" | "trace"
host = "127.0.0.1"                              # HTTP bind address
port = 8080                                     # HTTP port
allowed_ips = ["127.0.0.0/8", "::1/128"]        # HTTP: client IP ranges (CIDR or single address); peers outside get 403
# token = "..."                                 # HTTP: required `Authorization: Bearer`; LOCI_TOKEN overrides; 401 without
# remote = "http://host:8080"                   # Client: `loci hook` calls this server's /hook/<event> (sends the token); LOCI_REMOTE overrides

[storage]
db_path = "~/.loci/memory.db"
default_group = "default"
group_from_git = false                          # Group = the cwd's git repository name (a linked worktree counts as its main repository)
group_visibility = "wall"                       # "wall": group-scoped memories stay in their group; "rank": groups only rank
isolated_groups = []                            # Groups that stay walled in "rank" mode, both directions

[storage.group_paths]                           # cwd prefix -> group; the longest match wins and beats group_from_git
# "~/work/acme" = "acme"

[embedding]
provider = "local"                              # Only "local" is supported
model = "all-MiniLM-L6-v2"
cache_dir = "~/.loci/models"

[retrieval]
default_max_results = 5
preload_token_budget = 2000                     # Not read by any code yet
recall_token_budget = 4000                      # Default recall_memory token_budget
rrf_k = 60                                      # RRF constant
dedup_threshold = 0.92                          # Cosine similarity for dedup gate
relation_preview_limit = 10                     # Max relation previews per entity result in recall
confidence_weight = 0.5                         # Ranking weight of effective confidence, [0, 1]
candidate_limit = 50                            # Min candidates per channel before filtering
similar_threshold = 0.80                        # store_memory reports cosine in [this, dedup_threshold) as `similar`
similar_lexical_score = 0.4                     # ...and lexical scores >= this (shared rare words and word pairs); 0 = off
min_similarity = 0.3                            # Query relevance floor for results no keyword matched, [0, 1]; 0 = off


[review]
misfiled_min_linked = 5                         # misfiled queue: an entity votes with this many group-scoped linked memories...
misfiled_share = 0.8                            # ...and this share of them in one group, (0.5, 1]
recurring_min_versions = 4                      # recurring queue: procedures with this many earlier versions

[maintenance]
enabled = false                                 # Not read by any code (no automatic runs)
interval_days = 7                               # Not read by any code
episodic_half_life_days = 95                    # Wall-clock half-life of episodic confidence
semantic_half_life_days = 480                   # Semantic, procedural and entity
compaction_age_days = 30
compaction_min_group_size = 5
promotion_threshold = 3                         # Episodic occurrences before promoting to semantic
promotion_similarity = 0.88
cleanup_confidence_floor = 0.05                 # Applied to effective confidence
cleanup_no_access_days = 90

[push]
max_results = 5                                 # Memories pushed per prompt, 1-20
token_budget = 600                              # Estimated tokens per prompt push
session_budget = 1500                           # Estimated tokens for the session-start block
min_words = 3                                   # Shorter prompts push nothing
segment_words = 3                               # Shorter sentence fragments merge into a neighbour, 1-64
min_similarity = 0.4                            # Relevance floor for pushed memories, [0, 1]
min_standout = 0.05                             # A segment's best match must beat its neighbours' median by this
margin = 0.1                                    # Only memories within this of a segment's best qualify
hub_weight = 1.0                                # Hubness penalty weight, [0, 2]; 0 = off
hub_penalty = 0.01                              # Per earlier push nobody opened (up to 10)
max_segments = 8                                # Sentence segments embedded per prompt, 1-32
mode = "legacy"                                 # Ranking rules: "legacy" or "fused" (a cosine needs a second signal)
strong_similarity = 0.55                        # Fused: a cosine that qualifies on its own
fused_similarity = 0.35                         # Fused: cosine floor when a rare term or named entity backs the match
rare_share = 0.02                               # Fused: a prompt term is rare in at most this share of active memories
entity_kinds = ["service", "repo", "product"]   # Fused: entity kinds whose mention anchors a push
entity_results = 1                              # Fused: memories pushed per named entity (0-5)
gate_words = 6                                  # Fused: shorter prompts load the model only with a rare term or entity
episodic = "double"                             # Fused: episodes need "backed" (one signal), "double" (both) or "never"

[sync]
# dir = "~/loci-sync"                           # Default directory for `loci sync`
# machine_id = "laptop"                         # Optional override; letters, digits, '-', '_', '.'
```

Every key is optional; a missing file means all defaults. The config file is always `~/.loci/config.toml`.

**Group from the working directory (since 0.9.0).** Unless `LOCI_GROUP` is set, the group comes from the working directory. Both it and each `storage.group_paths` prefix (`~` expanded) are resolved first: symlinks and `..` through the filesystem when the path exists, `.` and `..` lexically when it doesn't, so a symlinked spelling and its target select the same group. Then the longest prefix that contains it (whole path components) wins; else, with `storage.group_from_git`, the git repository's name: the directory holding a `.git` directory; for a `.git` file, a linked worktree (its gitdir has a `commondir`) names the shared repository — `<repo>` for `<repo>/.git`, the checkout named by `core.worktree` for a submodule's git directory, `<name>` for a bare `<name>.git` or `<name>` — while a submodule or separate git dir without `commondir` names its own checkout; inside a bare repository, its name. A gitfile whose target isn't a git directory names nothing. Else `default_group`. Every command applies it to its own working directory, except `serve --transport http` (one server for many directories) and `loci hook`, which uses the `cwd` field of the hook input (Claude Code sends it; the opencode and pi adapters send the project directory), falling back to its own working directory. An explicit `group` parameter or `--group` still wins. The stdio MCP server, which Claude Code, opencode and pi start in the project directory, therefore stores and reads in the same group the hooks push from. Empty `group_paths` keys or values are rejected at load.

### Environment Variables

| Variable | Purpose | Overrides |
|----------|---------|-----------|
| `LOCI_DB` | Database path | `storage.db_path` |
| `LOCI_GROUP` | Current group/project context; when set, the working directory never picks the group | `storage.default_group` |
| `LOCI_LOG_LEVEL` | Log verbosity | `server.log_level` |

---

## Client Integration

### Claude Code

**.mcp.json (project-level or global):**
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

### Push and pull: equally supported

Loci reaches agents two ways, and supports both for Claude Code, opencode and pi (setup: `examples/README.md`):

- **Pull:** the MCP tools, with the workflow guide in the server instructions (below). It carries mid-task lookups and workers without prompt hooks. Alone, it fails quietly whenever the model assumes it knows enough: in one harness's month of logs (175 interactive sessions), 44% never called a memory tool despite instructions to.
- **Push:** client hooks call `loci hook <event>`, which injects memories without the model asking. Alone, it pays a relevance tax (a third of injected bytes were irrelevant in that sample) and misses mid-task needs.

`loci hook` reads the hook's JSON (stdin, or `--input` for clients whose exec can't pass stdin) and prints Claude Code hook output (`--format claude`, the default) or `{"context", "ids", "guide"?}` (`--format json`, for adapters). Events:

| Event | Injects |
|---|---|
| `session-start` | The working-set block within `push.session_budget`: pinned memories in full, then the top semantic and procedural memories as pointers, leaving out any already pushed in the session. Since 0.9.0 the pointers are budgeted at their preview size (160 bytes), not their full content, so about 20 fit instead of a handful, and copies with the same preview appear once. The group comes from the input's `cwd` (see Configuration). |
| `prompt` | Up to `push.max_results` memories relevant to the prompt, within `push.token_budget`, as pointers: `[type, date] 160-character preview (id)`, under a header telling the agent to hydrate before relying on one, since they can be stale. |
| `subagent-start` | The session block, plus memories relevant to the subagent's task when the input carries one (Claude Code's SubagentStart doesn't, so there task lookups are pulls). A subagent has its own novelty (`session_id/agent_id`), since it doesn't see what its parent was given. |
| (any, `--guide`) | Also the server instructions (a separate `guide` field in JSON, nothing recorded), for clients that don't show them (pi). Adapters send `session_start: true` with a session's first `prompt` to get the session block in the same call. |
| `stop` | After tool failures since the last Loci store (from Claude Code's transcript, or `failures` from an adapter), once per new failure count: a request to store a procedural lesson (Claude Code `decision: block`; JSON `{"block", "reason"}`). Writes lag reads without a nudge. |

Precision rules (since 0.8.2). A push works from the user's own words. A message containing a recognised agent or system tag (`<agent-message>`, `<system-reminder>`, `<task-notification>`, `<hc>` and similar, matched exactly, so `<hcl>` isn't one) pushes nothing: that is a marker of harness delivery, not proof of it, so a user who quotes such a tag loses the prompt push too (pull still works, and a session's first message still gets its session block). Otherwise fenced code (a fence closes only with the same marker, at least as long), quoted lines (`>`), indented blocks and log-like lines (fewer than half letters) are removed first; a prompt that is only a paste therefore pushes nothing, and error identifiers inside a paste don't count as the user's words. What is left pushes nothing if it has fewer than `push.min_words` space-separated words (so languages written without spaces mostly don't push) or only assent words ("ok, sounds good, do it"). Neither check loads the model. The rest is split into segments at sentence ends (`.`, `?`, `!`, and `。？！`) and line breaks, a fragment shorter than `push.segment_words` (default 3, apart from `min_words` so a stricter prompt gate doesn't regroup long prompts) merging into its neighbour; a segment is then cut, with the model's own tokenizer, into windows of at most 48 tokens (about a clause) aligned to its end and to word boundaries, so a trailing ask is neither cut off by the 256-token window nor drowned out by a long run-on lead-in; technical words and identifiers tokenize far denser than prose (120 words of jargon came to 351 tokens, 116 identifiers to 1,219), so a word count can't bound this. Without a tokenizer (no model), segments longer than 120 words are cut by words instead. The cap comes after this: at most `push.max_segments` (default 8) are kept, half from the start and half from the end (`max_segments = 1` keeps the last), so an ask in the middle of a very long text can be lost. All segments are embedded in one batch. Each segment's background is its 10 nearest eligible memories by cosine (keyword channels play no part in it), and it contributes only if its best stands out: at least `push.min_standout` (0.05) above their median, so a flat set of half-matches pushes nothing; with fewer than five neighbours of positive cosine (a tiny store) the test is skipped. The neighbours are then penalized: `push.hub_penalty` (0.01) per earlier push of the memory, in another session, that nobody opened (up to 10), and, relative to each other, for hubness: by how much the mean cosine of a memory's 5 nearest stored memories (over all stored vectors, any state or group; copies at ≥ 0.98 excluded) exceeds the neighbours' median, times `push.hub_weight` (1.0). Long multi-topic memories are close to everything, so they lose; it is relative because stores differ a lot in overall density, and a penalty only, so nothing passes on a bonus. A neighbour qualifies if its raw cosine and its penalized score both reach `push.min_similarity` (0.4) and its score is within `push.margin` (0.1) of the segment's best. Content keyword matches on all of a segment's words qualify too (alias or tag matches alone don't). A memory keeps its best score across segments, and identical copies (the same preview) appear once. The push is the top `push.max_results` of that ranking minus memories already pushed in the session: slots vacated by novelty stay empty. Scoring is a read and runs before the transaction that selects unseen memories and records them. Measured on the `push_noise` eval fixture (a dense store with hub memories, real model; in-sample, written with this change, 11 queries): push precision 1.0 over 8 pushes on 8 answerable queries, including a deploy and a Redis question after a long jargon and identifier lead-in (0.86 before on the first 9 queries), 1 of 3 unanswerable queries pushed (2 of 3 before; the remaining one, a status update naming several topics, is a judgment call), recall 1.0; `coding_agent` and `temporal` are unchanged. On a copy of the author's store (2026-12-09), sample prompts pushed only relevant memories, and a mixed status update and an agent hand-back pushed nothing (before: five unrelated memories each). The hook took about 1.10 s per 1–2 segment prompt there, against 1.06 s before, nearly all of it the cold model load (laptop, 1,527 memories). `LOCI_PUSH_DEBUG=1` prints each segment's candidates and scores to stderr, for tuning. Earlier rules, still in force: Calibration, in-sample: on a copy of the author's 1,357-memory store (2026-12-09), three sample prompts' relevant top results scored 0.56 and 0.65 and their unrelated results 0.33–0.38; the recall floor's broader sample (step 2d) saw unrelated in-domain results up to 0.48. Novelty drops memories already pushed in the session and never backfills with weaker ones; selecting and recording happen in one immediate transaction, so concurrent hooks can't push the same memory twice. Without the embedding model (or with `--lexical`, ~50 ms instead of ~0.8 s cold), push matches any significant prompt word (stopwords and words under three characters dropped) and keeps memories whose words include at least two distinct prompt keywords, or the only one if it is identifier-like (contains a digit, `_` or `-`). A push is not use: it never touches access stats or emits ops. A touching `recall_memory(ids)` that returns a pushed memory marks the latest unopened push of it in the last day as followed up (hydration carries no session, so one open credits one push); `loci hook stats` reports pushed, sessions and that follow-up rate per event: a usage proxy, not precision. `loci eval` also reports push recall, precision and false positives per fixture, as a prompt hook in a fresh session; precision counts only pushes on answerable queries, and pushes on unanswerable ones are the false-positive rate, so read the two together. A hook never fails the client: any error, a broken config included, prints nothing, exits 0 and logs to stderr.

Fused mode (since 0.12.0, `push.mode = "fused"`, off by default). On a real store, cosine alone can't separate a topical hit from an in-domain half-match: both sit around 0.4-0.5, so no floor fixes false pushes without losing hits. Fused mode keeps the cleaning, segmenting and novelty rules above and replaces the scoring. Candidates are each segment's 20 nearest memories, up to 12 keyword matches on the prompt's rare terms, and, per named entity, the `push.entity_results` linked memories closest to the prompt (best cosine over the segments), taken from its 4 × `entity_results` closest after faded ones are dropped (an entity whose closest few are all faded gets no anchor). A prompt term is a significant word or a pair of adjacent ones, taken from the head and the tail of a long prompt (the tail read from its end, 96 terms at most); it is rare when 1 to `push.rare_share` (2%, at least 3) of the active memories the caller can see hold it, counted with FTS, so other walled or isolated groups never shape rarity. A named entity is a visible active entity of a kind in `push.entity_kinds` whose name or alias appears as a whole word (the review queues' matcher, with `map.link_allow`/`link_deny`). Every cosine has the unopened-push penalty applied; a candidate qualifies if that reaches `push.strong_similarity` (0.55), or reaches `push.fused_similarity` (0.35) with a shared rare term or as one of a named entity's closest memories. Episodic memories need both signals under `push.episodic = "double"` (default; `backed` needs one, `never` none). Entity memories are never pushed. Each second signal adds 0.05 to the ranking score; the stand-out, margin and hub-density rules don't apply. Prompts under `push.gate_words` (6) words are embedded only if they hold a rare term or name an entity, so a short follow-up ("fixed, commit and push") pushes nothing without loading the model (48 ms p50 against 0.8 s on the author's laptop); the gate's terms are reused for scoring. A gate error falls back to embedding, and a scoring error drops the prompt push but keeps the session block. Without the model, fused falls back to lexical push. Rarity needs a real corpus: in a store of a few dozen memories nearly every word is rare. The new `[push]` keys are validated in legacy mode too, so an out-of-range value fails the config even where fused never reads it. Measured on a labelled fixture of 120 real prompts from one week against the author's 1,326-memory store (2026-12-16, real model; labels by an LLM judge, pooled over every variant's pushes so no push went unjudged; in-sample): legacy precision 0.27, recall 0.26, false-positive rate 0.31; fused with `max_results = 3` precision 0.43, recall 0.31, false-positive rate 0.15; a strict setting (`fused_similarity = 0.45`, `strong_similarity = 0.6`, `episodic = "never"`, `max_results = 3`) precision 0.62, recall 0.23, false-positive rate 0.085. Halves of the fixture tuned and tested separately agreed. `LOCI_PUSH_DEBUG=1` prints every fused candidate with its cosine, penalized score and signals (`push-fused` lines), and `loci eval` then prints its key map and query labels too.

Adapters (shipped in `examples/`, tested against the real binary by `tests/adapters_test.rs`):

- **Claude Code:** user-scope MCP (`claude mcp add --scope user`), and user hooks `SessionStart`, `UserPromptSubmit`, `SubagentStart`, `Stop` (`examples/claude-code/settings.json`, which also sets `autoMemoryEnabled: false` so Claude Code's own memory files don't compete). User hooks merge with project ones, so they apply in every project unless `disableAllHooks` or managed policy turns them off. The Stop gate reads the transcript's `tool_use`/`tool_result` blocks: failures since the last successful Loci store.
- **opencode:** global MCP entry, plus a plugin (`examples/opencode/loci.js`) on `chat.message`, which fires once per user message, task subagents included; one `loci hook prompt` call per message, context added as a synthetic text part. The plugin enforces its own deadline (`LOCI_HOOK_TIMEOUT_MS`, default 15 s; the pi extension reads the same variable), killing a hung `loci` with SIGKILL. Both adapters find `loci` on `PATH`, or at `LOCI_BIN`. opencode shows the server instructions itself. No end-of-turn hook can stop the agent, so there is no stop nudge.
- **pi:** MCP in `~/.pi/agent/mcp.json` with `exposure: "direct"` (the default hides tools from the model), plus an extension (`examples/pi/loci.ts`): the guide as a stable system-prompt section on every run (pi patches only changed sections, so the prompt cache holds), memories per user prompt as a custom message on `before_agent_start`, and the stop nudge on `agent_before_settle`, appended to earlier handlers' entries (returned entries replace the proposal). Only a successful `mcp__loci__store_memory` clears a pending failure. Subagents that run as child pi processes loading global extensions get the same; a worker hydrates only if its tool list allows the Loci tools.

**Procedural lesson template.** A content convention for `procedural` memories (not a new type), so lessons are comparable and checkable:

```text
Trigger: <when this applies>
Environment: <tool/OS/version>
Failure: <what went wrong, the exact error>
Fix: <what resolved it>
Verification: <how it was confirmed>
Limits: <where it doesn't apply>
Source: <path, URL, ticket or commit>  (also as metadata.source)
```

**Agent guidance: the server instructions.** Agents need no CLAUDE.md snippet or skill. The workflow guide is the `instructions` string of the MCP `initialize` result (`src/tools/instructions.md`, compiled in), which clients load into the model's context at connect time; per-tool detail lives in the tool descriptions. It covers: recalling at the start of a task (`memory_context` or `recall_memory`) and before assuming, progressive disclosure (summaries, then hydrate IDs), what an empty result means, `lexical` mode and `list_memories`; storing one claim of about 300–800 characters per memory, which type to use, entities as `about` links, provenance in metadata, no workflow state, `split_memory` for long ones, and never storing secrets; keeping memory current with `supersedes`, the `similar` warning, `forget_memory` and `consolidate_memories`; and default scopes. The one sentence about `group` depends on the transport (`tools::instructions(shared)`): a stdio server runs in the project and maps its directory to a group, so it says the default group "selects the project"; an HTTP server serves many directories and can't, so it tells the agent to pass `group` (the repo name) on every call, and a remote hook's session block adds a `## Loci group` line with the group the client resolved (not when the client resolved none). Both variants are kept under 2,000 characters, because Claude Code truncates server instructions (4,096 characters, 2,048 before v2.1.296), and a test checks it names only real tools. Clients that want more can still add their own rules; the session-start hook above adds the context block.

---

## CLI Interface

The binary serves dual purpose: MCP server and management CLI.

```
loci serve                     # Start MCP server (transport from config, default stdio)
loci serve --transport http    # Streamable HTTP at http://<host>:<port>/mcp (--host, --port, --allowed-ip, --token)
loci serve --transport stdio   # Force stdio

loci model download            # Download model.onnx + tokenizer.json to embedding.cache_dir
loci model status              # Model files present? configured vs. stored model

loci search <query>            # Hybrid search from terminal
                               #   --explain: ranks, scores, cut reasons (no access tracking)
                               #   --no-track-access: read without touching access stats
                               #   --min-similarity X: relevance floor (default retrieval.min_similarity)
loci stats [--group <group>]   # Memory statistics, including replication status
loci inspect <id>              # Full memory details, relations and audit log
loci export                    # Export all memories and relations as JSON to stdout
loci import <file>             # Import a JSON export (ID-preserving, idempotent)
loci reset                     # Delete all memories (type YES to confirm)

loci compact                   # Compaction, then promotion
loci compact --dry-run         # Preview both passes; change nothing
loci compact --candidates      # Source bundles (JSON) for an agent to consolidate; no model needed
loci cleanup --dry-run         # Preview what would be cleaned up
loci cleanup                   # Delete low-confidence stale memories

loci sync [<dir>]              # Replicate through a shared directory (default: [sync] dir)
loci doctor                    # Schema version, model match, row counts, integrity, policy, review counts (non-zero exit on structure errors)
loci doctor --rebuild-index    # Rebuild the alias/tag index first (repair only)
loci relation rm <id>          # Delete a relation (replicates; the ID never comes back)
loci context [--group G] [--budget N] [--json]  # Working-set block: pins, then top facts and procedures
loci review [QUEUE] [--cursor C] [--group G] [--json]  # memory_review queues: counts, or one page of structure|unlinked|mentions|orphaned|duplicates|misfiled|recurring
loci map seed <snapshot.json>... [--dry-run]  # Catalog rows from source snapshots, one transaction; JSON report
loci pin add|rm <id>, pin ls   # Local pins for the context block (never replicated)
loci hook <event>              # Push for client hooks: session-start, prompt, subagent-start, stop (--remote URL: from a Loci HTTP server)
                               #   --format claude|json, --input JSON (else stdin), --guide, --lexical,
                               #   --group G (default: [storage] default_group)
loci hook stats [--json]       # Follow-up rate (usage proxy): pushed vs later opened
loci list [filters]            # Browse newest first: --type --scope --state --created-after/-before
                               #   --event-after/-before --source --tag --alias --about --limit --cursor --json
loci re-embed                  # Re-embed active memories with the configured model
loci eval <fixture>...         # Replay evaluation fixtures; report retrieval quality
                               #   --real-model: ONNX instead of the hashing embedder
                               #   --min-similarity X: relevance floor for every fixture (calibration)
                               #   --json: machine-readable report
```

### Evaluation (`loci eval`)

`loci eval` replays JSON fixtures (`tests/fixtures/eval/`) against temporary databases in a scratch directory under the system temp dir, removed afterwards. A fixture is a list of steps in time order (a step earlier than the previous one is rejected), each at a fixed RFC 3339 time: `store` (under a fixture key, optionally superseding another key), `forget`, `sync` between named databases (two rounds through a shared directory), and `query` with the keys expected in the top `k` and their expected state (`current` or `superseded`; no keys means unanswerable). Every write path reads time and new IDs through one crate-internal clock seam, which the harness pins to each step's time, so a run is reproducible: IDs are UUID v7s built from the pinned time plus a counter. The seam is not reachable through MCP. Queries read with `track_access: false`.

The report gives Recall@k and MRR over answerable queries, the correct-state rate over expected keys that were found, the false-positive rate (any result at all) over unanswerable queries, the top score of each query (how confident a false positive was), the relevance floor used (`min_similarity`, from the fixture or `--min-similarity`), stores the dedup gate folded into an earlier memory, tokens returned, and p50/p95 query latency (excluding query embedding). By default the embedder is a deterministic bag-of-words hash, so the bundled fixtures run in CI against a checked-in baseline (`tests/eval_baseline.json`, regenerated with `UPDATE_EVAL_BASELINE=1 cargo test --test eval_test`); this shows algorithmic behaviour, not semantic quality. `--real-model` uses the ONNX model and is run by hand. Latency is reported, never compared. Fixtures and reports never enter the op log.

`import` takes only the file path. It keeps memory IDs, supersession chains and relation IDs, skips IDs that already exist (or are tombstoned) without re-embedding, and emits ops for what it inserts. `reset` deletes memories, relations, pins and the audit log, and scrubs the op log; it is not replicated.

---

## Rust Crate Dependencies

| Crate | Purpose |
|-------|---------|
| `rusqlite` | SQLite with bundled feature (and `vtab`) |
| `sqlite-vec` | Vector similarity search (registered as an SQLite auto-extension) |
| `ort` | ONNX Runtime for local embeddings |
| `tokenizers` | HuggingFace tokenizer for MiniLM input processing |
| `rmcp` | MCP protocol implementation (stdio and Streamable HTTP server) |
| `schemars` | JSON Schema for tool parameters |
| `axum` | HTTP server for the Streamable HTTP transport |
| `uuid` | UUID v7 generation |
| `chrono` | Timestamps (RFC 3339) |
| `serde` / `serde_json` | Serialization |
| `toml` | Config file parsing |
| `clap` | CLI argument parsing |
| `anyhow` / `thiserror` | Error handling |
| `tracing` / `tracing-subscriber` | Structured logging (to stderr) |
| `tokio` | Async runtime (MCP server, model download) |
| `reqwest` | HTTP client (model download only) |
| `indicatif` | Progress bars (model download, re-embed) |
| `dirs` | Platform-appropriate home directory resolution |

---

## Project Structure

```
loci/
├── Cargo.toml
├── CLAUDE.md                      # Build context for agents
├── loci-prd.md                    # This document
├── README.md
├── LICENSE
├── config.example.toml
├── docs/                          # architecture, getting-started, cheatsheet, why, sync
├── examples/                      # Supported client setups (pull + push): claude-code/, opencode/, pi/
├── src/
│   ├── main.rs                    # CLI entry point (clap), dispatches to serve/commands
│   ├── lib.rs                     # Library crate root
│   ├── server.rs                  # MCP server setup, transports (stdio, Streamable HTTP)
│   ├── config.rs                  # Config loading (toml file + env vars)
│   ├── clock.rs                   # Clock and ID seam (pinned by loci eval)
│   ├── eval.rs                    # loci eval: fixtures, metrics, reports
│   ├── db/
│   │   ├── mod.rs                 # DB init (WAL, busy_timeout, secure_delete), sqlite-vec, health check
│   │   ├── schema.rs              # SQL schema definitions (v1)
│   │   └── migrations.rs          # Schema versioning (v2–v9)
│   ├── memory/
│   │   ├── mod.rs                 # Public API surface, shared helpers
│   │   ├── types.rs               # MemoryType, Memory, Scope, EntityRelation
│   │   ├── store.rs               # Write path: create, supersede, dedup gate
│   │   ├── search.rs              # Read path: hybrid search, RRF, budgeting, hydration, inspect
│   │   ├── forget.rs              # Soft and hard forget
│   │   ├── relations.rs           # Entity relationship CRUD
│   │   ├── stats.rs               # memory_stats
│   │   ├── decay.rs               # Wall-clock decay (effective confidence)
│   │   ├── consolidate.rs         # consolidate_memories (caller-written consolidation)
│   │   ├── split.rs               # split_memory (caller-written split into atoms)
│   │   ├── context.rs             # Pins and the working-set context block
│   │   ├── push.rs                # Push context for client hooks (loci hook)
│   │   ├── metadata.rs            # source/event_at/tags/aliases conventions and validation
│   │   ├── filters.rs             # Date and metadata filters (list and recall)
│   │   ├── list.rs                # list_memories: keyset-paginated browsing
│   │   ├── terms.rs               # Alias/tag FTS index (memory_terms)
│   │   └── maintenance.rs         # Compaction, promotion, cleanup
│   ├── embedding/
│   │   ├── mod.rs                 # Trait definition, provider dispatch
│   │   └── local.rs               # ONNX Runtime + MiniLM pipeline
│   ├── sync/
│   │   ├── mod.rs                 # `loci sync` run, machine_id override
│   │   ├── ops.rs                 # Op wire format (v1)
│   │   ├── log.rs                 # op_log emission, tombstones, scrubbing
│   │   ├── apply.rs               # Applying remote ops, forks, deferral
│   │   ├── files.rs               # Per-machine JSONL files, permissions
│   │   ├── backfill.rs            # First-sync backfill of pre-sync data
│   │   └── status.rs              # Replication status (memory_stats, loci stats)
│   ├── tools/
│   │   ├── mod.rs                 # Tool registration and handlers
│   │   ├── store_memory.rs        # Parameter struct (one file per tool)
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
│   │   └── filter_params.rs       # Date/metadata filters shared by recall and list
│   └── cli/
│       ├── mod.rs                 # Model download
│       ├── search.rs              # Terminal search command
│       ├── list.rs                # loci list
│       ├── eval.rs                # loci eval
│       ├── hook.rs                # loci hook: push for Claude Code / opencode / pi
│       ├── stats.rs               # Stats display
│       ├── inspect.rs             # Memory details
│       ├── export.rs              # JSON export
│       ├── import.rs              # JSON import
│       ├── reset.rs               # Delete everything
│       ├── maintenance.rs         # compact / cleanup commands
│       ├── sync.rs                # loci sync
│       ├── doctor.rs              # Health report
│       ├── re_embed.rs            # Re-embedding
│       └── model_status.rs        # loci model status
└── tests/                         # Integration tests (one file per area, temp databases)
    ├── helpers/
    ├── write_read_test.rs, dedup_test.rs, supersession_test.rs, ...
    ├── maintenance_test.rs, compaction_successor_test.rs, ...
    ├── sync_test.rs, op_emission_test.rs, migration_test.rs, ...
    └── tools_test.rs, resilience_test.rs, sqlite_vec_spike.rs, ...
```

---

## Feature Milestones

### M0: Foundation ✅

Establish the core infrastructure. After this milestone, the binary compiles, the database initializes, and the MCP server starts and responds to tool calls with stub responses.

- Project scaffolding: Cargo workspace, clap CLI, config loading
- SQLite database initialization with full schema (memories, FTS5, entity_relations, memory_log)
- sqlite-vec extension loading and vec0 virtual table creation
- MCP server with stdio transport, tool registration (stubs)
- `loci serve` and `loci model download` commands

### M1: Embedding Engine ✅

Local embedding pipeline operational. After this milestone, text can be converted to 384-dim vectors without any network calls.

- ONNX Runtime integration via `ort` crate
- MiniLM-L6-v2 model download and caching to `~/.loci/models/`
- Tokenizer loading (HuggingFace tokenizer JSON)
- `embed(text) -> Vec<f32>` function with batch support
- Unit tests for embedding consistency and dimension validation

### M2: Write Path ✅

Memories can be stored. After this milestone, `store_memory` is fully functional including deduplication.

- `store_memory` MCP tool handler (full implementation)
- Memory creation: UUID v7 generation, embedding, SQLite insert, FTS5 sync, vec0 insert
- Deduplication gate: cosine similarity check against same-type memories, threshold 0.92
- Supersession: `superseded_by` linkage when `supersedes` param provided
- Audit log writes on memory mutations (not on `store_relation` or access tracking)
- Scope defaulting by memory type

### M3: Read Path ✅

Memories can be retrieved. After this milestone, `recall_memory` delivers hybrid search results with progressive disclosure.

- `recall_memory` MCP tool handler (full implementation)
- Vector similarity search via sqlite-vec KNN
- BM25 keyword search via FTS5
- Reciprocal Rank Fusion merge (k=60)
- Post-merge filtering: superseded exclusion, scope rules, type filter, confidence floor
- Token budget enforcement (`chars / 4` estimation)
- Summary-only mode for progressive disclosure step 1
- ID-based hydration for progressive disclosure step 2
- Access tracking: bump `access_count` and `last_accessed` on retrieval

### M4: Entity Graph ✅

Entity relationships can be stored and queried. After this milestone, the lightweight knowledge graph is functional.

- `store_relation` MCP tool handler
- `memory_inspect` tool with relation traversal
- Relation deduplication on (subject, predicate, object)
- Cascade behavior: relations removed when an endpoint is hard-deleted (soft forget keeps them)
- Entity-aware search: when recalling an entity, include its direct relations in results

### M5: Management Tools ✅

Introspection and management via MCP tools and CLI. After this milestone, users can understand and manage their memory store.

- `memory_stats` MCP tool handler
- `forget_memory` MCP tool handler (soft and hard delete)
- CLI commands: `search`, `stats`, `inspect`, `export`, `import`, `reset`
- JSON export/import format for backup and migration

### M6: Maintenance Engine ✅

Memory lifecycle management, run from the CLI (see [Memory Maintenance](#memory-maintenance)). Nothing runs automatically.

- Confidence decay (per-type decay factors, one cycle per `loci compact`; replaced in 0.5 by wall-clock half-lives computed at read time)
- ~~Confidence boost on access~~: not implemented; recall only tracks access. The only boost is the +0.1 on a dedup hit.
- Episodic compaction (age threshold, weekly grouping, concatenated roll-up)
- Episodic-to-semantic promotion (occurrence threshold, similarity clustering)
- Cleanup command (confidence floor + staleness threshold, dry-run support)
- CLI: `compact`, `cleanup --dry-run`, `cleanup`
- Configuration for all maintenance parameters

### M7: Resilience and Polish ✅

Production hardening. After this milestone, the tool is reliable enough for daily use.

- Schema migrations (versioned, forward-only, run on every open)
- Graceful handling of corrupt/missing DB (quick check on open, recovery hints, `loci doctor`)
- Concurrent access safety: SQLite WAL mode and a 5 s `busy_timeout`; the server shares one connection behind a mutex (no connection pool)
- Embedding model version tracking (`schema_meta.embedding_model`, mismatch warning, `loci re-embed`)
- HTTP transport option (rmcp Streamable HTTP at `/mcp`)
- Integration tests in `tests/`
- README, installation docs (`docs/`), server instructions for agents (see [Client Integration](#client-integration))

### Sync: op-log replication ✅

Built after M7. See [Sync Between Machines](#sync-between-machines) and [`docs/sync.md`](docs/sync.md).

- Schema v3 (replication tables, `machine_id`) and v4 (`supersessions`)
- Ops emitted in the same transaction as every local mutation
- `loci sync [<dir>]` with idempotent apply, deferral, tombstones and fork detection
- Hard-delete containment (op-log scrub, in-place `noop` rewrite of sync files)
- Backfill for pre-sync data; ID-preserving `export` / `import`
- Replication status in `memory_stats` and `loci stats`

### Context map, step 1 (0.10.0) ✅

- Named, classified entities with name-based dedup and handle resolution
- `about` links: deterministic UUIDv8 IDs, rejection by pair, authoring and replay validation, import deferral
- Pull: `recall_memory` and `list_memories` with `about`
- `memory_review` queues and `loci review`; `loci doctor` review summary
- `wall` / `rank` visibility policy with isolated groups; promotion within one group
- Schema v9 (indexes only)

### Context map, step 2 (folded into 0.10.0) ✅

- Sourced catalog: `loci map seed` (one transaction, adoption by name, drift flags, claims ensured, never deleted); `metadata.local` for agents
- Key-based catalog identity behind one resolver; one rejection rule in every reader; catalog-key index in v9
- Anchors and the session-start map; per-surface packing within the budget; `memory_context(cwd)`
- Provenance suggestions; catalog checks in `structure`; eval `seed` and `anchors` steps

### Next: memory evolution plan

The active plan for further work is `PLAN.md` (memory evolution plan, an untracked file in the working tree). It is a sequence of small, numbered steps, each a separate PR that updates this document along with the code. Nothing in it is described here until it is implemented.

---

## Distribution

### Primary: Cargo Install

```bash
cargo install loci-mcp        # crate name; installs the `loci` binary
```

Single binary, no runtime dependencies. Run `loci model download` once to fetch the ONNX model.

Building needs Rust 1.94 or newer (`rust-version` in `Cargo.toml`; ort 2.0.0-rc.15 needs 1.92, and 1.94 is the oldest toolchain the code was verified on). The repository pins the toolchain it is developed and tested with in `rust-toolchain.toml` (1.100, with rustfmt and clippy), which rustup installs on the first build inside the checkout.

### Secondary: Pre-built Binaries

Planned; the repository has no release workflow yet. GitHub Releases with binaries for:
- `x86_64-unknown-linux-gnu`
- `x86_64-apple-darwin`
- `aarch64-apple-darwin` (Apple Silicon)
- `x86_64-pc-windows-msvc`

### Tertiary: Homebrew

Planned; no formula exists yet.

```bash
brew install loci
```

---

## Success Criteria

- Agent consistently stores relevant memories without prompting (the MCP server instructions are sufficient guidance; no CLAUDE.md snippet or skill)
- Recall latency < 200ms for hybrid search against 1,000 memories
- Engine benchmark (`cargo test --release --test perf_bench -- --ignored --nocapture`): search plus one-hop expansion over 10,000 memories with a ~1,000-edge hub, excluding query embedding and access-tracking writes, against a ~50 ms target (measured on the dev laptop at 0.7.x: hybrid p50 ≈ 5 ms, lexical p50 ≈ 0.7 ms). Reported, not asserted beyond a gross-regression bound. End-to-end latency with the real model (embedding included) is not part of this benchmark.
- Cross-cutting replication invariants are pinned by `tests/local_state_test.rs`: local access stats, decay, derived columns (`created_utc`, `event_utc`) and pins never replicate; reads emit no ops; `memory.put` keeps the v1 field set; cleanup, import and the first-sync backfill keep the replication contract.
- Token overhead for memory pre-loading stays within configured budget
- Zero network calls during normal operation (local embeddings)
- Memory store grows manageably (compaction prevents unbounded growth)
- Portable: works with Claude Code, Cowork, and any MCP-compatible client
- Single binary install, no Docker, no Node.js, no Python required

---

## Non-Goals (Explicit Exclusions)

- **Multi-user / shared memory** — This is a personal memory system. Shared team memory is a different product.
- **Cloud sync / shared backend** — No cloud service, no server that machines sync through, no real-time sync. ~~No cross-device replication; memory lives on one machine.~~ *Superseded by op-log sync:* the user's own machines can replicate through a directory they copy themselves (see [Sync Between Machines](#sync-between-machines)).
- **LLM-in-the-loop for writes** — The agent decides what to store. No separate summarization LLM call on the write path; compaction and promotion don't call an LLM either.
- **Full knowledge graph** — One reserved annotation predicate (`about`) and a fixed structural reading of a few predicates (ownership, membership) for review; no inference, no general graph queries, no graph database.
- **Model training / fine-tuning** — Memory is retrieval-only, not used for model adaptation.
- **Crypto token / monetization** — This is a tool, not a platform.

---

## Resolved Questions

1. **Rust MCP SDK maturity:** Chose `rmcp` (now 3.13). Uses `#[tool_router]` / `#[tool]` / `#[tool_handler]` macros with `schemars` for JSON Schema generation. Serves both stdio and Streamable HTTP.

2. **sqlite-vec in Rust:** Loads via `sqlite3_auto_extension(transmute(sqlite3_vec_init))` with `std::sync::Once` guard. Works reliably across platforms without bundling separate C extensions.

3. **Embedding model distribution:** Explicit download via `loci model download` from HuggingFace, cached to `~/.loci/models/`. Network only required once.

4. **Conflict resolution:** Agent-controlled via supersession. The server instructions (see [Client Integration](#client-integration)) tell agents to `recall_memory` for existing facts, then `store_memory` once with `supersedes` to replace outdated ones; when a store reports a `similar` memory it replaces, `consolidate_memories` with both IDs and `supersede_sources: true` leaves one active memory. No automatic contradiction detection — the agent reasons about when facts change. Locally, only an active memory can be superseded; conflicting supersessions from different machines become recorded forks (see [Sync Between Machines](#sync-between-machines)).

5. **Multi-machine use:** Solved by op-log sync through a user-managed directory rather than a shared backend (`docs/sync.md`).

## Open Questions

1. **Compaction without LLM:** Resolved. `loci compact` still concatenates and truncates, and the agent can write a real summary itself and commit it with `consolidate_memories` (option a). An LLM call inside Loci (option b) stays out: it conflicts with the no-LLM principle.

2. **Group identity in non-Claude-Code contexts:** Partly resolved in 0.9.0: the group follows the working directory (`storage.group_paths`, `storage.group_from_git`), for hooks through their input's `cwd`. A shared HTTP server and clients that start Loci outside the project still need the group set explicitly. A memory still belongs to exactly one group; since 0.10.0 `about` links place it by the entities it concerns across groups, and `rank` visibility lets those links reach across non-isolated groups.
