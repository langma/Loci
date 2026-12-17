# Architecture

Loci is a single Rust binary that serves two roles: an **MCP server** for AI agents and a **CLI** for human operators. Everything runs locally — no cloud services, no Docker, no Node.js.

---

## System Overview

```mermaid
graph TB
    subgraph Clients
        CC[Claude Code]
        CW[Cowork]
        SDK[Agent SDK]
        OTHER[Other MCP Clients]
    end

    subgraph Loci["loci serve"]
        direction TB
        MCP["MCP Tool Interface<br/><i>rmcp · stdio · JSON-RPC</i>"]

        subgraph Tools["11 MCP Tools"]
            SM[store_memory]
            RM[recall_memory]
            FM[forget_memory]
            MS[memory_stats]
            MI[memory_inspect]
            SR[store_relation]
            LM[list_memories]
            CM[consolidate_memories]
            DR[delete_relation]
            MC[memory_context]
            MR[memory_review]
        end

        subgraph Engine["Memory Engine"]
            WP["Write Path<br/><small>embed → dedup → store → FTS → vec → audit</small>"]
            RP["Read Path<br/><small>embed → KNN + BM25 → RRF → filter → budget</small>"]
            MT["Maintenance<br/><small>compact → promote → cleanup</small>"]
        end

        subgraph Storage["SQLite Storage"]
            MEM[(memories)]
            FTS[(memories_fts<br/><i>FTS5 · BM25</i>)]
            VEC[(memories_vec<br/><i>sqlite-vec · 384d</i>)]
            REL[(entity_relations)]
            LOG[(memory_log)]
        end

        EMB["Embedding Engine<br/><i>ONNX Runtime · all-MiniLM-L6-v2</i>"]
    end

    CC & CW & SDK & OTHER -->|"stdio or Streamable HTTP"| MCP
    MCP --> Tools
    Tools --> Engine
    Engine --> Storage
    Engine --> EMB
```

---

## Memory Taxonomy

Loci classifies memories into four cognitive types, each with different lifecycle behaviors:

```mermaid
graph LR
    subgraph Types["Memory Types"]
        direction TB
        EP["🟡 Episodic<br/><i>'I remember that session'</i>"]
        SE["🔵 Semantic<br/><i>'I know that X is true'</i>"]
        PR["🟢 Procedural<br/><i>'I know how to do X'</i>"]
        EN["🟣 Entity<br/><i>'I know who/what X is'</i>"]
    end

    EP -->|"decays fast<br/>95-day half-life"| COMPACT["Compacts into<br/>weekly summaries"]
    COMPACT -->|"repeated patterns"| PROMOTE["Promotes to<br/>semantic"]
    SE -->|"decays slow<br/>480-day half-life"| STABLE1["Long-lived<br/>recall restarts the clock"]
    PR -->|"decays slow<br/>480-day half-life"| STABLE2["Stable<br/>versioned via supersession"]
    EN -->|"decays slow<br/>480-day half-life"| GRAPH["Relationship graph<br/>via entity_relations"]
```

| Type | Stores | Default Scope | Lifecycle |
|------|--------|---------------|-----------|
| **Episodic** | Events, decisions, interactions | `group` | Decays → compacts into summaries → may promote to semantic |
| **Semantic** | Facts, knowledge, preferences | `global` | Long-lived (480-day half-life); access restarts its decay clock |
| **Procedural** | Workflows, patterns, sequences | `global` | Stable, versioned via supersession |
| **Entity** | People, projects, systems | `global` | Stable, relationships tracked in graph |

**Scope** controls visibility:
- `global` — visible across all groups/projects
- `group` — visible only within the originating project context

---

## Storage Layer

Everything lives in a single SQLite database (`~/.loci/memory.db`), using three storage engines:

```mermaid
erDiagram
    memories {
        TEXT id PK "UUID v7 (time-sortable)"
        TEXT content "The memory text"
        TEXT type "episodic|semantic|procedural|entity"
        TEXT scope "global|group"
        TEXT source_group "Project context"
        REAL confidence "0.0 - 1.0"
        INT access_count "Retrieval counter"
        TEXT superseded_by "FK → memories.id"
        TEXT metadata "JSON blob"
        TEXT created_at
        TEXT updated_at
        TEXT last_accessed
    }

    memories_fts {
        TEXT content "FTS5 indexed"
        TEXT id "External content link"
        TEXT type "Filterable"
    }

    memories_vec {
        BLOB embedding "FLOAT[384]"
    }

    entity_relations {
        TEXT subject_id FK
        TEXT predicate "works_at, manages, etc."
        TEXT object_id FK
    }

    memory_log {
        TEXT memory_id FK
        TEXT operation "create|update|supersede|decay|compact|delete"
        TEXT details "JSON blob"
        TEXT timestamp
    }

    memories ||--o{ memories_fts : "FTS5 sync"
    memories ||--o| memories_vec : "embedding"
    memories ||--o{ entity_relations : "subject"
    memories ||--o{ entity_relations : "object"
    memories ||--o{ memory_log : "audit trail"
```

### SQLite Core
The `memories` table stores content, metadata, confidence scores, access counts, and lifecycle state. UUID v7 primary keys provide time-sortable ordering.

### FTS5 (Full-Text Search)
An external-content FTS5 virtual table (`memories_fts`) enables BM25-ranked keyword search. Kept in sync on write via application logic.

### sqlite-vec (Vector Search)
A `vec0` virtual table (`memories_vec`) stores 384-dimensional float embeddings. Supports KNN queries via `WHERE embedding MATCH ? ORDER BY distance LIMIT N`.

> **Note:** sqlite-vec uses L2 (Euclidean) distance, not cosine similarity. Since all embeddings are L2-normalized to unit vectors, the relationship is: `L2 = √(2 × (1 − cosine_sim))`.

### Entity Relations
A lightweight triple store (`entity_relations`) links entity memories: `(subject_id, predicate, object_id)`. Foreign keys cascade deletes. Deduplicated on the full triple.

### Catalog
Catalog rows are entities with `metadata.catalog.key`, written only by `loci map seed` (`memory/seed.rs`) from source snapshot files; agents may change only `metadata.local`. Identity is by key, behind one resolver (`entities::resolve_chain`): every version carrying a key is one entity, so links, rejections and pins never run into the 64-hop chain limit. `memory/catalog.rs` holds the write rules; every local supersession (catalog or not, and consolidation with `supersede_sources`) moves edges and outgoing links to the new head through `relations::carry`. `memory/map.rs` turns a working directory into anchors (config prefixes, the git checkout's repository entity, path entries) and renders the map.

### Audit Log
Memory mutations (create, update, supersede, compact, delete) are logged in `memory_log` with a JSON details blob. `decay` rows exist only in databases from before 0.5, when decay was a per-run pass.

---

## Embedding Pipeline

```mermaid
graph LR
    A["Raw Text"] --> B["HuggingFace Tokenizer<br/><small>max 256 tokens</small>"]
    B --> C["ONNX Runtime<br/><small>all-MiniLM-L6-v2</small>"]
    C --> D["Raw Output<br/><small>[batch, seq_len, 384]</small>"]
    D --> E["Mean Pooling<br/><small>attention-mask weighted</small>"]
    E --> F["L2 Normalize"]
    F --> G["Vec&lt;f32&gt;<br/><small>384 dimensions</small>"]
    G --> H[(sqlite-vec)]

    style A fill:#f9f9f9,stroke:#333
    style H fill:#e8f4fd,stroke:#333
```

The model (~90MB ONNX + tokenizer JSON) is fetched once by `loci model download` into `~/.loci/models/` and loaded lazily, on the first operation that needs an embedding. All inference is local — zero network calls during normal operation.

**Thread safety:** The ONNX `Session` is `!Send`, so it's wrapped in a `Mutex` with exclusive access during inference.

---

## Search: Hybrid Retrieval with RRF

Recall uses two parallel search strategies merged with **Reciprocal Rank Fusion**:

```mermaid
graph TB
    Q["Query: 'deployment workflow'"] --> EMB["Embed Query"]
    Q --> TOK["Tokenize for FTS"]

    EMB --> VEC["Vector Search (KNN)<br/><small>memories_vec · L2 distance</small>"]
    TOK --> FTS["Keyword Search (BM25)<br/><small>memories_fts · FTS5</small>"]

    VEC --> |"ranked list A"| RRF["RRF Merge<br/><code>score = Σ 1/(60 + rank)</code>"]
    FTS --> |"ranked list B"| RRF

    RRF --> F1["Filter superseded"]
    F1 --> F2["Apply scope rules<br/><small>global + current group</small>"]
    F2 --> F3["Type & effective-confidence filters"]
    F3 --> RK["Rank<br/><code>rrf × (1 − w + w × effective)</code>"]
    RK --> EX["Relation expansion (optional)<br/><small>top 3 seeds, ≤10 neighbours each, score × 0.5</small>"]
    EX --> F4["Pack: max_results + token budget<br/><small>serialized bytes / 4</small>"]
    F4 --> R["Ranked Results"]
    R --> AT["Track access<br/><small>bump access_count, set last_accessed</small>"]

    style Q fill:#fff3cd,stroke:#333
    style RRF fill:#d4edda,stroke:#333
    style R fill:#e8f4fd,stroke:#333
```

Documents appearing in **both** lists get higher combined scores. The RRF constant `k=60` controls how quickly rank-based scores diminish.

Each channel fetches `max(3 × max_results, retrieval.candidate_limit)` candidates (default 50, at most 4096) before filtering, so ineligible hits can't crowd out eligible ones. The surviving candidates are then re-ranked by `rrf × (1 − w + w × effective_confidence)` with `w = retrieval.confidence_weight` (default 0.5; 0 is pure RRF), ties broken by newer `created_at`, then ID. Confidence only re-orders this candidate set; it cannot pull in a memory that neither channel returned.

Before ranking, a relevance floor drops candidates that no keyword channel matched and whose vector cosine to the query is below `retrieval.min_similarity` (default 0.3; per query, `min_similarity`). The vector channel always returns its nearest neighbours, and RRF scores only encode rank, so without the floor a query about something never stored still returns results; with it, weak vector-only matches are dropped and an off-topic query usually returns nothing. Keyword and alias/tag matches always qualify and expanded neighbours aren't gated, so it is a relevance filter, not a check that an answer exists. `0` turns it off.

### Progressive Disclosure

To avoid dumping large text payloads into agent context:

```mermaid
sequenceDiagram
    participant Agent
    participant Loci

    Agent->>Loci: recall_memory(query: "...", summary_only: true, max_results: 10)
    Loci-->>Agent: Compact index (id + type + preview + score)

    Note over Agent: Scans summaries,<br/>selects relevant IDs

    Agent->>Loci: recall_memory(ids: ["id1", "id2"])
    Loci-->>Agent: Full content for selected memories
```

---

## Write Path

```mermaid
flowchart TB
    START["store_memory(content, type, ...)"] --> EMBED["Embed content"]
    EMBED --> DEDUP{"Dedup Gate<br/><small>cosine sim ≥ 0.92<br/>same type?</small>"}

    DEDUP -->|"Match found"| UPDATE["Update existing memory<br/><small>bump updated_at<br/>confidence += 0.1<br/>access_count++</small>"]
    DEDUP -->|"No match"| INSERT["Insert new memory<br/><small>UUID v7 primary key</small>"]

    UPDATE --> FTS["Sync FTS5 index"]
    INSERT --> FTS

    FTS --> VEC["Insert embedding<br/>into sqlite-vec"]
    VEC --> SUP{"supersedes<br/>param?"}

    SUP -->|"Yes"| MARK["Mark old memory's<br/>superseded_by"]
    SUP -->|"No"| AUDIT

    MARK --> AUDIT["Write audit log"]

    style START fill:#fff3cd,stroke:#333
    style DEDUP fill:#fce4ec,stroke:#333
    style AUDIT fill:#e8f4fd,stroke:#333
```

---

## Maintenance Engine

Confidence decay is not a maintenance pass: effective confidence is computed at read time as `confidence × 0.5^(age / half-life)`, where age is the time since the memory was last touched on this machine (a recall, a dedup hit, or its arrival through import or sync). Half-lives are 95 days for episodic and 480 for the other types (`maintenance.*_half_life_days`). Recall's `min_confidence` and cleanup use effective confidence.

Three operations for memory lifecycle management, run via `loci compact` and `loci cleanup`:

```mermaid
graph TB
    subgraph Cycle["Maintenance Cycle (loci compact)"]
        direction TB
        COMPACT["1. Episodic Compaction<br/><small>Group by (project, week)<br/>5+ members → summary</small>"]
        PROMOTE["2. Promotion<br/><small>3+ similar episodics<br/>→ create semantic memory</small>"]
    end

    subgraph Cleanup["Cleanup (loci cleanup)"]
        STALE["3. Stale Cleanup<br/><small>effective confidence &lt; 0.05<br/>no access in 90+ days<br/>→ hard delete</small>"]
    end

    COMPACT --> PROMOTE
    STALE -.->|"--dry-run for preview"| STALE

    style COMPACT fill:#d4edda,stroke:#333
    style PROMOTE fill:#e8f4fd,stroke:#333
    style STALE fill:#fce4ec,stroke:#333
```

| Operation | Trigger | What Happens |
|-----------|---------|--------------|
| **Compaction** | Episodics > 30 days | Group by `(source_group, calendar week)` (`strftime('%Y-W%W')`, weeks start Monday). 5+ group → concatenate into summary, supersede originals. `loci compact --dry-run` previews it. |
| **Promotion** | 3+ similar episodics | KNN cluster (cosine > 0.88). Create semantic from most-accessed. Does NOT supersede sources. |
| **Cleanup** | On demand | Hard-delete memories with *effective* confidence < 0.05 AND no local touch in 90+ days. Rows with unreadable timestamps are skipped. |

---

## MCP Protocol

Loci uses the `rmcp` crate (3.x) for the MCP server, over stdio (JSON-RPC over stdin/stdout, the default) or Streamable HTTP at `/mcp` (`transport = "http"`; it is not the old two-endpoint HTTP+SSE transport). Over HTTP, clients on protocol versions before 2026-07-28 get a session (`Mcp-Session-Id`); 2026-07-28 clients are served statelessly, per request. HTTP clients are admitted by peer IP (`server.allowed_ips`, loopback by default) and, when `server.token` or `LOCI_TOKEN` is set, by an `Authorization: Bearer` header; the IP check runs first. `SIGINT` and `SIGTERM` close sessions and stop the server. The server reports itself as `loci` with its own version.

- Tools registered via `#[tool_router]` / `#[tool]` macros
- Parameter schemas derived from structs via `schemars`
- Each tool call spawns blocking work on the tokio runtime

---

## Push: Context From Client Hooks

Pull (the MCP tools) depends on the model deciding to look; push doesn't. Client hooks call `loci hook <event>` (`src/cli/hook.rs`, logic in `src/memory/push.rs`), which reads the hook JSON and prints what to inject:

- `session-start`: the map for the hook's `cwd` (at most `map.share` of `push.session_budget`), then the working-set block (pins, then top facts and procedures, anchor-linked first); every emitted byte counts against the budget. With `--guide`, the server instructions too.
- `prompt`: up to 5 memories relevant to the prompt, as pointers (`[type, date] preview (id)`), above `push.min_similarity` (0.4), never twice per session, nothing for short or bare-assent prompts.
- `subagent-start`: both, with novelty of its own.
- `stop`: once per new tool failure since the last store, a request to record a procedural lesson.

Pushing never touches access stats or emits ops. `push_log` (schema v8, local, never replicated) records what was pushed; hydrating a pushed memory marks a follow-up, and `loci hook stats` reports the rate. Errors never reach the client: the hook prints nothing and exits 0. With `server.remote` (`LOCI_REMOTE`, `--remote`) the hook is a thin client: it resolves the group, the place (anchor prefixes and git checkout, `memory::map::Place`) and the tool-failure count on its own machine, POSTs a `HookRequest` to `/hook/<event>` of a Loci HTTP server (same admission and bearer token as `/mcp`), and formats the returned outcome; the server runs the same `compute` against its database and shared model and records the push there. Supported adapters for Claude Code, opencode and pi live in `examples/`. The server instructions (`tools::instructions`) have one transport-dependent sentence: over HTTP they tell the agent to pass `group`, since a shared server can't map a client's directory; stdio servers keep "the default group selects the project".

## Configuration

TOML config at `~/.loci/config.toml` with seven sections:

| Section | Controls |
|---------|----------|
| `[server]` | Transport mode, log level |
| `[storage]` | Database path, default group |
| `[embedding]` | Model provider, cache directory |
| `[retrieval]` | Max results, token budget, RRF k, dedup threshold, confidence weight, candidate limit, relevance floor |
| `[maintenance]` | Decay half-lives, compaction/promotion/cleanup thresholds |
| `[sync]` | Sync directory, machine ID override |
| `[push]` | What `loci hook` pushes: per-prompt results and budget, session-start budget, minimum prompt words, relevance floor |

Environment variable overrides: `LOCI_DB`, `LOCI_GROUP`, `LOCI_LOG_LEVEL`, `LOCI_TOKEN`, `LOCI_REMOTE`.

---

## Module Map

```mermaid
graph TB
    subgraph Entry["Entry Points"]
        MAIN["main.rs<br/><small>clap CLI</small>"]
        SERVER["server.rs<br/><small>MCP server + stdio</small>"]
    end

    subgraph Config
        CFG["config.rs<br/><small>TOML + env vars</small>"]
    end

    subgraph DB["db/"]
        DBMOD["mod.rs<br/><small>init + sqlite-vec</small>"]
        SCHEMA["schema.rs<br/><small>CREATE TABLE</small>"]
        MIG["migrations.rs"]
    end

    subgraph Memory["memory/"]
        TYPES["types.rs<br/><small>MemoryType, Scope, etc.</small>"]
        STORE["store.rs<br/><small>write path + dedup</small>"]
        SEARCH["search.rs<br/><small>hybrid search + RRF</small>"]
        RELS["relations.rs<br/><small>entity graph</small>"]
        ABOUT["about.rs / entities.rs<br/><small>about links, names, key identity</small>"]
        CAT["catalog.rs / seed.rs<br/><small>catalog rows, loci map seed</small>"]
        MAP["map.rs<br/><small>anchors, session map</small>"]
        VIS["visibility.rs<br/><small>wall / rank policy</small>"]
        REV["review.rs<br/><small>maintenance queues</small>"]
        FORGET["forget.rs<br/><small>soft/hard delete</small>"]
        STATS["stats.rs<br/><small>aggregations</small>"]
        MAINT["maintenance.rs<br/><small>compact, promote, cleanup</small>"]
    end

    subgraph Embedding["embedding/"]
        EMBMOD["mod.rs<br/><small>trait + dispatch</small>"]
        LOCAL["local.rs<br/><small>ONNX pipeline</small>"]
    end

    subgraph ToolsMod["tools/"]
        TMOD["mod.rs<br/><small>LociTools struct</small>"]
        T1["store_memory.rs"]
        T2["recall_memory.rs"]
        T3["forget_memory.rs"]
        T4["memory_stats.rs"]
        T5["memory_inspect.rs"]
        T6["store_relation.rs"]
        T7["list_memories.rs"]
        T8["consolidate_memories.rs"]
        T9["delete_relation.rs"]
        T10["memory_context.rs"]
        T11["memory_review.rs"]
    end

    subgraph CLI["cli/"]
        CMOD["mod.rs<br/><small>command dispatch</small>"]
        CSEARCH["search.rs"]
        CSTATS["stats.rs"]
        CEXP["export.rs / import.rs"]
        CMAINT["maintenance.rs"]
    end

    MAIN --> SERVER & CFG & CLI
    SERVER --> ToolsMod
    ToolsMod --> Memory & Embedding
    Memory --> DB
    CLI --> Memory & Embedding
```

---

## Key Dependencies

| Crate | Version | Purpose |
|-------|---------|---------|
| `rusqlite` | 0.43 | SQLite with bundled build, vtab support |
| `sqlite-vec` | 0.1 | Vector similarity via SQLite extension |
| `ort` | 2.0.0-rc.15 | ONNX Runtime for local embedding inference (one process-wide environment) |
| `tokenizers` | 0.23 | HuggingFace tokenizer for MiniLM input |
| `rmcp` | 3.13 | MCP server protocol (stdio and Streamable HTTP) |
| `uuid` | 1 | UUID v7 (time-sortable) generation |
| `tokio` | 1 | Async runtime |
| `clap` | 4 | CLI argument parsing (derive API) |
| `tracing` | 0.1 | Structured logging |
| `schemars` | 1.x | JSON Schema generation for tool params |
| `anyhow` | 1 | Error handling |
| `serde` / `serde_json` | 1 | Serialization |
