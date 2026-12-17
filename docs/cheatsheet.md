# Cheatsheet

Quick reference for all Loci MCP tools, CLI commands, hooks and configuration. Agents get a short workflow guide from the server itself when they connect; this page is for humans. The full specification is [loci-prd.md](../loci-prd.md).

## Tools at a Glance

| Tool | What it does |
|------|--------------|
| `store_memory` | Store a memory (near-duplicates are merged; `supersedes` replaces an old one) |
| `recall_memory` | Search by query (hybrid or keyword) or fetch by ID; summaries first, then full content |
| `forget_memory` | Hide a memory (soft) or delete its content (hard) |
| `list_memories` | Browse newest first with date, type, tag and source filters (no model needed) |
| `memory_inspect` | Everything about one memory: content, scope, group, metadata, `about` links, relations, audit log |
| `memory_stats` | Counts, size, timestamps and sync status |
| `memory_context` | A bounded working set: pinned memories, then top facts and procedures |
| `store_relation` | Link entities (`owns`, `part_of`, ...) or link any memory `about` an entity; batches of 100 |
| `delete_relation` | Delete a relation by ID, or reject an `about` pair for good; batches of 100 |
| `memory_review` | Read-only maintenance queues: structure, unlinked, mentions, orphaned, duplicates, misfiled, recurring, long |
| `consolidate_memories` | Commit a summary the agent wrote from existing memories |
| `split_memory` | Split one long memory into atoms the agent wrote, each with its own about links |

---

## Which Memory Type?

```mermaid
flowchart TD
    START{"What are you<br/>storing?"} -->|"Something happened"| EP["<b>episodic</b><br/><small>event, decision, session note</small>"]
    START -->|"A fact or preference"| SE["<b>semantic</b><br/><small>knowledge, preference, rule</small>"]
    START -->|"How to do something"| PR["<b>procedural</b><br/><small>workflow, pattern, sequence</small>"]
    START -->|"A person, project, or system"| EN["<b>entity</b><br/><small>who/what exists + relationships</small>"]

    style EP fill:#fff3cd,stroke:#f9a825
    style SE fill:#e3f2fd,stroke:#1565c0
    style PR fill:#e8f5e9,stroke:#2e7d32
    style EN fill:#f3e5f5,stroke:#7b1fa2
```

| Type | Use When | Default Scope | Decay (half-life since last local touch) |
|------|----------|---------------|------------|
| `episodic` | Something happened | `group` | 95 days, compacts after 30d |
| `semantic` | A fact is known | `global` | 480 days, stable |
| `procedural` | A process is learned | `global` | 480 days, stable |
| `entity` | A person/thing exists | `global` | 480 days, has relations |

---

## MCP Tools

### store_memory

Store a new memory or update an existing near-duplicate.

```json
{
  "content": "User prefers Rust over Go for systems work",
  "type": "semantic",
  "scope": "global",
  "metadata": { "category": "preference" }
}
```

| Param | Type | Required | Default | Notes |
|-------|------|----------|---------|-------|
| `content` | string | yes | | The memory text |
| `type` | string | yes | | `episodic` `semantic` `procedural` `entity` |
| `scope` | string | no | by type | `global` or `group` |
| `group` | string | no | env/config | Project context |
| `metadata` | object | no | `{}` | Arbitrary JSON. Conventions: `source` (locator, ≤512 chars, no secrets), `event_at` (ISO 8601), `tags`, `aliases` (string arrays); fixed at creation |
| `supersedes` | string | no | | ID of memory this replaces (its relations and about links carry over) |
| `keep_history` | bool | no | false | With `supersedes` and the same content and type: re-file (group, scope, metadata) keeping created_at, confidence and access stats |
| `confidence` | float | no | 1.0 | 0.0–1.0 |

> **Dedup:** If content is ≥0.92 cosine similar to an existing same-type memory, the existing one is updated (confidence boosted, timestamp bumped) instead of creating a duplicate. Skipped when `supersedes` is set.

> **Similar:** Active same-type memories visible to your group with cosine in `[0.80, 0.92)` come back as `similar: [{id, preview, similarity, via, lexical, group}]` (at most 3), and so do memories sharing enough rare words and word pairs with the new text (`via: lexical`), which catches paraphrases. The new memory is already stored: if it replaces one of them, call `consolidate_memories` with both IDs, the current text and `supersede_sources: true` (storing again with `supersedes` would leave two copies). Omitted when empty.

---

### recall_memory

Search by query or hydrate by IDs.

**Search mode:**
```json
{ "query": "deployment workflow", "summary_only": true, "max_results": 10 }
```

**Hydration mode:**
```json
{ "ids": ["01953a2b-...", "01953a2c-..."] }
```

| Param | Type | Required | Default | Notes |
|-------|------|----------|---------|-------|
| `query` | string | if no `ids` | | Natural language search |
| `ids` | string[] | if no `query` | | Direct hydration by ID |
| `type` | string | no | | Filter by memory type |
| `scope` | string | no | | Filter: `global` / `group` |
| `group` | string | no | env/config | Group for scope filtering |
| `max_results` | int | no | 5 | Range: 1–20 |
| `summary_only` | bool | no | false | Compact index mode |
| `token_budget` | int | no | 4000 | Max estimated tokens of the serialized results; an oversized first result is cut and marked `truncated` |
| `min_confidence` | float | no | 0.1 | Floor on effective confidence |
| `track_access` | bool | no | true | `false`: a read that changes nothing |
| `mode` | string | no | hybrid | `lexical`: keywords only, for IDs/paths/numbers; works without the model |
| `explain` | bool | no | false | Ranks, scores and cut reasons; never touches access stats |
| `include_superseded` | bool | no | false | Also return outdated (superseded) memories, with `superseded_by` and `successor_status` |
| `expand_relations` | bool | no | false | Also return entities one relation away from the top 3 results, marked `via: {id, predicate, direction}` |
| `min_similarity` | float | no | 0.3 | Relevance floor: results no keyword matched need this vector cosine; `0` turns it off |
| `created_after`, `created_before`, `event_after`, `event_before`, `source`, `tags`, `aliases` | | no | | Date and metadata filters, as for `list_memories` |

> Results carry `state`, `created_at` and `source` (when set). Entity results carry up to 10 relation previews (`relations`, with relation IDs). An empty result means nothing passed the relevance and confidence filters, not that nothing is stored. With `explain`, cut candidates are listed with a reason: `forgotten`, `superseded`, `below_min_similarity`, `scope_filter`, `type_filter`, `date_filter`, `metadata_filter`, `min_confidence`, `max_results` or `token_budget`.

**Recommended two-step pattern:**

```mermaid
sequenceDiagram
    participant A as Agent
    participant L as Loci

    A->>L: recall_memory(query: "...", summary_only: true)
    L-->>A: Compact results (id + type + preview + score)
    Note over A: Pick relevant IDs
    A->>L: recall_memory(ids: ["id1", "id2"])
    L-->>A: Full content
```

---

### forget_memory

Soft-delete (default) or hard-delete a memory.

```json
{ "memory_id": "01953a2b-...", "reason": "outdated info" }
```

| Param | Type | Required | Default | Notes |
|-------|------|----------|---------|-------|
| `memory_id` | string | yes | | Target memory |
| `reason` | string | no | | Why it's being forgotten |
| `hard_delete` | bool | no | false | Deletes the content, vector and search entries, and replicates; an ID-only tombstone and audit entry remain |

> Soft (default): the memory is marked forgotten, and no query returns it again (fetching it by ID still shows it, marked forgotten).

---

### memory_stats

```json
{}
```

Returns: counts by type and scope, relation count, db size, oldest/newest timestamps, and sync status (pending and deferred ops, unresolved forks).

Optional `group` param filters to a specific project.

---

### memory_inspect

```json
{ "memory_id": "01953a2b-...", "include_relations": true, "include_log": true }
```

`include_relations` defaults to true, `include_log` to false.

Returns: full content, metadata, stored and effective confidence, access history, relations (with relation IDs, for `delete_relation`), and audit log. A read that changes nothing.

---

### memory_context

The working set for the start of a task: with `cwd`, the map (the entities the directory is about and what surrounds them, at most `map.share` of the budget), then pinned memories (followed through supersessions to their current version), then the top active semantic and procedural memories (those linked to the map's anchors first), within a token budget. Changes nothing and needs no model. Pins are managed with `loci pin`.

```json
{ "budget": 1500, "cwd": "/home/me/work/repo/services/api" }
```

| Param | Type | Required | Default | Notes |
|-------|------|----------|---------|-------|
| `group` | string | no | env/config | Your group |
| `budget` | int | no | 2000 | Estimated tokens |
| `cwd` | string | no | — | Your working directory, for the map |

---

### list_memories

Browse newest first, without a query or the embedding model.

```json
{ "type": "procedural", "tags": ["deploy"], "created_after": "2026-03-01", "limit": 20 }
```

Params: `group` (your group), `limit` (1-100, default 20), `cursor`. Filters: `type`, `scope`, `state` (`active` default, `superseded`, `forgotten`, `any`), `created_after`/`created_before`, `event_after`/`event_before` (ISO 8601), `source`, `tags`, `aliases`. Pass `next_cursor` back as `cursor` with the same filters for the next page. The same date and metadata filters work on `recall_memory`.

---

### consolidate_memories

Commit a summary or lesson you wrote from existing memories. With `supersede_sources: true` the sources are replaced by it (default: they stay active).

```json
{ "source_ids": ["01953a...", "01953b..."], "content": "Lesson: ...", "type": "procedural", "supersede_sources": false }
```

Also `group`, `confidence` (default 1.0) and `metadata`. Sources must be active and visible to your group (1-50, no duplicates). Stored with `metadata.derived_from`; group-scoped if any source is.

---

### split_memory

```
split_memory(source_id, atoms: [{content, type, about?, metadata?}], group?)
```

2-12 atoms, one claim each (about 300-800 characters), never `entity`. In one transaction: each atom is stored with `metadata.split_from` = the source and the source's `source`/`event_at` unless it sets its own, its `about` entities are linked, any link of the source no atom names moves to the first atom (`carried_links`), and the source is superseded by the first atom. The source's text stays readable by ID. Replicates as ordinary put, link and supersede ops. `store_memory` returns `too_long: {chars, limit, hint}` above 900 characters (entities excepted); the `long` review queue lists such memories, most pushed and recalled first.

### delete_relation

```json
{ "id": "<relation id from memory_inspect>" }
{ "subject_id": "<memory id>", "object_id": "Scene Automod" }
```

Deletes and replicates; the ID never comes back through sync or import. The pair form rejects an `about` link for good, whether or not it exists: to link that memory to that entity again, supersede the memory. `relations: [...]` takes up to 100 items of either form in one transaction.

---

### store_relation

Link two entity memories.

```json
{
  "subject_id": "01953a2b-...",
  "predicate": "works_at",
  "object_id": "01953a2c-..."
}
```

Both IDs must reference entity-type memories. Deduplicated on the full triple.

**Common predicates:** `owns`, `owns_service`, `part_of`, `contains_service`, `uses`, `calls`, `depends_on`

**`about`** links any memory to the entity it concerns; the object can be a name or alias:

```json
{ "subject_id": "<memory id>", "predicate": "about", "object_id": "Scene Automod" }
```

Or link while storing: `store_memory` with `"about": ["Scene Automod"]`. Give entities `metadata.name` and `metadata.kind` (`org`, `product`, `repo`, `service`, `system`, `person`, `tool`, `other`); an entity stored again under the same name returns the existing one.

---

### Pull

```json
{ "query": "retry a stuck decision", "about": ["Scene Automod"] }
```

Ranks only memories linked to the entity. Without `query`, the linked set is ordered by effective confidence and no model is needed. `list_memories` takes `about` too. When nothing qualifies, retry without `about`.

---

### memory_review

```json
{}
{ "queue": "structure" }
{ "queue": "unlinked", "cursor": "<next_cursor>" }
```

Counts per queue, or a 16 KiB page of items with a suggested fix each. Fix with `store_memory` (`supersedes`), `store_relation` and `delete_relation`; a fixed or rejected item is gone on the next call. `loci review` prints the same.

Catalog entities (`metadata.catalog`) come from `loci map seed`; agents change only their `metadata.local` (`aliases`, `paths`), by superseding with the current content.

---

## CLI Commands

```bash
# Server and model
loci serve                          # MCP server over stdio
loci serve --transport http         # Streamable HTTP at /mcp (--host, --port, --allowed-ip CIDR, --token; LOCI_TOKEN)
loci model download                 # Fetch the embedding model (~90MB, once)
loci model status                   # Model files present? Configured vs stored model

# Search and browse
loci search "rust async patterns"   # Hybrid search from terminal
loci search "x" --explain           # ...with ranks, scores and why candidates were cut
loci search "x" --no-track-access   # A read that changes nothing
loci search --mode lexical E4096    # Keyword-only search; no embedding model needed
loci search "x" --min-similarity 0  # No relevance floor: always return the nearest memories
loci list --tag deploy --limit 10   # Browse newest first (--type --scope --state --created-after/-before
                                    #   --event-after/-before --source --tag --alias --json; --cursor for the next page)
loci inspect <memory-id>            # Full details for one memory
loci stats [--group my-project]     # Counts, size, sync status

# Working set
loci context --budget 1500          # Pins, then top facts and procedures (--group, --json)
loci pin add <id>                   # Pin a memory locally; loci pin rm <id>; loci pin ls
loci relation rm <id>               # Delete a relation (replicates)

# Push (client hooks; see examples/README.md)
loci hook session-start             # Pinned and top memories for a new session
loci hook prompt                    # Memories relevant to the prompt in the hook JSON (stdin)
loci hook subagent-start            # The session block for a subagent (plus task memories if the input has a prompt)
loci hook stop                      # After new tool failures, once: "store a lesson"
                                    #   --format claude|json, --input JSON (instead of stdin),
                                    #   --group G, --guide (add the workflow guide), --lexical (no model)
echo '{"session_id":"s","prompt":"how do we deploy staging"}' | loci hook prompt   # Try it
loci hook stats                     # Follow-up rate (usage proxy): pushed vs later opened
loci hook prompt --remote http://host:8080   # Push from a Loci HTTP server (or LOCI_REMOTE; LOCI_TOKEN is the bearer token)

# Data management
loci export > backup.json           # Export (no embeddings)
loci import backup.json             # Import (ID-preserving, idempotent; re-embeds)
loci sync [DIR]                     # Replicate with other machines via a shared directory (docs/sync.md)
loci reset                          # Delete everything (confirms)

# Catalog
loci map seed ros.json workspace.json --dry-run   # Preview a seed from source snapshots (JSON report)
loci map seed ros.json workspace.json             # Write it, one transaction

# Maintenance
loci compact                        # Compact + promote (decay is computed at read time)
loci compact --dry-run              # Preview what compact would do; change nothing
loci compact --candidates           # Bundles (JSON) for consolidate_memories
loci cleanup --dry-run              # Preview stale candidates
loci cleanup                        # Hard-delete stale memories
loci doctor                         # Health check: schema, model, integrity
loci doctor --rebuild-index         # Repair the alias/tag index
loci re-embed                       # Re-embed all memories (after a model change)
LOCI_LOG_LEVEL=warn loci eval tests/fixtures/eval/*.json  # Retrieval and push quality on fixtures (--real-model, --json, --min-similarity)
```

---

## Metadata Examples

**Episodic:**
```json
{ "event_at": "2026-02-22T14:00:00Z", "session_id": "sess_abc123", "source": "PROJ-123" }
```

**Semantic:**
```json
{ "category": "preference", "subject": "programming_language" }
```

**Procedural:**
```json
{ "trigger": "deployment", "steps": ["test", "build", "deploy"], "version": 2 }
```

**Entity:**
```json
{ "entity_type": "service", "name": "payments-api", "aliases": ["payments", "pay-api"], "tags": ["backend"] }
```

`source`, `event_at`, `tags` and `aliases` are the conventional keys: validated on store, filterable in `recall_memory` and `list_memories`, and `name`, `aliases` and `tags` feed keyword search. Everything else is free-form.

---

## Configuration Defaults

All optional, in `~/.loci/config.toml`; every key with its default is in [config.example.toml](../config.example.toml).

```toml
[server]
transport = "stdio"            # or "http" (Streamable HTTP)
host = "127.0.0.1"             # HTTP only
port = 8080
allowed_ips = ["127.0.0.0/8", "::1/128"]   # HTTP only: client ranges (CIDR or single address)
# token = "..."                # HTTP only: required bearer token; LOCI_TOKEN overrides; clients send it to `remote`
# remote = "http://host:8080"   # Client: `loci hook` pushes from this server, not the local database; LOCI_REMOTE overrides
log_level = "info"

[storage]
db_path = "~/.loci/memory.db"
default_group = "default"      # Your project; LOCI_GROUP overrides it
group_from_git = false         # Group = the cwd's git repository name (worktrees count as their main repo)
group_visibility = "wall"      # "rank": groups only rank, except isolated_groups
isolated_groups = []           # Walled in "rank" mode, both directions
# [storage.group_paths]        # cwd prefix -> group; longest match wins, beats group_from_git
# "~/work/acme" = "acme"

[retrieval]
default_max_results = 5        # Results per recall
recall_token_budget = 4000     # Max tokens in response
rrf_k = 60                     # RRF merge constant
dedup_threshold = 0.92         # Cosine sim for dedup gate
similar_threshold = 0.80       # store_memory reports [this, dedup) as `similar`
similar_lexical_score = 0.4    # ...plus lexical matches of shared rare terms; 0 = off
min_similarity = 0.3           # Recall drops non-keyword results below this cosine; 0 = off
confidence_weight = 0.5        # Ranking: rrf * (1 - w + w * effective confidence)
candidate_limit = 50           # Candidates per channel before filtering (1-4096)
relation_preview_limit = 10    # Relation previews per entity result

[maintenance]
episodic_half_life_days = 95   # Wall-clock half-life of episodic confidence
semantic_half_life_days = 480  # Semantic/procedural/entity
compaction_age_days = 30       # Compact episodics older than this
compaction_min_group_size = 5  # Min group size to trigger compaction
promotion_threshold = 3        # Similar episodics needed for promotion
promotion_similarity = 0.88    # Cosine sim for promotion clustering
cleanup_confidence_floor = 0.05 # Below this = cleanup candidate
cleanup_no_access_days = 90    # Days without access before eligible

[sync]
# dir = "~/loci-sync"          # Default directory for loci sync
# machine_id = "laptop"        # Optional stable name

[push]
max_results = 5                # Memories per prompt push (1-20)
token_budget = 600             # Estimated tokens per prompt push
session_budget = 1500          # Estimated tokens for the session-start block
min_words = 3                  # Shorter prompts push nothing
segment_words = 3              # Shorter sentence fragments merge into a neighbour
min_similarity = 0.4           # Relevance floor for pushed memories
min_standout = 0.05            # A segment's best match must stand out from its neighbours
margin = 0.1                   # Only memories close to a segment's best match
hub_weight = 1.0               # Penalize hub memories (close to everything); 0 = off
hub_penalty = 0.01             # Per earlier push nobody opened
max_segments = 8               # Prompt sentences scored separately
mode = "legacy"                # Ranking rules: "legacy" or "fused" (a cosine needs a second signal)
strong_similarity = 0.55       # Fused: a cosine that qualifies on its own
fused_similarity = 0.35        # Fused: cosine floor when a rare term or named entity backs the match
rare_share = 0.02              # Fused: a prompt term is rare in at most this share of active memories
entity_kinds = ["service", "repo", "product"]# Fused: entity kinds whose mention anchors a push
entity_results = 1             # Fused: memories pushed per named entity (0-5)
gate_words = 6                 # Fused: shorter prompts load the model only with a rare term or entity
episodic = "double"            # Fused: episodes need "backed" (one signal), "double" (both) or "never"
```

---

## Environment Variables

```bash
LOCI_DB=/path/to/memory.db      # Override database path
LOCI_GROUP=my-project           # Override default group
LOCI_LOG_LEVEL=debug            # Override log level
LOCI_TOKEN=...                  # Override server.token: the bearer token the HTTP transport requires (and a client sends)
LOCI_REMOTE=http://host:8080    # Override server.remote: `loci hook` calls this Loci server
LOCI_BIN=~/.cargo/bin/loci      # opencode plugin and pi extension: the loci binary (default: loci on PATH)
LOCI_HOOK_TIMEOUT_MS=15000      # opencode plugin and pi extension: longest wait for a hook
LOCI_PUSH_DEBUG=1               # loci hook: print each prompt segment's candidates and scores to stderr
```

---

## File Locations

```
~/.loci/
  config.toml      # Configuration (optional)
  memory.db        # SQLite database (check it with loci doctor, not the system sqlite3)
  models/
    model.onnx     # Embedding model (~90MB)
    tokenizer.json # HuggingFace tokenizer
```
