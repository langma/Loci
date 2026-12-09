# Cheatsheet

Quick reference for all Loci MCP tools, CLI commands, and configuration.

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
| `supersedes` | string | no | | ID of memory this replaces |
| `confidence` | float | no | 1.0 | 0.0–1.0 |

> **Dedup:** If content is ≥0.92 cosine similar to an existing same-type memory, the existing one is updated (confidence boosted, timestamp bumped) instead of creating a duplicate. Skipped when `supersedes` is set.

> **Similar:** Active same-type memories visible to your group with cosine in `[0.80, 0.92)` come back as `similar: [{id, preview, similarity}]` (at most 3). If one is outdated, store again with `supersedes`. Omitted when empty.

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
| `hard_delete` | bool | no | false | Permanent removal from all tables |

---

### memory_stats

```json
{}
```

Returns: counts by type, scope, relation count, db size, oldest/newest timestamps.

Optional `group` param filters to a specific project.

---

### memory_inspect

```json
{ "memory_id": "01953a2b-...", "include_relations": true, "include_log": true }
```

Returns: full content, metadata, confidence, access history, relations, and audit log.

---

### list_memories

Browse newest first, without a query or the embedding model.

```json
{ "type": "procedural", "tags": ["deploy"], "created_after": "2026-03-01", "limit": 20 }
```

Filters: `type`, `scope`, `state` (`active` default, `superseded`, `forgotten`, `any`), `created_after`/`created_before`, `event_after`/`event_before` (ISO 8601), `source`, `tags`, `aliases`. Pass `next_cursor` back as `cursor` with the same filters for the next page. The same date and metadata filters work on `recall_memory`.

---

### consolidate_memories

Commit a summary or lesson you wrote from existing memories.

```json
{ "source_ids": ["01953a...", "01953b..."], "content": "Lesson: ...", "type": "procedural", "supersede_sources": false }
```

Sources must be active and visible to your group (1-50, no duplicates). Stored with `metadata.derived_from`; group-scoped if any source is.

---

### delete_relation

```json
{ "id": "<relation id from memory_inspect>" }
```

Deletes and replicates; the ID never comes back through sync or import.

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

**Common predicates:** `works_at`, `manages`, `part_of`, `related_to`, `depends_on`, `created_by`, `owns`

---

## CLI Commands

```bash
# Server
loci serve                          # Start MCP server (stdio)

# Model
loci model download                 # Pre-download embedding model

# Search
loci search "rust async patterns"   # Hybrid search from terminal
loci search "x" --explain           # ...with ranks, scores and why candidates were cut
loci search --mode lexical E4096    # Keyword-only search; no embedding model needed
loci search "x" --min-similarity 0  # No relevance floor: always return the nearest memories
loci list --tag deploy --limit 10   # Browse newest first; --cursor for the next page
loci doctor --rebuild-index         # Repair the alias/tag index
loci relation rm <id>               # Delete a relation (replicates)
loci context --budget 1500          # Pins, then top facts/procedures
echo '{"session_id":"s","prompt":"how do we deploy staging"}' | loci hook prompt   # What a prompt hook would push
loci hook stats                     # Follow-up rate (usage proxy): pushed vs later opened
loci pin add <id>                   # Pin a memory locally (rm, ls)

# Inspect
loci stats                          # Global stats
loci stats --group my-project       # Group-filtered stats
loci inspect <memory-id>            # Full details for one memory

# Data management
loci export > backup.json           # Export (no embeddings)
loci import backup.json             # Import (re-embeds)
loci reset                          # Delete everything (confirms)

# Maintenance
loci compact                        # Compact + promote (decay is computed at read time)
loci compact --dry-run              # Preview what compact would do; change nothing
loci compact --candidates           # Bundles (JSON) for consolidate_memories
LOCI_LOG_LEVEL=warn loci eval tests/fixtures/eval/*.json  # Retrieval quality on fixtures (--real-model, --json, --min-similarity)
loci cleanup --dry-run              # Preview stale candidates
loci cleanup                        # Hard-delete stale memories
```

---

## Metadata Examples

**Episodic:**
```json
{ "event_date": "2026-02-22", "session_id": "sess_abc123", "summary": true }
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
{ "entity_type": "person", "name": "John Smith", "aliases": ["John", "JS"] }
```

---

## Configuration Defaults

```toml
[retrieval]
default_max_results = 5        # Results per recall
recall_token_budget = 4000     # Max tokens in response
rrf_k = 60                     # RRF merge constant
dedup_threshold = 0.92         # Cosine sim for dedup gate
similar_threshold = 0.80       # store_memory reports [this, dedup) as `similar`
min_similarity = 0.3           # Recall drops non-keyword results below this cosine; 0 = off

[maintenance]
episodic_half_life_days = 95   # Wall-clock half-life of episodic confidence
semantic_half_life_days = 480  # Semantic/procedural/entity
compaction_age_days = 30       # Compact episodics older than this
compaction_min_group_size = 5  # Min group size to trigger compaction
promotion_threshold = 3        # Similar episodics needed for promotion
promotion_similarity = 0.88    # Cosine sim for promotion clustering
cleanup_confidence_floor = 0.05 # Below this = cleanup candidate
cleanup_no_access_days = 90    # Days without access before eligible
```

---

## Environment Variables

```bash
LOCI_DB=/path/to/memory.db     # Override database path
LOCI_GROUP=my-project           # Override default group
LOCI_LOG_LEVEL=debug            # Override log level
```

---

## File Locations

```
~/.loci/
  config.toml      # Configuration (optional)
  memory.db        # SQLite database
  models/
    model.onnx     # Embedding model (~30MB)
    tokenizer.json # HuggingFace tokenizer
```
