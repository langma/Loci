# Getting Started

## Quick Setup

```mermaid
graph LR
    A["1. Install"] --> B["2. Download Model"] --> C["3. Connect agent<br/>(MCP + hooks)"] --> D["4. Check push<br/>follow-ups"] --> E["Ready"]

    style A fill:#e8f5e9,stroke:#2e7d32
    style E fill:#e3f2fd,stroke:#1565c0
```

---

## 1. Install

From crates.io:

```bash
cargo install loci-mcp
```

Or from a checkout of this repository:

```bash
cargo install --path .
```

Building needs Rust 1.94 or newer. Inside the repo, `rust-toolchain.toml` pins the toolchain Loci is tested with (1.100); rustup installs it on the first build.

This builds a single `loci` binary. No runtime dependencies.

## 2. Download the Embedding Model

```bash
loci model download
```

Downloads all-MiniLM-L6-v2 (~90MB ONNX model + tokenizer) to `~/.loci/models/`, once. Nothing downloads automatically: without the model, the server still starts, keyword search (`mode: lexical`), browsing and the context block work, and storing or hybrid recall report "model unavailable" until you run this. `loci model status` checks the files.

## 3. Connect Your Agent

Loci supports **Claude Code**, **opencode** and **pi**, each with two parts:

- **Pull (MCP):** the memory tools, plus a short workflow guide in the server instructions (`src/tools/instructions.md`): when to recall, what to store as which type, superseding outdated facts, what an empty result means, never storing secrets. No CLAUDE.md snippet or skill is needed; earlier versions asked for a `## Memory` section in `CLAUDE.md`, which you can delete.
- **Push (hooks):** `loci hook <event>` injects pinned and top memories at session start and memories relevant to each prompt, so the model sees them without asking. Prompt pushes are pointers (type, date, preview, ID) above a relevance floor; nothing repeats within a session, and prompts like "ok, sounds good" push nothing.

For Claude Code:

```bash
claude mcp add --scope user loci -- loci serve
```

and merge [`examples/claude-code/settings.json`](../examples/claude-code/settings.json) into `~/.claude/settings.json`. For opencode and pi, see [examples/README.md](../examples/README.md).

> `LOCI_GROUP` (or `[storage] default_group`, or the working directory through `[storage] group_paths` and `group_from_git`) is the group (project) memories are stored in and read from. Episodic memories default to group scope; other types default to global unless stored with `scope: "group"`.

## 4. Check Push Follow-ups

After a few sessions, `loci hook stats` reports how many pushed memories the agent later opened with `recall_memory(ids)`. It's a usage signal rather than a precision measure: a preview is sometimes enough, and opening one doesn't prove it was relevant. If few are opened, raising `[push] min_similarity` (default 0.4) trims weak semantic matches; keyword and tag matches and the session-start block aren't affected.

---

## Verify It Works

```bash
# Start the server manually (blocks on stdin — that's normal)
loci serve

# Check stats from the CLI
loci stats

# Search your memories
loci search "deployment workflow"
```

---

## How It Works in Practice

```mermaid
sequenceDiagram
    participant User
    participant Agent as AI Agent
    participant Loci

    Note over Agent,Loci: Session Start
    Agent->>Loci: recall_memory(query: "user preferences",<br/>summary_only: true)
    Loci-->>Agent: [{id: "abc", type: "semantic",<br/>preview: "Prefers Rust over Go..."}]

    Note over User,Agent: During Session
    User->>Agent: "I've switched to using bun instead of npm"
    Agent->>Loci: recall_memory(query: "JS package manager preference",<br/>summary_only: true)
    Loci-->>Agent: [{id: "abc", preview: "Prefers npm for JS projects"}]
    Agent->>Loci: store_memory(content: "User prefers bun<br/>over npm for JS projects",<br/>type: "semantic", supersedes: "abc")
    Loci-->>Agent: {id: "def", superseded: "abc"}

    Note over User,Agent: Later in Session
    User->>Agent: "Set up the project like we did last time"
    Agent->>Loci: recall_memory(query: "project setup workflow",<br/>summary_only: true)
    Loci-->>Agent: [{id: "ghi", type: "procedural",<br/>preview: "Standard project scaffold..."}]
    Agent->>Loci: recall_memory(ids: ["ghi"])
    Loci-->>Agent: Full procedural memory with steps

    Note over Agent,Loci: Session End
    Agent->>Loci: store_memory(content: "Session summary:<br/>migrated build tool to bun...",<br/>type: "episodic")
```

---

## CLI Commands

| Command | Description |
|---------|-------------|
| `loci serve [--transport]` | Start MCP server (stdio or sse) |
| `loci model download` | Pre-download the embedding model |
| `loci search <query>` | Search memories from terminal (`--explain` shows ranks and cut reasons) |
| `loci stats [--group GROUP]` | Memory statistics |
| `loci inspect <id>` | Full memory details |
| `loci export` | Export all memories as JSON |
| `loci import <file>` | Import memories from JSON |
| `loci compact` | Run maintenance (compact + promote; decay is computed at read time) |
| `loci compact --dry-run` | Preview what compaction and promotion would do, without changing anything |
| `loci cleanup [--dry-run]` | Preview or delete stale memories |
| `loci doctor` | Database health check + diagnostics |
| `loci re-embed` | Re-embed all memories (after model change) |
| `loci reset` | Delete all memories (requires confirmation) |

---

## Configuration

Create `~/.loci/config.toml` (optional — all values have sensible defaults):

```toml
[server]
transport = "stdio"  # or "sse" for HTTP transport
log_level = "info"
host = "127.0.0.1"   # only used with sse transport
port = 8080           # only used with sse transport

[storage]
db_path = "~/.loci/memory.db"
default_group = "default"

[embedding]
provider = "local"
model = "all-MiniLM-L6-v2"
cache_dir = "~/.loci/models"

[retrieval]
default_max_results = 5
recall_token_budget = 4000
rrf_k = 60
dedup_threshold = 0.92
min_similarity = 0.3        # recall usually returns nothing for queries unrelated to any memory; 0 = off

[maintenance]
episodic_half_life_days = 95
semantic_half_life_days = 480
compaction_age_days = 30
cleanup_confidence_floor = 0.05
cleanup_no_access_days = 90
```

### Environment Variable Overrides

| Variable | Overrides | Example |
|----------|-----------|---------|
| `LOCI_DB` | `storage.db_path` | `LOCI_DB=/tmp/test.db loci serve` |
| `LOCI_GROUP` | `storage.default_group` | `LOCI_GROUP=my-project loci serve` |
| `LOCI_LOG_LEVEL` | `server.log_level` | `LOCI_LOG_LEVEL=debug loci serve` |

---

## Maintenance

Run periodically to keep the memory store healthy:

```bash
# Preview the maintenance cycle without changing anything
loci compact --dry-run

# Maintenance cycle: compact old episodics, promote repeated patterns to semantic
loci compact

# Preview what would be cleaned up
loci cleanup --dry-run

# Actually delete stale memories (confidence < 0.05, no access in 90+ days)
loci cleanup
```

```mermaid
graph LR
    A["loci compact"] --> C["Compact old<br/>episodics"]
    C --> D["Promote repeated<br/>patterns"]

    E["loci cleanup<br/>--dry-run"] --> F["Preview<br/>candidates"]
    F --> G["loci cleanup"] --> H["Hard delete<br/>stale memories"]

    style A fill:#d4edda,stroke:#333
    style E fill:#fff3cd,stroke:#333
    style G fill:#fce4ec,stroke:#333
```

---

## File Locations

| Path | Contents |
|------|----------|
| `~/.loci/config.toml` | Configuration (optional) |
| `~/.loci/memory.db` | SQLite database (all memories) |
| `~/.loci/models/` | Cached ONNX model + tokenizer |

## Remote Server (SSE)

For remote deployment, Loci supports Streamable HTTP transport:

```toml
# ~/.loci/config.toml
[server]
transport = "sse"
host = "0.0.0.0"
port = 8080
```

Start the server:

```bash
loci serve
# or override on the command line:
loci serve --transport sse
```

The MCP endpoint will be available at `http://<host>:<port>/mcp`. This is Streamable HTTP (one endpoint); `sse` is the historical name of the setting.

Note: binding `0.0.0.0` is not enough for remote clients today. The MCP SDK only accepts requests whose `Host` header is `localhost`, `127.0.0.1` or `::1` (DNS-rebinding protection), and Loci doesn't yet expose a setting for more hosts, so reach it through a local tunnel or reverse proxy that presents a loopback `Host`.

---

## Diagnostics

Run `loci doctor` to check database health:

```bash
loci doctor
```

This reports schema version, database integrity, embedding model status, row counts, and sqlite-vec version. If the configured embedding model differs from the one used to create existing embeddings, run:

```bash
loci re-embed
```

This re-embeds all active memories with the currently configured model.

---

## Backup and Restore

```bash
# Export all memories (no embeddings — they're re-generated on import)
loci export > backup.json

# Import into a fresh database
loci import backup.json

# Or just copy the SQLite file
cp ~/.loci/memory.db ~/backups/memory.db.bak
```
