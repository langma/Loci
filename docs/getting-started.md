# Getting Started

## Quick Setup

```mermaid
graph LR
    A["1. Install"] --> B["2. Download Model"] --> C["3. Configure MCP"] --> D["4. (Optional)<br/>session hook"] --> E["Ready"]

    style A fill:#e8f5e9,stroke:#2e7d32
    style E fill:#e3f2fd,stroke:#1565c0
```

---

## 1. Install

```bash
cargo install --path .
```

Building needs Rust 1.94 or newer. Inside the repo, `rust-toolchain.toml` pins the toolchain Loci is tested with (1.100); rustup installs it on the first build.

This builds a single `loci` binary. No runtime dependencies.

## 2. Download the Embedding Model

```bash
loci model download
```

Downloads all-MiniLM-L6-v2 (~30MB ONNX model + tokenizer) to `~/.loci/models/`. This happens automatically on first use, but pre-downloading avoids the initial delay.

## 3. Connect to Claude Code

```bash
claude mcp add loci -- loci serve
```

Or add manually to your `.mcp.json` (project-level or global `~/.claude/.mcp.json`):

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

> `LOCI_GROUP` scopes episodic memories to the current project. Global memories (semantic, procedural, entity) are visible everywhere.

## 4. Agent Instructions

Nothing to add. When an agent connects, Loci sends a short workflow guide in the MCP `instructions` field (the source is `src/tools/instructions.md`), and clients such as Claude Code load it into the model's context. It covers when to recall (at the start of a task and before assuming), progressive disclosure (summaries, then full content by ID), what to store as which memory type, superseding outdated facts instead of adding contradictions, and never storing secrets. Each tool's own description covers its parameters. Earlier versions asked you to paste a `## Memory` section into `CLAUDE.md`; that is no longer needed, and you can delete it.

Optional: preload memories at session start with a Claude Code `SessionStart` hook (in `~/.claude/settings.json` or `.claude/settings.json`):

```json
{ "hooks": { "SessionStart": [ { "hooks": [ { "type": "command", "command": "loci context --budget 1500" } ] } ] } }
```

It prints pinned memories, then the top facts and procedures, within the budget, without changing any memory.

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
