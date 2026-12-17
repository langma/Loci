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
| `loci serve [--transport] [--host] [--port] [--allowed-ip] [--token]` | Start MCP server (stdio or http) |
| `loci hook <event> [--remote URL]` | Push for client hooks, from the local database or a remote server |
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
transport = "stdio"  # or "http" for Streamable HTTP
log_level = "info"
host = "127.0.0.1"   # only used with http transport
port = 8080           # only used with http transport
allowed_ips = ["127.0.0.0/8", "::1/128"]  # http: client IP ranges
# token = "..."      # http: required bearer token (prefer LOCI_TOKEN); a client sends it to `remote`
# remote = "http://loci.internal:8080"   # client: `loci hook` calls this server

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
| `LOCI_TOKEN` | `server.token` | `LOCI_TOKEN=... loci serve --transport http` (a client sends it to `remote`) |
| `LOCI_REMOTE` | `server.remote` | `LOCI_REMOTE=http://loci.internal:8080 loci hook prompt` |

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

## HTTP Server

Besides stdio, Loci serves MCP over Streamable HTTP (one endpoint, `/mcp`):

```toml
# ~/.loci/config.toml
[server]
transport = "http"
host = "0.0.0.0"
port = 8080
allowed_ips = ["127.0.0.1", "10.20.0.0/16"]   # CIDR blocks or single addresses
```

```bash
export LOCI_TOKEN=$(openssl rand -hex 32)      # the required bearer token
loci serve                                     # transport from the config
# or everything on the command line:
loci serve --transport http --host 0.0.0.0 --port 8080 \
  --allowed-ip 127.0.0.1 --allowed-ip 10.20.0.0/16
```

The endpoint is `http://<host>:<port>/mcp`.

**Admission.** Every request is checked, IP first:

1. The peer address of the connection must be inside `server.allowed_ips` (`--allowed-ip`,
   repeatable or comma-separated; it replaces the list). The default is loopback only,
   so binding `0.0.0.0` alone admits nobody else. A rejected peer gets `403`. Behind a
   reverse proxy the peer is the proxy, so list the proxy's address and let it do the
   per-client filtering.
2. With a token (`server.token`, `LOCI_TOKEN` or `--token`), the request must carry
   `Authorization: Bearer <token>`; otherwise `401`. Without a token there is no
   authentication. Prefer `LOCI_TOKEN` over `--token`, which shows in the process list.

This is rudimentary access control. The token is static and shared, the transport is
plain HTTP (the token and every memory cross the network in the clear), and a client
that gets in can read, change and forget all memories. Keep it on a trusted network, or
terminate TLS in front of it.

The `Host` header is checked only for a loopback-bound server without a token (DNS
rebinding protection: it must then be `localhost`, `127.0.0.1` or `::1`). With a token,
or bound to a non-loopback address, any `Host` is accepted. Binding beyond loopback
without a token logs a warning.

`SIGINT` and `SIGTERM` shut it down: open sessions are closed and the process exits 0.

One HTTP server serves clients in many directories, so it doesn't map its own working
directory to a group; clients pass `group` or the server's `default_group` applies. The
server instructions tell an agent on an HTTP server to pass `group` (the repo name) on
every call; stdio users don't see that sentence, since their server maps the project
itself. Remote hooks (below) add the group the client resolved to the session block, so
the agent is told its project name once.
Client configs are in [`examples/http`](../examples/http).

### Push from a remote server

`loci hook` normally reads the local database. On a machine that shares a server, point
it at the server instead and the push comes from there:

```bash
export LOCI_REMOTE=http://loci.internal:8080    # or [server] remote = "..." in config.toml
export LOCI_TOKEN=...                           # the server's token, if it has one
echo '{"session_id":"s","prompt":"how do we deploy staging"}' | loci hook prompt
# one-off: loci hook prompt --remote http://loci.internal:8080
```

With `remote` set, the hook opens no local database and loads no model; the client
configs, adapters and `settings.json` hooks need no other change, since they call
`loci hook`. The client POSTs to `/hook/<event>` on the same port and passes the same
admission as the MCP endpoint (`allowed_ips`, then the bearer token).

What runs where:

- **The client** resolves what depends on its own machine and sends the result: the
  group (`--group`, `LOCI_GROUP`, or its `group_paths` and `group_from_git`), where the
  session works (its `[map.anchors]` prefixes and git checkout, for the session-start
  map) and, for `stop`, the tool-failure count from its transcript. The server never
  reads a path a client names. A client's `[map] anchor_from_git` and `[map.anchors]`
  therefore apply, but the entities they name must exist on the server.
- **The server** scores, records and formats nothing for a particular client: it uses its
  own database, embedding model and `[push]`/`[retrieval]` settings, so push tuning is
  the server's. What it pushed to a session is recorded there, so novelty (never twice
  per session) and `loci hook stats` are the server's too. A session id shared by two
  machines shares its history.
- **No group from the client** means the server's `default_group`, as for its tools.

A hook never fails its client: an unreachable server, a wrong token or a timeout (3 s to
connect, 10 s in all) prints nothing, writes the reason to stderr and exits 0.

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
