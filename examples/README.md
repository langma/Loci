# Client setup: pull and push

Loci supports three agent harnesses: **Claude Code**, **opencode** and **pi**. Each gets
memory two ways, and both are needed:

- **Pull**: the MCP tools (`recall_memory`, `store_memory`, ...), with a workflow guide in
  the server instructions. This carries mid-task lookups and anything a worker needs.
- **Push**: hooks call `loci hook <event>`, which injects relevant memories without the
  model having to ask. It catches what the model doesn't know to look for: in one
  harness's month of logs, 44% of interactive sessions never pulled memory at all.

Push stays relevant. It reads only what you typed: pasted code, logs and quotes are
ignored, and messages delivered by the harness (an agent's report, a task notification)
push nothing. Each sentence is matched on its own, a match has to stand out from the
rest, and "hub" memories that loosely match everything are held back. (A message that
contains such a tag is skipped even if you typed it; the tools still work.) Push also stays
cheap. A prompt push sends pointers (type, date, a 160-character preview,
the ID to hydrate) rather than full memories, above a relevance floor
(`push.min_similarity`, 0.4; content keyword matches on all of a sentence's words qualify regardless), never
the same memory twice in a session, and nothing for short or bare-assent prompts ("ok,
sounds good"). The session-start block shows pinned memories in full (you chose them)
and the top facts and procedures as pointers. Pushing never touches access stats, and
its state is local. `loci hook stats` shows how many pushed memories the agent later
opened: a usage signal, not proof of relevance.

Install Loci (`cargo install --path .`) and the model (`loci model download`) first.
The examples call `loci` from `PATH`; use a full path (for example `~/.cargo/bin/loci`)
if your client doesn't inherit your shell's `PATH`. Set `LOCI_BIN` for the opencode and
pi adapters.

## Claude Code

1. Pull, for every project: `claude mcp add --scope user loci -- loci serve`
2. Push: merge [`claude-code/settings.json`](claude-code/settings.json) into
   `~/.claude/settings.json`:

   | Hook | `loci hook` | Injects |
   |---|---|---|
   | `SessionStart` | `session-start` | pinned and top facts and procedures |
   | `UserPromptSubmit` | `prompt` | memories relevant to the prompt |
   | `SubagentStart` | `subagent-start` | the session block (Claude Code passes no task text, so task lookups are pulls) |
   | `Stop` | `stop` | after new tool failures, once: "store a procedural lesson" |

   User hooks apply in every project: hook entries merge across settings levels, so
   project settings add to them rather than replace them. `disableAllHooks` and managed
   (organization) hook policy can still turn them off.
3. The example also sets `"autoMemoryEnabled": false`, so Claude Code's own memory
   files don't compete with Loci.

Claude Code loads the MCP server instructions itself, so session start doesn't need
`--guide`.

## opencode

1. Pull: add the `loci` entry from [`opencode/opencode.json`](opencode/opencode.json) to
   `~/.config/opencode/opencode.json`. opencode puts the server instructions in every
   system prompt, subagents included.
2. Push: copy [`opencode/loci.js`](opencode/loci.js) to `~/.config/opencode/plugins/`.
   On each user message (task subagents included) it makes one `loci hook prompt` call:
   the session-start block on a session's first message, plus memories relevant to the
   message, added as a synthetic part the model sees. A message waits at most
   `LOCI_HOOK_TIMEOUT_MS` (default 15 s, also read by the pi extension; a cold hybrid push
   takes about a second), after
   which the call is killed and the message goes on without memories.

opencode has no hook that can stop the agent at the end of a turn, so the stop nudge
isn't available there.

## pi

1. Pull: add [`pi/mcp.json`](pi/mcp.json) to `~/.pi/agent/mcp.json`. Keep
   `"exposure": "direct"`: pi's default exposure hides MCP tools from the model.
2. Push: copy [`pi/loci.ts`](pi/loci.ts) to `~/.pi/agent/extensions/` (loaded globally).
   pi doesn't show MCP server instructions for direct tools, so the extension adds the
   workflow guide as a stable system-prompt section (`--guide`), then pushes memories per
   prompt and nudges for a lesson after tool failures (`agent_before_settle`).

Subagents that run as child pi processes loading global extensions (like pi's example
subagent) get the same push. pi has no single subagent model, so check yours; a worker
can only hydrate pointers if its tool list allows the `mcp__loci__` tools.

## Remote HTTP server

For a Loci server on another machine, run `loci serve --transport http` there (see
[Getting started](../docs/getting-started.md#http-server): `--allowed-ip` ranges and a
`LOCI_TOKEN` bearer token) and point the clients at it. The configs in [`http/`](http/):

- [`server.toml`](http/server.toml): the server's `[server]` section.
- [`client.toml`](http/client.toml): a client's `[server] remote`, for push.
- [`mcp.json`](http/mcp.json): Claude Code (`claude mcp add-json loci '<json>'`, or a
  project `.mcp.json`).
- [`opencode.json`](http/opencode.json): opencode (`type: remote`).
- [`pi-mcp.json`](http/pi-mcp.json): pi's `~/.pi/agent/mcp.json`.

Each reads the token from `LOCI_TOKEN` in the client's environment.

For push, set `LOCI_REMOTE=http://loci.internal:8080` (and `LOCI_TOKEN`) in the same
environment, or `remote` in the client's `~/.loci/config.toml`. The Claude Code hooks, the
opencode plugin and the pi extension all run `loci hook`, which then asks the server
instead of opening a database, so they need no other change and the machine needs no
database or model. Without `LOCI_REMOTE` they push from a local database.

## Tuning and checking

```toml
[push]
max_results = 5        # memories per prompt
token_budget = 600     # estimated tokens per prompt push
session_budget = 1500  # estimated tokens for the session-start block
min_words = 3          # shorter prompts push nothing
min_similarity = 0.4   # relevance floor for pushed memories
min_standout = 0.05    # a sentence's best match must stand out from its neighbours
margin = 0.1           # only memories close to that best match
hub_weight = 1.0       # hold back memories that loosely match everything; 0 = off
hub_penalty = 0.01     # per earlier push nobody opened
max_segments = 8       # sentences scored separately per prompt
```

`LOCI_PUSH_DEBUG=1` makes `loci hook` print each sentence's candidates and scores to
stderr, which helps when tuning these.

- `loci hook stats` reports pushes, sessions and the follow-up rate: pushes later opened
  with `recall_memory(ids)`, each open crediting one push (the latest of that memory in
  the last day). It is a usage proxy, not precision: a preview is sometimes enough, and
  an open doesn't prove relevance. If it stays low, raising `min_similarity` trims weak
  semantic matches, but not keyword or tag matches or the session-start block.
- `loci eval` reports push recall, precision and false positives on fixtures (as a
  prompt hook in a fresh session).
- A per-prompt push loads the embedding model, about 0.8 s on a laptop. `loci hook prompt
  --lexical` skips the model (about 50 ms) at some cost in recall. Without the model, push
  falls back to keyword matching on its own.
- Hooks never fail the client: on any error, a broken config included, they print
  nothing and exit 0, logging to stderr.
- The adapter tests (`tests/adapters_test.rs`) need Node; the pi one needs a Node that
  runs TypeScript (22.18 or newer) and is skipped otherwise.
