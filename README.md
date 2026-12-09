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
  <img src="https://img.shields.io/badge/rust-1.94+-7c3aed?style=flat-square&logo=rust&logoColor=white" alt="rust" />
  <img src="https://img.shields.io/badge/MCP-compatible-7c3aed?style=flat-square" alt="MCP" />
</p>

<p align="center">
  <a href="docs/getting-started.md">Get started</a> · <a href="docs/cheatsheet.md">Cheatsheet</a> · <a href="docs/architecture.md">Architecture</a> · <a href="docs/why.md">Why Loci?</a>
</p>

---

AI agents forget everything between sessions. Loci gives them a memory that lasts: they
remember your preferences, how your systems work, what was decided last week, and the fix
for the problem they hit yesterday. It all lives in one SQLite file on your machine.

Memories come in four kinds, as in human memory: **episodic** (what happened),
**semantic** (what's true), **procedural** (how to do things) and **entity** (who and
what exists, and how they relate). Each ages and behaves in its own way.

## What it does

- **Finds the right memory.** Meaning-based and keyword search together, with local
  embeddings: no API key, no network. A question unrelated to anything stored returns
  nothing, rather than its nearest guess.
- **Brings memory to the agent, not just on request.** Hooks put relevant memories in
  front of the agent at the start of a session and with each prompt, alongside the tools
  it can call itself. ([Client setup](examples/README.md))
- **Stays current.** Near-duplicates merge, outdated facts are superseded rather than
  contradicted, and unused memories fade over time.
- **Stays small.** Short summaries first and full detail on request, within a token budget.
- **Keeps a working set.** Pin the memories that matter most; they lead every session.
- **Connects things.** Entities form a small graph that search can follow.
- **Lets the agent tidy up.** It can summarize old notes into lessons, and maintenance
  compacts, promotes and cleans up when you run it.
- **Syncs between machines.** Each machine keeps its own database and exchanges small op
  files through any shared folder; deletions stay deleted. ([Sync](docs/sync.md))
- **Explains itself.** See why a result ranked where it did, and measure retrieval
  quality on your own fixtures.

## Works with

**Claude Code**, **opencode** and **pi** have tested setups, covering both the tools and the
hooks. Any other MCP client gets the tools, plus a built-in guide on how to use them;
no prompt snippet or skill file needed.

## Get started

```bash
cargo install loci-mcp      # the `loci` binary
loci model download         # the local embedding model, once (~90MB)
claude mcp add --scope user loci -- loci serve
```

Then add the hooks for your client from [examples/](examples/README.md). The
[getting-started guide](docs/getting-started.md) walks through everything, including
opencode and pi.

## Learn more

| | |
|---|---|
| [Getting Started](docs/getting-started.md) | Install, connect your agent, check it works |
| [Client setup](examples/README.md) | Claude Code, opencode and pi: tools and hooks |
| [Cheatsheet](docs/cheatsheet.md) | Every tool, command, hook and setting |
| [Architecture](docs/architecture.md) | How search, storage and maintenance work |
| [Sync](docs/sync.md) | Sharing memories between machines |
| [Why Loci?](docs/why.md) | The design ideas, and what Loci deliberately isn't |
| [Product spec](loci-prd.md) | The full specification |

## The name

Named for the *method of loci*, the ancient memory technique of placing things to
remember in the rooms of an imagined palace. Loci builds that palace for your agents:
rooms for what happened, halls for what's known, corridors for how things work, and
chambers for who and what matters.

## License

MIT
