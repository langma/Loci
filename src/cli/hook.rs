//! `loci hook <event>`: the push side of Loci, called by client hooks and adapters.
//!
//! Input is the hook's JSON (stdin, or `--input`); output is either Claude Code's hook
//! format or plain JSON for adapters (opencode, pi). A hook must never break the
//! client: any error is logged to stderr and the hook prints nothing (exit 0).

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::io::Read;

use crate::config::LociConfig;
use crate::embedding::EmbeddingProvider;
use crate::memory::map::Place;
use crate::memory::push::{self, Push, PushStats};

/// Which hook fired.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum HookEvent {
    /// A session started: pinned and top memories (and the guide with `--guide`).
    SessionStart,
    /// The user submitted a prompt: memories relevant to it.
    Prompt,
    /// A subagent started: the session block, plus memories relevant to its task.
    SubagentStart,
    /// The agent is about to stop: ask once for a lesson after new tool failures.
    Stop,
    /// Print the follow-up rate (usage proxy: pushed vs later opened); not a hook.
    Stats,
}

impl HookEvent {
    fn name(self) -> &'static str {
        match self {
            Self::SessionStart => "session-start",
            Self::Prompt => "prompt",
            Self::SubagentStart => "subagent-start",
            Self::Stop => "stop",
            Self::Stats => "stats",
        }
    }
    fn claude_name(self) -> &'static str {
        match self {
            Self::SessionStart => "SessionStart",
            Self::Prompt => "UserPromptSubmit",
            Self::SubagentStart => "SubagentStart",
            Self::Stop | Self::Stats => "Stop",
        }
    }
}

/// Output format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum HookFormat {
    /// Claude Code hook output (`hookSpecificOutput.additionalContext`, Stop `decision`).
    Claude,
    /// `{"context", "ids"}`, or for `stop` `{"block", "reason"}`: for adapters.
    Json,
}

/// Fields read from the hook input. Claude Code's names; adapters send the same.
#[derive(Debug, Default, Deserialize)]
pub struct HookInput {
    pub session_id: Option<String>,
    /// Prompt text (prompt), or a subagent's task (subagent-start).
    pub prompt: Option<String>,
    /// Subagent identity: a subagent gets its own novelty, since it doesn't see what
    /// was pushed to its parent.
    pub agent_id: Option<String>,
    /// Claude Code: the session transcript, to count tool failures at `stop`.
    pub transcript_path: Option<String>,
    /// Adapters: tool failures in this session so far (instead of a transcript).
    pub failures: Option<u64>,
    /// Claude Code: set when Stop already blocked once in this turn.
    #[serde(default)]
    pub stop_hook_active: bool,
    /// Adapters: with `prompt`, also include the session-start block (one call for a
    /// session's first message instead of two).
    #[serde(default)]
    pub session_start: bool,
    /// The client's working directory (default: the hook's own); picks the group via
    /// `storage.group_paths` and `storage.group_from_git` unless `--group` is given.
    pub cwd: Option<String>,
}

/// Options for one hook run.
pub struct HookArgs {
    pub event: HookEvent,
    pub format: HookFormat,
    pub input: Option<String>,
    pub group: Option<String>,
    pub guide: bool,
    pub lexical: bool,
}

/// What the server needs for one hook, with everything that depends on the client's
/// machine already resolved: the group (its `group_paths` and git checkout), the place
/// (its `[map.anchors]` and git checkout) and the tool-failure count (its transcript).
/// The server never reads a path or a file named by a client.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct HookRequest {
    pub session_id: Option<String>,
    pub agent_id: Option<String>,
    /// Prompt text (prompt), or a subagent's task (subagent-start).
    pub prompt: Option<String>,
    /// Tool failures in the session so far (stop).
    pub failures: Option<u64>,
    /// With `prompt`, also include the session-start block.
    #[serde(default)]
    pub session_start: bool,
    /// The group, when the client resolved one; otherwise the server's `default_group`.
    pub group: Option<String>,
    /// Where the session works, for the map.
    pub place: Option<Place>,
    /// Include the workflow guide.
    #[serde(default)]
    pub guide: bool,
    /// Keyword recall only.
    #[serde(default)]
    pub lexical: bool,
}

impl HookRequest {
    fn session_key(&self) -> String {
        let base = self.session_id.as_deref().unwrap_or("none");
        match &self.agent_id {
            Some(a) => format!("{base}/{a}"),
            None => base.to_string(),
        }
    }

    fn with_session(&self, event: HookEvent) -> bool {
        match event {
            HookEvent::SessionStart | HookEvent::SubagentStart => true,
            HookEvent::Prompt => self.session_start,
            HookEvent::Stop | HookEvent::Stats => false,
        }
    }
}

/// What a hook computed, before it is formatted for a client.
#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// `stop`: the nudge to show, if any.
    Stop(Option<String>),
    /// `session-start`, `prompt`, `subagent-start`.
    Push(Push),
    /// `stats`.
    Stats(PushStats),
}

/// Where the embedding model comes from: loaded on demand for a one-shot CLI call, or
/// shared by a server that keeps it loaded.
pub enum Embedder<'a> {
    Local(&'a LociConfig),
    Shared(&'a dyn EmbeddingProvider),
}

impl Embedder<'_> {
    /// Whether this runs inside a server shared by many clients (a remote hook), as
    /// opposed to a one-shot CLI call in the client's own project.
    fn on_shared_server(&self) -> bool {
        matches!(self, Self::Shared(_))
    }

    /// Run `f` with the provider, or `None` (lexical push) when the model is unavailable.
    fn with<R>(&self, f: impl FnOnce(Option<&dyn EmbeddingProvider>) -> R) -> R {
        match self {
            Self::Local(config) => {
                let p = provider(config);
                f(p.as_deref())
            }
            Self::Shared(e) => f(Some(*e)),
        }
    }
}

/// Run a hook, never failing: errors are logged and produce no output. With
/// `server.remote` set the work is done by that Loci server and no local database is
/// opened.
pub async fn hook(config: &LociConfig, args: &HookArgs) {
    let result = match &config.server.remote {
        Some(url) => run_remote(config, args, url).await,
        None => run(config, args),
    };
    match result {
        Ok(Some(out)) => println!("{out}"),
        Ok(None) => {}
        Err(e) => eprintln!("loci hook {}: {e:#}", args.event.name()),
    }
}

fn read_input(args: &HookArgs) -> Result<HookInput> {
    let raw = match &args.input {
        Some(s) => s.clone(),
        None => {
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s)?;
            s
        }
    };
    Ok(if raw.trim().is_empty() {
        HookInput::default()
    } else {
        serde_json::from_str(&raw)?
    })
}

/// The directory the hook fired in: the input's `cwd`, else this process's.
fn input_cwd(input: &HookInput) -> Option<std::path::PathBuf> {
    match &input.cwd {
        Some(c) => Some(std::path::PathBuf::from(c)),
        None => std::env::current_dir().ok(),
    }
}

fn anchor_config(config: &LociConfig) -> crate::memory::map::AnchorConfig<'_> {
    crate::memory::map::AnchorConfig {
        anchors: &config.map.anchors,
        from_git: config.map.anchor_from_git,
    }
}

/// The request for this hook; `group` is what this machine could resolve.
fn build_request(
    config: &LociConfig,
    args: &HookArgs,
    input: &HookInput,
    cwd: Option<&std::path::Path>,
    group: Option<String>,
) -> HookRequest {
    let failures = match (input.failures, &input.transcript_path) {
        (Some(n), _) => Some(n),
        (None, Some(p)) if args.event == HookEvent::Stop => Some(failures_since_store(p)),
        _ => None,
    };
    let mut req = HookRequest {
        session_id: input.session_id.clone(),
        agent_id: input.agent_id.clone(),
        prompt: input.prompt.clone(),
        failures,
        session_start: input.session_start,
        group,
        place: None,
        guide: args.guide,
        lexical: args.lexical,
    };
    if req.with_session(args.event) {
        req.place = cwd.map(|d| Place::from_cwd(d, &anchor_config(config)));
    }
    req
}

fn run(config: &LociConfig, args: &HookArgs) -> Result<Option<String>> {
    let input = read_input(args)?;
    let mut conn = crate::db::open_database(config.resolved_db_path())?;
    let cwd = input_cwd(&input);
    let group = args
        .group
        .clone()
        .or_else(|| config.group_for_dir(cwd.as_deref()?))
        .unwrap_or_else(|| config.storage.default_group.clone());
    if args.event == HookEvent::Stop && input.stop_hook_active {
        return Ok(None);
    }
    let req = build_request(config, args, &input, cwd.as_deref(), Some(group.clone()));
    let outcome = compute(
        config,
        &mut conn,
        &Embedder::Local(config),
        args.event,
        &req,
        &group,
    )?;
    render(args.event, args.format, outcome)
}

async fn run_remote(config: &LociConfig, args: &HookArgs, url: &str) -> Result<Option<String>> {
    let input = read_input(args)?;
    if args.event == HookEvent::Stop && input.stop_hook_active {
        return Ok(None);
    }
    let cwd = input_cwd(&input);
    // Only what this machine decides on its own: an explicit group, a path or git
    // mapping, or LOCI_GROUP. Otherwise the server's `default_group`, as for its tools.
    let group = args
        .group
        .clone()
        .or_else(|| config.group_for_dir(cwd.as_deref()?))
        .or_else(|| {
            config
                .storage
                .group_from_env
                .then(|| config.storage.default_group.clone())
        });
    let req = build_request(config, args, &input, cwd.as_deref(), group);
    let outcome: Outcome = post(config, url, args.event, &req).await?;
    render(args.event, args.format, outcome)
}

/// POST to `<server>/hook/<event>`, with the bearer token when one is configured.
async fn post<B: Serialize, R: serde::de::DeserializeOwned>(
    config: &LociConfig,
    url: &str,
    event: HookEvent,
    body: &B,
) -> Result<R> {
    let endpoint = hook_endpoint(url, event);
    let client = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(3))
        .timeout(std::time::Duration::from_secs(10))
        .build()?;
    let mut request = client
        .post(&endpoint)
        .header("content-type", "application/json")
        .body(serde_json::to_string(body)?);
    if let Some(token) = &config.server.token {
        request = request.bearer_auth(token);
    }
    let response = request
        .send()
        .await
        .with_context(|| format!("remote hook at {endpoint}"))?;
    let status = response.status();
    if !status.is_success() {
        anyhow::bail!("remote hook at {endpoint}: HTTP {status}");
    }
    serde_json::from_str(&response.text().await?).context("remote hook: unreadable response")
}

/// The hook endpoint of a server given as `http://host:port`, with or without `/mcp`.
pub fn hook_endpoint(url: &str, event: HookEvent) -> String {
    let base = url.trim_end_matches('/');
    let base = base.strip_suffix("/mcp").unwrap_or(base);
    format!("{base}/hook/{}", event.name())
}

/// The hook proper: scores and records against `conn`. Used for a CLI call on the local
/// database and by the server for a remote client's request, which differ only in who
/// resolved `group` and `req.place`.
pub fn compute(
    config: &LociConfig,
    conn: &mut rusqlite::Connection,
    embedder: &Embedder<'_>,
    event: HookEvent,
    req: &HookRequest,
    group: &str,
) -> Result<Outcome> {
    let session = req.session_key();
    let cfg = config.push_config();

    if event == HookEvent::Stats {
        return Ok(Outcome::Stats(push::stats(conn)?));
    }
    if event == HookEvent::Stop {
        let reason = push::stop_gate(conn, &session, req.failures.unwrap_or(0))?;
        return Ok(Outcome::Stop(reason));
    }

    let with_session = req.with_session(event);
    let prompt = req
        .prompt
        .as_deref()
        .filter(|_| matches!(event, HookEvent::Prompt | HookEvent::SubagentStart));
    // Cleaning, segmenting and embedding (the slow part) come before the transaction.
    // A prompt with nothing to push (a harness delivery, a pure paste) never loads the
    // model.
    // Fused mode skips the model for short prompts with nothing rare or named in them; a
    // gate error falls back to embedding, so fused never loses a push legacy would make.
    let mut fused_terms = None;
    let prompt = prompt.filter(|p| {
        if cfg.mode != push::PushMode::Fused || req.lexical {
            return true;
        }
        match crate::memory::fused::gate(conn, p, group, &cfg) {
            Ok(Some(t)) => {
                fused_terms = Some(t);
                true
            }
            Ok(None) => false,
            Err(e) => {
                eprintln!("loci hook: fused gate failed: {e:#}");
                true
            }
        }
    });
    let prepared = prompt.map(|p| {
        let mut prepared = if req.lexical || !push::pushable(p, &cfg) {
            push::prepare(p, None, &cfg)
        } else {
            embedder.with(|e| push::prepare(p, e, &cfg))
        };
        prepared.fused = fused_terms.take();
        prepared
    });
    // Scoring is a read; only selecting unseen memories and recording them need the
    // transaction.
    let search = config.search_config(cfg.max_results, cfg.token_budget);
    // A scoring failure costs the prompt push only, never the session block beside it.
    let ranked = match &prepared {
        Some(p) => push::candidates(conn, p, &session, group, &search, &cfg).unwrap_or_else(|e| {
            eprintln!("loci hook: prompt push skipped: {e:#}");
            Vec::new()
        }),
        None => Vec::new(),
    };
    // Selecting unseen memories and recording them is one immediate transaction, so two
    // hooks firing at once for the same session can't both push the same memory.
    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    let mut out = Push::default();
    if with_session {
        let map = req
            .place
            .as_ref()
            .and_then(|pl| session_map_at(&tx, config, pl, &config.visibility(group)));
        out = push::session_push(
            &tx,
            group,
            &session,
            config.half_lives(),
            &cfg,
            map.as_ref(),
        )?;
        push::record(&tx, &session, event.name(), &out.ids)?;
        // A shared server can't tell a client's project from its tool calls, so the
        // client's own answer travels once, with the session block, where the agent
        // reads it. Only a group the client resolved: the server's default is no news.
        if embedder.on_shared_server()
            && let Some(g) = &req.group
        {
            out.context = format!(
                "## Loci group: this project is {g:?}; pass it as `group` on Loci tool calls\n{}",
                out.context
            );
        }
    }
    if prepared.is_some() {
        let p = push::select(&tx, &ranked, &session, &cfg)?;
        push::record(&tx, &session, event.name(), &p.ids)?;
        if !p.context.is_empty() {
            if !out.context.is_empty() {
                out.context.push('\n');
            }
            out.context.push_str(&p.context);
        }
        out.ids.extend(p.ids);
    }
    tx.commit()?;
    if req.guide {
        out.guide = Some(crate::tools::instructions(embedder.on_shared_server()));
    }
    Ok(Outcome::Push(out))
}

/// Format an outcome for the client that asked.
fn render(event: HookEvent, format: HookFormat, outcome: Outcome) -> Result<Option<String>> {
    match outcome {
        Outcome::Stats(_) => Ok(None),
        Outcome::Stop(reason) => Ok(match (format, reason) {
            (HookFormat::Claude, Some(r)) => {
                Some(serde_json::json!({"decision": "block", "reason": r}).to_string())
            }
            (HookFormat::Claude, None) => None,
            (HookFormat::Json, r) => {
                Some(serde_json::json!({"block": r.is_some(), "reason": r}).to_string())
            }
        }),
        Outcome::Push(mut out) => Ok(match format {
            HookFormat::Json => Some(serde_json::to_string(&out)?),
            HookFormat::Claude => {
                if let Some(g) = out.guide.take() {
                    out.context = format!("## Loci memory: how to use it\n{g}\n{}", out.context);
                }
                if out.context.is_empty() {
                    return Ok(None);
                }
                Some(
                    serde_json::json!({"hookSpecificOutput": {
                        "hookEventName": event.claude_name(),
                        "additionalContext": out.context,
                    }})
                    .to_string(),
                )
            }
        }),
    }
}

/// The map for `cwd`, or `None` when there are no anchors. A failure drops the map
/// only, never the rest of the block.
pub fn session_map(
    conn: &rusqlite::Connection,
    config: &LociConfig,
    cwd: &std::path::Path,
    vis: &crate::memory::visibility::Visibility,
) -> Option<push::SessionMap> {
    session_map_at(
        conn,
        config,
        &Place::from_cwd(cwd, &anchor_config(config)),
        vis,
    )
}

/// As [`session_map`], for a place a client resolved on its own machine.
pub fn session_map_at(
    conn: &rusqlite::Connection,
    config: &LociConfig,
    place: &Place,
    vis: &crate::memory::visibility::Visibility,
) -> Option<push::SessionMap> {
    crate::memory::map::session_map_at(conn, config.map.share, place, vis).unwrap_or_else(|e| {
        eprintln!("loci hook: map skipped: {e:#}");
        None
    })
}

/// The embedding provider, or `None` (lexical push) when the model is unavailable.
fn provider(config: &LociConfig) -> Option<Box<dyn crate::embedding::EmbeddingProvider>> {
    match crate::embedding::create_provider(&config.embedding) {
        Ok(p) => Some(p),
        Err(e) => {
            tracing::warn!(error = %e, "loci hook: embedding unavailable, using lexical recall");
            None
        }
    }
}

/// The Loci store tool's name in Claude Code (server `loci`).
const CLAUDE_STORE_TOOL: &str = "mcp__loci__store_memory";

/// Claude Code transcript (JSONL): tool failures in the session so far, or 0 if the
/// last tool outcome was a successful Loci store. Tool calls (`tool_use` blocks in
/// assistant messages) are matched to their results (`tool_result` blocks, by
/// `tool_use_id`); a failed store counts as a failure. Unparseable lines are skipped.
pub fn failures_since_store(path: &str) -> u64 {
    let Ok(text) = std::fs::read_to_string(path) else {
        return 0;
    };
    let mut names: std::collections::HashMap<String, String> = Default::default();
    let (mut errors, mut pending) = (0u64, false);
    for line in text.lines() {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        let Some(blocks) = v["message"]["content"].as_array() else {
            continue;
        };
        for b in blocks {
            match b["type"].as_str() {
                Some("tool_use") => {
                    if let (Some(id), Some(name)) = (b["id"].as_str(), b["name"].as_str()) {
                        names.insert(id.to_string(), name.to_string());
                    }
                }
                Some("tool_result") => {
                    let name = b["tool_use_id"].as_str().and_then(|id| names.get(id));
                    if b["is_error"].as_bool() == Some(true) && !is_rate_limited(&b["content"]) {
                        errors += 1;
                        pending = true;
                    } else if name.is_some_and(|n| n == CLAUDE_STORE_TOOL) {
                        pending = false;
                    }
                }
                _ => {}
            }
        }
    }
    if pending { errors } else { 0 }
}

/// A throttled call teaches nothing new, and retries would re-ask on every 429.
fn is_rate_limited(content: &serde_json::Value) -> bool {
    let text = match content {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p["text"].as_str())
            .collect::<Vec<_>>()
            .join(" "),
        _ => return false,
    }
    .to_ascii_lowercase();
    ["too many requests", "rate limit", "rate-limit", "429"]
        .iter()
        .any(|m| text.contains(m))
}

/// `loci hook stats`: the follow-up rate over the retained history, of the local
/// database or of `server.remote`.
pub async fn stats(config: &LociConfig, json: bool) -> Result<()> {
    let s = match &config.server.remote {
        Some(url) => {
            let req = HookRequest::default();
            match post(config, url, HookEvent::Stats, &req).await? {
                Outcome::Stats(s) => s,
                _ => anyhow::bail!("remote hook: unexpected response to stats"),
            }
        }
        None => push::stats(&crate::db::open_database(config.resolved_db_path())?)?,
    };
    if json {
        println!("{}", serde_json::to_string_pretty(&s)?);
        return Ok(());
    }
    println!(
        "Pushed {} memories in {} sessions; {} followed up ({:.0}%; a usage proxy, not precision).",
        s.pushed,
        s.sessions,
        s.followed_up,
        s.follow_up_rate * 100.0
    );
    for (event, pushed, followed) in &s.by_event {
        println!("  {event}: {pushed} pushed, {followed} followed up");
    }
    Ok(())
}
