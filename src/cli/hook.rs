//! `loci hook <event>`: the push side of Loci, called by client hooks and adapters.
//!
//! Input is the hook's JSON (stdin, or `--input`); output is either Claude Code's hook
//! format or plain JSON for adapters (opencode, pi). A hook must never break the
//! client: any error is logged to stderr and the hook prints nothing (exit 0).

use anyhow::Result;
use serde::Deserialize;
use std::io::Read;

use crate::config::LociConfig;
use crate::memory::push::{self, Push};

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

impl HookInput {
    fn session_key(&self) -> String {
        let base = self.session_id.as_deref().unwrap_or("none");
        match &self.agent_id {
            Some(a) => format!("{base}/{a}"),
            None => base.to_string(),
        }
    }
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

/// Run a hook, never failing: errors are logged and produce no output.
pub fn hook(config: &LociConfig, args: &HookArgs) {
    match run(config, args) {
        Ok(Some(out)) => println!("{out}"),
        Ok(None) => {}
        Err(e) => eprintln!("loci hook {}: {e:#}", args.event.name()),
    }
}

fn run(config: &LociConfig, args: &HookArgs) -> Result<Option<String>> {
    let raw = match &args.input {
        Some(s) => s.clone(),
        None => {
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s)?;
            s
        }
    };
    let input: HookInput = if raw.trim().is_empty() {
        HookInput::default()
    } else {
        serde_json::from_str(&raw)?
    };
    let mut conn = crate::db::open_database(config.resolved_db_path())?;
    let cwd = match &input.cwd {
        Some(c) => Some(std::path::PathBuf::from(c)),
        None => std::env::current_dir().ok(),
    };
    let group = args
        .group
        .clone()
        .or_else(|| config.group_for_dir(cwd.as_deref()?))
        .unwrap_or_else(|| config.storage.default_group.clone());
    let session = input.session_key();
    let cfg = config.push_config();

    if args.event == HookEvent::Stop {
        if input.stop_hook_active {
            return Ok(None);
        }
        let failures = match (input.failures, &input.transcript_path) {
            (Some(n), _) => n,
            (None, Some(p)) => failures_since_store(p),
            (None, None) => 0,
        };
        let reason = push::stop_gate(&conn, &session, failures)?;
        return Ok(match (args.format, reason) {
            (HookFormat::Claude, Some(r)) => {
                Some(serde_json::json!({"decision": "block", "reason": r}).to_string())
            }
            (HookFormat::Claude, None) => None,
            (HookFormat::Json, r) => {
                Some(serde_json::json!({"block": r.is_some(), "reason": r}).to_string())
            }
        });
    }

    let with_session = match args.event {
        HookEvent::SessionStart | HookEvent::SubagentStart => true,
        HookEvent::Prompt => input.session_start,
        HookEvent::Stop | HookEvent::Stats => false,
    };
    let prompt = input
        .prompt
        .as_deref()
        .filter(|_| matches!(args.event, HookEvent::Prompt | HookEvent::SubagentStart));
    // Cleaning, segmenting and embedding (the slow part) come before the transaction.
    // A prompt with nothing to push (a harness delivery, a pure paste) never loads the
    // model.
    // Fused mode skips the model for short prompts with nothing rare or named in them; a
    // gate error falls back to embedding, so fused never loses a push legacy would make.
    let mut fused_terms = None;
    let prompt = prompt.filter(|p| {
        if cfg.mode != push::PushMode::Fused || args.lexical {
            return true;
        }
        match crate::memory::fused::gate(&conn, p, &group, &cfg) {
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
        let provider = if args.lexical || !push::pushable(p, &cfg) {
            None
        } else {
            provider(config)
        };
        let mut prepared = push::prepare(p, provider.as_deref(), &cfg);
        prepared.fused = fused_terms.take();
        prepared
    });
    // Scoring is a read; only selecting unseen memories and recording them need the
    // transaction.
    let search = config.search_config(cfg.max_results, cfg.token_budget);
    // A scoring failure costs the prompt push only, never the session block beside it.
    let ranked = match &prepared {
        Some(p) => {
            push::candidates(&conn, p, &session, &group, &search, &cfg).unwrap_or_else(|e| {
                eprintln!("loci hook: prompt push skipped: {e:#}");
                Vec::new()
            })
        }
        None => Vec::new(),
    };
    // Selecting unseen memories and recording them is one immediate transaction, so two
    // hooks firing at once for the same session can't both push the same memory.
    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    let mut out = Push::default();
    if with_session {
        let map = cwd
            .as_deref()
            .and_then(|d| session_map(&tx, config, d, &config.visibility(&group)));
        out = push::session_push(
            &tx,
            &group,
            &session,
            config.half_lives(),
            &cfg,
            map.as_ref(),
        )?;
        push::record(&tx, &session, args.event.name(), &out.ids)?;
    }
    if prepared.is_some() {
        let p = push::select(&tx, &ranked, &session, &cfg)?;
        push::record(&tx, &session, args.event.name(), &p.ids)?;
        if !p.context.is_empty() {
            if !out.context.is_empty() {
                out.context.push('\n');
            }
            out.context.push_str(&p.context);
        }
        out.ids.extend(p.ids);
    }
    tx.commit()?;
    if args.guide {
        out.guide = Some(crate::tools::SERVER_INSTRUCTIONS.to_string());
    }

    Ok(match args.format {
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
                    "hookEventName": args.event.claude_name(),
                    "additionalContext": out.context,
                }})
                .to_string(),
            )
        }
    })
}

/// The map for `cwd`, or `None` when there are no anchors. A failure drops the map
/// only, never the rest of the block.
pub fn session_map(
    conn: &rusqlite::Connection,
    config: &LociConfig,
    cwd: &std::path::Path,
    vis: &crate::memory::visibility::Visibility,
) -> Option<push::SessionMap> {
    let cfg = crate::memory::map::AnchorConfig {
        anchors: &config.map.anchors,
        from_git: config.map.anchor_from_git,
    };
    crate::memory::map::session_map(conn, &cfg, config.map.share, cwd, vis).unwrap_or_else(|e| {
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

/// `loci hook stats`: the follow-up rate over the retained history.
pub fn stats(config: &LociConfig, json: bool) -> Result<()> {
    let conn = crate::db::open_database(config.resolved_db_path())?;
    let s = push::stats(&conn)?;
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
