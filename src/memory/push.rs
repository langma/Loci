//! Push: memory context injected by client hooks (`loci hook`), alongside the pull tools.
//!
//! Pull alone misses sessions where the model never thinks to ask; push alone misses
//! mid-task and worker lookups. A push is pointer-only (type, date, a short preview and
//! the ID to hydrate), passes the recall relevance floor, abstains on short or bare-assent
//! prompts, and never repeats a memory within one client session (novelty). Pushing is
//! not use: it never touches access stats. Hydrating a pushed memory later
//! (`recall_memory(ids)`) is recorded as a follow-up, a usage proxy that can be read
//! locally (`loci hook stats`). All of this is local state, never replicated.

use anyhow::Result;
use rusqlite::{Connection, params};
use std::collections::HashSet;

use super::search::{RetrievalMode, SearchConfig, SearchFilter};

/// Characters of content shown per pushed memory.
const PREVIEW_CHARS: usize = 160;
/// Push history older than this is pruned.
const RETENTION_DAYS: i64 = 30;
/// Longest prompt text used as the query.
const MAX_QUERY_CHARS: usize = 1000;

/// Words that, alone, make a prompt a bare continuation ("ok, sounds good").
const ASSENT: &[&str] = &[
    "ok", "okay", "k", "yes", "yep", "yeah", "y", "sure", "sounds", "good", "great", "fine",
    "cool", "nice", "perfect", "thanks", "thank", "you", "ty", "do", "it", "that", "go", "ahead",
    "please", "continue", "proceed", "lgtm", "looks", "to", "me", "right", "alright", "done",
    "works", "carry", "on", "keep", "going", "and", "approved", "approve", "agreed",
];

/// Common words that don't make a lexical match relevant.
const STOPWORDS: &[&str] = &[
    "the", "and", "for", "are", "but", "not", "you", "your", "with", "this", "that", "from",
    "have", "has", "had", "was", "were", "will", "would", "can", "could", "should", "does", "did",
    "how", "what", "why", "when", "where", "which", "who", "whom", "into", "onto", "about",
    "there", "their", "them", "then", "than", "these", "those", "its", "our", "out", "all", "any",
    "some", "just", "also", "use", "using", "used", "get", "got", "make", "need", "want", "like",
    "work", "works", "please", "let", "now", "here", "there", "again", "more",
];

/// Significant query words for lexical push: lowercase, at least three characters,
/// not stopwords, deduplicated.
fn keywords(prompt: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for w in prompt.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-') {
        let w = w.to_lowercase();
        if w.chars().count() >= 3 && !STOPWORDS.contains(&w.as_str()) && !out.contains(&w) {
            out.push(w);
        }
    }
    out
}

/// The distinct lowercase words of a text, split as [`keywords`] splits a prompt.
fn tokens(text: &str) -> HashSet<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}

/// An identifier rather than a word: contains a digit, `_` or `-`.
fn identifier_like(w: &str) -> bool {
    w.chars()
        .any(|c| c.is_ascii_digit() || c == '_' || c == '-')
}

/// Push settings (`[push]` in config).
#[derive(Debug, Clone, Copy)]
pub struct PushConfig {
    /// Memories pushed per prompt, at most.
    pub max_results: usize,
    /// Estimated tokens per prompt push.
    pub token_budget: usize,
    /// Estimated tokens for the session-start block.
    pub session_budget: usize,
    /// Prompts with fewer words than this push nothing.
    pub min_words: usize,
    /// Relevance floor for pushed memories (vector cosine; keyword matches qualify).
    /// Stricter than recall's: a push costs attention on every prompt. On a real
    /// 1,357-memory store, relevant top results scored 0.49-0.65 and unrelated
    /// in-domain ones 0.33-0.38 (in-sample; measure with `loci hook stats`).
    pub min_similarity: f64,
}

impl Default for PushConfig {
    fn default() -> Self {
        Self {
            max_results: 5,
            token_budget: 600,
            session_budget: 1500,
            min_words: 3,
            min_similarity: 0.4,
        }
    }
}

/// What a hook injects.
#[derive(Debug, Default, serde::Serialize)]
pub struct Push {
    /// Text for the model; empty when nothing qualifies.
    pub context: String,
    /// Memory IDs pushed (recorded for novelty and follow-up).
    pub ids: Vec<String>,
    /// The workflow guide (with `loci hook --guide`), kept apart from `context` so
    /// adapters can put it in a stable system-prompt section.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub guide: Option<String>,
}

/// Whether a prompt should push nothing: too short, or only assent words.
pub fn abstains(prompt: &str, min_words: usize) -> bool {
    let words: Vec<String> = prompt
        .split_whitespace()
        .map(|w| {
            w.chars()
                .filter(|c| c.is_alphanumeric())
                .collect::<String>()
                .to_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect();
    words.len() < min_words || words.iter().all(|w| ASSENT.contains(&w.as_str()))
}

/// IDs already pushed in this session.
fn seen(conn: &Connection, session: &str) -> Result<HashSet<String>> {
    Ok(conn
        .prepare("SELECT memory_id FROM push_log WHERE session_key = ?1")?
        .query_map(params![session], |r| r.get(0))?
        .collect::<Result<_, _>>()?)
}

/// Record pushed IDs, and prune old history.
pub fn record(conn: &Connection, session: &str, event: &str, ids: &[String]) -> Result<()> {
    let now = crate::clock::now();
    for id in ids {
        conn.execute(
            "INSERT OR IGNORE INTO push_log (session_key, memory_id, event, pushed_at) \
             VALUES (?1, ?2, ?3, ?4)",
            params![session, id, event, now.to_rfc3339()],
        )?;
    }
    let cutoff = (now - chrono::Duration::days(RETENTION_DAYS)).to_rfc3339();
    conn.execute("DELETE FROM push_log WHERE pushed_at < ?1", params![cutoff])?;
    conn.execute(
        "DELETE FROM hook_state WHERE updated_at < ?1",
        params![cutoff],
    )?;
    Ok(())
}

/// Mark pushes as opened: for each memory actually returned by a hydration, the most
/// recent unopened push of it in the last day. Hydration doesn't say which client
/// session it came from, so one open credits one push, never every session's.
pub fn mark_followed_up(conn: &Connection, returned: &[&str]) -> Result<()> {
    let now = crate::clock::now();
    let since = (now - chrono::Duration::days(1)).to_rfc3339();
    for id in returned {
        conn.execute(
            "UPDATE push_log SET followed_up_at = ?1 WHERE rowid = (\
               SELECT rowid FROM push_log \
               WHERE memory_id = ?2 AND followed_up_at IS NULL AND pushed_at >= ?3 \
               ORDER BY pushed_at DESC LIMIT 1)",
            params![now.to_rfc3339(), id, since],
        )?;
    }
    Ok(())
}

fn line(memory_type: &str, created_at: Option<&str>, content: &str, id: &str) -> String {
    let preview = super::search::truncate_preview(
        &content.split_whitespace().collect::<Vec<_>>().join(" "),
        PREVIEW_CHARS,
    );
    match created_at {
        Some(c) => format!(
            "- [{memory_type}, {}] {preview} ({id})\n",
            c.get(..10).unwrap_or(c)
        ),
        None => format!("- [{memory_type}] {preview} ({id})\n"),
    }
}

const PROMPT_HEADER: &str = "Loci memories that may be relevant (previews; hydrate with \
recall_memory ids before relying on one; they can be stale):\n";

/// Memories relevant to a prompt, not yet pushed in this session. `embedding` empty
/// means lexical retrieval (no model). Nothing is recorded; see [`record`].
pub fn prompt_push(
    conn: &Connection,
    embedding: &[f32],
    prompt: &str,
    session: &str,
    group: &str,
    search: &SearchConfig,
    cfg: &PushConfig,
) -> Result<Push> {
    if abstains(prompt, cfg.min_words) {
        return Ok(Push::default());
    }
    let lexical = embedding.is_empty();
    // Without a model, match any significant word (a natural prompt rarely contains
    // every word of a memory), then keep only memories whose own words include at
    // least two distinct prompt keywords, since there is no similarity score to filter
    // on. One exception: a prompt with a single identifier-like keyword (a digit, `_`
    // or `-` in it, like E4096 or rate_limit) needs only that one.
    let words = keywords(prompt);
    let needed = match words.as_slice() {
        [w] if identifier_like(w) => 1,
        _ => 2,
    };
    if lexical && words.len() < needed {
        return Ok(Push::default());
    }
    let query: String = if lexical {
        words.join(" ")
    } else {
        prompt.chars().take(MAX_QUERY_CHARS).collect()
    };
    let seen = seen(conn, session)?;
    let filter = SearchFilter {
        memory_type: None,
        scope: None,
        group: group.to_string(),
        min_confidence: 0.1,
        include_superseded: false,
        expand_relations: false,
        meta: Default::default(),
    };
    // Novelty drops already-pushed memories from the top results; it never reaches
    // further down for weaker ones to fill their slots.
    let config = SearchConfig {
        max_results: cfg.max_results.clamp(1, 20),
        min_similarity: cfg.min_similarity,
        any_word: lexical,
        token_budget: usize::MAX,
        track_access: false,
        explain: false,
        mode: if lexical {
            RetrievalMode::Lexical
        } else {
            RetrievalMode::Hybrid
        },
        ..search.clone()
    };
    let response = super::search::recall_by_query(conn, embedding, &query, &filter, &config)?;
    let mut push = Push::default();
    let mut used = PROMPT_HEADER.len() / 4;
    let overlaps = |content: &str| {
        let own = tokens(content);
        words.iter().filter(|w| own.contains(w.as_str())).count() >= needed
    };
    for r in response
        .results
        .iter()
        .filter(|r| !seen.contains(&r.id) && (!lexical || overlaps(&r.content)))
    {
        if push.ids.len() >= cfg.max_results {
            break;
        }
        let l = line(&r.memory_type, Some(&r.created_at), &r.content, &r.id);
        let t = l.len().div_ceil(4);
        if used + t > cfg.token_budget {
            break;
        }
        used += t;
        push.context.push_str(&l);
        push.ids.push(r.id.clone());
    }
    if !push.ids.is_empty() {
        push.context.insert_str(0, PROMPT_HEADER);
    }
    Ok(push)
}

/// The session-start block: pinned and top memories (the working-set context). Pushed
/// IDs are not yet recorded; see [`record`].
///
/// Memories already pushed in `session` are left out before rendering. Pinned memories
/// are shown in full (the user chose them as the working set); the top facts and
/// procedures are pointers, like a prompt push.
pub fn session_push(
    conn: &Connection,
    group: &str,
    session: &str,
    half_lives: super::decay::HalfLives,
    cfg: &PushConfig,
) -> Result<Push> {
    let seen = seen(conn, session)?;
    let block = super::context::context_at(
        conn,
        group,
        cfg.session_budget,
        half_lives,
        crate::clock::now(),
    )?;
    let mut push = Push::default();
    let pinned: Vec<_> = block
        .pinned
        .iter()
        .filter(|e| !seen.contains(&e.id))
        .collect();
    let top: Vec<_> = block.top.iter().filter(|e| !seen.contains(&e.id)).collect();
    if !pinned.is_empty() {
        push.context.push_str("## Loci memory: pinned\n");
        for e in &pinned {
            let content = e.content.split_whitespace().collect::<Vec<_>>().join(" ");
            push.context
                .push_str(&format!("- [{}] {content} ({})\n", e.memory_type, e.id));
        }
    }
    if !top.is_empty() {
        push.context.push_str(
            "## Loci memory: top facts and procedures (previews; hydrate with recall_memory ids)\n",
        );
        for e in &top {
            push.context
                .push_str(&line(&e.memory_type, None, &e.content, &e.id));
        }
    }
    push.ids = pinned.iter().chain(&top).map(|e| e.id.clone()).collect();
    Ok(push)
}

/// The stop gate: if this session saw more tool failures than at the last check, ask
/// once for a procedural memory. Returns the reason to show, or `None`.
pub fn stop_gate(conn: &Connection, session: &str, failures: u64) -> Result<Option<String>> {
    let seen: u64 = conn
        .query_row(
            "SELECT stop_failures FROM hook_state WHERE session_key = ?1",
            params![session],
            |r| r.get::<_, i64>(0),
        )
        .map(|n| n.max(0) as u64)
        .or_else(|e| match e {
            rusqlite::Error::QueryReturnedNoRows => Ok(0),
            e => Err(e),
        })?;
    if failures <= seen {
        return Ok(None);
    }
    conn.execute(
        "INSERT INTO hook_state (session_key, stop_failures, updated_at) VALUES (?1, ?2, ?3) \
         ON CONFLICT(session_key) DO UPDATE SET stop_failures = ?2, updated_at = ?3",
        params![session, failures as i64, crate::clock::now().to_rfc3339()],
    )?;
    Ok(Some(
        "A tool call failed since the last Loci store. If the failure taught something \
         non-obvious, store a procedural memory (root cause and resolution) with \
         store_memory; otherwise stop."
            .into(),
    ))
}

/// Push follow-ups over the retained history (a usage proxy).
#[derive(Debug, serde::Serialize)]
pub struct PushStats {
    pub sessions: i64,
    pub pushed: i64,
    pub followed_up: i64,
    /// `followed_up / pushed`: a usage proxy (an opened push), not precision. A preview
    /// is sometimes enough, and opening one doesn't prove it was relevant.
    pub follow_up_rate: f64,
    /// Per event: (event, pushed, followed up).
    pub by_event: Vec<(String, i64, i64)>,
}

pub fn stats(conn: &Connection) -> Result<PushStats> {
    let (sessions, pushed, followed_up): (i64, i64, i64) = conn.query_row(
        "SELECT COUNT(DISTINCT session_key), COUNT(*), COUNT(followed_up_at) FROM push_log",
        [],
        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
    )?;
    let by_event = conn
        .prepare(
            "SELECT event, COUNT(*), COUNT(followed_up_at) FROM push_log GROUP BY event ORDER BY event",
        )?
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
        .collect::<Result<_, _>>()?;
    Ok(PushStats {
        sessions,
        pushed,
        followed_up,
        follow_up_rate: if pushed == 0 {
            0.0
        } else {
            followed_up as f64 / pushed as f64
        },
        by_event,
    })
}

#[cfg(test)]
mod tests {
    use super::abstains;

    #[test]
    fn short_and_assent_prompts_abstain() {
        for p in [
            "ok",
            "yes, do it",
            "ok sounds good",
            "Sounds good, thanks!",
            "lgtm please continue",
            "go ahead",
        ] {
            assert!(abstains(p, 3), "{p}");
        }
        for p in [
            "why does the sync stall",
            "ok, now fix the flaky test",
            "deploy the staging api",
        ] {
            assert!(!abstains(p, 3), "{p}");
        }
    }
}
