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
pub(crate) const ASSENT: &[&str] = &[
    "ok", "okay", "k", "yes", "yep", "yeah", "y", "sure", "sounds", "good", "great", "fine",
    "cool", "nice", "perfect", "thanks", "thank", "you", "ty", "do", "it", "that", "go", "ahead",
    "please", "continue", "proceed", "lgtm", "looks", "to", "me", "right", "alright", "done",
    "works", "carry", "on", "keep", "going", "and", "approved", "approve", "agreed",
];

/// Common words that don't make a lexical match relevant.
pub(crate) const STOPWORDS: &[&str] = &[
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
#[derive(Debug, Clone)]
pub struct PushConfig {
    /// Memories pushed per prompt, at most.
    pub max_results: usize,
    /// Estimated tokens per prompt push.
    pub token_budget: usize,
    /// Estimated tokens for the session-start block.
    pub session_budget: usize,
    /// Prompts with fewer words than this push nothing.
    pub min_words: usize,
    /// Sentence fragments shorter than this merge into a neighbour before embedding;
    /// apart from `min_words`, so a stricter prompt gate doesn't regroup long prompts.
    pub segment_words: usize,
    /// Relevance floor for pushed memories (vector cosine, raw and after penalties;
    /// all-words keyword matches qualify). Stricter than recall's: a push costs
    /// attention on every prompt. On a real 1,357-memory store, relevant top results
    /// scored 0.49-0.65 and unrelated in-domain ones 0.33-0.38 (in-sample samples).
    /// `loci hook stats` shows only a usage proxy, not this calibration.
    pub min_similarity: f64,
    /// A segment's best match must beat the median of its nearest neighbours by this
    /// (cosine), or the segment pushes nothing: a flat set of half-matches is noise.
    pub min_standout: f64,
    /// Only memories within this of a segment's best match qualify.
    pub margin: f64,
    /// Subtracted from a memory's score per earlier push nobody opened (up to 10), so
    /// hub memories that half-match everything sink.
    pub hub_penalty: f64,
    /// Weight of the hubness penalty: a memory whose nearest stored neighbours are
    /// closer than those of the segment's other candidates (by their median) loses that
    /// difference times this. 0 turns it off.
    pub hub_weight: f64,
    /// Sentence segments embedded per prompt, at most.
    pub max_segments: usize,
    /// `storage.group_visibility`, applied with the hook's group.
    pub group_visibility: super::visibility::Mode,
    /// `storage.isolated_groups`.
    pub isolated_groups: Vec<String>,
    /// Ranking rules: legacy (cosine with stand-out and margin) or fused (cosine plus a
    /// second signal; see [`super::fused`]).
    pub mode: PushMode,
    /// Fused: a cosine that qualifies on its own, after the unopened-push penalty.
    pub strong_similarity: f64,
    /// Fused: the cosine floor for a match backed by a rare term or a named entity.
    pub fused_similarity: f64,
    /// Fused: a prompt term is rare when at most this share of active memories hold it.
    pub rare_share: f64,
    /// Fused: entity kinds whose mention anchors a push (`metadata.kind`).
    pub entity_kinds: Vec<String>,
    /// Fused: memories pushed per named entity, at most.
    pub entity_results: usize,
    /// Fused: shorter prompts are embedded only with a rare term or a named entity.
    pub gate_words: usize,
    /// Fused: what an episodic memory needs besides a strong cosine. Episodes were the
    /// least useful pushes on a real store (27% helpful vs about 40% for facts).
    pub episodic: EpisodicRule,
    /// `map.link_allow` and `map.link_deny`, for entity mentions.
    pub link_allow: Vec<String>,
    pub link_deny: Vec<String>,
}

/// What an episodic memory needs to be pushed in fused mode (`push.episodic`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EpisodicRule {
    /// One second signal, like any other memory.
    Backed,
    /// Both a rare term and a named entity.
    #[default]
    Double,
    /// Never.
    Never,
}

impl EpisodicRule {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "backed" => Some(Self::Backed),
            "double" => Some(Self::Double),
            "never" => Some(Self::Never),
            _ => None,
        }
    }
}

/// Prompt push ranking rules (`push.mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PushMode {
    #[default]
    Legacy,
    Fused,
}

impl PushMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "legacy" => Some(Self::Legacy),
            "fused" => Some(Self::Fused),
            _ => None,
        }
    }
}

impl PushConfig {
    pub(crate) fn visibility(&self, group: &str) -> super::visibility::Visibility {
        super::visibility::Visibility::new(group, self.group_visibility, &self.isolated_groups)
    }
}

/// The candidate filter for a push in `group`: active memories the group may see.
pub(crate) fn filter(group: &str, cfg: &PushConfig) -> SearchFilter {
    SearchFilter {
        memory_type: None,
        scope: None,
        group: group.to_string(),
        min_confidence: 0.1,
        include_superseded: false,
        expand_relations: false,
        meta: Default::default(),
        visibility: Some(cfg.visibility(group)),
        about: None,
    }
}

impl Default for PushConfig {
    fn default() -> Self {
        Self {
            max_results: 5,
            token_budget: 600,
            session_budget: 1500,
            min_words: 3,
            segment_words: 3,
            min_similarity: 0.4,
            min_standout: 0.05,
            margin: 0.1,
            hub_penalty: 0.01,
            hub_weight: 1.0,
            max_segments: 8,
            group_visibility: super::visibility::Mode::Wall,
            isolated_groups: Vec::new(),
            mode: PushMode::Legacy,
            strong_similarity: 0.55,
            fused_similarity: 0.35,
            rare_share: 0.02,
            entity_kinds: vec!["service".into(), "repo".into(), "product".into()],
            entity_results: 1,
            gate_words: 6,
            episodic: EpisodicRule::Double,
            link_allow: Vec::new(),
            link_deny: Vec::new(),
        }
    }
}

/// What a hook injects.
#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Push {
    /// Text for the model; empty when nothing qualifies.
    pub context: String,
    /// Memory IDs pushed (recorded for novelty and follow-up).
    pub ids: Vec<String>,
    /// The workflow guide (with `loci hook --guide`), kept apart from `context` so
    /// adapters can put it in a stable system-prompt section.
    #[serde(default, skip_serializing_if = "Option::is_none")]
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

const PROMPT_HEADER: &str = "Loci memories that may be relevant (previews, a sample and not a \
search: hydrate with recall_memory ids before relying on one, and search recall_memory on \
the task's topic for the rest; they can be stale):\n";

/// A prompt prepared for push: the user's own words (pasted code, logs, quotes and
/// tagged agent/system blocks removed), split into segments, each embedded. Embedding
/// runs here, before any database work. No embeddings (no model) means lexical push.
#[derive(Debug, Default)]
pub struct PreparedPrompt {
    /// What's left of the prompt after removing non-user text.
    pub text: String,
    /// Segments of `text`, at most `push.max_segments`, each within the model's window.
    pub segments: Vec<String>,
    /// One embedding per segment; empty for lexical push.
    pub embeddings: Vec<Vec<f32>>,
    /// Fused mode: the terms the gate already computed, reused by scoring.
    pub fused: Option<super::fused::PromptTerms>,
}

/// Whether a prompt has anything to push from: no foreign block, and enough of the
/// user's own words. Cheap; callers check it before loading the embedding model.
pub fn pushable(prompt: &str, cfg: &PushConfig) -> bool {
    !has_foreign_block(prompt) && !abstains(&own_words(prompt), cfg.min_words)
}

/// Prepare a prompt: clean it, segment it and (with a provider) embed the segments in
/// one batch. An embedding failure falls back to lexical push.
pub fn prepare(
    prompt: &str,
    embedder: Option<&dyn crate::embedding::EmbeddingProvider>,
    cfg: &PushConfig,
) -> PreparedPrompt {
    // A recognised agent or system block (an agent's hand-back, a task notification)
    // anywhere in the message makes it push nothing: it is a marker of harness
    // delivery, not proof of it, so a user quoting such a tag loses the prompt push
    // too (pull still works).
    if has_foreign_block(prompt) {
        return PreparedPrompt::default();
    }
    let text = own_words(prompt);
    if abstains(&text, cfg.min_words) {
        return PreparedPrompt {
            text,
            ..Default::default()
        };
    }
    let mut segments = segments(&text, cfg.segment_words, usize::MAX);
    // The word bound is only an estimate: technical words and identifiers tokenize far
    // denser than prose. With a tokenizer, re-cut each segment so the model reads it
    // whole; the cap comes last, so the trailing ask survives it.
    if let Some(e) = embedder {
        segments = segments
            .into_iter()
            .flat_map(|seg| e.windows(&seg, WINDOW_TOKENS).unwrap_or_else(|| vec![seg]))
            .collect();
    }
    let segments = cap(segments, cfg.max_segments);
    let embeddings = match embedder {
        Some(e) if !segments.is_empty() => {
            let refs: Vec<&str> = segments.iter().map(String::as_str).collect();
            e.embed_batch(&refs).unwrap_or_else(|err| {
                tracing::warn!(error = %err, "loci hook: embedding failed, using lexical recall");
                Vec::new()
            })
        }
        _ => Vec::new(),
    };
    PreparedPrompt {
        text,
        segments,
        embeddings,
        fused: None,
    }
}

/// Block tags whose content is never the user's own words (agent hand-backs, harness
/// and system notices).
const FOREIGN_TAGS: &[&str] = &[
    "agent-message",
    "system-reminder",
    "task-notification",
    "hc",
    "command-output",
    "local-command-stdout",
    "tool_result",
    "function_results",
    "file_content",
];

/// Byte offset of the next opening tag of exactly `tag` at or after `from`: `<tag`
/// followed by `>`, `/` or whitespace (so `<hc>` matches and `<hcl>` doesn't).
fn find_open_tag(text: &str, tag: &str, from: usize) -> Option<usize> {
    let open = format!("<{tag}");
    let mut at = from;
    while let Some(i) = text[at..].find(&open) {
        let start = at + i;
        let next = text[start + open.len()..].chars().next();
        if next.is_some_and(|c| c == '>' || c == '/' || c.is_whitespace()) {
            return Some(start);
        }
        at = start + open.len();
    }
    None
}

/// Whether the prompt contains an opening tag of a [`FOREIGN_TAGS`] block.
pub fn has_foreign_block(prompt: &str) -> bool {
    FOREIGN_TAGS
        .iter()
        .any(|tag| find_open_tag(prompt, tag, 0).is_some())
}

/// A fence line: its marker character (backtick or tilde) and run length, if `line`
/// opens or closes a fenced block.
fn fence(line: &str) -> Option<(char, usize)> {
    let t = line.trim_start();
    let c = t.chars().next().filter(|c| *c == '`' || *c == '~')?;
    let run = t.chars().take_while(|x| *x == c).count();
    (run >= 3).then_some((c, run))
}

/// The user's own words: drops fenced code (a fence closes only with the same marker,
/// at least as long), quoted lines (`>`), indented blocks (4+ spaces or a tab) and
/// log-like lines (fewer than half letters). Foreign blocks are removed too, though
/// [`prepare`] skips prompts that have them.
pub fn own_words(prompt: &str) -> String {
    let mut text = prompt.to_string();
    for tag in FOREIGN_TAGS {
        let close = format!("</{tag}>");
        while let Some(start) = find_open_tag(&text, tag, 0) {
            let end = text[start..]
                .find(&close)
                .map_or(text.len(), |e| start + e + close.len());
            text.replace_range(start..end, "\n");
        }
    }
    let mut out = Vec::new();
    let mut open: Option<(char, usize)> = None;
    for line in text.lines() {
        let t = line.trim_start();
        if let Some((c, run)) = fence(line) {
            match open {
                None => open = Some((c, run)),
                Some((oc, orun))
                    if oc == c && run >= orun && t.trim_end().chars().all(|x| x == c) =>
                {
                    open = None
                }
                Some(_) => {}
            }
            continue;
        }
        if open.is_some()
            || t.starts_with('>')
            || line.starts_with("    ")
            || line.starts_with('\t')
        {
            continue;
        }
        let visible: Vec<char> = t.chars().filter(|c| !c.is_whitespace()).collect();
        let letters = visible.iter().filter(|c| c.is_alphabetic()).count();
        if visible.is_empty() || letters * 2 < visible.len() {
            continue;
        }
        out.push(t);
    }
    out.join("\n").trim().to_string()
}

/// Longest segment push embeds, in model tokens (about a clause): short enough that a
/// trailing ask isn't drowned out by a long run-on lead-in, long enough for meaning.
const WINDOW_TOKENS: usize = 48;

/// Longest segment, in words: a first cut for prose (all-MiniLM-L6-v2 reads 256 tokens,
/// prose runs about 1.3 a word). Technical text tokenizes denser, so [`prepare`] re-cuts
/// segments with the model's own tokenizer when it has one.
const MAX_SEGMENT_WORDS: usize = 120;

/// Split text into segments: at sentence ends (`.`, `?`, `!` before whitespace, and
/// `。`, `？`, `！`) and line breaks, merging fragments shorter than `min_words` into a
/// neighbour, then cutting any segment longer than the model's window into windows
/// (the last window keeps a trailing ask). Beyond `max`, the first and last segments
/// are kept (the last ones first: that's where the ask usually is).
pub fn segments(text: &str, min_words: usize, max: usize) -> Vec<String> {
    let mut raw: Vec<String> = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = text.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        if c == '\n' {
            raw.push(std::mem::take(&mut cur));
            continue;
        }
        cur.push(c);
        let ascii_end =
            matches!(c, '.' | '?' | '!') && chars.get(i + 1).is_none_or(|n| n.is_whitespace());
        if ascii_end || matches!(c, '。' | '？' | '！') {
            raw.push(std::mem::take(&mut cur));
        }
    }
    raw.push(cur);
    let mut merged: Vec<String> = Vec::new();
    for seg in raw
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    {
        let short = seg.split_whitespace().count() < min_words;
        match merged.last_mut() {
            Some(prev) if short || prev.split_whitespace().count() < min_words => {
                prev.push(' ');
                prev.push_str(&seg);
            }
            _ => merged.push(seg),
        }
    }
    let mut out: Vec<String> = Vec::new();
    for seg in merged {
        let words: Vec<&str> = seg.split_whitespace().collect();
        if words.len() <= MAX_SEGMENT_WORDS {
            out.push(seg);
            continue;
        }
        // Windows aligned to the end, so the last one holds the trailing words.
        let mut end = words.len();
        let mut windows = Vec::new();
        while end > 0 {
            let start = end.saturating_sub(MAX_SEGMENT_WORDS);
            windows.push(words[start..end].join(" "));
            end = start;
        }
        windows.reverse();
        out.extend(windows);
    }
    cap(out, max)
}

/// At most `max` segments: half from the start, the rest (and with `max = 1`, the one)
/// from the end, where the ask usually is.
fn cap(segments: Vec<String>, max: usize) -> Vec<String> {
    let max = max.max(1);
    if segments.len() <= max {
        return segments;
    }
    let head = max / 2;
    let tail = max - head;
    let mut kept: Vec<String> = segments[..head].to_vec();
    kept.extend_from_slice(&segments[segments.len() - tail..]);
    kept
}

/// Nearest eligible memories per segment: the background for the standout test.
const NEIGHBOURS: usize = 10;
/// Below this many neighbours with a positive cosine, the standout test is skipped (a
/// tiny store has no meaningful spread).
const MIN_SPREAD: usize = 5;
/// Unopened pushes counted for the hub penalty, at most.
const MAX_UNOPENED: i64 = 10;
/// Nearest stored memories used to measure how central (hub-like) a memory is.
const HUB_K: usize = 5;
/// Neighbours at least this similar are copies, left out of the hub measure.
const DUPLICATE_COSINE: f64 = 0.98;
/// Stored vectors scanned to find `HUB_K` neighbours that aren't copies.
const HUB_SCAN: usize = 40;

/// Mean cosine of a memory to its `HUB_K` nearest other stored memories, copies left
/// out: high for hubs, long multi-topic memories that are moderately close to
/// everything. Over every stored vector, whatever its state or group: only this number
/// is used, never the neighbours themselves. `None` without a stored vector or
/// neighbours.
fn neighbourhood(conn: &Connection, id: &str) -> Result<Option<f64>> {
    use rusqlite::OptionalExtension;
    let blob: Option<Vec<u8>> = conn
        .query_row(
            "SELECT embedding FROM memories_vec WHERE id = ?1",
            params![id],
            |r| r.get(0),
        )
        .optional()?;
    let Some(blob) = blob else { return Ok(None) };
    let cosines: Vec<f64> = conn
        .prepare(
            "SELECT id, distance FROM memories_vec WHERE embedding MATCH ?1 \
             ORDER BY distance LIMIT ?2",
        )?
        .query_map(params![blob, HUB_SCAN as i64], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?))
        })?
        .filter_map(|row| row.ok())
        .filter(|(other, _)| other != id)
        .map(|(_, d)| super::store::l2_to_cosine(d))
        .filter(|c| *c < DUPLICATE_COSINE)
        .take(HUB_K)
        .collect();
    Ok((!cosines.is_empty()).then(|| cosines.iter().sum::<f64>() / cosines.len() as f64))
}

/// Pushes of `id` in other sessions that nobody opened.
pub(crate) fn unopened(conn: &Connection, id: &str, session: &str) -> Result<i64> {
    Ok(conn
        .prepare_cached(
            "SELECT COUNT(*) FROM push_log \
         WHERE memory_id = ?1 AND session_key != ?2 AND followed_up_at IS NULL",
        )?
        .query_row(params![id, session], |r| r.get(0))?)
}

/// Push candidates for a prepared prompt, best first, before novelty: a read that
/// changes nothing, so it can run outside the transaction that records the push.
///
/// With embeddings, each segment is scored on its own, so a mixed or long prompt can't
/// average into a vague query that half-matches everything. A segment's background is
/// its `NEIGHBOURS` nearest eligible memories by cosine; it contributes only if its
/// best stands out from their median by `push.min_standout`. Those neighbours are
/// penalized for hubness relative to each other, and qualify if their raw and
/// penalized cosines reach `push.min_similarity` and their score is within
/// `push.margin` of the segment's best, after the unopened-push penalty. Content
/// keyword matches on all of a segment's words qualify regardless. A memory keeps its
/// best score across segments; identical copies (same preview) appear once.
pub fn candidates(
    conn: &Connection,
    prepared: &PreparedPrompt,
    session: &str,
    group: &str,
    search: &SearchConfig,
    cfg: &PushConfig,
) -> Result<Vec<super::search::SearchResult>> {
    if abstains(&prepared.text, cfg.min_words) {
        return Ok(Vec::new());
    }
    if cfg.mode == PushMode::Fused && !prepared.embeddings.is_empty() {
        return super::fused::candidates(conn, prepared, session, group, search, cfg);
    }
    let filter = filter(group, cfg);
    let mut picked: Vec<(f64, super::search::SearchResult)> = Vec::new();
    if prepared.embeddings.is_empty() {
        lexical_candidates(conn, &prepared.text, &filter, search, cfg, &mut picked)?;
    } else {
        // Nearest neighbours only: no query text (so no keyword channels) and no
        // confidence weighting, so results come in cosine order.
        let nearest = SearchConfig {
            max_results: NEIGHBOURS,
            min_similarity: 0.0,
            confidence_weight: 0.0,
            any_word: false,
            token_budget: usize::MAX,
            track_access: false,
            explain: true,
            mode: RetrievalMode::Hybrid,
            ..search.clone()
        };
        let keyword = SearchConfig {
            mode: RetrievalMode::Lexical,
            ..nearest.clone()
        };
        let mut hub_cache: std::collections::HashMap<String, Option<f64>> = Default::default();
        for (seg, emb) in prepared.segments.iter().zip(&prepared.embeddings) {
            // (score, raw cosine, result), in cosine order
            let mut scored: Vec<(f64, f64, super::search::SearchResult)> = Vec::new();
            for r in super::search::recall_by_query(conn, emb, "", &filter, &nearest)?.results {
                let Some(cos) = r
                    .explain
                    .as_ref()
                    .and_then(|e| e.vector_distance)
                    .map(super::store::l2_to_cosine)
                else {
                    continue;
                };
                scored.push((cos, cos, r));
            }
            let cosines: Vec<f64> = scored.iter().map(|x| x.1).filter(|c| *c > 0.0).collect();
            let best_cos = cosines.first().copied().unwrap_or(0.0);
            let stands_out = cosines.len() < MIN_SPREAD
                || best_cos - cosines[cosines.len() / 2] >= cfg.min_standout;
            if stands_out {
                for x in scored.iter_mut() {
                    x.0 -= cfg.hub_penalty
                        * unopened(conn, &x.2.id, session)?.min(MAX_UNOPENED) as f64;
                }
                if cosines.len() >= MIN_SPREAD && cfg.hub_weight > 0.0 {
                    // Hubness, relative to this segment's other neighbours: a memory
                    // whose own neighbourhood is denser than theirs is a hub and loses
                    // the difference. Relative, because stores differ a lot in overall
                    // density; a penalty only, so nothing passes on a bonus.
                    let mut hubs = Vec::with_capacity(scored.len());
                    for x in &scored {
                        let h = match hub_cache.get(&x.2.id) {
                            Some(h) => *h,
                            None => {
                                let h = neighbourhood(conn, &x.2.id)?;
                                hub_cache.insert(x.2.id.clone(), h);
                                h
                            }
                        };
                        hubs.push(h);
                    }
                    let mut known: Vec<f64> = hubs.iter().flatten().copied().collect();
                    known.sort_by(f64::total_cmp);
                    if let Some(median) = known.get(known.len() / 2).copied() {
                        for (x, h) in scored.iter_mut().zip(&hubs) {
                            if let Some(h) = h {
                                x.0 -= cfg.hub_weight * (h - median).max(0.0);
                            }
                        }
                    }
                }
            }
            let best = scored.iter().map(|x| x.0).fold(f64::MIN, f64::max);
            if std::env::var_os("LOCI_PUSH_DEBUG").is_some() {
                for x in &scored {
                    eprintln!(
                        "push-debug seg={:?} stands_out={stands_out} cos={:.3} score={:.3} {}",
                        seg.chars().take(40).collect::<String>(),
                        x.1,
                        x.0,
                        x.2.content.chars().take(40).collect::<String>()
                    );
                }
            }
            if stands_out {
                for (score, cos, r) in scored {
                    // The floor holds for the raw cosine and after the penalties; the
                    // margin is on the adjusted score.
                    if cos >= cfg.min_similarity
                        && score >= cfg.min_similarity
                        && score >= best - cfg.margin
                    {
                        keep_best(&mut picked, score, r);
                    }
                }
            }
            // Content keyword matches on all of the segment's words (not alias or tag
            // matches) qualify on their own.
            for r in super::search::recall_by_query(conn, &[], seg, &filter, &keyword)?.results {
                if r.explain.as_ref().is_some_and(|e| e.fts_rank.is_some()) {
                    keep_best(&mut picked, f64::MIN, r);
                }
            }
        }
        picked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.id.cmp(&b.1.id)));
    }
    // One copy per preview, keeping the best-ranked.
    let mut previews: HashSet<String> = HashSet::new();
    Ok(picked
        .into_iter()
        .map(|(_, r)| r)
        .filter(|r| previews.insert(preview_of(&r.content)))
        .collect())
}

fn keep_best(
    picked: &mut Vec<(f64, super::search::SearchResult)>,
    score: f64,
    r: super::search::SearchResult,
) {
    match picked.iter_mut().find(|(_, p)| p.id == r.id) {
        Some(slot) if slot.0 < score => slot.0 = score,
        Some(_) => {}
        None => picked.push((score, r)),
    }
}

pub(crate) fn preview_of(content: &str) -> String {
    super::search::truncate_preview(
        &content.split_whitespace().collect::<Vec<_>>().join(" "),
        PREVIEW_CHARS,
    )
}

/// The push for this session from ranked candidates: the top `push.max_results`, minus
/// memories already pushed in the session. Vacated slots stay empty: novelty never
/// backfills with weaker candidates. Run it in the transaction that records the push.
pub fn select(
    conn: &Connection,
    ranked: &[super::search::SearchResult],
    session: &str,
    cfg: &PushConfig,
) -> Result<Push> {
    let seen = seen(conn, session)?;
    let mut push = Push::default();
    let mut used = PROMPT_HEADER.len() / 4;
    for r in ranked
        .iter()
        .take(cfg.max_results)
        .filter(|r| !seen.contains(&r.id))
    {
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

/// [`candidates`] then [`select`] on one connection.
pub fn prompt_push(
    conn: &Connection,
    prepared: &PreparedPrompt,
    session: &str,
    group: &str,
    search: &SearchConfig,
    cfg: &PushConfig,
) -> Result<Push> {
    let ranked = candidates(conn, prepared, session, group, search, cfg)?;
    select(conn, &ranked, session, cfg)
}

/// Lexical push (no model): match any significant word of the user's text, then keep
/// memories whose own words include at least two distinct prompt keywords, or the only
/// one if it is identifier-like (a digit, `_` or `-` in it, like E4096 or rate_limit).
fn lexical_candidates(
    conn: &Connection,
    text: &str,
    filter: &SearchFilter,
    search: &SearchConfig,
    cfg: &PushConfig,
    picked: &mut Vec<(f64, super::search::SearchResult)>,
) -> Result<()> {
    let words = keywords(text);
    let needed = match words.as_slice() {
        [w] if identifier_like(w) => 1,
        _ => 2,
    };
    if words.len() < needed {
        return Ok(());
    }
    let config = SearchConfig {
        max_results: cfg.max_results.clamp(1, 20),
        any_word: true,
        token_budget: usize::MAX,
        track_access: false,
        explain: false,
        mode: RetrievalMode::Lexical,
        ..search.clone()
    };
    let query: String = words.join(" ").chars().take(MAX_QUERY_CHARS).collect();
    let response = super::search::recall_by_query(conn, &[], &query, filter, &config)?;
    for r in response.results {
        let own = tokens(&r.content);
        if words.iter().filter(|w| own.contains(w.as_str())).count() >= needed {
            picked.push((0.0, r));
        }
    }
    Ok(())
}

/// The map shown at session start: its entries, the share of the budget it may take,
/// and the memories linked to its anchors (ranked first in top).
#[derive(Debug, Clone, Default)]
pub struct SessionMap {
    pub entries: Vec<super::map::MapEntry>,
    pub share: f64,
    pub linked: std::collections::HashSet<String>,
}

/// The session-start block: the map, then pinned and top memories (the working-set
/// context). Pushed IDs are not yet recorded; see [`record`]. Map entities never are.
///
/// Every emitted byte counts against `session_budget`: headers, lines and notices.
/// Pinned memories are shown in full; top facts and procedures are pointers.
pub fn session_push(
    conn: &Connection,
    group: &str,
    session: &str,
    half_lives: super::decay::HalfLives,
    cfg: &PushConfig,
    map: Option<&SessionMap>,
) -> Result<Push> {
    use super::map::{fit_text, render, text_tokens};
    let budget = cfg.session_budget;
    let map_text = match map {
        Some(m) if !m.entries.is_empty() => {
            let cap = ((budget as f64) * m.share).floor() as usize;
            render(&fit_text(&m.entries, cap))
        }
        _ => String::new(),
    };
    let rest = budget.saturating_sub(text_tokens(&map_text));
    let empty = std::collections::HashSet::new();
    let prefer = map.map_or(&empty, |m| &m.linked);
    let seen = seen(conn, session)?;
    // Candidates come unbudgeted: a JSON budget would cut entries whose text fits.
    let block = super::context::context_at_pref(
        conn,
        &cfg.visibility(group),
        usize::MAX / 4,
        Some(PREVIEW_CHARS),
        half_lives,
        crate::clock::now(),
        prefer,
    )?;
    const PINNED: &str = "## Loci memory: pinned\n";
    const TOP: &str = "## Loci memory: top facts and procedures (previews; hydrate with recall_memory ids; \
         search recall_memory before acting on anything that touches a system or earlier work)\n";
    // Greedy over the rendered text, header included with a section's first line; an
    // entry that doesn't fit is skipped and a smaller later one may still fit.
    let mut text = String::new();
    let mut pinned = Vec::new();
    let mut top = Vec::new();
    for e in block.pinned.iter().filter(|e| !seen.contains(&e.id)) {
        let content = e.content.split_whitespace().collect::<Vec<_>>().join(" ");
        let line = format!("- [{}] {content} ({})\n", e.memory_type, e.id);
        let add = if pinned.is_empty() {
            format!("{PINNED}{line}")
        } else {
            line
        };
        if (text.len() + add.len()).div_ceil(4) <= rest {
            text.push_str(&add);
            pinned.push(e);
        }
    }
    for e in block.top.iter().filter(|e| !seen.contains(&e.id)) {
        let line = format!("- [{}] {} ({})\n", e.memory_type, e.content, e.id);
        let add = if top.is_empty() {
            format!("{TOP}{line}")
        } else {
            line
        };
        if (text.len() + add.len()).div_ceil(4) <= rest {
            text.push_str(&add);
            top.push(e);
        }
    }
    let mut push = Push {
        context: format!("{map_text}{text}"),
        ..Push::default()
    };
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
#[derive(Debug, serde::Serialize, serde::Deserialize)]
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
    use super::{PushConfig, abstains, has_foreign_block, own_words, prepare, pushable, segments};

    #[test]
    fn own_words_drops_pasted_and_foreign_text() {
        let prompt = "why does the build fail?\n```\nerror[E0063]: missing field\n```\n> quoted reply\n    indented log line\n2026-12-09T18:59:56Z 42 0x7f 11:22 /a/b\n<system-reminder>\nnotice\n</system-reminder>\nand how do I fix it";
        assert_eq!(
            own_words(prompt),
            "why does the build fail?\nand how do I fix it"
        );
        assert_eq!(own_words("```\nonly code\n```"), "");
    }

    #[test]
    fn foreign_blocks_are_recognised_by_exact_tag() {
        assert!(has_foreign_block(
            "Note:\n<agent-message from=\"x\">hi</agent-message>"
        ));
        assert!(has_foreign_block(
            "<task-notification>\n<task-id>1</task-id>"
        ));
        assert!(has_foreign_block("<hc from=\"t7 review\">done</hc>"));
        assert!(!has_foreign_block(
            "use the <hcl> syntax and an <html> page"
        ));
        assert!(!has_foreign_block("plain prompt about agent messages"));
    }

    #[test]
    fn segments_split_sentences_merge_fragments_and_keep_both_ends() {
        let s = segments(
            "How do deploys work? Thanks.\nAlso: why is the cache cold. ok",
            3,
            8,
        );
        assert_eq!(
            s,
            vec![
                "How do deploys work? Thanks.",
                "Also: why is the cache cold. ok"
            ]
        );
        let long: String = (0..20)
            .map(|i| format!("Sentence number {i} here. "))
            .collect();
        let s = segments(&long, 3, 4);
        assert_eq!(s.len(), 4);
        assert!(
            s[0].contains("number 0") && s[3].contains("number 19"),
            "{s:?}"
        );
        // A file name or version number isn't a sentence end.
        assert_eq!(
            segments("edit main.rs and bump to 0.9.2 then test it", 3, 8).len(),
            1
        );
    }

    #[test]
    fn a_stricter_prompt_gate_keeps_the_segments() {
        let strict = PushConfig {
            min_words: 8,
            ..Default::default()
        };
        assert!(!pushable("check PR comments - fix findings", &strict));
        let p = "Run the subscriber pass now. Nobody is watching. Record every ask you find in the ledger.";
        assert_eq!(
            prepare(p, None, &strict).segments,
            prepare(p, None, &PushConfig::default()).segments
        );
        assert_eq!(prepare(p, None, &strict).segments.len(), 3);
        // What min_words used to do to the segments as well.
        let merged = PushConfig {
            segment_words: 8,
            ..strict
        };
        assert!(prepare(p, None, &merged).segments.len() < 3);
    }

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
