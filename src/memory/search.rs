//! Hybrid search engine — vector KNN + BM25 keyword, merged via Reciprocal Rank Fusion.
//!
//! The primary entry points are [`recall_by_query`] (hybrid search with post-filtering
//! and token budgeting) and [`recall_by_ids`] (direct hydration for progressive disclosure).

use anyhow::Result;
use rusqlite::{Connection, OptionalExtension, params};
use serde::Serialize;
use std::collections::HashMap;

use crate::memory::types::{MemoryType, Scope};

// ── Public types ──────────────────────────────────────────────────────────────

/// A single search result with full content.
#[derive(Debug, Clone, Serialize)]
pub struct SearchResult {
    /// Memory UUID.
    pub id: String,
    /// Memory type (e.g. `"semantic"`, `"entity"`).
    #[serde(rename = "type")]
    pub memory_type: String,
    /// Lifecycle state in Loci: `active`, `superseded`, or `forgotten` (hydration by ID
    /// only). Active means not replaced or forgotten here, not verified true.
    pub state: &'static str,
    /// `metadata.source`, the caller's locator (path, URL, ticket, commit), if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Full text content.
    pub content: String,
    /// Stored (base) confidence score.
    pub confidence: f64,
    /// Confidence after wall-clock decay since the last local touch, evaluated before
    /// this recall touched the memory. This is what `min_confidence` filters on.
    pub effective_confidence: f64,
    /// Ranking score: RRF relevance scaled by effective confidence (higher is better).
    /// `1.0` for direct hydration by ID.
    pub score: f64,
    /// ISO 8601 creation timestamp.
    pub created_at: String,
    /// Arbitrary JSON metadata, if present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<serde_json::Value>,
    /// Outbound entity relations (only populated for entity-type memories).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub relations: Option<Vec<RelationEntry>>,
    /// The stored replacement pointer, for a superseded memory (history mode, or
    /// hydration by ID). Kept even if the successor no longer exists; `"forgotten"`
    /// marks a soft-forgotten memory (hydration only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,
    /// State of the successor named by `superseded_by`: `active`, `superseded`,
    /// `forgotten` or `missing` (deleted, or never arrived on this machine). Absent for
    /// active and forgotten memories.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub successor_status: Option<&'static str>,
    /// How this result was reached by relation expansion; absent for direct hits.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub via: Option<Via>,
    /// `true` if the content was cut to fit the token budget (only ever the first
    /// result, when it alone is larger than the budget).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub truncated: bool,
    /// Ranking diagnostics, only with `explain`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub explain: Option<ResultExplain>,
}

/// Why a result ranked where it did (`explain` only). Ranks are 1-based positions in
/// each retrieval channel; absent if the channel did not return the memory (or, for an
/// expanded neighbour, because neither channel did).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ResultExplain {
    /// Position in the vector (KNN) channel.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vector_rank: Option<usize>,
    /// L2 distance to the query embedding (vector channel only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vector_distance: Option<f64>,
    /// Position in the keyword (BM25) channel.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fts_rank: Option<usize>,
    /// Position in the alias/tag channel (entity names, aliases, tags).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub term_rank: Option<usize>,
    /// Reciprocal Rank Fusion score; absent for expanded neighbours.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rrf: Option<f64>,
    /// Effective confidence used for filtering and ranking.
    pub effective_confidence: f64,
    /// Final ranking score.
    pub score: f64,
}

/// A candidate that was not returned, and why (`explain` only). Only candidates visible
/// to the caller's group are named.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ExcludedCandidate {
    /// Memory ID.
    pub id: String,
    /// `forgotten`, `superseded`, `scope_filter`, `type_filter`, `min_confidence`,
    /// `max_results` or `token_budget`.
    pub reason: &'static str,
}

/// Response-level explain output.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RecallExplain {
    /// Visible candidates that were not returned, in candidate order, then rank order.
    pub excluded: Vec<ExcludedCandidate>,
    /// Number of candidates outside the caller's group or scope visibility. They are
    /// counted, never named.
    pub hidden_candidates: usize,
}

/// Provenance of a result added by relation expansion: the seed it was reached from,
/// the relation's predicate, and the edge direction relative to the seed (`outgoing`:
/// seed → result; `incoming`: result → seed).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Via {
    /// The seed result's ID.
    pub id: String,
    /// The relation's predicate.
    pub predicate: String,
    /// `outgoing` or `incoming`, relative to the seed.
    pub direction: &'static str,
}

/// A compact summary result for progressive disclosure.
#[derive(Debug, Clone, Serialize)]
pub struct SummaryResult {
    /// Memory UUID.
    pub id: String,
    /// Memory type (e.g. `"semantic"`).
    #[serde(rename = "type")]
    pub memory_type: String,
    /// Truncated content preview (up to 80 chars).
    pub preview: String,
    /// RRF-merged relevance score.
    pub score: f64,
    /// See [`SearchResult::state`].
    pub state: &'static str,
    /// ISO 8601 creation timestamp.
    pub created_at: String,
    /// See [`SearchResult::source`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// See [`SearchResult::superseded_by`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,
    /// See [`SearchResult::successor_status`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub successor_status: Option<&'static str>,
    /// See [`SearchResult::via`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub via: Option<Via>,
    /// `true` if the preview was cut further to fit the token budget.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub truncated: bool,
    /// See [`SearchResult::explain`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub explain: Option<ResultExplain>,
}

/// Response from recall_by_query or recall_by_ids.
#[derive(Debug, Serialize)]
pub struct RecallResponse {
    /// Ranked search results (within token budget).
    pub results: Vec<SearchResult>,
    /// Total matches before token-budget truncation.
    pub total_matched: usize,
    /// Estimated token count of the returned results: serialized JSON bytes / 4,
    /// rounded up, per result.
    pub token_estimate: usize,
    /// Explain output (query mode with `explain` only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub explain: Option<RecallExplain>,
}

/// Response with summary-only results (for progressive disclosure).
#[derive(Debug, Serialize)]
pub struct RecallSummaryResponse {
    /// Compact result summaries with truncated previews.
    pub results: Vec<SummaryResult>,
    /// Total matches before truncation.
    pub total_matched: usize,
    /// Estimated token count of the summary results.
    pub token_estimate: usize,
    /// See [`RecallResponse::explain`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub explain: Option<RecallExplain>,
}

/// Filters applied after RRF merge.
#[derive(Debug, Clone)]
pub struct SearchFilter {
    /// Restrict results to a single memory type, or `None` for all types.
    pub memory_type: Option<MemoryType>,
    /// Restrict results to a single scope, or `None` for all scopes.
    pub scope: Option<Scope>,
    /// The caller's group — group-scoped memories outside this group are excluded.
    pub group: String,
    /// Minimum confidence score to include in results.
    pub min_confidence: f64,
    /// Also return superseded memories (history). Forgotten memories are never
    /// returned by query recall.
    pub include_superseded: bool,
    /// Add one-hop entity-relation neighbours of the top seeds.
    pub expand_relations: bool,
    /// Date and metadata constraints (`created_*`, `event_*`, `source`, `tags`,
    /// `aliases`). The default matches everything.
    pub meta: super::filters::MetaFilter,
    /// The caller's policy; `None` is the wall rule for `group`.
    pub visibility: Option<super::visibility::Visibility>,
    /// Restrict every channel and expansion to these IDs: the linked set of
    /// `recall_memory(about=...)`, already filtered by [`linked_set`].
    pub about: Option<Vec<String>>,
}

impl SearchFilter {
    /// The effective policy.
    pub fn vis(&self) -> super::visibility::Visibility {
        self.visibility
            .clone()
            .unwrap_or_else(|| super::visibility::Visibility::wall(&self.group))
    }

    fn about_json(&self) -> Option<String> {
        self.about
            .as_ref()
            .map(|ids| serde_json::to_string(ids).unwrap_or_else(|_| "[]".into()))
    }
}

/// Most memories `about` may select; larger sets need a narrower handle.
pub const MAX_LINKED_SET: usize = 5000;

/// The effective linked set for `handles`: distinct memories with an unrejected link
/// into any handle's lineage, visible to `vis`, active (or also superseded), never
/// forgotten. Errors on a bad handle or above [`MAX_LINKED_SET`].
pub fn linked_set(
    conn: &Connection,
    handles: &[String],
    vis: &super::visibility::Visibility,
    include_superseded: bool,
) -> Result<Vec<String>> {
    if handles.is_empty() {
        anyhow::bail!("about must not be empty");
    }
    let mut entities = Vec::with_capacity(handles.len());
    for h in handles {
        entities.push(super::entities::resolve(conn, h, vis)?.require(h)?);
    }
    let lifecycle = if include_superseded {
        "m.superseded_by IS NULL OR m.superseded_by <> 'forgotten'"
    } else {
        "m.superseded_by IS NULL"
    };
    let ids = super::about::eligible_linked(conn, &entities, vis, lifecycle, MAX_LINKED_SET + 1)?;
    if ids.len() > MAX_LINKED_SET {
        anyhow::bail!("about selects more than {MAX_LINKED_SET} memories; use a narrower entity");
    }
    Ok(ids)
}

/// Search configuration knobs.
#[derive(Debug, Clone)]
pub struct SearchConfig {
    /// Maximum number of results to return.
    pub max_results: usize,
    /// Approximate token budget; results stop being added once exceeded.
    pub token_budget: usize,
    /// RRF constant `k` — controls rank-score decay (default 60).
    pub rrf_k: usize,
    /// Maximum relation previews attached to each entity result (default 10).
    pub relation_preview_limit: usize,
    /// Decay half-lives used to compute effective confidence.
    pub half_lives: super::decay::HalfLives,
    /// Weight `w` of effective confidence in ranking, in `[0, 1]`:
    /// `score = rrf * (1 - w + w * effective_confidence)`. `0` is pure RRF.
    pub confidence_weight: f64,
    /// Minimum candidates fetched per retrieval channel before filtering (the actual
    /// limit is `max(max_results * 3, candidate_limit)`), so ineligible hits can't
    /// crowd out eligible ones.
    pub candidate_limit: usize,
    /// Update `access_count` / `last_accessed` on returned memories (the default).
    /// `false` makes the read change no row.
    pub track_access: bool,
    /// Attach ranking diagnostics and cut reasons (query mode). Implies no access
    /// tracking, in both modes.
    pub explain: bool,
    /// Retrieval channels for query mode.
    pub mode: RetrievalMode,
    /// Relevance floor for query mode, in `[0, 1]`: a candidate that no keyword channel
    /// (FTS or the alias/tag index) matched is kept only if its vector cosine to the
    /// query is at least this. The vector channel always returns its nearest
    /// neighbours, however unrelated, so without the floor every query returns
    /// something. `0` turns the floor off (every candidate is kept).
    pub min_similarity: f64,
    /// Keyword channel matches any query word instead of all of them (push's lexical
    /// fallback for natural-language prompts; recall keeps all-words matching).
    pub any_word: bool,
}

/// Which retrieval channels a query uses.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RetrievalMode {
    /// Vector KNN + BM25, merged with RRF. Needs a query embedding; never silently
    /// falls back to lexical.
    #[default]
    Hybrid,
    /// BM25 only, no query embedding: for identifiers, paths and numbers, and usable
    /// without the embedding model.
    Lexical,
}

impl std::str::FromStr for RetrievalMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "hybrid" => Ok(Self::Hybrid),
            "lexical" => Ok(Self::Lexical),
            other => Err(format!(
                "invalid mode {other:?}: expected 'hybrid' or 'lexical'"
            )),
        }
    }
}

impl SearchConfig {
    /// Whether this read may touch the returned rows.
    fn touches(&self) -> bool {
        self.track_access && !self.explain
    }
}

impl Default for SearchConfig {
    /// The built-in defaults (5 results, 4000-token budget, RRF k = 60, 10 relation
    /// previews, default half-lives).
    fn default() -> Self {
        Self {
            max_results: 5,
            token_budget: 4000,
            rrf_k: 60,
            relation_preview_limit: DEFAULT_RELATION_PREVIEW_LIMIT,
            half_lives: super::decay::HalfLives::default(),
            confidence_weight: DEFAULT_CONFIDENCE_WEIGHT,
            candidate_limit: DEFAULT_CANDIDATE_LIMIT,
            track_access: true,
            explain: false,
            mode: RetrievalMode::Hybrid,
            min_similarity: DEFAULT_MIN_SIMILARITY,
            any_word: false,
        }
    }
}

/// Full inspection response for a single memory.
#[derive(Debug, Serialize)]
pub struct InspectResponse {
    /// Complete memory record.
    pub memory: InspectMemory,
    /// Outbound entity relations, if requested and the memory is entity-type.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub relations: Option<Vec<RelationEntry>>,
    /// Audit log entries, if requested.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub log: Option<Vec<LogEntry>>,
    /// Effective `about` links of this memory.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub about: Option<Vec<super::about::EffectiveLink>>,
    /// For an entity: structural relations pointing at it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inbound: Option<Vec<RelationEntry>>,
    /// For an entity: active visible memories linked to it with `about`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub linked_memories: Option<usize>,
}

/// Full details of a single inspected memory.
#[derive(Debug, Serialize)]
pub struct InspectMemory {
    /// Memory UUID.
    pub id: String,
    /// Memory type (e.g. `"semantic"`).
    #[serde(rename = "type")]
    pub memory_type: String,
    /// Full text content.
    pub content: String,
    /// `global` or `group`.
    pub scope: String,
    /// Group the memory was stored in.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_group: Option<String>,
    /// Stored (base) confidence score.
    pub confidence: f64,
    /// Confidence after wall-clock decay since the last local touch.
    pub effective_confidence: f64,
    /// Number of times recalled.
    pub access_count: u32,
    /// Last local touch (recall, dedup hit or arrival), or `None`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_accessed: Option<String>,
    /// ISO 8601 creation timestamp.
    pub created_at: String,
    /// ISO 8601 last-modification timestamp.
    pub updated_at: String,
    /// ID of the replacement memory, or `"forgotten"`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,
    /// Arbitrary JSON metadata, if present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<serde_json::Value>,
}

/// An outbound relation from the inspected entity.
#[derive(Debug, Clone, Serialize)]
pub struct RelationEntry {
    /// The relation's own ID (what `delete_relation` takes).
    pub id: String,
    /// Relationship label (e.g. `"works_at"`).
    pub predicate: String,
    /// The target entity at the other end of the relation.
    pub object: RelationTarget,
}

/// Compact representation of a related entity.
#[derive(Debug, Clone, Serialize)]
pub struct RelationTarget {
    /// Target entity UUID.
    pub id: String,
    /// Target entity's memory type (always `"entity"`).
    #[serde(rename = "type")]
    pub memory_type: String,
    /// Truncated content preview.
    pub preview: String,
}

/// A single audit log entry.
#[derive(Debug, Serialize)]
pub struct LogEntry {
    /// Operation name (e.g. `"create"`, `"delete"`, `"decay"`).
    pub operation: String,
    /// Operation-specific details as JSON.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<serde_json::Value>,
    /// ISO 8601 timestamp.
    pub created_at: String,
}

// ── Internal row struct for fetched memories ──────────────────────────────────

#[derive(Clone)]
struct MemoryRow {
    id: String,
    memory_type: String,
    content: String,
    source_group: Option<String>,
    scope: String,
    confidence: f64,
    /// Effective confidence; filled in by the caller (0 from `fetch_memories`).
    effective_confidence: f64,
    access_count: u32,
    last_accessed: Option<String>,
    superseded_by: Option<String>,
    created_at: String,
    metadata: Option<serde_json::Value>,
    /// Derived UTC key of `created_at` (`''` if unparseable).
    created_utc: String,
    /// Derived UTC key of `metadata.event_at`, if it parses.
    event_utc: Option<String>,
}

// ── Public API ────────────────────────────────────────────────────────────────

/// Hybrid search: vector KNN + FTS5 BM25 → RRF merge → filter → rank → (optional
/// one-hop relation expansion) → pack → track.
pub fn recall_by_query(
    conn: &Connection,
    query_embedding: &[f32],
    query_text: &str,
    filter: &SearchFilter,
    config: &SearchConfig,
) -> Result<RecallResponse> {
    recall_by_query_at(
        conn,
        query_embedding,
        query_text,
        filter,
        config,
        crate::clock::now(),
    )
}

/// [`recall_by_query`] at an explicit `now`. Effective confidence is computed once
/// per row from this snapshot, before access tracking touches the returned rows.
pub fn recall_by_query_at(
    conn: &Connection,
    query_embedding: &[f32],
    query_text: &str,
    filter: &SearchFilter,
    config: &SearchConfig,
    now: chrono::DateTime<chrono::Utc>,
) -> Result<RecallResponse> {
    let ranked = query_candidates(conn, query_embedding, query_text, filter, config, now)?;
    let vis = filter.vis();
    let total_matched = ranked.items.len();
    let order = ranked.order();
    let mut vias = ranked.vias;
    let items = ranked.items.into_iter().map(|(mem, score)| {
        let relations = if mem.memory_type == "entity" {
            fetch_relation_previews(conn, &mem.id, &vis, config.relation_preview_limit)?
        } else {
            None
        };
        Ok(SearchResult {
            via: vias.remove(&mem.id),
            successor_status: successor_status(conn, mem.superseded_by.as_deref(), &vis)?,
            state: state_of(mem.superseded_by.as_deref()),
            source: super::metadata::source_of(mem.metadata.as_ref()),
            id: mem.id,
            memory_type: mem.memory_type,
            content: mem.content,
            confidence: mem.confidence,
            effective_confidence: mem.effective_confidence,
            score,
            created_at: mem.created_at,
            metadata: mem.metadata,
            relations,
            superseded_by: mem.superseded_by,
            truncated: false,
            explain: None,
        })
    });
    let (mut results, token_estimate) = pack(items, config.max_results, config.token_budget)?;
    let explain = ranked.explain.map(|mut state| {
        for r in &mut results {
            r.explain = state.per_result.remove(&r.id);
        }
        state.finish(&order, results.len(), config.max_results)
    });
    // Access tracking runs last, so a recall that fails touches nothing.
    if config.touches() {
        let returned: Vec<&str> = results.iter().map(|r| r.id.as_str()).collect();
        update_access(conn, &returned)?;
    }
    Ok(RecallResponse {
        results,
        total_matched,
        token_estimate,
        explain,
    })
}

/// [`recall_by_query`] returning compact summaries. The budget is applied to the
/// summaries themselves, not to the full content they were cut from.
pub fn recall_summary_by_query(
    conn: &Connection,
    query_embedding: &[f32],
    query_text: &str,
    filter: &SearchFilter,
    config: &SearchConfig,
) -> Result<RecallSummaryResponse> {
    let now = crate::clock::now();
    let ranked = query_candidates(conn, query_embedding, query_text, filter, config, now)?;
    let vis = filter.vis();
    let total_matched = ranked.items.len();
    let order = ranked.order();
    let mut vias = ranked.vias;
    let items = ranked.items.into_iter().map(|(mem, score)| {
        Ok(SummaryResult {
            via: vias.remove(&mem.id),
            successor_status: successor_status(conn, mem.superseded_by.as_deref(), &vis)?,
            state: state_of(mem.superseded_by.as_deref()),
            source: super::metadata::source_of(mem.metadata.as_ref()),
            created_at: mem.created_at,
            preview: truncate_preview(&mem.content, 80),
            id: mem.id,
            memory_type: mem.memory_type,
            score,
            superseded_by: mem.superseded_by,
            truncated: false,
            explain: None,
        })
    });
    let (mut results, token_estimate) = pack(items, config.max_results, config.token_budget)?;
    let explain = ranked.explain.map(|mut state| {
        for r in &mut results {
            r.explain = state.per_result.remove(&r.id);
        }
        state.finish(&order, results.len(), config.max_results)
    });
    if config.touches() {
        let returned: Vec<&str> = results.iter().map(|r| r.id.as_str()).collect();
        update_access(conn, &returned)?;
    }
    Ok(RecallSummaryResponse {
        results,
        total_matched,
        token_estimate,
        explain,
    })
}

/// Ranked, filtered query candidates (seeds, plus expanded neighbours when asked),
/// before packing.
struct Ranked {
    items: Vec<(MemoryRow, f64)>,
    /// Provenance of expanded neighbours, keyed by ID.
    vias: HashMap<String, Via>,
    /// Diagnostics, only with `explain`.
    explain: Option<ExplainState>,
}

impl Ranked {
    /// Ranked IDs (only collected when explaining).
    fn order(&self) -> Vec<String> {
        if self.explain.is_some() {
            self.items.iter().map(|(m, _)| m.id.clone()).collect()
        } else {
            Vec::new()
        }
    }
}

#[derive(Default)]
struct ExplainState {
    per_result: HashMap<String, ResultExplain>,
    excluded: Vec<ExcludedCandidate>,
    hidden: usize,
}

impl ExplainState {
    /// Add cut reasons for ranked candidates that packing did not return: the cap if it
    /// was reached, otherwise the budget (packing stops at the first that doesn't fit).
    fn finish(mut self, order: &[String], returned: usize, max_results: usize) -> RecallExplain {
        let reason = if returned >= max_results {
            "max_results"
        } else {
            "token_budget"
        };
        for id in order.iter().skip(returned) {
            self.excluded.push(ExcludedCandidate {
                id: id.clone(),
                reason,
            });
        }
        RecallExplain {
            excluded: self.excluded,
            hidden_candidates: self.hidden,
        }
    }
}

fn query_candidates(
    conn: &Connection,
    query_embedding: &[f32],
    query_text: &str,
    filter: &SearchFilter,
    config: &SearchConfig,
    now: chrono::DateTime<chrono::Utc>,
) -> Result<Ranked> {
    let clock = super::decay::DecayClock::load(conn, config.half_lives, now);
    if let Some(ids) = &filter.about
        && query_text.trim().is_empty()
    {
        return about_candidates(conn, ids, filter, config, &clock);
    }
    let candidate_limit = (config.max_results.saturating_mul(3))
        .max(config.candidate_limit)
        .min(MAX_CANDIDATE_LIMIT);

    // 1. Vector KNN search (hybrid only)
    let vec_results = match config.mode {
        RetrievalMode::Lexical => Vec::new(),
        RetrievalMode::Hybrid => {
            if query_embedding.is_empty() {
                anyhow::bail!("hybrid recall needs a query embedding");
            }
            match &filter.about {
                Some(ids) => vector_search_within(conn, query_embedding, ids, candidate_limit)?,
                None => vector_search(conn, query_embedding, candidate_limit)?,
            }
        }
    };

    let about_json = filter.about_json();
    // 2. FTS5 BM25 search
    let fts_results = fts_search(
        conn,
        query_text,
        candidate_limit,
        config.any_word,
        about_json.as_deref(),
    )?;

    // 3. RRF merge
    // 2b. Alias/tag index (entity names, aliases, tags), in both modes
    // Any word may match: an alias or tag is usually one word of a longer query.
    let term_results = super::terms::search(
        conn,
        &escape_fts_query(query_text)
            .split(' ')
            .filter(|w| !w.is_empty())
            .collect::<Vec<_>>()
            .join(" OR "),
        candidate_limit,
        about_json.as_deref(),
    )?;

    // 3. RRF merge
    let merged = rrf_merge(&[&vec_results, &fts_results, &term_results], config.rrf_k);

    // Relevance evidence per candidate: a keyword match, or its vector cosine.
    let lexical: std::collections::HashSet<&str> = fts_results
        .iter()
        .chain(&term_results)
        .map(|(id, _)| id.as_str())
        .collect();
    let cosine: HashMap<&str, f64> = vec_results
        .iter()
        .map(|(id, d)| (id.as_str(), super::store::l2_to_cosine(*d)))
        .collect();
    // A floor of 0 turns the gate off: normalized vectors can have negative cosine, so
    // `>= 0` would still cut opposite-direction neighbours.
    let gated = config.min_similarity > 0.0;
    let relevant = |id: &str| {
        !gated
            || lexical.contains(id)
            || cosine.get(id).is_some_and(|c| *c >= config.min_similarity)
    };

    // 4. Fetch full records for all candidate IDs
    let candidate_ids: Vec<&str> = merged.iter().map(|(id, _)| id.as_str()).collect();
    let memories = fetch_memories(conn, &candidate_ids)?;

    // 5. Post-filter and build ordered results
    let vis = filter.vis();
    let mut explain = config.explain.then(ExplainState::default);
    let channel_ranks = |list: &[(String, f64)]| -> HashMap<String, (usize, f64)> {
        list.iter()
            .enumerate()
            .map(|(i, (id, v))| (id.clone(), (i + 1, *v)))
            .collect()
    };
    let (vec_ranks, fts_ranks, term_ranks) = if config.explain {
        (
            channel_ranks(&vec_results),
            channel_ranks(&fts_results),
            channel_ranks(&term_results),
        )
    } else {
        (HashMap::new(), HashMap::new(), HashMap::new())
    };
    let mut filtered: Vec<(MemoryRow, f64)> = Vec::new();
    let mut invalid_timestamps = 0usize;
    for (id, rrf) in &merged {
        let Some(mem) = memories.get(id.as_str()) else {
            continue;
        };
        // Visibility first: global, or group-scoped in the caller's group. A hidden
        // candidate is only ever counted, never named.
        if !vis.sees(&mem.scope, mem.source_group.as_deref()) {
            if let Some(e) = explain.as_mut() {
                e.hidden += 1;
            }
            continue;
        }
        let mut reason = match mem.superseded_by.as_deref() {
            None => None,
            // Forgotten never; superseded only in history mode.
            Some("forgotten") => Some("forgotten"),
            Some(_) if filter.include_superseded => None,
            Some(_) => Some("superseded"),
        };
        if reason.is_none() && !relevant(id) {
            reason = Some("below_min_similarity");
        }
        if reason.is_none()
            && let Some(ref scope_filter) = filter.scope
            && mem.scope != scope_filter.as_str()
        {
            reason = Some("scope_filter");
        }
        if reason.is_none()
            && let Some(ref type_filter) = filter.memory_type
            && mem.memory_type != type_filter.as_str()
        {
            reason = Some("type_filter");
        }
        if reason.is_none() {
            reason = filter.meta.exclusion(
                &mem.created_utc,
                mem.event_utc.as_deref(),
                mem.metadata.as_ref(),
            );
        }
        let eff = if reason.is_none() {
            // Confidence floor, on effective (decayed) confidence
            let eff = clock.effective(
                &mem.memory_type,
                mem.confidence,
                mem.last_accessed.as_deref(),
                &mem.created_at,
            );
            if !eff.timestamps_valid {
                invalid_timestamps += 1;
            }
            if eff.value < filter.min_confidence {
                reason = Some("min_confidence");
            }
            eff.value
        } else {
            0.0
        };
        if let Some(reason) = reason {
            if let Some(e) = explain.as_mut() {
                e.excluded.push(ExcludedCandidate {
                    id: id.clone(),
                    reason,
                });
            }
            continue;
        }
        let score = ranking_score(*rrf, eff, config.confidence_weight);
        if let Some(e) = explain.as_mut() {
            let v = vec_ranks.get(id);
            e.per_result.insert(
                id.clone(),
                ResultExplain {
                    vector_rank: v.map(|x| x.0),
                    vector_distance: v.map(|x| x.1),
                    fts_rank: fts_ranks.get(id).map(|x| x.0),
                    term_rank: term_ranks.get(id).map(|x| x.0),
                    rrf: Some(*rrf),
                    effective_confidence: eff,
                    score,
                },
            );
        }
        filtered.push((
            MemoryRow {
                id: mem.id.clone(),
                memory_type: mem.memory_type.clone(),
                content: mem.content.clone(),
                source_group: mem.source_group.clone(),
                scope: mem.scope.clone(),
                confidence: mem.confidence,
                effective_confidence: eff,
                access_count: mem.access_count,
                last_accessed: mem.last_accessed.clone(),
                superseded_by: mem.superseded_by.clone(),
                created_at: mem.created_at.clone(),
                metadata: mem.metadata.clone(),
                created_utc: mem.created_utc.clone(),
                event_utc: mem.event_utc.clone(),
            },
            score,
        ));
    }
    // Rank on the final score before any cap or budget, so the right items survive
    // truncation. Ties: newer first, then ID, so the order never depends on HashMap
    // iteration.
    sort_ranked(&mut filtered);
    if invalid_timestamps > 0 {
        tracing::warn!(
            count = invalid_timestamps,
            "recall: memories with unparseable timestamps (treated as undecayed)"
        );
    }

    // 6. One-hop relation expansion from the top seeds
    let mut vias = HashMap::new();
    if filter.expand_relations {
        let expanded = expand(conn, &filtered, filter, &clock)?;
        vias = expanded.vias;
        if let Some(e) = explain.as_mut() {
            for (m, score) in &expanded.items {
                e.per_result.insert(
                    m.id.clone(),
                    ResultExplain {
                        vector_rank: None,
                        vector_distance: None,
                        fts_rank: None,
                        term_rank: None,
                        rrf: None,
                        effective_confidence: m.effective_confidence,
                        score: *score,
                    },
                );
            }
            // A neighbour reached from a seed is returned even if it was cut as a direct
            // candidate (only below_min_similarity isn't re-applied to neighbours), so it
            // must not also be listed as excluded.
            let reached: std::collections::HashSet<&str> =
                expanded.items.iter().map(|(m, _)| m.id.as_str()).collect();
            e.excluded.retain(|x| !reached.contains(x.id.as_str()));
        }
        filtered.extend(expanded.items);
        sort_ranked(&mut filtered);
    }
    Ok(Ranked {
        items: filtered,
        vias,
        explain,
    })
}

/// `about` without a query: the linked set ordered by effective confidence, then
/// creation time (newest first), then ID, with every recall filter applied.
fn about_candidates(
    conn: &Connection,
    ids: &[String],
    filter: &SearchFilter,
    config: &SearchConfig,
    clock: &super::decay::DecayClock,
) -> Result<Ranked> {
    let refs: Vec<&str> = ids.iter().map(String::as_str).collect();
    let rows = fetch_memories(conn, &refs)?;
    let vis = filter.vis();
    let mut explain = config.explain.then(ExplainState::default);
    let mut items: Vec<(MemoryRow, f64)> = Vec::new();
    for id in ids {
        let Some(mem) = rows.get(id.as_str()) else {
            continue;
        };
        if !vis.sees(&mem.scope, mem.source_group.as_deref()) {
            continue;
        }
        let mut reason = match mem.superseded_by.as_deref() {
            None => None,
            Some("forgotten") => Some("forgotten"),
            Some(_) if filter.include_superseded => None,
            Some(_) => Some("superseded"),
        };
        if reason.is_none()
            && let Some(ref f) = filter.scope
            && mem.scope != f.as_str()
        {
            reason = Some("scope_filter");
        }
        if reason.is_none()
            && let Some(ref f) = filter.memory_type
            && mem.memory_type != f.as_str()
        {
            reason = Some("type_filter");
        }
        if reason.is_none() {
            reason = filter.meta.exclusion(
                &mem.created_utc,
                mem.event_utc.as_deref(),
                mem.metadata.as_ref(),
            );
        }
        let eff = clock
            .effective(
                &mem.memory_type,
                mem.confidence,
                mem.last_accessed.as_deref(),
                &mem.created_at,
            )
            .value;
        if reason.is_none() && eff < filter.min_confidence {
            reason = Some("min_confidence");
        }
        if let Some(reason) = reason {
            if let Some(e) = explain.as_mut() {
                e.excluded.push(ExcludedCandidate {
                    id: id.clone(),
                    reason,
                });
            }
            continue;
        }
        let mut m = mem.clone();
        m.effective_confidence = eff;
        if let Some(e) = explain.as_mut() {
            e.per_result.insert(
                id.clone(),
                ResultExplain {
                    vector_rank: None,
                    vector_distance: None,
                    fts_rank: None,
                    term_rank: None,
                    rrf: None,
                    effective_confidence: eff,
                    score: eff,
                },
            );
        }
        items.push((m, eff));
    }
    let by_score = |(a, sa): &(MemoryRow, f64), (b, sb): &(MemoryRow, f64)| {
        sb.total_cmp(sa)
            .then_with(|| b.created_utc.cmp(&a.created_utc))
            .then_with(|| a.id.cmp(&b.id))
    };
    items.sort_by(by_score);
    let mut vias = HashMap::new();
    if filter.expand_relations {
        let expanded = expand(conn, &items, filter, clock)?;
        vias = expanded.vias;
        items.extend(expanded.items);
        items.sort_by(by_score);
    }
    Ok(Ranked {
        items,
        vias,
        explain,
    })
}

/// Direct hydration by IDs — no search, no filtering of the requested memories
/// themselves (a caller that knows an ID may read it, whatever its state).
///
/// Relation previews attached to entity results are recall-side, though: they only show
/// active targets visible to `group`, capped at `relation_preview_limit`, so hydrating
/// one ID can't reveal hidden memories the caller didn't ask for.
pub fn recall_by_ids(
    conn: &Connection,
    ids: &[String],
    group: &str,
    config: &SearchConfig,
) -> Result<RecallResponse> {
    recall_by_ids_vis(
        conn,
        ids,
        &super::visibility::Visibility::wall(group),
        config,
    )
}

/// [`recall_by_ids`] under an explicit policy.
pub fn recall_by_ids_vis(
    conn: &Connection,
    ids: &[String],
    vis: &super::visibility::Visibility,
    config: &SearchConfig,
) -> Result<RecallResponse> {
    let relation_preview_limit = config.relation_preview_limit;
    let clock = super::decay::DecayClock::load(conn, config.half_lives, crate::clock::now());
    let id_refs: Vec<&str> = ids.iter().map(|s| s.as_str()).collect();
    let memories = fetch_memories(conn, &id_refs)?;

    let mut results: Vec<SearchResult> = Vec::new();

    // Preserve input order
    for id in ids {
        if let Some(mem) = memories.get(id.as_str()) {
            let relations = if mem.memory_type == "entity" {
                fetch_relation_previews(conn, &mem.id, vis, relation_preview_limit)?
            } else {
                None
            };
            results.push(SearchResult {
                state: state_of(mem.superseded_by.as_deref()),
                source: super::metadata::source_of(mem.metadata.as_ref()),
                id: mem.id.clone(),
                memory_type: mem.memory_type.clone(),
                content: mem.content.clone(),
                confidence: mem.confidence,
                effective_confidence: clock
                    .effective(
                        &mem.memory_type,
                        mem.confidence,
                        mem.last_accessed.as_deref(),
                        &mem.created_at,
                    )
                    .value,
                score: 1.0, // No search score for direct hydration
                created_at: mem.created_at.clone(),
                metadata: mem.metadata.clone(),
                relations,
                superseded_by: mem.superseded_by.clone(),
                successor_status: successor_status(conn, mem.superseded_by.as_deref(), vis)?,
                via: None,
                truncated: false,
                explain: None,
            });
        }
    }

    let total = results.len();
    let token_estimate = results.iter().map(estimate_tokens).sum();
    if config.touches() {
        update_access(conn, &id_refs)?;
        // Hydrating a memory a hook pushed is the follow-up that `loci hook stats`
        // counts. Local only, and only on a touching read (no-touch reads change no row).
        let returned: Vec<&str> = results.iter().map(|r| r.id.as_str()).collect();
        super::push::mark_followed_up(conn, &returned)?;
    }

    Ok(RecallResponse {
        results,
        total_matched: total,
        token_estimate,
        explain: None,
    })
}

/// Convert full results to summary format.
pub fn to_summary(response: &RecallResponse) -> RecallSummaryResponse {
    let results: Vec<SummaryResult> = response
        .results
        .iter()
        .map(|r| SummaryResult {
            id: r.id.clone(),
            memory_type: r.memory_type.clone(),
            preview: truncate_preview(&r.content, 80),
            score: r.score,
            superseded_by: r.superseded_by.clone(),
            successor_status: r.successor_status,
            via: r.via.clone(),
            truncated: false,
            explain: r.explain.clone(),
            state: r.state,
            created_at: r.created_at.clone(),
            source: r.source.clone(),
        })
        .collect();

    let token_estimate = results.iter().map(estimate_tokens).sum();

    RecallSummaryResponse {
        results,
        total_matched: response.total_matched,
        token_estimate,
        explain: response.explain.clone(),
    }
}

/// [`inspect_memory`] plus `about` links and, for an entity, inbound structural
/// relations and its linked-memory count, under the caller's policy.
pub fn inspect_with_links(
    conn: &Connection,
    memory_id: &str,
    include_relations: bool,
    include_log: bool,
    half_lives: super::decay::HalfLives,
    vis: &super::visibility::Visibility,
) -> Result<InspectResponse> {
    let mut r = inspect_memory(conn, memory_id, include_relations, include_log, half_lives)?;
    let links = super::about::effective_links(conn, memory_id, vis)?;
    r.about = (!links.is_empty()).then_some(links);
    if r.memory.memory_type == "entity" {
        if include_relations {
            let mut stmt = conn.prepare(
                "SELECT er.predicate, m.id, m.type, m.content, er.id \
                 FROM entity_relations er JOIN memories m ON er.subject_id = m.id \
                 WHERE er.object_id = ?1 AND er.predicate <> 'about' ORDER BY er.created_at, er.id",
            )?;
            let rows: Vec<RelationEntry> = stmt
                .query_map(params![memory_id], relation_entry_from_row)?
                .collect::<Result<_, _>>()?;
            r.inbound = (!rows.is_empty()).then_some(rows);
        }
        // Counted from the current visible version, so history agrees with pull.
        if let super::entities::Resolution::Resolved { id } =
            super::entities::current(conn, memory_id, vis)?
        {
            r.linked_memories = Some(super::about::link_count(conn, &id, vis)?);
        }
    }
    Ok(r)
}

/// Inspect a single memory by ID with optional relations and audit log.
pub fn inspect_memory(
    conn: &Connection,
    memory_id: &str,
    include_relations: bool,
    include_log: bool,
    half_lives: super::decay::HalfLives,
) -> Result<InspectResponse> {
    let clock = super::decay::DecayClock::load(conn, half_lives, crate::clock::now());
    // Fetch the memory
    let memory = conn
        .query_row(
            "SELECT id, type, content, source_group, scope, confidence, access_count, \
             last_accessed, created_at, updated_at, superseded_by, metadata \
             FROM memories WHERE id = ?1",
            params![memory_id],
            |row| {
                let metadata_str: Option<String> = row.get(11)?;
                Ok(InspectMemory {
                    id: row.get(0)?,
                    memory_type: row.get(1)?,
                    content: row.get(2)?,
                    source_group: row.get(3)?,
                    scope: row.get(4)?,
                    confidence: row.get(5)?,
                    effective_confidence: 0.0,
                    access_count: row.get(6)?,
                    last_accessed: row.get(7)?,
                    created_at: row.get(8)?,
                    updated_at: row.get(9)?,
                    superseded_by: row.get(10)?,
                    metadata: metadata_str.and_then(|s| serde_json::from_str(&s).ok()),
                })
            },
        )
        .map_err(|e| match e {
            rusqlite::Error::QueryReturnedNoRows => {
                anyhow::anyhow!("memory not found: {memory_id}")
            }
            other => anyhow::anyhow!("database error: {other}"),
        })?;
    let mut memory = memory;
    memory.effective_confidence = clock
        .effective(
            &memory.memory_type,
            memory.confidence,
            memory.last_accessed.as_deref(),
            &memory.created_at,
        )
        .value;

    // Fetch relations
    let relations = if include_relations {
        fetch_outbound_relations(conn, memory_id)?
    } else {
        None
    };

    // Fetch audit log
    let log = if include_log {
        let mut stmt = conn.prepare(
            "SELECT operation, details, created_at \
             FROM memory_log WHERE memory_id = ?1 ORDER BY created_at",
        )?;
        let rows = stmt
            .query_map(params![memory_id], |row| {
                let details_str: Option<String> = row.get(1)?;
                Ok(LogEntry {
                    operation: row.get(0)?,
                    details: details_str.and_then(|s| serde_json::from_str(&s).ok()),
                    created_at: row.get(2)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Some(rows)
    } else {
        None
    };

    Ok(InspectResponse {
        memory,
        relations,
        log,
        about: None,
        inbound: None,
        linked_memories: None,
    })
}

// ── Internal helpers ──────────────────────────────────────────────────────────

/// Lifecycle state for a stored `superseded_by` value.
fn state_of(superseded_by: Option<&str>) -> &'static str {
    match superseded_by {
        None => "active",
        Some("forgotten") => "forgotten",
        Some(_) => "superseded",
    }
}

/// State of the memory a `superseded_by` pointer names, as seen from `group`. `None`
/// for active rows and the `"forgotten"` marker. Only a status word is returned, never
/// the successor's content, and reading it is not an access. A successor the caller
/// cannot see (group-scoped in another group) is reported as `missing`, like one that
/// was deleted or has not synced here.
fn successor_status(
    conn: &Connection,
    superseded_by: Option<&str>,
    vis: &super::visibility::Visibility,
) -> Result<Option<&'static str>> {
    let successor = match superseded_by {
        None | Some("forgotten") => return Ok(None),
        Some(id) => id,
    };
    let row: Option<(Option<String>, String, Option<String>)> = conn
        .query_row(SUCCESSOR_STATE_SQL, params![successor], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })
        .optional()?;
    Ok(Some(match row {
        None => "missing",
        Some((_, scope, source_group)) if !vis.sees(&scope, source_group.as_deref()) => "missing",
        Some((None, _, _)) => "active",
        Some((Some(s), _, _)) if s == "forgotten" => "forgotten",
        Some((Some(_), _, _)) => "superseded",
    }))
}

const SUCCESSOR_STATE_SQL: &str =
    "SELECT superseded_by, scope, source_group FROM memories WHERE id = ?1";

// ── Relation expansion ───────────────────────────────────────────────────────

/// Seeds (top-ranked direct results) that relation expansion starts from.
pub const EXPANSION_SEEDS: usize = 3;
/// Neighbours fetched per seed, both directions together, newest relation first.
pub const EXPANSION_NEIGHBOURS: usize = 10;
/// A neighbour scores this fraction of its seed's score.
pub const EXPANSION_FACTOR: f64 = 0.5;

/// One-hop neighbours of `seed`: active, visible to the filter's group, matching its
/// type and scope filters, newest relation first, at most [`EXPANSION_NEIGHBOURS`]
/// rows (the limit is in SQL, so a hub returns no more rows). Self-edges are
/// skipped. Returns `(neighbour_id, predicate, direction)`. `min_confidence` is applied
/// by the caller, which knows the decay clock.
pub fn expansion_neighbours(
    conn: &Connection,
    seed: &str,
    filter: &SearchFilter,
) -> Result<Vec<(String, String, &'static str)>> {
    let sql = format!(
        "SELECT n.nb, n.predicate, n.dir FROM ( \
           SELECT er.object_id AS nb, er.predicate, 'outgoing' AS dir, er.created_at, er.id AS rid \
             FROM entity_relations er WHERE er.subject_id = ?1 AND er.object_id <> ?1 AND er.predicate <> 'about' \
           UNION ALL \
           SELECT er.subject_id, er.predicate, 'incoming', er.created_at, er.id \
             FROM entity_relations er WHERE er.object_id = ?1 AND er.subject_id <> ?1 AND er.predicate <> 'about' \
         ) n JOIN memories m ON m.id = n.nb \
         WHERE m.superseded_by IS NULL \
           AND {vis} \
           AND (?3 IS NULL OR m.type = ?3) \
           AND (?4 IS NULL OR m.scope = ?4) \
           AND (?6 IS NULL OR n.nb IN (SELECT value FROM json_each(?6))) \
         ORDER BY n.created_at DESC, n.rid \
         LIMIT ?5",
        vis = filter.vis().sql("m")
    );
    let limit = i64::try_from(EXPANSION_NEIGHBOURS).unwrap_or(i64::MAX);
    let mut stmt = conn.prepare_cached(&sql)?;
    let rows = stmt
        .query_map(
            params![
                seed,
                filter.group,
                filter.memory_type.as_ref().map(|t| t.as_str()),
                filter.scope.as_ref().map(|s| s.as_str()),
                limit,
                filter.about_json()
            ],
            |r| {
                let dir: String = r.get(2)?;
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    if dir == "outgoing" {
                        "outgoing"
                    } else {
                        "incoming"
                    },
                ))
            },
        )?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

/// Expand the top [`EXPANSION_SEEDS`] of `ranked` (already sorted) one hop. A
/// neighbour scores `seed_score * EXPANSION_FACTOR`; reached from several seeds or
/// edges, it keeps its best score and that path's provenance (the higher-ranked seed
/// and newer edge on ties). A memory that is itself a direct result stays one.
fn expand(
    conn: &Connection,
    ranked: &[(MemoryRow, f64)],
    filter: &SearchFilter,
    clock: &super::decay::DecayClock,
) -> Result<Ranked> {
    let direct: std::collections::HashSet<&str> =
        ranked.iter().map(|(m, _)| m.id.as_str()).collect();
    let mut best: HashMap<String, (f64, Via)> = HashMap::new();
    for (seed, seed_score) in ranked.iter().take(EXPANSION_SEEDS) {
        let score = seed_score * EXPANSION_FACTOR;
        for (nb, predicate, direction) in expansion_neighbours(conn, &seed.id, filter)? {
            if direct.contains(nb.as_str()) {
                continue;
            }
            let via = Via {
                id: seed.id.clone(),
                predicate,
                direction,
            };
            match best.get(&nb) {
                Some((s, _)) if *s >= score => {}
                _ => {
                    best.insert(nb, (score, via));
                }
            }
        }
    }
    let ids: Vec<&str> = best.keys().map(String::as_str).collect();
    let mut rows = fetch_memories(conn, &ids)?;
    let mut out = Vec::with_capacity(best.len());
    let mut vias = HashMap::with_capacity(best.len());
    for (id, (score, via)) in best {
        let Some(mut mem) = rows.remove(&id) else {
            continue;
        };
        let eff = clock.effective(
            &mem.memory_type,
            mem.confidence,
            mem.last_accessed.as_deref(),
            &mem.created_at,
        );
        if eff.value < filter.min_confidence
            || filter
                .meta
                .exclusion(
                    &mem.created_utc,
                    mem.event_utc.as_deref(),
                    mem.metadata.as_ref(),
                )
                .is_some()
        {
            continue;
        }
        mem.effective_confidence = eff.value;
        vias.insert(id, via);
        out.push((mem, score));
    }
    Ok(Ranked {
        items: out,
        vias,
        explain: None,
    })
}

// ── Packing ───────────────────────────────────────────────────────────────────

/// A result representation that can be packed into a token budget.
trait Packed: Serialize {
    /// The text that is cut when the first result alone exceeds the budget.
    fn text_mut(&mut self) -> &mut String;
    fn mark_truncated(&mut self);
}

impl Packed for SearchResult {
    fn text_mut(&mut self) -> &mut String {
        &mut self.content
    }
    fn mark_truncated(&mut self) {
        self.truncated = true;
    }
}

impl Packed for SummaryResult {
    fn text_mut(&mut self) -> &mut String {
        &mut self.preview
    }
    fn mark_truncated(&mut self) {
        self.truncated = true;
    }
}

/// Estimated tokens of one serialized result (`bytes / 4`, rounded up).
pub(crate) fn estimate_tokens<T: Serialize>(item: &T) -> usize {
    serde_json::to_string(item).map_or(0, |s| s.len().div_ceil(4))
}

/// Take results in order until `max_results` or until the next one would exceed
/// `budget`, counting each result as serialized (with every attached field). The
/// first result is always returned: if it alone exceeds the budget, its text is cut
/// on a character boundary until it fits (or is empty) and it is marked `truncated`.
/// Items after the stopping point are never built. Returns the results and their
/// total token estimate.
fn pack<T: Packed>(
    items: impl Iterator<Item = Result<T>>,
    max_results: usize,
    budget: usize,
) -> Result<(Vec<T>, usize)> {
    let mut out = Vec::new();
    let mut used = 0usize;
    let mut items = items;
    while out.len() < max_results {
        let Some(item) = items.next() else {
            break;
        };
        let mut item = item?;
        let mut tokens = estimate_tokens(&item);
        if out.is_empty() && tokens > budget {
            truncate_to_budget(&mut item, budget);
            tokens = estimate_tokens(&item);
        } else if used + tokens > budget {
            break;
        }
        used += tokens;
        out.push(item);
    }
    Ok((out, used))
}

/// Cut the item's text to the longest prefix (on a character boundary) whose
/// serialized item fits `budget`, or to empty if nothing fits. Binary search, because
/// JSON escaping makes serialized size grow faster than the text in places.
fn truncate_to_budget<T: Packed>(item: &mut T, budget: usize) {
    item.mark_truncated();
    let text = std::mem::take(item.text_mut());
    // No prefix longer than the budget in bytes can fit: serializing never shrinks it.
    let max = budget.saturating_mul(4);
    let cuts: Vec<usize> = text
        .char_indices()
        .map(|(i, _)| i)
        .chain(std::iter::once(text.len()))
        .take_while(|&i| i <= max)
        .collect();
    let fitting = cuts.partition_point(|&end| {
        *item.text_mut() = text[..end].to_string();
        estimate_tokens(item) <= budget
    });
    let end = fitting.checked_sub(1).map_or(0, |k| cuts[k]);
    *item.text_mut() = text[..end].to_string();
}

/// Default weight of effective confidence in ranking.
pub const DEFAULT_CONFIDENCE_WEIGHT: f64 = 0.5;

/// Default [`SearchConfig::min_similarity`]. Calibrated on the eval fixtures with
/// all-MiniLM-L6-v2: correct answers scored cosine 0.46 or more, results for
/// unanswerable queries 0.19 or less, and unrelated results for answerable queries up
/// to 0.36. 0.3 leaves room on the recall side (long memories score lower).
pub const DEFAULT_MIN_SIMILARITY: f64 = 0.3;

/// Default minimum candidates per retrieval channel.
pub const DEFAULT_CANDIDATE_LIMIT: usize = 50;

/// Upper bound on candidates per retrieval channel. sqlite-vec rejects a KNN `k` above
/// 4096, so a larger limit (from config or a large `max_results`) would fail every
/// query.
pub const MAX_CANDIDATE_LIMIT: usize = 4096;

/// Final ranking score: RRF relevance scaled by effective confidence.
pub fn ranking_score(rrf: f64, effective_confidence: f64, weight: f64) -> f64 {
    rrf * (1.0 - weight + weight * effective_confidence)
}

/// Default cap on relation previews per entity result in recall.
pub const DEFAULT_RELATION_PREVIEW_LIMIT: usize = 10;

/// Outbound relation previews for recall results: only targets that are active and
/// visible to `group`, newest relation first, at most `limit`. Previews are pointers,
/// not results, so they are not filtered by `min_confidence`.
///
/// Returns `None` if there is nothing to show (for cleaner serialization).
fn fetch_relation_previews(
    conn: &Connection,
    memory_id: &str,
    vis: &super::visibility::Visibility,
    limit: usize,
) -> Result<Option<Vec<RelationEntry>>> {
    let sql = format!(
        "SELECT er.predicate, m.id, m.type, m.content, er.id \
         FROM entity_relations er \
         JOIN memories m ON er.object_id = m.id \
         WHERE er.subject_id = ?1 AND er.predicate <> 'about' \
           AND m.superseded_by IS NULL \
           AND {} \
         ORDER BY er.created_at DESC, er.id \
         LIMIT ?3",
        vis.sql("m")
    );
    let mut stmt = conn.prepare(&sql)?;
    let limit = i64::try_from(limit).unwrap_or(i64::MAX);
    let rows: Vec<RelationEntry> = stmt
        .query_map(
            params![memory_id, rusqlite::types::Null, limit],
            relation_entry_from_row,
        )?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(if rows.is_empty() { None } else { Some(rows) })
}

fn relation_entry_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<RelationEntry> {
    let content: String = row.get(3)?;
    Ok(RelationEntry {
        id: row.get(4)?,
        predicate: row.get(0)?,
        object: RelationTarget {
            id: row.get(1)?,
            memory_type: row.get(2)?,
            preview: truncate_preview(&content, 100),
        },
    })
}

/// All outbound relations for a memory, whatever the target's state or scope. This is
/// the administrative view used by `memory_inspect`; recall uses
/// [`fetch_relation_previews`].
///
/// Returns `Some(vec)` if the memory has relations (possibly empty),
/// or `None` if there are no relations at all (for cleaner serialization).
fn fetch_outbound_relations(
    conn: &Connection,
    memory_id: &str,
) -> Result<Option<Vec<RelationEntry>>> {
    let mut stmt = conn.prepare(
        "SELECT er.predicate, m.id, m.type, m.content, er.id \
         FROM entity_relations er \
         JOIN memories m ON er.object_id = m.id \
         WHERE er.subject_id = ?1 AND er.predicate <> 'about'",
    )?;
    let rows: Vec<RelationEntry> = stmt
        .query_map(params![memory_id], relation_entry_from_row)?
        .collect::<Result<Vec<_>, _>>()?;

    if rows.is_empty() {
        Ok(None)
    } else {
        Ok(Some(rows))
    }
}

/// Vector KNN search via sqlite-vec.
fn vector_search(conn: &Connection, embedding: &[f32], limit: usize) -> Result<Vec<(String, f64)>> {
    let embedding_bytes = super::embedding_to_bytes(embedding);
    let mut stmt = conn.prepare(
        "SELECT id, distance FROM memories_vec \
         WHERE embedding MATCH ?1 ORDER BY distance LIMIT ?2",
    )?;
    let results = stmt
        .query_map(params![embedding_bytes, limit as i64], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, f64>(1)?))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(results)
}

/// Vector scores for `ids` only, by brute force: cosine clamped to `[-1, 1]` and
/// converted to the KNN channel's L2 distance, nearest first, at most `limit`.
fn vector_search_within(
    conn: &Connection,
    embedding: &[f32],
    ids: &[String],
    limit: usize,
) -> Result<Vec<(String, f64)>> {
    let mut stmt = conn.prepare_cached(
        "SELECT id, embedding FROM memories_vec WHERE id IN (SELECT value FROM json_each(?1))",
    )?;
    let mut out: Vec<(String, f64)> = stmt
        .query_map(params![serde_json::to_string(ids)?], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?))
        })?
        .map(|row| {
            let (id, blob) = row?;
            let dot: f64 = blob
                .as_chunks::<4>()
                .0
                .iter()
                .zip(embedding)
                .map(|(b, q)| f64::from(f32::from_le_bytes(*b)) * f64::from(*q))
                .sum();
            let cos = dot.clamp(-1.0, 1.0);
            Ok((id, (2.0 * (1.0 - cos)).max(0.0).sqrt()))
        })
        .collect::<rusqlite::Result<_>>()?;
    out.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    out.truncate(limit);
    Ok(out)
}

/// FTS5 BM25 keyword search.
///
/// Returns (id, rank) pairs. FTS5 rank is negative (more negative = better),
/// so we negate it for consistent ordering.
fn fts_search(
    conn: &Connection,
    query_text: &str,
    limit: usize,
    any_word: bool,
    within: Option<&str>,
) -> Result<Vec<(String, f64)>> {
    // Escape the query for FTS5: wrap each word in double quotes to avoid syntax errors
    let mut escaped = escape_fts_query(query_text);
    if escaped.is_empty() {
        return Ok(Vec::new());
    }
    if any_word {
        escaped = escaped.split(' ').collect::<Vec<_>>().join(" OR ");
    }

    let mut stmt = conn.prepare_cached(
        "SELECT memories_fts.id, memories_fts.rank FROM memories_fts \
         JOIN memories m ON m.rowid = memories_fts.rowid \
         WHERE memories_fts MATCH ?1 \
           AND (?3 IS NULL OR m.id IN (SELECT value FROM json_each(?3))) \
         ORDER BY memories_fts.rank LIMIT ?2",
    )?;
    let results = stmt
        .query_map(params![escaped, limit as i64, within], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, f64>(1)?))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(results)
}

/// Escape a user query for FTS5 MATCH syntax.
///
/// Wraps each whitespace-delimited word in double quotes and joins with spaces
/// so FTS5 treats them as individual terms (implicit AND). Strips empty tokens.
fn escape_fts_query(query: &str) -> String {
    query
        .split_whitespace()
        .map(|word| {
            // Strip any existing quotes and wrap in fresh ones
            let clean = word.replace('"', "");
            format!("\"{clean}\"")
        })
        .filter(|w| w != "\"\"")
        .collect::<Vec<_>>()
        .join(" ")
}

/// Reciprocal Rank Fusion merge.
///
/// Combines ranked lists from vector and FTS search. Documents appearing in
/// both lists get additive scores; those in only one list get a single score.
fn rrf_merge(channels: &[&[(String, f64)]], k: usize) -> Vec<(String, f64)> {
    let mut scores: HashMap<String, f64> = HashMap::new();

    for list in channels {
        for (rank, (id, _)) in list.iter().enumerate() {
            *scores.entry(id.clone()).or_insert(0.0) += 1.0 / (k as f64 + rank as f64);
        }
    }

    let mut merged: Vec<(String, f64)> = scores.into_iter().collect();
    // Ties (common: crossed ranks in the two channels give equal sums) break by ID, so
    // the candidate order never depends on HashMap iteration.
    merged.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    merged
}

/// Sort by score descending, then newer `created_at` first, then `id` ascending.
fn sort_ranked(items: &mut [(MemoryRow, f64)]) {
    items.sort_by(|(a, sa), (b, sb)| {
        sb.partial_cmp(sa)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.created_at.cmp(&a.created_at))
            .then_with(|| a.id.cmp(&b.id))
    });
}

/// Batch-fetch memory records by IDs.
fn fetch_memories(conn: &Connection, ids: &[&str]) -> Result<HashMap<String, MemoryRow>> {
    if ids.is_empty() {
        return Ok(HashMap::new());
    }

    // Build a parameterized IN clause
    let placeholders: Vec<String> = (1..=ids.len()).map(|i| format!("?{i}")).collect();
    let sql = format!(
        "SELECT id, type, content, source_group, scope, confidence, access_count, \
         superseded_by, created_at, metadata, last_accessed, created_utc, event_utc \
         FROM memories WHERE id IN ({})",
        placeholders.join(", ")
    );

    let mut stmt = conn.prepare(&sql)?;

    let params: Vec<&dyn rusqlite::types::ToSql> = ids
        .iter()
        .map(|id| id as &dyn rusqlite::types::ToSql)
        .collect();

    let rows = stmt
        .query_map(params.as_slice(), |row| {
            let metadata_str: Option<String> = row.get(9)?;
            Ok(MemoryRow {
                id: row.get(0)?,
                memory_type: row.get(1)?,
                content: row.get(2)?,
                source_group: row.get(3)?,
                scope: row.get(4)?,
                confidence: row.get(5)?,
                effective_confidence: 0.0,
                access_count: row.get(6)?,
                last_accessed: row.get(10)?,
                superseded_by: row.get(7)?,
                created_at: row.get(8)?,
                metadata: metadata_str.and_then(|s| serde_json::from_str(&s).ok()),
                created_utc: row.get(11)?,
                event_utc: row.get(12)?,
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;

    let mut map = HashMap::new();
    for row in rows {
        map.insert(row.id.clone(), row);
    }
    Ok(map)
}

/// Batch update access_count and last_accessed for returned results.
fn update_access(conn: &Connection, ids: &[&str]) -> Result<()> {
    if ids.is_empty() {
        return Ok(());
    }
    let now = crate::clock::now().to_rfc3339();
    let mut stmt = conn.prepare(
        "UPDATE memories SET access_count = access_count + 1, last_accessed = ?1 WHERE id = ?2",
    )?;
    for id in ids {
        stmt.execute(params![now, id])?;
    }
    Ok(())
}

/// Truncate content to max_chars, appending "..." if truncated.
pub(crate) fn truncate_preview(content: &str, max_chars: usize) -> String {
    if content.len() <= max_chars {
        content.to_string()
    } else {
        // Find a clean char boundary
        let end = content
            .char_indices()
            .take_while(|(i, _)| *i < max_chars)
            .last()
            .map(|(i, c)| i + c.len_utf8())
            .unwrap_or(max_chars);
        format!("{}...", &content[..end])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db;
    use crate::memory::store;

    fn test_db() -> Connection {
        db::load_sqlite_vec();
        let conn = Connection::open_in_memory().unwrap();
        conn.pragma_update(None, "foreign_keys", "ON").unwrap();
        crate::db::schema::init_schema(&conn).unwrap();
        crate::db::migrations::run_migrations(&conn).unwrap();
        conn
    }

    /// Unit vector along dimension 0.
    fn embedding_a() -> Vec<f32> {
        let mut v = vec![0.0f32; 384];
        v[0] = 1.0;
        v
    }

    /// Unit vector along dimension 100 — orthogonal to embedding_a.
    fn embedding_b() -> Vec<f32> {
        let mut v = vec![0.0f32; 384];
        v[100] = 1.0;
        v
    }

    /// Helper: insert a test memory directly via the store module.
    fn insert_test_memory(
        conn: &mut Connection,
        content: &str,
        memory_type: MemoryType,
        scope: Scope,
        group: &str,
        confidence: f64,
        embedding: &[f32],
    ) -> String {
        store::store_memory(
            conn,
            content,
            memory_type,
            scope,
            Some(group),
            confidence,
            None,
            None,
            embedding,
            0.92,
        )
        .unwrap()
        .id
    }

    fn default_filter(group: &str) -> SearchFilter {
        SearchFilter {
            memory_type: None,
            scope: None,
            group: group.to_string(),
            min_confidence: 0.1,
            include_superseded: false,
            expand_relations: false,
            meta: Default::default(),
            visibility: None,
            about: None,
        }
    }

    fn default_config() -> SearchConfig {
        SearchConfig {
            max_results: 5,
            token_budget: 4000,
            rrf_k: 60,
            relation_preview_limit: DEFAULT_RELATION_PREVIEW_LIMIT,
            half_lives: Default::default(),
            confidence_weight: crate::memory::search::DEFAULT_CONFIDENCE_WEIGHT,
            candidate_limit: crate::memory::search::DEFAULT_CANDIDATE_LIMIT,
            track_access: true,
            explain: false,
            mode: Default::default(),
            min_similarity: DEFAULT_MIN_SIMILARITY,
            any_word: false,
        }
    }

    #[test]
    fn test_vector_search_returns_nearest() {
        let mut conn = test_db();
        let id_a = insert_test_memory(
            &mut conn,
            "Alpha memory about Rust",
            MemoryType::Semantic,
            Scope::Global,
            "default",
            1.0,
            &embedding_a(),
        );
        let _id_b = insert_test_memory(
            &mut conn,
            "Beta memory about Python",
            MemoryType::Semantic,
            Scope::Global,
            "default",
            1.0,
            &embedding_b(),
        );

        // Search with embedding_a — should find alpha first
        let results = vector_search(&conn, &embedding_a(), 10).unwrap();
        assert!(!results.is_empty());
        assert_eq!(results[0].0, id_a);
        assert!(results[0].1 < 0.01); // very close distance
    }

    #[test]
    fn test_fts_search_matches_keywords() {
        let mut conn = test_db();
        let id_a = insert_test_memory(
            &mut conn,
            "The quantum computer operates at very low temperatures",
            MemoryType::Semantic,
            Scope::Global,
            "default",
            1.0,
            &embedding_a(),
        );
        let _id_b = insert_test_memory(
            &mut conn,
            "Rust is a systems programming language",
            MemoryType::Semantic,
            Scope::Global,
            "default",
            1.0,
            &embedding_b(),
        );

        let results = fts_search(&conn, "quantum computer", 10, false, None).unwrap();
        assert!(!results.is_empty());
        assert_eq!(results[0].0, id_a);
    }

    #[test]
    fn test_rrf_merge_combines_signals() {
        let vec_results = vec![
            ("doc_a".to_string(), 0.1),
            ("doc_b".to_string(), 0.3),
            ("doc_c".to_string(), 0.5),
        ];
        let fts_results = vec![
            ("doc_b".to_string(), -5.0),
            ("doc_a".to_string(), -3.0),
            ("doc_d".to_string(), -1.0),
        ];

        let merged = rrf_merge(&[&vec_results, &fts_results], 60);

        // doc_a and doc_b appear in both lists, should score higher
        let scores: HashMap<String, f64> = merged.into_iter().collect();
        assert!(scores["doc_a"] > scores["doc_c"]); // doc_a in both, doc_c in one
        assert!(scores["doc_b"] > scores["doc_d"]); // doc_b in both, doc_d in one
    }

    #[test]
    fn test_post_filter_excludes_superseded() {
        let mut conn = test_db();
        let id_old = insert_test_memory(
            &mut conn,
            "Old fact about Rust",
            MemoryType::Semantic,
            Scope::Global,
            "default",
            1.0,
            &embedding_a(),
        );
        // Supersede the old one
        let _id_new = store::store_memory(
            &mut conn,
            "Updated fact about Rust",
            MemoryType::Semantic,
            Scope::Global,
            Some("default"),
            1.0,
            None,
            Some(&id_old),
            &embedding_b(),
            0.92,
        )
        .unwrap()
        .id;

        // Search with embedding_a — should NOT return the superseded old memory
        let response = recall_by_query(
            &conn,
            &embedding_a(),
            "fact about Rust",
            &default_filter("default"),
            &default_config(),
        )
        .unwrap();

        let ids: Vec<&str> = response.results.iter().map(|r| r.id.as_str()).collect();
        assert!(!ids.contains(&id_old.as_str()));
    }

    #[test]
    fn test_post_filter_by_type() {
        let mut conn = test_db();
        let id_sem = insert_test_memory(
            &mut conn,
            "Semantic knowledge about databases",
            MemoryType::Semantic,
            Scope::Global,
            "default",
            1.0,
            &embedding_a(),
        );
        let id_epi = insert_test_memory(
            &mut conn,
            "Episodic event about databases",
            MemoryType::Episodic,
            Scope::Group,
            "default",
            1.0,
            &embedding_b(),
        );

        let filter = SearchFilter {
            memory_type: Some(MemoryType::Semantic),
            scope: None,
            group: "default".to_string(),
            min_confidence: 0.1,
            include_superseded: false,
            expand_relations: false,
            meta: Default::default(),
            visibility: None,
            about: None,
        };

        let response = recall_by_query(
            &conn,
            &embedding_a(),
            "databases",
            &filter,
            &default_config(),
        )
        .unwrap();

        let ids: Vec<&str> = response.results.iter().map(|r| r.id.as_str()).collect();
        assert!(ids.contains(&id_sem.as_str()));
        assert!(!ids.contains(&id_epi.as_str()));
    }

    #[test]
    fn test_post_filter_by_scope() {
        let mut conn = test_db();
        let id_global = insert_test_memory(
            &mut conn,
            "Global knowledge for everyone",
            MemoryType::Semantic,
            Scope::Global,
            "default",
            1.0,
            &embedding_a(),
        );
        let id_group = insert_test_memory(
            &mut conn,
            "Group-specific event log",
            MemoryType::Episodic,
            Scope::Group,
            "project-x",
            1.0,
            &embedding_b(),
        );

        // Search from "default" group — should see global but NOT project-x group memory
        let response = recall_by_query(
            &conn,
            &embedding_a(),
            "knowledge event",
            &default_filter("default"),
            &default_config(),
        )
        .unwrap();

        let ids: Vec<&str> = response.results.iter().map(|r| r.id.as_str()).collect();
        assert!(ids.contains(&id_global.as_str()));
        assert!(!ids.contains(&id_group.as_str()));
    }

    #[test]
    fn test_confidence_floor() {
        let mut conn = test_db();
        let _id_high = insert_test_memory(
            &mut conn,
            "High confidence fact",
            MemoryType::Semantic,
            Scope::Global,
            "default",
            0.9,
            &embedding_a(),
        );
        let id_low = insert_test_memory(
            &mut conn,
            "Low confidence guess",
            MemoryType::Semantic,
            Scope::Global,
            "default",
            0.05,
            &embedding_b(),
        );

        let response = recall_by_query(
            &conn,
            &embedding_a(),
            "fact guess",
            &default_filter("default"),
            &default_config(),
        )
        .unwrap();

        let ids: Vec<&str> = response.results.iter().map(|r| r.id.as_str()).collect();
        assert!(!ids.contains(&id_low.as_str()));
    }

    #[test]
    fn test_token_budget_truncates() {
        let mut conn = test_db();
        // Each memory is ~100 chars = ~25 tokens
        for i in 0..10 {
            let mut emb = vec![0.0f32; 384];
            emb[i] = 1.0;
            insert_test_memory(
                &mut conn,
                &format!(
                    "Memory number {i} with enough content to take up some token budget space in the response payload"
                ),
                MemoryType::Semantic,
                Scope::Global,
                "default",
                1.0,
                &emb,
            );
        }

        let config = SearchConfig {
            max_results: 10,
            token_budget: 50, // Very tight budget — ~200 chars
            rrf_k: 60,
            relation_preview_limit: DEFAULT_RELATION_PREVIEW_LIMIT,
            half_lives: Default::default(),
            confidence_weight: crate::memory::search::DEFAULT_CONFIDENCE_WEIGHT,
            candidate_limit: crate::memory::search::DEFAULT_CANDIDATE_LIMIT,
            track_access: true,
            explain: false,
            mode: Default::default(),
            min_similarity: DEFAULT_MIN_SIMILARITY,
            any_word: false,
        };

        let response = recall_by_query(
            &conn,
            &embedding_a(),
            "memory content",
            &default_filter("default"),
            &config,
        )
        .unwrap();

        // Should have fewer results than total due to budget
        assert!(response.results.len() < 10);
        assert!(response.token_estimate <= 75); // some slack
    }

    #[test]
    fn test_summary_only_mode() {
        let response = RecallResponse {
            results: vec![SearchResult {
                state: "active",
                source: None,
                id: "test-id".to_string(),
                memory_type: "semantic".to_string(),
                content: "This is a fairly long piece of content that should be truncated to eighty characters when shown in summary mode for progressive disclosure".to_string(),
                confidence: 0.9,
                effective_confidence: 0.9,
                score: 0.03,
                created_at: "2026-01-01T00:00:00Z".to_string(),
                metadata: None,
                relations: None,
                superseded_by: None,
                successor_status: None,
                via: None,
                truncated: false,
                explain: None,
            }],
            total_matched: 1,
            token_estimate: 35,
            explain: None,
        };

        let summary = to_summary(&response);
        assert_eq!(summary.results.len(), 1);
        assert!(summary.results[0].preview.len() <= 83); // 80 + "..."
        assert!(summary.results[0].preview.ends_with("..."));
    }

    #[test]
    fn test_recall_by_ids() {
        let mut conn = test_db();
        let id_a = insert_test_memory(
            &mut conn,
            "Memory alpha",
            MemoryType::Semantic,
            Scope::Global,
            "default",
            1.0,
            &embedding_a(),
        );
        let id_b = insert_test_memory(
            &mut conn,
            "Memory beta",
            MemoryType::Semantic,
            Scope::Global,
            "default",
            1.0,
            &embedding_b(),
        );

        let response = recall_by_ids(
            &conn,
            &[id_b.clone(), id_a.clone()],
            "default",
            &SearchConfig::default(),
        )
        .unwrap();

        assert_eq!(response.results.len(), 2);
        // Order should match input
        assert_eq!(response.results[0].id, id_b);
        assert_eq!(response.results[1].id, id_a);
    }

    #[test]
    fn test_access_tracking() {
        let mut conn = test_db();
        let id = insert_test_memory(
            &mut conn,
            "Trackable memory",
            MemoryType::Semantic,
            Scope::Global,
            "default",
            1.0,
            &embedding_a(),
        );

        // Initial access_count is 0
        let count: u32 = conn
            .query_row(
                "SELECT access_count FROM memories WHERE id = ?1",
                params![id],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(count, 0);

        // Recall by query
        recall_by_query(
            &conn,
            &embedding_a(),
            "trackable",
            &default_filter("default"),
            &default_config(),
        )
        .unwrap();

        // access_count should be incremented
        let count: u32 = conn
            .query_row(
                "SELECT access_count FROM memories WHERE id = ?1",
                params![id],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(count, 1);

        // last_accessed should be set
        let last_accessed: Option<String> = conn
            .query_row(
                "SELECT last_accessed FROM memories WHERE id = ?1",
                params![id],
                |row| row.get(0),
            )
            .unwrap();
        assert!(last_accessed.is_some());
    }

    #[test]
    fn test_empty_results() {
        let conn = test_db();
        // Empty DB — should return empty, not error
        let response = recall_by_query(
            &conn,
            &embedding_a(),
            "nonexistent",
            &default_filter("default"),
            &default_config(),
        )
        .unwrap();

        assert_eq!(response.results.len(), 0);
        assert_eq!(response.total_matched, 0);
    }

    #[test]
    fn test_inspect_memory_basic() {
        let mut conn = test_db();
        let id = insert_test_memory(
            &mut conn,
            "Inspectable memory content",
            MemoryType::Semantic,
            Scope::Global,
            "default",
            0.85,
            &embedding_a(),
        );

        let response = inspect_memory(&conn, &id, false, false, Default::default()).unwrap();
        assert_eq!(response.memory.id, id);
        assert_eq!(response.memory.memory_type, "semantic");
        assert_eq!(response.memory.content, "Inspectable memory content");
        assert!((response.memory.confidence - 0.85).abs() < 0.001);
        assert!(response.relations.is_none());
        assert!(response.log.is_none());
    }

    #[test]
    fn test_inspect_memory_with_log() {
        let mut conn = test_db();
        let id = insert_test_memory(
            &mut conn,
            "Memory with audit trail",
            MemoryType::Semantic,
            Scope::Global,
            "default",
            1.0,
            &embedding_a(),
        );

        let response = inspect_memory(&conn, &id, false, true, Default::default()).unwrap();
        assert!(response.log.is_some());
        let log = response.log.unwrap();
        assert!(!log.is_empty());
        assert_eq!(log[0].operation, "create");
    }

    #[test]
    fn test_inspect_memory_not_found() {
        let conn = test_db();
        let result = inspect_memory(&conn, "nonexistent-id", false, false, Default::default());
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("memory not found"));
    }

    #[test]
    fn test_truncate_preview() {
        assert_eq!(truncate_preview("short", 80), "short");
        assert_eq!(
            truncate_preview("a".repeat(100).as_str(), 80),
            format!("{}...", "a".repeat(80))
        );
    }

    #[test]
    fn test_escape_fts_query() {
        assert_eq!(escape_fts_query("hello world"), "\"hello\" \"world\"");
        assert_eq!(
            escape_fts_query("rust OR python"),
            "\"rust\" \"OR\" \"python\""
        );
        assert_eq!(escape_fts_query("  spaces  "), "\"spaces\"");
        assert_eq!(escape_fts_query(""), "");
    }

    #[test]
    fn test_entity_aware_search() {
        let mut conn = test_db();

        // Create two entity memories
        let id_person = insert_test_memory(
            &mut conn,
            "John Smith is an engineer",
            MemoryType::Entity,
            Scope::Global,
            "default",
            1.0,
            &embedding_a(),
        );
        let id_company = insert_test_memory(
            &mut conn,
            "Acme Corp is a technology company",
            MemoryType::Entity,
            Scope::Global,
            "default",
            1.0,
            &embedding_b(),
        );

        // Create a relation between them
        crate::memory::relations::store_relation(&conn, &id_person, "works_at", &id_company)
            .unwrap();

        // Recall the person entity — should include relations
        let response = recall_by_query(
            &conn,
            &embedding_a(),
            "John Smith engineer",
            &default_filter("default"),
            &default_config(),
        )
        .unwrap();

        // Find the person result
        let person_result = response
            .results
            .iter()
            .find(|r| r.id == id_person)
            .expect("person entity should be in results");

        assert_eq!(person_result.memory_type, "entity");
        let relations = person_result
            .relations
            .as_ref()
            .expect("entity should have relations");
        assert_eq!(relations.len(), 1);
        assert_eq!(relations[0].predicate, "works_at");
        assert_eq!(relations[0].object.id, id_company);
    }

    #[test]
    fn test_non_entity_search_no_relations() {
        let mut conn = test_db();

        let id = insert_test_memory(
            &mut conn,
            "Semantic knowledge about databases",
            MemoryType::Semantic,
            Scope::Global,
            "default",
            1.0,
            &embedding_a(),
        );

        let response = recall_by_query(
            &conn,
            &embedding_a(),
            "databases",
            &default_filter("default"),
            &default_config(),
        )
        .unwrap();

        let result = response
            .results
            .iter()
            .find(|r| r.id == id)
            .expect("semantic memory should be in results");

        assert!(result.relations.is_none());
    }

    fn row(id: &str, created_at: &str) -> MemoryRow {
        MemoryRow {
            id: id.into(),
            memory_type: "semantic".into(),
            content: String::new(),
            source_group: None,
            scope: "global".into(),
            confidence: 1.0,
            effective_confidence: 1.0,
            access_count: 0,
            last_accessed: None,
            superseded_by: None,
            created_at: created_at.into(),
            metadata: None,
            created_utc: created_at.into(),
            event_utc: None,
        }
    }

    #[test]
    fn ranking_ties_break_by_newer_then_id() {
        let mut v = vec![
            (row("b", "2026-01-01T00:00:00Z"), 0.5),
            (row("a", "2026-01-01T00:00:00Z"), 0.5),
            (row("c", "2026-02-01T00:00:00Z"), 0.5),
            (row("d", "2025-01-01T00:00:00Z"), 0.9),
        ];
        sort_ranked(&mut v);
        let ids: Vec<&str> = v.iter().map(|(r, _)| r.id.as_str()).collect();
        assert_eq!(ids, vec!["d", "c", "a", "b"]);
    }

    #[test]
    fn ranking_score_weights() {
        assert_eq!(ranking_score(0.02, 0.3, 0.0), 0.02);
        assert!((ranking_score(0.02, 0.3, 1.0) - 0.006).abs() < 1e-12);
        assert!((ranking_score(0.02, 0.3, 0.5) - 0.013).abs() < 1e-12);
    }
}
