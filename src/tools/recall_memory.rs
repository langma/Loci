//! MCP `recall_memory` tool parameter definition.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Parameters for the `recall_memory` MCP tool.
///
/// Provide either `query` (hybrid search) or `ids` (direct hydration), not both.
#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct RecallMemoryParams {
    /// Natural language query for hybrid search. Required unless `ids` is provided.
    #[schemars(
        description = "Natural language query to search memories. Required unless 'ids' is provided."
    )]
    pub query: Option<String>,

    /// Specific memory IDs to hydrate (progressive disclosure). Required unless `query` is provided.
    #[schemars(
        description = "Specific memory IDs to hydrate (progressive disclosure). Required unless 'query' is provided."
    )]
    pub ids: Option<Vec<String>>,

    /// Restrict to memories linked to these entities.
    #[schemars(
        description = "Pull: rank only memories linked with `about` to these entities (IDs, names or aliases; several form a union), across groups as your visibility allows. With a query, every channel is restricted to the linked set; without one, the linked set is ordered by effective confidence. Not combinable with ids. When nothing in the linked set qualifies, retry without about."
    )]
    pub about: Option<Vec<String>>,

    /// Filter by memory type: `"episodic"`, `"semantic"`, `"procedural"`, `"entity"`.
    #[schemars(
        description = "Filter by memory type: 'episodic', 'semantic', 'procedural', 'entity'"
    )]
    pub r#type: Option<String>,

    /// Filter by scope: `"global"` or `"group"`.
    #[schemars(description = "Filter by scope: 'global' or 'group'")]
    pub scope: Option<String>,

    /// Filter by group/project name.
    #[schemars(description = "Filter by group/project name")]
    pub group: Option<String>,

    /// Maximum number of results to return (1–20). Defaults to 5.
    #[schemars(description = "Maximum number of results to return (1-20). Defaults to 5.")]
    pub max_results: Option<usize>,

    /// If `true`, return only compact summaries for token efficiency.
    #[schemars(
        description = "If true, return only summaries (id, type, truncated content, score) for token efficiency. Use recall_memory with ids or memory_inspect to get full details."
    )]
    pub summary_only: Option<bool>,

    /// Token budget limit for the response. Defaults to 4000.
    #[schemars(
        description = "Token budget for the results, estimated as serialized JSON bytes / 4 (full or summary form, all fields included). The first result is always returned; if it alone exceeds the budget, its text is cut and it is marked `truncated: true`. Defaults to 4000."
    )]
    pub token_budget: Option<usize>,

    /// Minimum effective confidence (0.0–1.0). Defaults to 0.1.
    #[schemars(
        description = "Minimum effective confidence (0.0-1.0): the stored confidence decayed by wall-clock time since the memory was last touched on this machine (a recall, a dedup hit on store_memory, or its arrival via import or sync). Results carry both `confidence` (stored) and `effective_confidence`. Defaults to 0.1."
    )]
    pub min_confidence: Option<f64>,

    /// Also return superseded memories (query mode only). Defaults to `false`.
    #[schemars(
        description = "Query mode only: also return superseded (outdated) memories, each with `superseded_by` (its replacement's ID, kept even if that replacement is gone) and `successor_status` (active, superseded, forgotten or missing). Forgotten memories are never returned by a query. Hydration by `ids` always returns the requested memories, whatever their state, with the same two fields (a forgotten memory shows superseded_by \"forgotten\"). Defaults to false."
    )]
    pub include_superseded: Option<bool>,

    /// Add one-hop entity-relation neighbours of the top results (query mode only).
    #[schemars(
        description = "Query mode only: also return entities one relation away (either direction) from the top 3 results, each marked with `via: {id, predicate, direction}` naming the result it was reached from. At most 10 neighbours per result, newest relation first, current memories only, with the same group, type and scope filters (min_confidence is applied after that limit); neighbours score half their seed's score and count toward max_results and token_budget. Defaults to false."
    )]
    pub expand_relations: Option<bool>,

    /// Update access stats of the returned memories. Defaults to `true`.
    #[schemars(
        description = "Update access stats (access_count, last_accessed) of the returned memories, which restarts their decay clock. Set false for a read that changes nothing, in either mode. Defaults to true."
    )]
    pub track_access: Option<bool>,

    /// Attach ranking diagnostics (query mode). Implies `track_access: false`.
    #[schemars(
        description = "Diagnostics (query mode): each result gets `explain` (vector and keyword rank, vector distance, RRF score, effective confidence, final score), and the response gets `explain.excluded` (candidates visible to you that were cut, with the reason: forgotten, superseded, below_min_similarity, scope_filter, type_filter, date_filter, metadata_filter, min_confidence, max_results or token_budget) and `explain.hidden_candidates` (a count of candidates outside your group). Never includes content. Implies track_access false, in both modes. Defaults to false."
    )]
    pub explain: Option<bool>,

    /// Retrieval mode for queries: `hybrid` (default) or `lexical`.
    #[schemars(
        description = "Query mode only: 'hybrid' (default; vector + keyword) or 'lexical' (keyword/BM25 only, no embedding: for identifiers, paths and numbers, and works when the embedding model is unavailable). A hybrid request never falls back to lexical; it fails if the model is unavailable."
    )]
    pub mode: Option<String>,

    /// Relevance floor for queries (cosine, `[0, 1]`).
    #[schemars(
        description = "Query mode only: a result that no keyword matched must have vector (cosine) similarity to the query of at least this, in [0, 1]. Keyword matches always qualify. Without a floor the vector search returns its nearest memories however unrelated, so a query about something never stored still returns results; with it, weak vector-only matches are dropped and such a query usually returns nothing. It is a relevance filter, not a check that an answer exists: keyword and alias/tag matches and expanded neighbours are kept, so an unstored detail about a stored topic still returns that topic's memories. 0 turns the floor off. Defaults to retrieval.min_similarity (0.3)."
    )]
    pub min_similarity: Option<f64>,

    /// Date and metadata filters (both modes for queries; ignored for `ids`).
    #[serde(flatten)]
    pub filters: super::filter_params::FilterParams,
}
