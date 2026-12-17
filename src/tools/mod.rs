//! MCP tool handlers — bridges JSON-RPC tool calls to the memory engine.
//!
//! Each tool is defined in its own submodule with a parameter struct (deriving
//! `JsonSchema` for MCP input validation). The [`LociTools`] struct holds shared
//! state and exposes all tools via the `#[tool_router]` macro from `rmcp`.

pub mod consolidate_memories;
pub mod delete_relation;
pub mod filter_params;
pub mod forget_memory;
pub mod list_memories;
pub mod memory_context;
pub mod memory_inspect;
pub mod memory_review;
pub mod memory_stats;
pub mod recall_memory;
pub mod split_memory;
pub mod store_memory;
pub mod store_relation;

use forget_memory::ForgetMemoryParams;
use memory_inspect::MemoryInspectParams;
use memory_stats::MemoryStatsParams;
use recall_memory::RecallMemoryParams;
use rmcp::handler::server::tool::ToolRouter;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::{ServerHandler, tool, tool_handler, tool_router};
use rusqlite::Connection;
use std::sync::{Arc, Mutex};
use store_memory::StoreMemoryParams;
use store_relation::StoreRelationParams;

use crate::config::LociConfig;
use crate::embedding::EmbeddingProvider;
use crate::memory::types::{MemoryType, Scope};

/// A replaced memory's scope and group, and for a catalog row its type and content.
type Replaced = (String, Option<String>, Option<(String, String)>);

/// The Loci MCP tool handler. Holds shared state (db connection, embedding provider,
/// config) and exposes all MCP tools via the `#[tool_router]` macro.
#[derive(Clone)]
pub struct LociTools {
    tool_router: ToolRouter<Self>,
    db: Arc<Mutex<Connection>>,
    embedding: Arc<dyn EmbeddingProvider>,
    config: Arc<LociConfig>,
    /// Served to many clients in many directories (HTTP): the instructions tell the
    /// agent to pass `group`, since the server can't map a client's directory.
    shared: bool,
}

#[tool_router]
impl LociTools {
    pub fn new(
        db: Arc<Mutex<Connection>>,
        embedding: Arc<dyn EmbeddingProvider>,
        config: Arc<LociConfig>,
    ) -> Self {
        Self {
            tool_router: Self::tool_router(),
            db,
            embedding,
            config,
            shared: false,
        }
    }

    /// Mark this handler as serving many clients (the HTTP transport), which changes
    /// the group sentence of the server instructions. See [`instructions`].
    pub fn shared(mut self) -> Self {
        self.shared = true;
        self
    }

    /// Store a new memory in the cognitive memory system.
    #[tool(
        description = "Store a new memory. Types: episodic (events/experiences), semantic (facts/knowledge), procedural (how-to/processes), entity (people/places/things). The response may include `similar`: existing active memories that are close but not duplicates, by vector or by shared rare words and phrases (`via`). The new memory is already stored; if it replaces one of them, call consolidate_memories with source_ids [new ID, old ID], the current text and supersede_sources true, so one active memory remains (storing it again with `supersedes` would leave two copies). To replace a known fact, recall it first and store once with `supersedes`. Optional metadata conventions: `source` (where this came from: a file path, URL, ticket or commit; at most 512 characters, never a credential), `event_at` (ISO 8601, when it happened), `tags` and `aliases` (arrays of strings). They are fixed at creation; to change them, supersede the memory. Entities with `metadata.catalog` are written by `loci map seed`: to change one, supersede it with its current content and only `metadata.local` (`aliases`, `paths`) changed. For procedural lessons, cover what applies of: trigger, environment (tool/OS/version), failure, fix, verification, limits, source."
    )]
    pub async fn store_memory(
        &self,
        Parameters(params): Parameters<StoreMemoryParams>,
    ) -> Result<String, String> {
        // A replacement keeps the replaced memory's scope and group unless given; a
        // catalog row's replacement also keeps its type and content.
        let mut params = params;
        let replaced = match &params.supersedes {
            Some(old) => {
                let db = Arc::clone(&self.db);
                let old = old.clone();
                tokio::task::spawn_blocking(move || -> anyhow::Result<Option<Replaced>> {
                    let conn = db
                        .lock()
                        .map_err(|e| anyhow::anyhow!("db lock poisoned: {e}"))?;
                    use rusqlite::OptionalExtension;
                    let row: Option<(String, Option<String>, String, String)> = conn
                        .query_row(
                            "SELECT scope, source_group, type, content FROM memories WHERE id = ?1",
                            [&old],
                            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
                        )
                        .optional()?;
                    let Some((scope, group, ty, content)) = row else {
                        return Ok(None);
                    };
                    let catalog =
                        crate::memory::entities::key_of_row(&conn, &old)?.map(|_| (ty, content));
                    Ok(Some((scope, group, catalog)))
                })
                .await
                .map_err(|e| format!("db task failed: {e}"))?
                .map_err(|e| format!("store failed: {e}"))?
            }
            None => None,
        };
        if let Some((_, _, Some((ty, content)))) = &replaced {
            if params.r#type.is_empty() {
                params.r#type = ty.clone();
            }
            if params.content.is_empty() {
                params.content = content.clone();
            }
        }
        let replaced = replaced.map(|(s, g, _)| (s, g));

        // 1. Validate inputs
        let memory_type: MemoryType = params.r#type.parse().map_err(|e: String| e)?;
        let scope = match (&params.scope, &replaced) {
            (Some(s), _) => s.parse::<Scope>().map_err(|e: String| e)?,
            (None, Some((s, _))) => s.parse::<Scope>().map_err(|e: String| e)?,
            (None, None) => memory_type.default_scope(),
        };

        let confidence = params.confidence.unwrap_or(1.0);
        if !(0.0..=1.0).contains(&confidence) {
            return Err("confidence must be between 0.0 and 1.0".into());
        }

        if params.content.is_empty() {
            return Err("content must not be empty".into());
        }
        if let Some(meta) = &params.metadata {
            crate::memory::metadata::validate_caller_metadata(meta)?;
            if meta.get("split_from").is_some() && params.supersedes.is_none() {
                return Err(
                    "metadata.split_from is set only by split_memory; don't supply it".into(),
                );
            }
        }

        // The caller's context and the row's destination are separate: a replacement
        // inherits the replaced memory's group (NULL included), the caller does not.
        let caller = params
            .group
            .clone()
            .unwrap_or_else(|| self.config.storage.default_group.clone());
        let destination: Option<String> = match (&params.group, &replaced) {
            (Some(g), _) => Some(g.clone()),
            (None, Some((_, inherited))) => inherited.clone(),
            (None, None) => Some(self.config.storage.default_group.clone()),
        };
        let group = destination.as_deref().unwrap_or("");
        // Filed in the configured fallback group: no explicit group, nothing inherited,
        // and no group_paths, git or LOCI_GROUP mapping for this session.
        let fallback = scope == Scope::Group
            && params.group.is_none()
            && replaced.is_none()
            && !self.config.storage.group_from_env
            && !self.config.storage.group_mapped;
        let fallback_group = group.to_string();
        let vis = self.config.visibility(&caller);
        let about = params.about.clone().unwrap_or_default();
        if params.about.as_ref().is_some_and(Vec::is_empty) {
            return Err("about must not be empty when given".into());
        }
        if !about.is_empty() {
            let db = Arc::clone(&self.db);
            let (about, vis) = (about.clone(), vis.clone());
            tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
                let conn = db
                    .lock()
                    .map_err(|e| anyhow::anyhow!("db lock poisoned: {e}"))?;
                for h in &about {
                    crate::memory::entities::resolve(&conn, h, &vis)?.require_for_link(h)?;
                }
                Ok(())
            })
            .await
            .map_err(|e| format!("db task failed: {e}"))?
            .map_err(|e| format!("store failed: {e}"))?;
        }

        tracing::info!(
            content_len = params.content.len(),
            memory_type = %memory_type,
            scope = %scope,
            group = %group,
            "store_memory called"
        );

        // 2. Embed content (CPU-heavy → spawn_blocking)
        let embedding_provider = Arc::clone(&self.embedding);
        let content_for_embed = params.content.clone();
        let content_chars = params.content.chars().count();
        let embedding =
            tokio::task::spawn_blocking(move || embedding_provider.embed(&content_for_embed))
                .await
                .map_err(|e| format!("embedding task failed: {e}"))?
                .map_err(|e| format!("embedding failed: {e}"))?;

        // 3. Run write path (sync DB ops → spawn_blocking)
        let db = Arc::clone(&self.db);
        let dedup_threshold = self.config.retrieval.dedup_threshold;
        let similar_threshold = self.config.retrieval.similar_threshold;
        let similar_lexical = self.config.retrieval.similar_lexical_score;
        let content = params.content;
        let metadata = params.metadata;
        let supersedes = params.supersedes;
        let keep_history = params.keep_history.unwrap_or(false);
        let keep_history_hint = keep_history;
        let map = self.config.map.clone();

        let (result, links, suggested) = tokio::task::spawn_blocking(move || {
            let mut conn = db
                .lock()
                .map_err(|e| anyhow::anyhow!("db lock poisoned: {e}"))?;
            let mut new = crate::memory::store::NewMemory::new(
                &content,
                memory_type,
                scope,
                destination.as_deref(),
                confidence,
                metadata.as_ref(),
            );
            new.supersedes = supersedes.as_deref();
            new.similar_threshold = Some(similar_threshold);
            new.similar_lexical = (similar_lexical > 0.0).then_some(similar_lexical);
            new.dedup_filter = crate::memory::store::DedupFilter::Visible(&vis);
            new.visibility = Some(&vis);
            new.author = crate::memory::catalog::Author::Agent;
            new.keep_history = keep_history;
            let (result, links) = crate::memory::store::store_with_links(
                &mut conn,
                &new,
                &embedding,
                Some(dedup_threshold),
                &about,
                &vis,
            )?;
            // Best-effort hint: the store is committed, so a failure here is not a failure.
            let suggested = crate::memory::about::suggest(
                &conn,
                Some(&result.id),
                &content,
                metadata.as_ref(),
                &vis,
                &map.link_allow,
                &map.link_deny,
            )
            .unwrap_or_else(|e| {
                tracing::warn!(error = %e, "suggested_about skipped");
                Vec::new()
            });
            anyhow::Ok((result, links, suggested))
        })
        .await
        .map_err(|e| format!("db task failed: {e}"))?
        .map_err(|e| format!("store failed: {e}"))?;

        tracing::info!(
            id = %result.id,
            deduplicated = result.deduplicated,
            "memory stored"
        );

        let mut out =
            serde_json::to_value(&result).map_err(|e| format!("serialization failed: {e}"))?;
        if !links.is_empty() {
            out["about"] = serde_json::to_value(&links).unwrap_or_default();
        }
        if !suggested.is_empty() {
            out["suggested_about"] = serde_json::to_value(&suggested).unwrap_or_default();
        }
        let chars = content_chars;
        if chars > crate::memory::store::LONG_CHARS
            && memory_type != MemoryType::Entity
            && !result.deduplicated
            && !keep_history_hint
        {
            out["too_long"] = serde_json::json!({
                "chars": chars,
                "limit": crate::memory::store::LONG_CHARS,
                "hint": "one claim per memory reads better and is found more often: if this holds several facts, steps or a session log, split it with split_memory, link entities with about instead of describing them, and keep where and when in metadata.source and event_at",
            });
        }
        if fallback && !result.deduplicated {
            out["group_source"] = serde_json::json!("fallback");
            out["hint"] = serde_json::json!(format!(
                "group-scoped in the fallback group {fallback_group:?}: no group_paths or git mapping matched this session. If it belongs to a project, store it again with supersedes {}, keep_history true and group set to that project.",
                result.id
            ));
        }
        serde_json::to_string(&out).map_err(|e| format!("serialization failed: {e}"))
    }

    /// Search and retrieve memories using natural language queries.
    #[tool(
        description = "Search memories by natural language query. Returns ranked results using hybrid vector + keyword search. Provide 'query' for search or 'ids' for direct hydration. A query returns only current memories unless include_superseded is set, and can add related entities with expand_relations; mode \"lexical\" searches keywords only (identifiers, paths, numbers) and works without the embedding model. Each result has `state` (active, superseded or forgotten: active means not replaced or forgotten in Loci, not verified true), `created_at`, and `source` when the memory has one; hydration by ids returns any existing memory, whatever its state."
    )]
    pub async fn recall_memory(
        &self,
        Parameters(params): Parameters<RecallMemoryParams>,
    ) -> Result<String, String> {
        // Validate: at least one of query, ids or about must be provided
        if params.query.is_none() && params.ids.is_none() && params.about.is_none() {
            return Err("either 'query', 'ids' or 'about' must be provided".into());
        }
        if params.ids.is_some() && params.about.is_some() {
            return Err("'about' cannot be combined with 'ids'".into());
        }

        let group = params
            .group
            .as_deref()
            .unwrap_or(&self.config.storage.default_group)
            .to_string();
        let summary_only = params.summary_only.unwrap_or(false);
        // Parsed up front so an invalid value is rejected in either mode (it only
        // affects queries).
        let mode = params
            .mode
            .as_deref()
            .map(str::parse::<crate::memory::search::RetrievalMode>)
            .transpose()?
            .unwrap_or_default();
        let track_access = params.track_access.unwrap_or(true);
        let explain = params.explain.unwrap_or(false);
        if let Some(m) = params.min_similarity
            && !(m.is_finite() && (0.0..=1.0).contains(&m))
        {
            return Err(format!("min_similarity must be in [0, 1] (got {m})"));
        }

        // ID hydration mode
        if let Some(ids) = params.ids {
            tracing::info!(count = ids.len(), "recall_memory: hydrating by IDs");
            let db = Arc::clone(&self.db);
            let mut ids_config = self.config.search_config(ids.len(), usize::MAX);
            ids_config.track_access = track_access;
            ids_config.explain = explain;
            let vis = self.config.visibility(&group);
            let response = tokio::task::spawn_blocking(move || {
                let conn = db
                    .lock()
                    .map_err(|e| anyhow::anyhow!("db lock poisoned: {e}"))?;
                crate::memory::search::recall_by_ids_vis(&conn, &ids, &vis, &ids_config)
            })
            .await
            .map_err(|e| format!("task failed: {e}"))?
            .map_err(|e| format!("recall failed: {e}"))?;

            if summary_only {
                let summary = crate::memory::search::to_summary(&response);
                return serde_json::to_string(&summary)
                    .map_err(|e| format!("serialization failed: {e}"));
            }
            return serde_json::to_string(&response)
                .map_err(|e| format!("serialization failed: {e}"));
        }

        // Query search mode (about alone has no query and needs no model)
        let about_only = params.query.is_none();
        let query = params.query.clone().unwrap_or_default();
        let mode = if about_only {
            crate::memory::search::RetrievalMode::Lexical
        } else {
            mode
        };
        tracing::info!(query = %query, ?mode, "recall_memory: search");

        // Embed the query (hybrid only: lexical never needs the model)
        let query_embedding = if mode == crate::memory::search::RetrievalMode::Lexical {
            Vec::new()
        } else {
            let embedding_provider = Arc::clone(&self.embedding);
            let query_for_embed = query.clone();
            tokio::task::spawn_blocking(move || embedding_provider.embed(&query_for_embed))
                .await
                .map_err(|e| format!("embedding task failed: {e}"))?
                .map_err(|e| format!("embedding failed: {e}"))?
        };

        // Parse optional filters
        let memory_type = params
            .r#type
            .as_deref()
            .map(|t| t.parse::<MemoryType>())
            .transpose()?;

        let scope = params
            .scope
            .as_deref()
            .map(|s| s.parse::<Scope>())
            .transpose()?;

        let max_results = params
            .max_results
            .unwrap_or(self.config.retrieval.default_max_results)
            .clamp(1, 20);

        let token_budget = params
            .token_budget
            .unwrap_or(self.config.retrieval.recall_token_budget);

        let min_confidence = params.min_confidence.unwrap_or(0.1);

        let vis = self.config.visibility(&group);
        let include_superseded = params.include_superseded.unwrap_or(false);
        let about_ids = match params.about.clone() {
            Some(handles) => {
                let db = Arc::clone(&self.db);
                let vis = vis.clone();
                Some(
                    tokio::task::spawn_blocking(move || {
                        let conn = db
                            .lock()
                            .map_err(|e| anyhow::anyhow!("db lock poisoned: {e}"))?;
                        crate::memory::search::linked_set(&conn, &handles, &vis, include_superseded)
                    })
                    .await
                    .map_err(|e| format!("task failed: {e}"))?
                    .map_err(|e| format!("recall failed: {e}"))?,
                )
            }
            None => None,
        };
        let filter = crate::memory::search::SearchFilter {
            memory_type,
            scope,
            group,
            min_confidence,
            include_superseded,
            expand_relations: params.expand_relations.unwrap_or(false),
            meta: params.filters.to_filter()?,
            visibility: Some(vis),
            about: about_ids,
        };

        let mut search_config = self.config.search_config(max_results, token_budget);
        search_config.track_access = track_access;
        search_config.explain = explain;
        search_config.mode = mode;
        if let Some(m) = params.min_similarity {
            search_config.min_similarity = m;
        }

        // Run hybrid search. Summary mode packs the summaries themselves into the
        // budget, so it is a separate call rather than a conversion afterwards.
        let db = Arc::clone(&self.db);
        let json = tokio::task::spawn_blocking(move || -> anyhow::Result<String> {
            let conn = db
                .lock()
                .map_err(|e| anyhow::anyhow!("db lock poisoned: {e}"))?;
            use crate::memory::search::{recall_by_query, recall_summary_by_query};
            let (q, e) = (query.as_str(), &query_embedding[..]);
            let (json, results, total_matched, token_estimate) = if summary_only {
                let r = recall_summary_by_query(&conn, e, q, &filter, &search_config)?;
                let n = r.results.len();
                (
                    serde_json::to_string(&r)?,
                    n,
                    r.total_matched,
                    r.token_estimate,
                )
            } else {
                let r = recall_by_query(&conn, e, q, &filter, &search_config)?;
                let n = r.results.len();
                (
                    serde_json::to_string(&r)?,
                    n,
                    r.total_matched,
                    r.token_estimate,
                )
            };
            tracing::info!(
                results,
                total_matched,
                token_estimate,
                "recall_memory complete"
            );
            Ok(json)
        })
        .await
        .map_err(|e| format!("search task failed: {e}"))?
        .map_err(|e| format!("search failed: {e}"))?;
        Ok(json)
    }

    /// Forget a memory by ID (soft-supersede or hard delete).
    #[tool(
        description = "Forget a memory by ID. Soft (default): it is marked forgotten and no query returns it again (direct hydration by ID still shows it, marked forgotten). Hard: its content, vector and search entries are deleted, and the deletion replicates; an ID-only tombstone and audit entry remain, and copies outside Loci (exports, backups) are not touched."
    )]
    pub async fn forget_memory(
        &self,
        Parameters(params): Parameters<ForgetMemoryParams>,
    ) -> Result<String, String> {
        if params.memory_id.is_empty() {
            return Err("memory_id must not be empty".into());
        }

        let hard_delete = params.hard_delete.unwrap_or(false);
        tracing::info!(
            id = %params.memory_id,
            hard_delete = hard_delete,
            "forget_memory called"
        );

        let db = Arc::clone(&self.db);
        let memory_id = params.memory_id;
        let reason = params.reason;

        let result = tokio::task::spawn_blocking(move || {
            let mut conn = db
                .lock()
                .map_err(|e| anyhow::anyhow!("db lock poisoned: {e}"))?;
            crate::memory::forget::forget_memory(
                &mut conn,
                &memory_id,
                reason.as_deref(),
                hard_delete,
            )
        })
        .await
        .map_err(|e| format!("task failed: {e}"))?
        .map_err(|e| format!("forget failed: {e}"))?;

        tracing::info!(
            id = %result.id,
            hard_deleted = result.hard_deleted,
            "memory forgotten"
        );

        serde_json::to_string(&result).map_err(|e| format!("serialization failed: {e}"))
    }

    /// Commit a summary or lesson the agent wrote from existing memories.
    #[tool(
        description = "Store a summary or lesson you wrote from existing memories (source_ids). Loci checks, in one transaction, that every source exists, is active and is visible to your group, then stores your content as a new memory (never deduplicated) with metadata.derived_from = source_ids. The result is group-scoped if any source is group-scoped. With supersede_sources, the sources are superseded by it, and the union of their structural relations and about links is carried to it (reported as `carried`). Use `loci compact --candidates` to find bundles worth consolidating."
    )]
    pub async fn consolidate_memories(
        &self,
        Parameters(params): Parameters<consolidate_memories::ConsolidateMemoriesParams>,
    ) -> Result<String, String> {
        let memory_type: MemoryType = params.r#type.parse()?;
        if let Some(meta) = &params.metadata {
            crate::memory::metadata::validate_caller_metadata(meta)?;
        }
        let group = params
            .group
            .clone()
            .unwrap_or_else(|| self.config.storage.default_group.clone());
        let vis = self.config.visibility(&group);
        // Cheap checks before embedding.
        crate::memory::consolidate::precheck(&params.request(memory_type, &group, Some(&vis)))
            .map_err(|e| e.to_string())?;
        let embedding_provider = Arc::clone(&self.embedding);
        let content = params.content.clone();
        let embedding = tokio::task::spawn_blocking(move || embedding_provider.embed(&content))
            .await
            .map_err(|e| format!("embedding task failed: {e}"))?
            .map_err(|e| format!("embedding failed: {e}"))?;
        let db = Arc::clone(&self.db);
        let result = tokio::task::spawn_blocking(move || {
            let mut conn = db
                .lock()
                .map_err(|e| anyhow::anyhow!("db lock poisoned: {e}"))?;
            crate::memory::consolidate::consolidate(
                &mut conn,
                &params.request(memory_type, &group, Some(&vis)),
                &embedding,
            )
        })
        .await
        .map_err(|e| format!("task failed: {e}"))?
        .map_err(|e| format!("consolidate failed: {e}"))?;
        serde_json::to_string(&result).map_err(|e| format!("serialization failed: {e}"))
    }

    /// Split one long memory into atoms the agent wrote.
    #[tool(
        description = "Split one long memory (source_id) into 2-12 atoms you wrote: one claim each, readable on its own, about 300-800 characters, with the entities it concerns as `about` links instead of descriptions in the text. In one transaction Loci stores each atom (never deduplicated) with metadata.split_from = source_id and the source's metadata.source and event_at unless the atom sets its own, links its entities, moves any link of the source that no atom names to the first atom (reported as `carried_links`; links to entities outside your group move too and are only counted, as `hidden_links`), and supersedes the source with the first atom. The source's full text stays readable by ID. Keep every number with its date and source; drop workflow state (branches, commits, test counts) that git or the tracker holds. Entities are not split."
    )]
    pub async fn split_memory(
        &self,
        Parameters(params): Parameters<split_memory::SplitMemoryParams>,
    ) -> Result<String, String> {
        let mut types = Vec::with_capacity(params.atoms.len());
        for a in &params.atoms {
            let t: MemoryType = a.r#type.parse()?;
            if let Some(meta) = &a.metadata {
                crate::memory::metadata::validate_caller_metadata(meta)?;
            }
            types.push(t);
        }
        let group = params
            .group
            .clone()
            .unwrap_or_else(|| self.config.storage.default_group.clone());
        let vis = self.config.visibility(&group);
        // (content, type, about, metadata), owned so the blocking task can borrow them.
        let owned: Vec<(String, MemoryType, Vec<String>, Option<serde_json::Value>)> = params
            .atoms
            .iter()
            .zip(&types)
            .map(|(a, t)| {
                (
                    a.content.clone(),
                    *t,
                    a.about.clone().unwrap_or_default(),
                    a.metadata.clone(),
                )
            })
            .collect();
        {
            let atoms: Vec<crate::memory::split::Atom<'_>> = owned
                .iter()
                .map(|(c, t, ab, m)| crate::memory::split::Atom {
                    content: c,
                    memory_type: *t,
                    about: ab,
                    metadata: m.as_ref(),
                })
                .collect();
            crate::memory::split::precheck(&crate::memory::split::SplitRequest {
                source_id: &params.source_id,
                atoms: &atoms,
                group: &group,
                visibility: Some(&vis),
            })
            .map_err(|e| e.to_string())?;
        }
        let embedding_provider = Arc::clone(&self.embedding);
        let texts: Vec<String> = owned.iter().map(|a| a.0.clone()).collect();
        let embeddings = tokio::task::spawn_blocking(move || {
            let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
            embedding_provider.embed_batch(&refs)
        })
        .await
        .map_err(|e| format!("embedding task failed: {e}"))?
        .map_err(|e| format!("embedding failed: {e}"))?;
        let db = Arc::clone(&self.db);
        let source_id = params.source_id.clone();
        let result = tokio::task::spawn_blocking(move || {
            let mut conn = db
                .lock()
                .map_err(|e| anyhow::anyhow!("db lock poisoned: {e}"))?;
            let atoms: Vec<crate::memory::split::Atom<'_>> = owned
                .iter()
                .map(|(c, t, ab, m)| crate::memory::split::Atom {
                    content: c,
                    memory_type: *t,
                    about: ab,
                    metadata: m.as_ref(),
                })
                .collect();
            crate::memory::split::split(
                &mut conn,
                &crate::memory::split::SplitRequest {
                    source_id: &source_id,
                    atoms: &atoms,
                    group: &group,
                    visibility: Some(&vis),
                },
                &embeddings,
            )
        })
        .await
        .map_err(|e| format!("task failed: {e}"))?
        .map_err(|e| format!("split failed: {e}"))?;
        serde_json::to_string(&result).map_err(|e| format!("serialization failed: {e}"))
    }

    /// The working-set block for session start.
    #[tool(
        description = "Get a bounded working-set block for this group. With `cwd`, it starts with the map: the entities that directory is about (anchors, with IDs to pass as `about`) and what surrounds them, within `map.share` of the budget. Then pinned memories (pins are resolved through supersessions to the current version; broken pins are listed separately), then the top active semantic and procedural memories (those linked to the anchors first) by effective confidence, within a token budget. A read that changes nothing and needs no embedding model. Pins are managed locally with `loci pin add|rm|ls`."
    )]
    pub async fn memory_context(
        &self,
        Parameters(params): Parameters<memory_context::MemoryContextParams>,
    ) -> Result<String, String> {
        let group = params
            .group
            .unwrap_or_else(|| self.config.storage.default_group.clone());
        let budget = params
            .budget
            .unwrap_or(crate::memory::context::DEFAULT_CONTEXT_BUDGET);
        let half_lives = self.config.half_lives();
        let vis = self.config.visibility(&group);
        let db = Arc::clone(&self.db);
        let config = Arc::clone(&self.config);
        let cwd = params.cwd;
        let block = tokio::task::spawn_blocking(move || {
            let conn = db
                .lock()
                .map_err(|e| anyhow::anyhow!("db lock poisoned: {e}"))?;
            let map = cwd.as_deref().and_then(|d| {
                crate::cli::hook::session_map(&conn, &config, std::path::Path::new(d), &vis)
            });
            crate::memory::map::context_with_map(
                &conn,
                &vis,
                budget,
                half_lives,
                crate::clock::now(),
                map.as_ref(),
            )
        })
        .await
        .map_err(|e| format!("task failed: {e}"))?
        .map_err(|e| format!("context failed: {e}"))?;
        serde_json::to_string(&block).map_err(|e| format!("serialization failed: {e}"))
    }

    /// Delete a relation by ID.
    #[tool(
        description = "Delete relations. Give `id`, or `subject_id` + `object_id` for an 'about' pair, or `relations` (at most 100 items of either form, one transaction, all or nothing). Deletion replicates and is permanent. Deleting an 'about' link rejects the pair for good: it covers every version of the entity still kept, works even if no link exists, and the memory can only be linked to that entity again by superseding the memory. A structural relation created independently on another machine has its own ID and must be deleted there."
    )]
    pub async fn delete_relation(
        &self,
        Parameters(params): Parameters<delete_relation::DeleteRelationParams>,
    ) -> Result<String, String> {
        let single = delete_relation::DeleteItem {
            id: params.id.clone(),
            subject_id: params.subject_id.clone(),
            object_id: params.object_id.clone(),
        };
        let has_single =
            single.id.is_some() || single.subject_id.is_some() || single.object_id.is_some();
        let batch = match (&params.relations, has_single) {
            (Some(_), true) => {
                return Err("relations is exclusive with id, subject_id and object_id".into());
            }
            (Some(items), false) => items.clone(),
            (None, _) => vec![single],
        };
        let targets = batch
            .iter()
            .enumerate()
            .map(|(i, it)| {
                it.target().map_err(|e| {
                    if params.relations.is_some() {
                        format!("relations[{i}]: {e}")
                    } else {
                        e
                    }
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let group = params
            .group
            .unwrap_or_else(|| self.config.storage.default_group.clone());
        let vis = self.config.visibility(&group);
        let db = Arc::clone(&self.db);
        let results = tokio::task::spawn_blocking(move || {
            let mut conn = db
                .lock()
                .map_err(|e| anyhow::anyhow!("db lock poisoned: {e}"))?;
            crate::memory::relations::delete_relations(&mut conn, &targets, &vis)
        })
        .await
        .map_err(|e| format!("task failed: {e}"))?
        .map_err(|e| format!("delete failed: {e}"))?;
        let out = if params.relations.is_some() {
            serde_json::json!({ "results": results })
        } else {
            let r = &results[0];
            let mut v = serde_json::json!({ "deleted": true, "ids": r.deleted });
            if let Some(id) = &params.id {
                v["id"] = serde_json::json!(id);
            }
            if let Some(e) = &r.rejected_about {
                v["rejected_about"] = serde_json::json!(e);
            }
            v
        };
        serde_json::to_string(&out).map_err(|e| format!("serialization failed: {e}"))
    }

    /// Browse memories deterministically, newest first, with keyset pagination.
    #[tool(
        description = "List memories newest first (by creation time, then ID), one page at a time, without a query and without the embedding model. Filters: type, scope, state, created_after/created_before, event_after/event_before (ISO 8601; resolve phrases like 'last week' to dates yourself), source, tags, aliases. Returns items (id, type, state, scope, preview, created_at, source, event_at, superseded_by) and next_cursor. Listing does not count as access."
    )]
    pub async fn list_memories(
        &self,
        Parameters(params): Parameters<list_memories::ListMemoriesParams>,
    ) -> Result<String, String> {
        let filter = crate::memory::list::ListFilter {
            group: params
                .group
                .clone()
                .unwrap_or_else(|| self.config.storage.default_group.clone()),
            memory_type: params
                .r#type
                .as_deref()
                .map(|t| t.parse::<MemoryType>())
                .transpose()?,
            scope: params
                .scope
                .as_deref()
                .map(|s| s.parse::<Scope>())
                .transpose()?,
            state: params
                .state
                .as_deref()
                .map(str::parse)
                .transpose()?
                .unwrap_or_default(),
            meta: params.filters.to_filter()?,
            visibility: Some(
                self.config.visibility(
                    params
                        .group
                        .as_deref()
                        .unwrap_or(&self.config.storage.default_group),
                ),
            ),
            about: params.about.clone(),
        };
        let limit = params
            .limit
            .unwrap_or(crate::memory::list::DEFAULT_LIST_LIMIT);
        let cursor = params.cursor;
        let db = Arc::clone(&self.db);
        let page = tokio::task::spawn_blocking(move || {
            let conn = db
                .lock()
                .map_err(|e| anyhow::anyhow!("db lock poisoned: {e}"))?;
            crate::memory::list::list_memories(&conn, &filter, limit, cursor.as_deref())
        })
        .await
        .map_err(|e| format!("task failed: {e}"))?
        .map_err(|e| format!("list failed: {e}"))?;
        serde_json::to_string(&page).map_err(|e| format!("serialization failed: {e}"))
    }

    /// Get statistics about the memory store.
    #[tool(
        description = "Get memory store statistics: counts by type and scope, entity relations count, storage size, oldest/newest timestamps."
    )]
    pub async fn memory_stats(
        &self,
        Parameters(params): Parameters<MemoryStatsParams>,
    ) -> Result<String, String> {
        tracing::info!("memory_stats called");

        let db = Arc::clone(&self.db);
        let group = params.group;
        let db_path = self.config.resolved_db_path();

        let result = tokio::task::spawn_blocking(move || {
            let conn = db
                .lock()
                .map_err(|e| anyhow::anyhow!("db lock poisoned: {e}"))?;
            crate::memory::stats::memory_stats(&conn, group.as_deref(), Some(&db_path))
        })
        .await
        .map_err(|e| format!("task failed: {e}"))?
        .map_err(|e| format!("stats failed: {e}"))?;

        serde_json::to_string(&result).map_err(|e| format!("serialization failed: {e}"))
    }

    /// Inspect a specific memory by ID.
    #[tool(
        description = "Inspect a memory by ID. Returns full content, scope, source_group, metadata, confidence and access history, its effective `about` links, and optionally its structural relations and audit log. For an entity, also the structural relations pointing at it and how many active memories are linked to it. Use it before superseding, to carry scope, group and metadata over faithfully."
    )]
    pub async fn memory_inspect(
        &self,
        Parameters(params): Parameters<MemoryInspectParams>,
    ) -> Result<String, String> {
        tracing::info!(id = %params.memory_id, "memory_inspect called");

        let include_relations = params.include_relations.unwrap_or(true);
        let include_log = params.include_log.unwrap_or(false);
        let memory_id = params.memory_id;

        let half_lives = self.config.half_lives();
        let vis = self.config.visibility(&self.config.storage.default_group);
        let db = Arc::clone(&self.db);
        let response = tokio::task::spawn_blocking(move || {
            let conn = db
                .lock()
                .map_err(|e| anyhow::anyhow!("db lock poisoned: {e}"))?;
            crate::memory::search::inspect_with_links(
                &conn,
                &memory_id,
                include_relations,
                include_log,
                half_lives,
                &vis,
            )
        })
        .await
        .map_err(|e| format!("task failed: {e}"))?
        .map_err(|e| format!("inspect failed: {e}"))?;

        serde_json::to_string(&response).map_err(|e| format!("serialization failed: {e}"))
    }

    /// Store relationships: structural edges between entities, or `about` links.
    #[tool(
        description = "Create relations. Structural predicates (e.g. 'owns', 'part_of', 'uses', 'contains_service') link two entity memories and are idempotent on (subject, predicate, object). The reserved predicate 'about' links any memory to the entity it concerns; its object may be an entity ID, name or alias, and is linked to the entity's current version. Give the single fields or `relations` (at most 100, one transaction, all or nothing)."
    )]
    pub async fn store_relation(
        &self,
        Parameters(params): Parameters<StoreRelationParams>,
    ) -> Result<String, String> {
        let has_single =
            params.subject_id.is_some() || params.predicate.is_some() || params.object_id.is_some();
        let items: Vec<crate::memory::relations::RelationSpec> =
            match (&params.relations, has_single) {
                (Some(_), true) => {
                    return Err(
                        "relations is exclusive with subject_id, predicate and object_id".into(),
                    );
                }
                (Some(items), false) => items
                    .iter()
                    .map(|r| crate::memory::relations::RelationSpec {
                        subject_id: r.subject_id.clone(),
                        predicate: r.predicate.clone(),
                        object_id: r.object_id.clone(),
                    })
                    .collect(),
                (None, _) => vec![crate::memory::relations::RelationSpec {
                    subject_id: params.subject_id.clone().unwrap_or_default(),
                    predicate: params.predicate.clone().unwrap_or_default(),
                    object_id: params.object_id.clone().unwrap_or_default(),
                }],
            };
        let batch = params.relations.is_some();
        let group = params
            .group
            .unwrap_or_else(|| self.config.storage.default_group.clone());
        let vis = self.config.visibility(&group);
        let db = Arc::clone(&self.db);
        let results = tokio::task::spawn_blocking(move || {
            let mut conn = db
                .lock()
                .map_err(|e| anyhow::anyhow!("db lock poisoned: {e}"))?;
            if batch {
                crate::memory::relations::store_relations(&mut conn, &items, &vis)
            } else {
                let tx = conn.transaction()?;
                let r = crate::memory::relations::store_relation_tx(&tx, &items[0], &vis)?;
                tx.commit()?;
                Ok(vec![r])
            }
        })
        .await
        .map_err(|e| format!("task failed: {e}"))?
        .map_err(|e| format!("store_relation failed: {e}"))?;
        let out = if batch {
            serde_json::json!({ "results": results })
        } else {
            serde_json::to_value(&results[0]).map_err(|e| format!("serialization failed: {e}"))?
        };
        serde_json::to_string(&out).map_err(|e| format!("serialization failed: {e}"))
    }

    /// Maintenance queues for an agent session.
    #[tool(
        description = "Read-only maintenance queues. Without `queue`: counts per queue (errors, warnings, todo) and the effective visibility policy. With `queue`: one page (at most 16 KiB) of items, each with the raw ID, a 400-character preview, the fields needed to supersede faithfully (type, scope, source_group, metadata) and a suggested fix. Fix items with store_memory (supersedes), store_relation and delete_relation; a fixed or rejected item leaves the queue on the next call. Seeding is ready when `structure` has no errors."
    )]
    pub async fn memory_review(
        &self,
        Parameters(params): Parameters<memory_review::MemoryReviewParams>,
    ) -> Result<String, String> {
        let group = params
            .group
            .unwrap_or_else(|| self.config.storage.default_group.clone());
        let vis = self.config.visibility(&group);
        let cfg = crate::memory::review::ReviewConfig::from_config(&self.config);
        let db = Arc::clone(&self.db);
        tokio::task::spawn_blocking(move || -> anyhow::Result<String> {
            let conn = db
                .lock()
                .map_err(|e| anyhow::anyhow!("db lock poisoned: {e}"))?;
            Ok(match params.queue.as_deref() {
                None => serde_json::to_string(&crate::memory::review::summary(&conn, &vis, &cfg)?)?,
                Some(q) => serde_json::to_string(&crate::memory::review::page(
                    &conn,
                    q,
                    params.cursor.as_deref(),
                    &vis,
                    &cfg,
                )?)?,
            })
        })
        .await
        .map_err(|e| format!("task failed: {e}"))?
        .map_err(|e| format!("review failed: {e}"))
    }
}

impl LociTools {
    /// Names of every registered MCP tool.
    pub fn tool_names() -> Vec<String> {
        Self::tool_router()
            .list_all()
            .into_iter()
            .map(|t| t.name.to_string())
            .collect()
    }
}

/// The instructions template (`instructions.md`), with one `{{group}}` slot.
const INSTRUCTIONS: &str = include_str!("instructions.md");

/// The group sentence for a server started in its client's project directory (stdio):
/// the server maps that directory to a group itself, so the agent can leave `group` out.
const GROUP_OWN: &str = "group (default: the configured one) selects the project.";

/// The group sentence for a server shared by many clients (HTTP). It knows no client's
/// directory, so without `group` a call lands in its one default group.
const GROUP_SHARED: &str =
    "pass group (the repo name) on every call: this server can't tell your project.";

/// Server-level instructions sent in the `initialize` result and by `loci hook --guide`:
/// the workflow guide. `shared` is true when one server serves clients in many
/// directories (HTTP), so stdio users never see the shared-server sentence.
pub fn instructions(shared: bool) -> String {
    INSTRUCTIONS.replace("{{group}}", if shared { GROUP_SHARED } else { GROUP_OWN })
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for LociTools {
    fn get_info(&self) -> rmcp::model::ServerConfig {
        rmcp::model::ServerConfig::new(
            rmcp::model::ServerCapabilities::builder()
                .enable_tools()
                .build(),
        )
        // `ServerConfig::new` fills in rmcp's own crate name and version.
        .with_server_info(rmcp::model::Implementation::new(
            "loci",
            env!("CARGO_PKG_VERSION"),
        ))
        // The workflow guide every MCP client gets at connect time, so agents need no
        // CLAUDE.md snippet or skill. Per-tool detail lives in the tool descriptions.
        .with_instructions(instructions(self.shared))
    }
}
