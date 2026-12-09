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
pub mod memory_stats;
pub mod recall_memory;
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

/// The Loci MCP tool handler. Holds shared state (db connection, embedding provider,
/// config) and exposes all MCP tools via the `#[tool_router]` macro.
#[derive(Clone)]
pub struct LociTools {
    tool_router: ToolRouter<Self>,
    db: Arc<Mutex<Connection>>,
    embedding: Arc<dyn EmbeddingProvider>,
    config: Arc<LociConfig>,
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
        }
    }

    /// Store a new memory in the cognitive memory system.
    #[tool(
        description = "Store a new memory. Types: episodic (events/experiences), semantic (facts/knowledge), procedural (how-to/processes), entity (people/places/things). The response may include `similar`: existing active memories that are close but not duplicates. The new memory is already stored; if it replaces one of them, call consolidate_memories with source_ids [new ID, old ID], the current text and supersede_sources true, so one active memory remains (storing it again with `supersedes` would leave two copies). To replace a known fact, recall it first and store once with `supersedes`. Optional metadata conventions: `source` (where this came from: a file path, URL, ticket or commit; at most 512 characters, never a credential), `event_at` (ISO 8601, when it happened), `tags` and `aliases` (arrays of strings). They are fixed at creation; to change them, supersede the memory. For procedural lessons, cover what applies of: trigger, environment (tool/OS/version), failure, fix, verification, limits, source."
    )]
    pub async fn store_memory(
        &self,
        Parameters(params): Parameters<StoreMemoryParams>,
    ) -> Result<String, String> {
        // 1. Validate inputs
        let memory_type: MemoryType = params.r#type.parse().map_err(|e: String| e)?;

        let scope = match &params.scope {
            Some(s) => s.parse::<Scope>().map_err(|e: String| e)?,
            None => memory_type.default_scope(),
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
        }

        let group = params
            .group
            .as_deref()
            .unwrap_or(&self.config.storage.default_group);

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
        let embedding =
            tokio::task::spawn_blocking(move || embedding_provider.embed(&content_for_embed))
                .await
                .map_err(|e| format!("embedding task failed: {e}"))?
                .map_err(|e| format!("embedding failed: {e}"))?;

        // 3. Run write path (sync DB ops → spawn_blocking)
        let db = Arc::clone(&self.db);
        let dedup_threshold = self.config.retrieval.dedup_threshold;
        let similar_threshold = self.config.retrieval.similar_threshold;
        let content = params.content;
        let metadata = params.metadata;
        let supersedes = params.supersedes;
        let group_owned = group.to_string();

        let result = tokio::task::spawn_blocking(move || {
            let mut conn = db
                .lock()
                .map_err(|e| anyhow::anyhow!("db lock poisoned: {e}"))?;
            let mut new = crate::memory::store::NewMemory::new(
                &content,
                memory_type,
                scope,
                Some(&group_owned),
                confidence,
                metadata.as_ref(),
            );
            new.supersedes = supersedes.as_deref();
            new.similar_threshold = Some(similar_threshold);
            crate::memory::store::store_new_memory(
                &mut conn,
                &new,
                &embedding,
                Some(dedup_threshold),
            )
        })
        .await
        .map_err(|e| format!("db task failed: {e}"))?
        .map_err(|e| format!("store failed: {e}"))?;

        tracing::info!(
            id = %result.id,
            deduplicated = result.deduplicated,
            "memory stored"
        );

        serde_json::to_string(&result).map_err(|e| format!("serialization failed: {e}"))
    }

    /// Search and retrieve memories using natural language queries.
    #[tool(
        description = "Search memories by natural language query. Returns ranked results using hybrid vector + keyword search. Provide 'query' for search or 'ids' for direct hydration. A query returns only current memories unless include_superseded is set, and can add related entities with expand_relations; mode \"lexical\" searches keywords only (identifiers, paths, numbers) and works without the embedding model. Each result has `state` (active, superseded or forgotten: active means not replaced or forgotten in Loci, not verified true), `created_at`, and `source` when the memory has one; hydration by ids returns any existing memory, whatever its state."
    )]
    pub async fn recall_memory(
        &self,
        Parameters(params): Parameters<RecallMemoryParams>,
    ) -> Result<String, String> {
        // Validate: at least one of query or ids must be provided
        if params.query.is_none() && params.ids.is_none() {
            return Err("either 'query' or 'ids' must be provided".into());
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
            let group_for_ids = group.clone();
            let response = tokio::task::spawn_blocking(move || {
                let conn = db
                    .lock()
                    .map_err(|e| anyhow::anyhow!("db lock poisoned: {e}"))?;
                crate::memory::search::recall_by_ids(&conn, &ids, &group_for_ids, &ids_config)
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

        // Query search mode
        let query = params.query.unwrap(); // safe: validated above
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

        let filter = crate::memory::search::SearchFilter {
            memory_type,
            scope,
            group,
            min_confidence,
            include_superseded: params.include_superseded.unwrap_or(false),
            expand_relations: params.expand_relations.unwrap_or(false),
            meta: params.filters.to_filter()?,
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
        description = "Store a summary or lesson you wrote from existing memories (source_ids). Loci checks, in one transaction, that every source exists, is active and is visible to your group, then stores your content as a new memory (never deduplicated) with metadata.derived_from = source_ids. The result is group-scoped if any source is group-scoped. With supersede_sources, the sources are superseded by it. Use `loci compact --candidates` to find bundles worth consolidating."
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
        // Cheap checks before embedding.
        crate::memory::consolidate::precheck(&params.request(memory_type, &group))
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
                &params.request(memory_type, &group),
                &embedding,
            )
        })
        .await
        .map_err(|e| format!("task failed: {e}"))?
        .map_err(|e| format!("consolidate failed: {e}"))?;
        serde_json::to_string(&result).map_err(|e| format!("serialization failed: {e}"))
    }

    /// The working-set block for session start.
    #[tool(
        description = "Get a bounded working-set block for this group: pinned memories first (pins are resolved through supersessions to the current version; broken pins are listed separately), then the top active semantic and procedural memories by effective confidence, within a token budget. A read that changes nothing and needs no embedding model. Pins are managed locally with `loci pin add|rm|ls`."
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
        let db = Arc::clone(&self.db);
        let block = tokio::task::spawn_blocking(move || {
            let conn = db
                .lock()
                .map_err(|e| anyhow::anyhow!("db lock poisoned: {e}"))?;
            crate::memory::context::context_at(
                &conn,
                &group,
                budget,
                None,
                half_lives,
                crate::clock::now(),
            )
        })
        .await
        .map_err(|e| format!("task failed: {e}"))?
        .map_err(|e| format!("context failed: {e}"))?;
        serde_json::to_string(&block).map_err(|e| format!("serialization failed: {e}"))
    }

    /// Delete a relation by ID.
    #[tool(
        description = "Delete an entity relation by its ID. The deletion replicates and is permanent: the same relation ID never comes back through sync or import. Another relation with the same subject, predicate and object created independently on another machine has its own ID, is kept there, and must be deleted there. Relation IDs are shown in memory_inspect and in entity results of recall_memory."
    )]
    pub async fn delete_relation(
        &self,
        Parameters(params): Parameters<delete_relation::DeleteRelationParams>,
    ) -> Result<String, String> {
        if params.id.is_empty() {
            return Err("id must not be empty".into());
        }
        let db = Arc::clone(&self.db);
        let id = params.id.clone();
        tokio::task::spawn_blocking(move || {
            let mut conn = db
                .lock()
                .map_err(|e| anyhow::anyhow!("db lock poisoned: {e}"))?;
            crate::memory::relations::delete_relation(&mut conn, &id)
        })
        .await
        .map_err(|e| format!("task failed: {e}"))?
        .map_err(|e| format!("delete failed: {e}"))?;
        serde_json::to_string(&serde_json::json!({ "id": params.id, "deleted": true }))
            .map_err(|e| format!("serialization failed: {e}"))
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
        description = "Inspect a memory by ID. Returns full content, metadata, confidence, access history, and optionally related entities and audit log."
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
        let db = Arc::clone(&self.db);
        let response = tokio::task::spawn_blocking(move || {
            let conn = db
                .lock()
                .map_err(|e| anyhow::anyhow!("db lock poisoned: {e}"))?;
            crate::memory::search::inspect_memory(
                &conn,
                &memory_id,
                include_relations,
                include_log,
                half_lives,
            )
        })
        .await
        .map_err(|e| format!("task failed: {e}"))?
        .map_err(|e| format!("inspect failed: {e}"))?;

        serde_json::to_string(&response).map_err(|e| format!("serialization failed: {e}"))
    }

    /// Store a relationship between two entity memories.
    #[tool(
        description = "Create a relationship between two entity memories (e.g. 'works_at', 'manages', 'part_of'). Both IDs must refer to entity-type memories. Idempotent on (subject, predicate, object)."
    )]
    pub async fn store_relation(
        &self,
        Parameters(params): Parameters<StoreRelationParams>,
    ) -> Result<String, String> {
        if params.subject_id.is_empty() {
            return Err("subject_id must not be empty".into());
        }
        if params.predicate.is_empty() {
            return Err("predicate must not be empty".into());
        }
        if params.object_id.is_empty() {
            return Err("object_id must not be empty".into());
        }

        tracing::info!(
            subject = %params.subject_id,
            predicate = %params.predicate,
            object = %params.object_id,
            "store_relation called"
        );

        let db = Arc::clone(&self.db);
        let subject_id = params.subject_id;
        let predicate = params.predicate;
        let object_id = params.object_id;

        let result = tokio::task::spawn_blocking(move || {
            let conn = db
                .lock()
                .map_err(|e| anyhow::anyhow!("db lock poisoned: {e}"))?;
            crate::memory::relations::store_relation(&conn, &subject_id, &predicate, &object_id)
        })
        .await
        .map_err(|e| format!("task failed: {e}"))?
        .map_err(|e| format!("store_relation failed: {e}"))?;

        tracing::info!(
            id = %result.id,
            deduplicated = result.deduplicated,
            "relation stored"
        );

        serde_json::to_string(&result).map_err(|e| format!("serialization failed: {e}"))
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

/// Server-level instructions sent in the `initialize` result.
pub const SERVER_INSTRUCTIONS: &str = include_str!("instructions.md");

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
        .with_instructions(SERVER_INSTRUCTIONS)
    }
}
