//! Configuration loading and management.
//!
//! Loci reads configuration from `~/.loci/config.toml` (if present) with environment
//! variable overrides (`LOCI_DB`, `LOCI_GROUP`, `LOCI_LOG_LEVEL`). All fields have
//! sensible defaults — no configuration file is required.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use tracing::info;

impl LociConfig {
    /// `[push]` settings with the storage visibility policy.
    pub fn push_config(&self) -> crate::memory::push::PushConfig {
        let mut c = self.push.config();
        c.group_visibility = crate::memory::visibility::Mode::parse(&self.storage.group_visibility)
            .unwrap_or_default();
        c.isolated_groups = self.storage.isolated_groups.clone();
        c.link_allow = self.map.link_allow.clone();
        c.link_deny = self.map.link_deny.clone();
        c
    }

    /// The visibility policy for a caller in `group`.
    pub fn visibility(&self, group: &str) -> crate::memory::visibility::Visibility {
        let mode = crate::memory::visibility::Mode::parse(&self.storage.group_visibility)
            .unwrap_or_default();
        crate::memory::visibility::Visibility::new(group, mode, &self.storage.isolated_groups)
    }
}

/// Top-level Loci configuration, deserialized from `config.toml`.
#[derive(Debug, Deserialize, Clone, Default)]
#[serde(default)]
pub struct LociConfig {
    /// MCP server transport and logging settings.
    pub server: ServerConfig,
    /// Database path and default group.
    pub storage: StorageConfig,
    /// Embedding model and cache directory.
    pub embedding: EmbeddingConfig,
    /// Search parameters (max results, token budgets, RRF, dedup).
    pub retrieval: RetrievalConfig,
    /// Lifecycle management (decay, compaction, promotion, cleanup).
    pub maintenance: MaintenanceConfig,
    /// Multi-machine replication settings (`loci sync`).
    pub sync: SyncConfig,
    /// Context pushed by client hooks (`loci hook`).
    pub push: PushSettings,
    /// Entity names for `about` suggestions.
    pub map: MapConfig,
    /// `memory_review` queue thresholds.
    pub review: ReviewSettings,
}

/// `[review]`: thresholds of the `memory_review` queues.
#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct ReviewSettings {
    /// `misfiled`: an entity votes for a group only with at least this many active
    /// linked memories (default 5).
    pub misfiled_min_linked: usize,
    /// `misfiled`: ...and at least this share of them in that one group, `(0.5, 1]`
    /// (default 0.8).
    pub misfiled_share: f64,
    /// `recurring`: distinct earlier versions (supersessions and consolidation
    /// sources) that make a procedure a recurring lesson (default 4).
    pub recurring_min_versions: usize,
}

impl Default for ReviewSettings {
    fn default() -> Self {
        Self {
            misfiled_min_linked: 5,
            misfiled_share: 0.8,
            recurring_min_versions: 4,
        }
    }
}

/// `[map]`: which entity names `suggested_about` may match.
#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct MapConfig {
    /// Names shorter than 4 characters that may still be suggested.
    pub link_allow: Vec<String>,
    /// Names never suggested.
    pub link_deny: Vec<String>,
    /// Anchor on the working directory's repository entity and its path entries.
    pub anchor_from_git: bool,
    /// Most of the session budget the map may take, `[0, 1]` (default 0.4).
    pub share: f64,
    /// Working-directory prefixes (`~` expanded) mapped to entity handles; `[]`
    /// suppresses every anchor at or above that depth.
    pub anchors: std::collections::BTreeMap<String, Vec<String>>,
}

impl Default for MapConfig {
    fn default() -> Self {
        Self {
            link_allow: Vec::new(),
            link_deny: Vec::new(),
            anchor_from_git: true,
            share: 0.4,
            anchors: Default::default(),
        }
    }
}

/// `[push]`: what `loci hook` injects. See [`crate::memory::push`].
#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct PushSettings {
    /// Memories pushed per prompt, at most (default 5).
    pub max_results: usize,
    /// Estimated tokens per prompt push (default 600).
    pub token_budget: usize,
    /// Estimated tokens for the session-start block (default 1500).
    pub session_budget: usize,
    /// Prompts with fewer words push nothing (default 3).
    pub min_words: usize,
    /// Sentence fragments shorter than this merge into a neighbour, 1-64 (default 3).
    pub segment_words: usize,
    /// Relevance floor for pushed memories, `[0, 1]` (default 0.4).
    pub min_similarity: f64,
    /// A segment's best match must beat its neighbours' median by this (default 0.05).
    pub min_standout: f64,
    /// Only memories within this of a segment's best match qualify (default 0.1).
    pub margin: f64,
    /// Score penalty per earlier push nobody opened, up to 10 (default 0.01).
    pub hub_penalty: f64,
    /// Weight of the hubness adjustment, 0-2 (default 1.0; 0 = off).
    pub hub_weight: f64,
    /// Sentence segments embedded per prompt, 1-32 (default 8).
    pub max_segments: usize,
    /// Ranking rules: `legacy` (default) or `fused`.
    pub mode: String,
    /// Fused: a cosine that qualifies alone, `[0, 1]` (default 0.55).
    pub strong_similarity: f64,
    /// Fused: the cosine floor for a match backed by a rare term or an entity (default 0.35).
    pub fused_similarity: f64,
    /// Fused: rare means held by at most this share of active memories, `(0, 1]` (default 0.02).
    pub rare_share: f64,
    /// Fused: entity kinds whose mention anchors a push (default service, repo, product).
    pub entity_kinds: Vec<String>,
    /// Fused: memories pushed per named entity, 0-5 (default 1).
    pub entity_results: usize,
    /// Fused: prompts shorter than this are embedded only with a rare term or entity (default 6).
    pub gate_words: usize,
    /// Fused: what an episodic memory needs: `backed`, `double` (default) or `never`.
    pub episodic: String,
}

impl Default for PushSettings {
    fn default() -> Self {
        let d = crate::memory::push::PushConfig::default();
        Self {
            max_results: d.max_results,
            token_budget: d.token_budget,
            session_budget: d.session_budget,
            min_words: d.min_words,
            segment_words: d.segment_words,
            min_similarity: d.min_similarity,
            min_standout: d.min_standout,
            margin: d.margin,
            hub_penalty: d.hub_penalty,
            hub_weight: d.hub_weight,
            max_segments: d.max_segments,
            mode: "legacy".to_string(),
            strong_similarity: d.strong_similarity,
            fused_similarity: d.fused_similarity,
            rare_share: d.rare_share,
            entity_kinds: d.entity_kinds,
            entity_results: d.entity_results,
            gate_words: d.gate_words,
            episodic: "double".to_string(),
        }
    }
}

impl PushSettings {
    pub fn config(&self) -> crate::memory::push::PushConfig {
        crate::memory::push::PushConfig {
            max_results: self.max_results,
            token_budget: self.token_budget,
            session_budget: self.session_budget,
            min_words: self.min_words,
            segment_words: self.segment_words,
            min_similarity: self.min_similarity,
            min_standout: self.min_standout,
            margin: self.margin,
            hub_penalty: self.hub_penalty,
            hub_weight: self.hub_weight,
            max_segments: self.max_segments,
            mode: crate::memory::push::PushMode::parse(&self.mode).unwrap_or_default(),
            strong_similarity: self.strong_similarity,
            fused_similarity: self.fused_similarity,
            rare_share: self.rare_share,
            entity_kinds: self.entity_kinds.clone(),
            entity_results: self.entity_results,
            gate_words: self.gate_words,
            episodic: crate::memory::push::EpisodicRule::parse(&self.episodic).unwrap_or_default(),
            ..Default::default()
        }
    }
}

/// Replication settings. Both fields are optional.
#[derive(Debug, Deserialize, Clone, Default)]
#[serde(default)]
pub struct SyncConfig {
    /// Default directory for `loci sync` (supports `~` expansion).
    pub dir: Option<String>,
    /// Override this database's stable `machine_id` (letters, digits, `-`, `_`, `.`).
    pub machine_id: Option<String>,
}

/// MCP server transport and logging settings.
#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct ServerConfig {
    /// Transport type: `"stdio"` (default) or `"http"` (Streamable HTTP at `/mcp`).
    pub transport: String,
    /// Tracing log level (e.g. `"info"`, `"debug"`, `"trace"`).
    pub log_level: String,
    /// Bind address for the HTTP transport (default `"127.0.0.1"`).
    pub host: String,
    /// Port for the HTTP transport (default `8080`).
    pub port: u16,
    /// Client IP ranges the HTTP transport accepts, as CIDR blocks or single addresses
    /// (default: loopback only). Checked against the peer address of the connection.
    pub allowed_ips: Vec<String>,
    /// Static bearer token the HTTP transport requires (`Authorization: Bearer <token>`).
    /// Unset means no token check. `LOCI_TOKEN` overrides it. A client sends the same
    /// token to a `remote` server.
    pub token: Option<String>,
    /// On a client: the Loci HTTP server `loci hook` calls instead of opening a local
    /// database, as `http://host:port`. `LOCI_REMOTE` overrides it.
    pub remote: Option<String>,
}

impl ServerConfig {
    /// The accepted client ranges, parsed. A bare address is a single-host range.
    pub fn parsed_allowed_ips(&self) -> Result<Vec<ipnet::IpNet>> {
        self.allowed_ips
            .iter()
            .map(|raw| {
                let raw = raw.trim();
                raw.parse::<ipnet::IpNet>()
                    .or_else(|_| raw.parse::<std::net::IpAddr>().map(ipnet::IpNet::from))
                    .map_err(|_| {
                        anyhow::anyhow!(
                            "invalid config: server.allowed_ips entry {raw:?} is not an IP \
                             address or CIDR range"
                        )
                    })
            })
            .collect()
    }
}

/// Database path and default memory group.
#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct StorageConfig {
    /// Path to the SQLite database file (supports `~` expansion).
    pub db_path: String,
    /// Default `source_group` for new memories (default `"default"`).
    pub default_group: String,
    /// Working-directory prefixes (`~` expanded) mapped to groups; the longest match
    /// wins and beats `group_from_git`.
    pub group_paths: std::collections::BTreeMap<String, String>,
    /// Name the group after the working directory's git repository (a linked worktree
    /// counts as its main repository) when no `group_paths` prefix matches.
    pub group_from_git: bool,
    /// `LOCI_GROUP` was set: an explicit group that the working directory never overrides.
    #[serde(skip)]
    pub group_from_env: bool,
    /// `default_group` came from `group_paths` or the git checkout of the working
    /// directory, not from the configured fallback.
    #[serde(skip)]
    pub group_mapped: bool,
    /// `"wall"` (default): group-scoped memories stay in their group. `"rank"`: groups
    /// only rank, except `isolated_groups`.
    pub group_visibility: String,
    /// Groups that stay walled in `rank` mode, in both directions.
    pub isolated_groups: Vec<String>,
}

/// Embedding model configuration.
#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct EmbeddingConfig {
    /// Provider type: `"local"` for ONNX Runtime (only option currently).
    pub provider: String,
    /// Model identifier (default `"all-MiniLM-L6-v2"`).
    pub model: String,
    /// Directory to cache model files (supports `~` expansion).
    pub cache_dir: String,
}

/// Search and deduplication parameters.
#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct RetrievalConfig {
    /// Maximum results returned by `recall_memory` (default 5).
    pub default_max_results: usize,
    /// Token budget for preload/summary mode (default 2000).
    pub preload_token_budget: usize,
    /// Token budget for full recall (default 4000).
    pub recall_token_budget: usize,
    /// Reciprocal Rank Fusion constant `k` (default 60).
    pub rrf_k: usize,
    /// Cosine similarity threshold for deduplication (default 0.92).
    pub dedup_threshold: f64,
    /// Maximum relation previews attached to each entity result in recall (default 10).
    pub relation_preview_limit: usize,
    /// Weight of effective confidence in ranking, `[0, 1]` (default 0.5; 0 = pure RRF).
    pub confidence_weight: f64,
    /// Minimum candidates per retrieval channel before filtering (default 50).
    pub candidate_limit: usize,
    /// `store_memory` reports active memories with cosine in
    /// `[similar_threshold, dedup_threshold)` as `similar` (default 0.80).
    pub similar_threshold: f64,
    /// Query recall drops candidates no keyword channel matched whose vector cosine
    /// is below this, `[0, 1]` (default 0.3; 0 keeps every candidate).
    pub min_similarity: f64,
    /// `store_memory` also reports memories sharing the new text's rare terms with a
    /// lexical score of at least this, and the `duplicates` review queue pairs them,
    /// `(0, 1]`, or 0 to turn the lexical channel off (default 0.4).
    pub similar_lexical_score: f64,
}

/// Memory lifecycle management settings.
#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct MaintenanceConfig {
    /// Enable automatic maintenance on startup (default `false`).
    pub enabled: bool,
    /// Days between automatic maintenance runs (default 7).
    pub interval_days: u64,
    /// Half-life in days of episodic confidence since the last local touch (default 95,
    /// which matches the old weekly 0.95 per-run factor).
    pub episodic_half_life_days: f64,
    /// Half-life in days for semantic, procedural and entity memories (default 480,
    /// matching the old weekly 0.99 factor).
    pub semantic_half_life_days: f64,
    /// Removed in 0.5: decay no longer runs per cycle. Read only to warn.
    #[serde(default, rename = "episodic_decay_factor")]
    pub deprecated_episodic_decay_factor: Option<toml::Value>,
    /// Removed in 0.5: decay no longer runs per cycle. Read only to warn.
    #[serde(default, rename = "semantic_decay_factor")]
    pub deprecated_semantic_decay_factor: Option<toml::Value>,
    /// Minimum age in days before episodic memories are eligible for compaction (default 30).
    pub compaction_age_days: u64,
    /// Minimum group size for episodic compaction (default 5).
    pub compaction_min_group_size: usize,
    /// Minimum cluster size for episodic-to-semantic promotion (default 3).
    pub promotion_threshold: usize,
    /// Cosine similarity threshold for promotion clustering (default 0.88).
    pub promotion_similarity: f64,
    /// Confidence below this floor makes a memory eligible for cleanup (default 0.05).
    pub cleanup_confidence_floor: f64,
    /// Days without access before a low-confidence memory is cleaned up (default 90).
    pub cleanup_no_access_days: u64,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            transport: "stdio".into(),
            log_level: "info".into(),
            host: "127.0.0.1".into(),
            port: 8080,
            allowed_ips: vec!["127.0.0.0/8".into(), "::1/128".into()],
            token: None,
            remote: None,
        }
    }
}

impl Default for StorageConfig {
    fn default() -> Self {
        let db_path = default_loci_dir()
            .join("memory.db")
            .to_string_lossy()
            .into_owned();
        Self {
            db_path,
            default_group: "default".into(),
            group_paths: Default::default(),
            group_from_git: false,
            group_from_env: false,
            group_mapped: false,
            group_visibility: "wall".into(),
            isolated_groups: Vec::new(),
        }
    }
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        let cache_dir = default_loci_dir()
            .join("models")
            .to_string_lossy()
            .into_owned();
        Self {
            provider: "local".into(),
            model: "all-MiniLM-L6-v2".into(),
            cache_dir,
        }
    }
}

impl Default for RetrievalConfig {
    fn default() -> Self {
        Self {
            default_max_results: 5,
            preload_token_budget: 2000,
            recall_token_budget: 4000,
            rrf_k: 60,
            dedup_threshold: 0.92,
            relation_preview_limit: crate::memory::search::DEFAULT_RELATION_PREVIEW_LIMIT,
            confidence_weight: crate::memory::search::DEFAULT_CONFIDENCE_WEIGHT,
            candidate_limit: crate::memory::search::DEFAULT_CANDIDATE_LIMIT,
            similar_threshold: 0.80,
            min_similarity: crate::memory::search::DEFAULT_MIN_SIMILARITY,
            similar_lexical_score: 0.4,
        }
    }
}

impl Default for MaintenanceConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            interval_days: 7,
            episodic_half_life_days: 95.0,
            semantic_half_life_days: 480.0,
            deprecated_episodic_decay_factor: None,
            deprecated_semantic_decay_factor: None,
            compaction_age_days: 30,
            compaction_min_group_size: 5,
            promotion_threshold: 3,
            promotion_similarity: 0.88,
            cleanup_confidence_floor: 0.05,
            cleanup_no_access_days: 90,
        }
    }
}

/// Returns `~/.loci/`
pub fn default_loci_dir() -> PathBuf {
    dirs::home_dir()
        .expect("home directory must exist")
        .join(".loci")
}

/// Returns the default config file path: `~/.loci/config.toml`
pub fn default_config_path() -> PathBuf {
    default_loci_dir().join("config.toml")
}

impl LociConfig {
    /// Load config from TOML file (if it exists) then apply env var overrides.
    pub fn load() -> Result<Self> {
        Self::load_from(default_config_path())
    }

    /// Load from a specific path, then apply env var overrides.
    pub fn load_from(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let mut config = if path.exists() {
            let contents = std::fs::read_to_string(path).context("failed to read config file")?;
            toml::from_str(&contents).context("failed to parse config TOML")?
        } else {
            info!("no config file at {}, using defaults", path.display());
            LociConfig::default()
        };

        config.apply_env_overrides();
        config.validate()?;
        Ok(config)
    }

    /// Reject values that would make decay or ranking meaningless (NaN, infinity,
    /// zero or negative half-lives). The error names the key.
    pub fn validate(&self) -> Result<()> {
        self.server.parsed_allowed_ips()?;
        if let Some(url) = &self.server.remote
            && !(url.starts_with("http://") || url.starts_with("https://"))
        {
            anyhow::bail!(
                "invalid config: server.remote must be an http:// or https:// URL (got {url:?})"
            );
        }
        if self
            .server
            .token
            .as_deref()
            .is_some_and(|t| t.trim().is_empty())
        {
            anyhow::bail!(
                "invalid config: server.token must not be empty (remove it for no token)"
            );
        }
        if crate::memory::visibility::Mode::parse(&self.storage.group_visibility).is_none() {
            anyhow::bail!(
                "invalid config: storage.group_visibility must be \"wall\" or \"rank\" (got {:?})",
                self.storage.group_visibility
            );
        }
        for (key, v) in [
            (
                "maintenance.episodic_half_life_days",
                self.maintenance.episodic_half_life_days,
            ),
            (
                "maintenance.semantic_half_life_days",
                self.maintenance.semantic_half_life_days,
            ),
        ] {
            if !(v.is_finite() && v > 0.0) {
                anyhow::bail!("invalid config: {key} must be a finite number > 0 (got {v})");
            }
        }
        let t = self.retrieval.similar_threshold;
        if !(t.is_finite() && t > 0.0 && t <= 1.0) {
            anyhow::bail!(
                "invalid config: retrieval.similar_threshold must be a number in (0, 1] (got {t})"
            );
        }
        let l = self.retrieval.similar_lexical_score;
        if !(l.is_finite() && (0.0..=1.0).contains(&l)) {
            anyhow::bail!(
                "invalid config: retrieval.similar_lexical_score must be a number in [0, 1] (got {l})"
            );
        }
        let r = &self.review;
        if r.misfiled_min_linked == 0 {
            anyhow::bail!("invalid config: review.misfiled_min_linked must be at least 1");
        }
        if r.recurring_min_versions == 0 {
            anyhow::bail!("invalid config: review.recurring_min_versions must be at least 1");
        }
        if !(r.misfiled_share.is_finite() && r.misfiled_share > 0.5 && r.misfiled_share <= 1.0) {
            anyhow::bail!(
                "invalid config: review.misfiled_share must be a number in (0.5, 1] (got {})",
                r.misfiled_share
            );
        }
        let w = self.retrieval.confidence_weight;
        if !(w.is_finite() && (0.0..=1.0).contains(&w)) {
            anyhow::bail!(
                "invalid config: retrieval.confidence_weight must be a number in [0, 1] (got {w})"
            );
        }
        let m = self.retrieval.min_similarity;
        if !(m.is_finite() && (0.0..=1.0).contains(&m)) {
            anyhow::bail!(
                "invalid config: retrieval.min_similarity must be a number in [0, 1] (got {m})"
            );
        }
        for (prefix, group) in &self.storage.group_paths {
            if prefix.trim().is_empty() || group.trim().is_empty() {
                anyhow::bail!(
                    "invalid config: storage.group_paths needs a non-empty path and group \
                     (got {prefix:?} = {group:?})"
                );
            }
        }
        let p = self.push.min_similarity;
        if !(p.is_finite() && (0.0..=1.0).contains(&p)) {
            anyhow::bail!("invalid config: push.min_similarity must be in [0, 1] (got {p})");
        }
        for (key, v) in [
            ("push.min_standout", self.push.min_standout),
            ("push.margin", self.push.margin),
            ("push.hub_penalty", self.push.hub_penalty),
            ("push.strong_similarity", self.push.strong_similarity),
            ("push.fused_similarity", self.push.fused_similarity),
            ("map.share", self.map.share),
        ] {
            if !(v.is_finite() && (0.0..=1.0).contains(&v)) {
                anyhow::bail!("invalid config: {key} must be in [0, 1] (got {v})");
            }
        }
        if crate::memory::push::PushMode::parse(&self.push.mode).is_none() {
            anyhow::bail!(
                "invalid config: push.mode must be legacy or fused (got {:?})",
                self.push.mode
            );
        }
        if crate::memory::push::EpisodicRule::parse(&self.push.episodic).is_none() {
            anyhow::bail!(
                "invalid config: push.episodic must be backed, double or never (got {:?})",
                self.push.episodic
            );
        }
        let r = self.push.rare_share;
        if !(r.is_finite() && r > 0.0 && r <= 1.0) {
            anyhow::bail!("invalid config: push.rare_share must be in (0, 1] (got {r})");
        }
        if self.push.fused_similarity > self.push.strong_similarity {
            anyhow::bail!(
                "invalid config: push.fused_similarity ({}) must not exceed push.strong_similarity ({})",
                self.push.fused_similarity,
                self.push.strong_similarity
            );
        }
        if !(1..=64).contains(&self.push.gate_words) {
            anyhow::bail!(
                "invalid config: push.gate_words must be in [1, 64] (got {})",
                self.push.gate_words
            );
        }
        if !(1..=64).contains(&self.push.segment_words) {
            anyhow::bail!(
                "invalid config: push.segment_words must be in [1, 64] (got {})",
                self.push.segment_words
            );
        }
        if let Some(k) = self
            .push
            .entity_kinds
            .iter()
            .find(|k| !crate::memory::entities::KINDS.contains(&k.to_lowercase().as_str()))
        {
            anyhow::bail!(
                "invalid config: push.entity_kinds has unknown kind {k:?} (one of {:?})",
                crate::memory::entities::KINDS
            );
        }
        if self.push.entity_results > 5 {
            anyhow::bail!(
                "invalid config: push.entity_results must be in [0, 5] (got {})",
                self.push.entity_results
            );
        }
        let w = self.push.hub_weight;
        if !(w.is_finite() && (0.0..=2.0).contains(&w)) {
            anyhow::bail!("invalid config: push.hub_weight must be in [0, 2] (got {w})");
        }
        if !(1..=32).contains(&self.push.max_segments) {
            anyhow::bail!(
                "invalid config: push.max_segments must be in [1, 32] (got {})",
                self.push.max_segments
            );
        }
        if !(1..=20).contains(&self.push.max_results) {
            anyhow::bail!(
                "invalid config: push.max_results must be in [1, 20] (got {})",
                self.push.max_results
            );
        }
        let max = crate::memory::search::MAX_CANDIDATE_LIMIT;
        let n = self.retrieval.candidate_limit;
        if !(1..=max).contains(&n) {
            anyhow::bail!(
                "invalid config: retrieval.candidate_limit must be in [1, {max}] (got {n})"
            );
        }
        Ok(())
    }

    /// Config keys that are still accepted but ignored. Call after tracing is set up so
    /// the warning is actually visible.
    pub fn deprecated_keys(&self) -> Vec<&'static str> {
        let mut keys = Vec::new();
        if self.maintenance.deprecated_episodic_decay_factor.is_some() {
            keys.push("maintenance.episodic_decay_factor");
        }
        if self.maintenance.deprecated_semantic_decay_factor.is_some() {
            keys.push("maintenance.semantic_decay_factor");
        }
        keys
    }

    /// Search settings shared by the MCP tool and the CLI.
    pub fn search_config(
        &self,
        max_results: usize,
        token_budget: usize,
    ) -> crate::memory::search::SearchConfig {
        crate::memory::search::SearchConfig {
            max_results,
            token_budget,
            rrf_k: self.retrieval.rrf_k,
            relation_preview_limit: self.retrieval.relation_preview_limit,
            half_lives: self.half_lives(),
            confidence_weight: self.retrieval.confidence_weight,
            candidate_limit: self.retrieval.candidate_limit,
            track_access: true,
            explain: false,
            mode: Default::default(),
            min_similarity: self.retrieval.min_similarity,
            any_word: false,
        }
    }

    /// Decay half-lives from the maintenance config.
    pub fn half_lives(&self) -> crate::memory::decay::HalfLives {
        crate::memory::decay::HalfLives::from(&self.maintenance)
    }

    /// Apply environment variable overrides (LOCI_DB, LOCI_GROUP, LOCI_LOG_LEVEL, LOCI_TOKEN, LOCI_REMOTE).
    fn apply_env_overrides(&mut self) {
        self.apply_env_overrides_with(|key| std::env::var(key));
    }

    /// Apply overrides using a custom env lookup function.
    fn apply_env_overrides_with(
        &mut self,
        env: impl Fn(&str) -> Result<String, std::env::VarError>,
    ) {
        if let Ok(val) = env("LOCI_DB") {
            self.storage.db_path = val;
        }
        if let Ok(val) = env("LOCI_GROUP") {
            self.storage.default_group = val;
            self.storage.group_from_env = true;
        }
        if let Ok(val) = env("LOCI_LOG_LEVEL") {
            self.server.log_level = val;
        }
        if let Ok(val) = env("LOCI_TOKEN") {
            self.server.token = Some(val);
        }
        if let Ok(val) = env("LOCI_REMOTE") {
            self.server.remote = Some(val).filter(|v| !v.trim().is_empty());
        }
    }

    /// The group for work in `dir`, or `None` when `LOCI_GROUP` is set or no rule
    /// applies (the caller keeps `default_group`). Paths compare after resolving.
    pub fn group_for_dir(&self, dir: &Path) -> Option<String> {
        if self.storage.group_from_env {
            return None;
        }
        let mapped = prefixes_containing(dir, &self.storage.group_paths)
            .into_iter()
            .max_by_key(|(depth, _)| *depth)
            .map(|(_, group)| group.clone());
        mapped.or_else(|| {
            self.storage
                .group_from_git
                .then(|| git_repo_name(&resolve_path(dir)))
                .flatten()
        })
    }

    /// Resolve the database path, expanding `~` if needed.
    pub fn resolved_db_path(&self) -> PathBuf {
        expand_tilde(&self.storage.db_path)
    }
}

/// Every entry of `map` whose key (`~` expanded, resolved) contains `dir` by component,
/// with the key's depth in components.
pub fn prefixes_containing<'a, T>(
    dir: &Path,
    map: &'a std::collections::BTreeMap<String, T>,
) -> Vec<(usize, &'a T)> {
    let dir = resolve_path(dir);
    map.iter()
        .map(|(prefix, v)| (resolve_path(&expand_tilde(prefix)), v))
        .filter(|(prefix, _)| dir.starts_with(prefix))
        .map(|(prefix, v)| (prefix.components().count(), v))
        .collect()
}

/// The git checkout containing a directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Repo {
    /// [`git_repo_name`]: a linked worktree names its main repository.
    pub identity: String,
    /// The working tree's own top level, where relative paths start.
    pub root: PathBuf,
}

impl Repo {
    /// `dir`'s path below the root, as components; `None` outside the root.
    pub fn relative(&self, dir: &Path) -> Option<Vec<String>> {
        let rel = resolve_path(dir)
            .strip_prefix(&self.root)
            .ok()?
            .to_path_buf();
        Some(
            rel.components()
                .filter_map(|c| c.as_os_str().to_str().map(str::to_string))
                .collect(),
        )
    }
}

/// The checkout containing `dir`, if any.
pub fn git_repo(dir: &Path) -> Option<Repo> {
    let dir = resolve_path(dir);
    let identity = git_repo_name(&dir)?;
    let root = dir
        .ancestors()
        .find(|d| d.join(".git").exists() || is_git_dir(d))?
        .to_path_buf();
    Some(Repo { identity, root })
}

/// The physical path when it exists, else `.` and `..` resolved lexically, so a
/// symlinked spelling and its target select the same group.
fn resolve_path(p: &Path) -> PathBuf {
    if let Ok(c) = std::fs::canonicalize(p) {
        return c;
    }
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                out.pop();
            }
            c => out.push(c.as_os_str()),
        }
    }
    out
}

/// Name of the git repository containing `dir`: a checkout's directory, a linked
/// worktree's main repository, or a bare repository. Invalid gitfiles name nothing.
pub fn git_repo_name(dir: &Path) -> Option<String> {
    for d in dir.ancestors() {
        let dot_git = d.join(".git");
        if dot_git.is_dir() {
            return name_of(d);
        }
        if dot_git.is_file() {
            return gitfile_repo_name(d, &dot_git);
        }
        if is_git_dir(d) {
            return repo_of_git_dir(d);
        }
    }
    None
}

fn name_of(p: &Path) -> Option<String> {
    p.file_name()?.to_str().map(str::to_string)
}

fn is_git_dir(d: &Path) -> bool {
    d.join("HEAD").is_file() && d.join("objects").is_dir() && d.join("refs").is_dir()
}

/// A `.git` file: a linked worktree (its gitdir has `commondir`) names the shared
/// repository; a submodule or separate git dir names the checkout itself.
fn gitfile_repo_name(top: &Path, dot_git: &Path) -> Option<String> {
    let text = std::fs::read_to_string(dot_git).ok()?;
    let target = text.lines().next()?.strip_prefix("gitdir:")?.trim();
    if target.is_empty() {
        return None;
    }
    let gitdir = resolve_path(&top.join(target));
    if !gitdir.join("HEAD").is_file() {
        return None;
    }
    match std::fs::read_to_string(gitdir.join("commondir")) {
        Ok(common) => {
            let common = resolve_path(&gitdir.join(common.trim()));
            is_git_dir(&common)
                .then(|| repo_of_git_dir(&common))
                .flatten()
        }
        Err(_) => is_git_dir(&gitdir).then(|| name_of(top)).flatten(),
    }
}

/// The repository a git directory belongs to: `<repo>/.git` names `<repo>`; one with
/// `core.worktree` (a submodule's) names that checkout; a bare `<name>[.git]` names `<name>`.
fn repo_of_git_dir(g: &Path) -> Option<String> {
    let name = name_of(g)?;
    if name == ".git" {
        return name_of(g.parent()?);
    }
    if let Some(wt) = core_worktree(g) {
        return name_of(&resolve_path(&g.join(wt)));
    }
    Some(match name.strip_suffix(".git") {
        Some(stem) if !stem.is_empty() => stem.to_string(),
        _ => name,
    })
}

/// `core.worktree` from a git directory's config: the last assignment wins, as in git.
/// Includes are not followed.
fn core_worktree(g: &Path) -> Option<String> {
    let config = std::fs::read_to_string(g.join("config")).ok()?;
    let mut in_core = false;
    let mut found = None;
    let mut text = config.as_str();
    while !text.is_empty() {
        let (line, next) = text.split_once('\n').unwrap_or((text, ""));
        let mut rest = line.trim_start();
        if let Some(header) = rest.strip_prefix('[') {
            if let Some((name, after)) = header.split_once(']') {
                in_core = name.trim().eq_ignore_ascii_case("core");
                rest = after.trim_start();
            } else {
                rest = "";
            }
        }
        if in_core
            && let Some((k, v)) = rest.split_once('=')
            && k.trim().eq_ignore_ascii_case("worktree")
        {
            // The value may continue past this line, so it parses from the whole text.
            let (value, after) =
                git_config_value(&text[v.as_ptr() as usize - text.as_ptr() as usize..]);
            found = Some(value);
            text = after;
            continue;
        }
        text = next;
    }
    found.filter(|v| !v.is_empty())
}

/// A git config value up to its unescaped newline, and the text after it: quotes
/// removed, escapes and backslash-newline continuations decoded, unquoted `#` or `;`
/// starts a comment, unquoted trailing whitespace dropped.
fn git_config_value(raw: &str) -> (String, &str) {
    let mut out = String::new();
    let mut quoted = false;
    let mut comment = false;
    let mut space = String::new();
    let raw = raw.trim_start_matches([' ', '\t']);
    let mut chars = raw.char_indices();
    while let Some((i, c)) = chars.next() {
        if c == '\n' {
            return (out, &raw[i + 1..]);
        }
        if comment {
            continue;
        }
        match c {
            '"' => {
                out.push_str(&std::mem::take(&mut space));
                quoted = !quoted;
            }
            '\\' => {
                out.push_str(&std::mem::take(&mut space));
                match chars.next().map(|(_, e)| e) {
                    Some('\n') => {}
                    Some('\r') if raw[i + 1..].starts_with("\r\n") => {
                        chars.next();
                    }
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some('b') => out.push('\u{8}'),
                    Some(e) => out.push(e),
                    None => {}
                }
            }
            '#' | ';' if !quoted => comment = true,
            '\r' if !quoted => {}
            c if c.is_whitespace() && !quoted => space.push(c),
            c => {
                out.push_str(&std::mem::take(&mut space));
                out.push(c);
            }
        }
    }
    (out, "")
}

pub fn expand_tilde(path: &str) -> PathBuf {
    if let Some(rest) = path.strip_prefix("~/") {
        dirs::home_dir()
            .expect("home directory must exist")
            .join(rest)
    } else {
        PathBuf::from(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_paths(paths: &[(&str, &str)], from_git: bool) -> LociConfig {
        let mut c = LociConfig::default();
        c.storage.group_paths = paths
            .iter()
            .map(|(p, g)| (p.to_string(), g.to_string()))
            .collect();
        c.storage.group_from_git = from_git;
        c
    }

    #[test]
    fn group_paths_match_resolved_whole_components_and_never_override_env() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let alpha = root.join("work/alpha");
        std::fs::create_dir_all(alpha.join("src")).unwrap();
        std::fs::create_dir_all(root.join("work/alphabet")).unwrap();
        std::fs::create_dir_all(root.join("work/invalid")).unwrap();
        let work = root.join("work").display().to_string();
        let a = alpha.display().to_string();
        let mapped = with_paths(&[(&work, "ws"), (&a, "a")], false);
        assert_eq!(
            mapped.group_for_dir(&alpha.join("src")).as_deref(),
            Some("a")
        );
        let bet = root.join("work/alphabet");
        assert_eq!(
            mapped.group_for_dir(&bet).as_deref(),
            Some("ws"),
            "components"
        );
        let sib = alpha.join("../invalid");
        assert_eq!(
            mapped.group_for_dir(&sib).as_deref(),
            Some("ws"),
            "`..` resolved"
        );
        let gone = alpha.join("missing/../src");
        assert_eq!(
            mapped.group_for_dir(&gone).as_deref(),
            Some("a"),
            "lexical fallback"
        );
        let dotted = format!("{}/../work/alpha/", root.join("work").display());
        let via_dots = with_paths(&[(&dotted, "d")], false);
        assert_eq!(
            via_dots.group_for_dir(&alpha).as_deref(),
            Some("d"),
            "prefix resolved"
        );
        assert_eq!(
            with_paths(&[], false).group_for_dir(&alpha),
            None,
            "git is opt-in"
        );

        let mut env = mapped.clone();
        env.apply_env_overrides_with(|k| {
            if k == "LOCI_GROUP" {
                Ok("pinned".into())
            } else {
                Err(std::env::VarError::NotPresent)
            }
        });
        assert_eq!(env.group_for_dir(&alpha), None);
        assert_eq!(env.storage.default_group, "pinned");
    }

    #[test]
    fn core_worktree_follows_git_value_rules_and_the_last_assignment() {
        let tmp = tempfile::tempdir().unwrap();
        let cases = [
            ("[core]\nworktree = ../plain\n", Some("../plain")),
            (
                "[core]\n\tworktree = \"../real\" # where\n",
                Some("../real"),
            ),
            (
                "[core]\nworktree = ../wrong\nworktree = ../real\n",
                Some("../real"),
            ),
            (
                "[core]\nworktree = ../a\n[core]\nworktree = ../b ; old\n",
                Some("../b"),
            ),
            (
                "[Core] worktree = \"../sp ace\\\"q\"  \n",
                Some("../sp ace\"q"),
            ),
            (
                "[core \"x\"]\nworktree = ../sub\n[remote]\nworktree = ../no\n",
                None,
            ),
            ("[core]\nbare = true\n", None),
            (
                "[core]\nworktree = ../check\\\nout-real\n",
                Some("../checkout-real"),
            ),
            (
                "[core]\nworktree = \"../ch eck\\\nout\"\nbare = x\n",
                Some("../ch eckout"),
            ),
            (
                "[core]\nworktree = \"../checkX\\bout\"\n",
                Some("../checkX\u{8}out"),
            ),
            ("[core]\nworktree=../keep   \"\"\n", Some("../keep   ")),
            (
                "# note \\\n[core]\nworktree = ../after-comment\n",
                Some("../after-comment"),
            ),
            (
                "[core]\nworktree = ../a ; c \\\nworktree = ../b\n",
                Some("../b"),
            ),
        ];
        for (config, want) in cases {
            let file = tmp.path().join("config");
            std::fs::write(&file, config).unwrap();
            assert_eq!(core_worktree(tmp.path()).as_deref(), want, "{config:?}");
            // Where git is installed, it must read the same value.
            let Ok(out) = std::process::Command::new("git")
                .args(["config", "--file"])
                .arg(&file)
                .args(["--get", "core.worktree"])
                .output()
            else {
                continue;
            };
            let git = String::from_utf8(out.stdout).unwrap();
            let git = git.strip_suffix('\n').filter(|v| !v.is_empty());
            assert_eq!(git, want, "git disagrees on {config:?}");
        }
    }

    #[test]
    fn empty_group_paths_entries_are_rejected() {
        assert!(with_paths(&[("/x", " ")], false).validate().is_err());
        assert!(with_paths(&[("", "g")], false).validate().is_err());
        assert!(with_paths(&[("/x", "g")], false).validate().is_ok());
    }

    #[test]
    fn default_config_is_valid() {
        let config = LociConfig::default();
        assert_eq!(config.server.transport, "stdio");
        assert_eq!(config.server.log_level, "info");
        assert_eq!(config.storage.default_group, "default");
        assert_eq!(config.retrieval.rrf_k, 60);
        assert!(config.storage.db_path.ends_with("memory.db"));
    }

    #[test]
    fn parse_toml_config() {
        let toml_str = r#"
[server]
log_level = "debug"

[storage]
db_path = "/tmp/test.db"
default_group = "myproject"

[retrieval]
default_max_results = 10
"#;
        let config: LociConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(config.server.log_level, "debug");
        assert_eq!(config.storage.db_path, "/tmp/test.db");
        assert_eq!(config.storage.default_group, "myproject");
        assert_eq!(config.retrieval.default_max_results, 10);
        // defaults still apply for unset fields
        assert_eq!(config.retrieval.rrf_k, 60);
    }

    #[test]
    fn env_overrides_apply() {
        let mut config = LociConfig::default();
        let env = |key: &str| match key {
            "LOCI_DB" => Ok("/tmp/override.db".into()),
            "LOCI_GROUP" => Ok("env-group".into()),
            "LOCI_LOG_LEVEL" => Ok("trace".into()),
            _ => Err(std::env::VarError::NotPresent),
        };

        config.apply_env_overrides_with(env);

        assert_eq!(config.storage.db_path, "/tmp/override.db");
        assert_eq!(config.storage.default_group, "env-group");
        assert_eq!(config.server.log_level, "trace");
    }
}
