//! Configuration loading and management.
//!
//! Loci reads configuration from `~/.loci/config.toml` (if present) with environment
//! variable overrides (`LOCI_DB`, `LOCI_GROUP`, `LOCI_LOG_LEVEL`). All fields have
//! sensible defaults — no configuration file is required.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use tracing::info;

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
}

impl Default for PushSettings {
    fn default() -> Self {
        let d = crate::memory::push::PushConfig::default();
        Self {
            max_results: d.max_results,
            token_budget: d.token_budget,
            session_budget: d.session_budget,
            min_words: d.min_words,
            min_similarity: d.min_similarity,
            min_standout: d.min_standout,
            margin: d.margin,
            hub_penalty: d.hub_penalty,
            hub_weight: d.hub_weight,
            max_segments: d.max_segments,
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
            min_similarity: self.min_similarity,
            min_standout: self.min_standout,
            margin: self.margin,
            hub_penalty: self.hub_penalty,
            hub_weight: self.hub_weight,
            max_segments: self.max_segments,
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
    /// Transport type: `"stdio"` (default) or `"sse"`.
    pub transport: String,
    /// Tracing log level (e.g. `"info"`, `"debug"`, `"trace"`).
    pub log_level: String,
    /// Bind address for SSE transport (default `"127.0.0.1"`).
    pub host: String,
    /// Port for SSE transport (default `8080`).
    pub port: u16,
}

/// Database path and default memory group.
#[derive(Debug, Deserialize, Clone)]
#[serde(default)]
pub struct StorageConfig {
    /// Path to the SQLite database file (supports `~` expansion).
    pub db_path: String,
    /// Default `source_group` for new memories (default `"default"`).
    pub default_group: String,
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
        let p = self.push.min_similarity;
        if !(p.is_finite() && (0.0..=1.0).contains(&p)) {
            anyhow::bail!("invalid config: push.min_similarity must be in [0, 1] (got {p})");
        }
        for (key, v) in [
            ("push.min_standout", self.push.min_standout),
            ("push.margin", self.push.margin),
            ("push.hub_penalty", self.push.hub_penalty),
        ] {
            if !(v.is_finite() && (0.0..=1.0).contains(&v)) {
                anyhow::bail!("invalid config: {key} must be in [0, 1] (got {v})");
            }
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

    /// Apply environment variable overrides (LOCI_DB, LOCI_GROUP, LOCI_LOG_LEVEL).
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
        }
        if let Ok(val) = env("LOCI_LOG_LEVEL") {
            self.server.log_level = val;
        }
    }

    /// Resolve the database path, expanding `~` if needed.
    pub fn resolved_db_path(&self) -> PathBuf {
        expand_tilde(&self.storage.db_path)
    }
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
