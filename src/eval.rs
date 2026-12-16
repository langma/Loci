//! `loci eval`: replay a JSON fixture of timestamped operations and queries against
//! temporary databases with a pinned clock, and report retrieval quality.
//!
//! A fixture is a list of steps, each at a fixed RFC 3339 time:
//!
//! - `store`: store a memory under a fixture `key` (optionally superseding another key)
//! - `forget`: soft- or hard-forget a key
//! - `sync`: sync the named databases through a shared directory (two full rounds)
//! - `query`: recall on one database, with the keys expected in the top `k` and the
//!   state each should be in (`current` or `superseded`); no keys means the query is
//!   unanswerable
//!
//! Queries read with `track_access: false`, so a fixture's queries never change each
//! other's results. Metrics: Recall@k and MRR over answerable queries, the
//! correct-state rate over expected keys that were found, and the false-positive rate
//! (any result at all) over unanswerable queries. Tokens and latency are reported too;
//! latency is never compared against a baseline.
//!
//! Everything runs under a scratch directory in the system temp dir, removed afterwards.
//! Nothing here is replicated: fixtures and reports never enter ops.

use anyhow::{Context, Result, bail};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::embedding::EmbeddingProvider;
use crate::memory::search::{SearchConfig, SearchFilter, recall_by_query_at};
use crate::memory::types::{MemoryType, Scope};

// ── Fixture format ───────────────────────────────────────────────────────────

/// A parsed fixture file.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fixture {
    /// Fixture name, echoed in the report.
    pub name: String,
    /// Results considered per query (`max_results`). Defaults to 5.
    #[serde(default = "default_k")]
    pub k: usize,
    /// Query relevance floor ([`SearchConfig::min_similarity`]). Defaults to the
    /// built-in default; `loci eval --min-similarity` overrides it, for calibration.
    #[serde(default)]
    pub min_similarity: Option<f64>,
    /// `storage.group_visibility` for every query (`wall` by default).
    #[serde(default)]
    pub group_visibility: Option<String>,
    /// `storage.isolated_groups`.
    #[serde(default)]
    pub isolated_groups: Vec<String>,
    /// `[push]` settings for push scoring; the built-in defaults when absent.
    #[serde(default)]
    pub push: Option<crate::config::PushSettings>,
    /// Steps, applied in order.
    pub steps: Vec<Step>,
}

fn default_k() -> usize {
    5
}

fn default_db() -> String {
    "a".to_string()
}

/// One fixture step.
#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Step {
    /// Store a memory.
    Store {
        at: String,
        #[serde(default = "default_db")]
        db: String,
        key: String,
        content: String,
        #[serde(rename = "type")]
        memory_type: String,
        #[serde(default)]
        group: Option<String>,
        #[serde(default)]
        scope: Option<String>,
        #[serde(default)]
        confidence: Option<f64>,
        /// Key of the memory this one replaces.
        #[serde(default)]
        supersedes: Option<String>,
        /// Metadata, e.g. an entity's `name` and `kind`.
        #[serde(default)]
        metadata: Option<serde_json::Value>,
        /// Keys of entities this memory is about.
        #[serde(default)]
        about: Vec<String>,
        /// Keys that must be in the store's `similar` warnings.
        #[serde(default)]
        expect_similar: Vec<String>,
        /// Keys that must not be in them.
        #[serde(default)]
        expect_not_similar: Vec<String>,
    },
    /// Read a review queue (`duplicates`) and check which key pairs it lists.
    Review {
        at: String,
        #[serde(default = "default_db")]
        db: String,
        queue: String,
        #[serde(default)]
        group: Option<String>,
        /// Pairs that must be listed, in either order.
        #[serde(default)]
        expect: Vec<[String; 2]>,
        /// Pairs that must not be listed.
        #[serde(default)]
        absent: Vec<[String; 2]>,
    },
    /// Store a relation between two stored keys (`about` or structural).
    Relate {
        at: String,
        #[serde(default = "default_db")]
        db: String,
        subject: String,
        predicate: String,
        object: String,
    },
    /// Run `loci map seed` on inline snapshots. Each seeded entity's catalog key
    /// (`<source>:<key>`) becomes a fixture key for its head.
    Seed {
        at: String,
        #[serde(default = "default_db")]
        db: String,
        snapshots: Vec<serde_json::Value>,
    },
    /// Resolve anchors for a directory under the scratch root, with `[map.anchors]`
    /// prefixes relative to it, and compare with the expected keys in order.
    Anchors {
        at: String,
        #[serde(default = "default_db")]
        db: String,
        dir: String,
        anchors: std::collections::BTreeMap<String, Vec<String>>,
        expect: Vec<String>,
    },
    /// Forget a memory.
    Forget {
        at: String,
        #[serde(default = "default_db")]
        db: String,
        key: String,
        #[serde(default)]
        hard: bool,
    },
    /// Sync databases through a shared directory.
    Sync { at: String, dbs: Vec<String> },
    /// Run a query and score it.
    Query {
        at: String,
        #[serde(default = "default_db")]
        db: String,
        /// Label for the report; defaults to the query text.
        #[serde(default)]
        label: Option<String>,
        query: String,
        #[serde(default)]
        group: Option<String>,
        #[serde(default, rename = "type")]
        memory_type: Option<String>,
        #[serde(default)]
        include_superseded: bool,
        #[serde(default)]
        min_confidence: Option<f64>,
        /// Keys of entities to pull from (`recall_memory(about=...)`).
        #[serde(default)]
        about: Vec<String>,
        /// Keys expected in the top `k`, in no particular order.
        #[serde(default)]
        expect: Vec<Expect>,
    },
}

/// An expected key and its expected state.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Expect {
    pub key: String,
    #[serde(default)]
    pub state: ExpectedState,
}

/// Whether an expected memory should be current or superseded when returned.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpectedState {
    #[default]
    Current,
    Superseded,
}

// ── Report ───────────────────────────────────────────────────────────────────

/// Results of one fixture run.
#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct Report {
    pub fixture: String,
    pub k: usize,
    /// `fake` (the deterministic hashing embedder) or `real` (ONNX).
    pub embedder: String,
    /// The query relevance floor used.
    pub min_similarity: f64,
    pub metrics: Metrics,
    pub queries: Vec<QueryReport>,
    /// Stores that the dedup gate folded into an earlier memory: `key` now names the
    /// same memory as `into`.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub dedup_hits: Vec<DedupHit>,
    /// Anchor resolutions checked by `anchors` steps.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub anchor_checks: Vec<AnchorCheck>,
    /// `similar` warnings checked by stores with `expect_similar` / `expect_not_similar`.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub similar_checks: Vec<SimilarCheck>,
    /// Review queues checked by `review` steps.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub review_checks: Vec<ReviewCheck>,
    /// Wall-clock query latency, excluding query embedding. Reported, never compared.
    pub latency_ms: Latency,
}

/// One `anchors` step: expected and resolved keys, deepest first.
#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct AnchorCheck {
    pub dir: String,
    pub expected: Vec<String>,
    pub got: Vec<String>,
    pub ok: bool,
}

/// One store's `similar` warnings: the keys reported (with their `via`).
#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct SimilarCheck {
    pub key: String,
    pub got: Vec<String>,
    pub ok: bool,
}

/// One `review` step: the key pairs the queue listed (`a+b`, keys sorted).
#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct ReviewCheck {
    pub queue: String,
    pub got: Vec<String>,
    pub ok: bool,
}

/// Aggregate quality metrics. All deterministic for a given fixture and embedder.
#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct Metrics {
    pub answerable_queries: usize,
    pub unanswerable_queries: usize,
    /// Mean over answerable queries of (expected keys in the top k / expected keys).
    pub recall_at_k: f64,
    /// Mean over answerable queries of 1 / rank of the first expected key (0 if none).
    pub mrr: f64,
    /// Expected keys found in the state the fixture expects, over expected keys found.
    pub correct_state_rate: f64,
    /// Unanswerable queries that returned anything, over unanswerable queries.
    pub false_positive_rate: f64,
    /// Push, per answerable query: expected current keys pushed / expected current keys
    /// (pushes never include superseded memories), averaged.
    #[serde(default)]
    pub push_recall: f64,
    /// Push: pushed keys that were expected, over all keys pushed for answerable queries.
    #[serde(default)]
    pub push_precision: f64,
    /// Push: unanswerable queries that pushed anything, over unanswerable queries.
    #[serde(default)]
    pub push_false_positive_rate: f64,
    /// Sum of `token_estimate` over all queries.
    pub tokens_returned: usize,
}

/// A store folded into an existing memory by the dedup gate.
#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct DedupHit {
    pub key: String,
    pub into: String,
}

/// One query's outcome.
#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct QueryReport {
    pub label: String,
    pub returned: usize,
    /// Score of the top result, if any: for unanswerable queries, how confident the
    /// false positive was (a lower value is better abstention material).
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub top_score: Option<f64>,
    pub tokens: usize,
    /// Per expected key: its 1-based rank (absent if not returned) and actual state.
    pub expected: Vec<ExpectedReport>,
    /// Keys returned, in rank order (`?` for memories the fixture did not name).
    pub ranked_keys: Vec<String>,
    /// Keys a `loci hook prompt` push would inject for this query, as a prompt in a
    /// fresh session (`?` for unnamed memories).
    #[serde(default)]
    pub pushed_keys: Vec<String>,
}

/// One expected key's outcome.
#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct ExpectedReport {
    pub key: String,
    pub expected_state: ExpectedState,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub rank: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub state: Option<ExpectedState>,
}

/// Latency percentiles.
#[derive(Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Latency {
    pub p50: f64,
    pub p95: f64,
}

impl Report {
    /// The report without latency, for comparing against a checked-in baseline.
    pub fn deterministic(&self) -> serde_json::Value {
        let mut v = serde_json::to_value(self).unwrap_or_default();
        if let Some(o) = v.as_object_mut() {
            o.remove("latency_ms");
        }
        v
    }
}

// ── Fake embedder ────────────────────────────────────────────────────────────

/// Deterministic bag-of-words embedder: each lowercase alphanumeric token is hashed
/// (FNV-1a) to one of 384 dimensions with a sign, and the sum is L2-normalized. Texts
/// sharing words are similar; there is no semantics. Used by default so `loci eval`
/// runs in CI without the ONNX model.
pub struct HashEmbedder;

impl EmbeddingProvider for HashEmbedder {
    fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let mut v = vec![0.0f32; 384];
        for token in text
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| !t.is_empty())
        {
            let h = token
                .to_lowercase()
                .bytes()
                .fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
                    (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
                });
            let sign = if h & (1 << 63) == 0 { 1.0 } else { -1.0 };
            v[(h % 384) as usize] += sign;
        }
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if n == 0.0 {
            v[0] = 1.0;
        } else {
            v.iter_mut().for_each(|x| *x /= n);
        }
        Ok(v)
    }
}

// ── Runner ───────────────────────────────────────────────────────────────────

/// Load a fixture file.
pub fn load_fixture(path: &Path) -> Result<Fixture> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading fixture {}", path.display()))?;
    serde_json::from_str(&raw).with_context(|| format!("parsing fixture {}", path.display()))
}

/// Removes the scratch directory on drop.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scratch_dir() -> Result<Scratch> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "loci-eval-{}-{}-{}",
        std::process::id(),
        Utc::now().timestamp_nanos_opt().unwrap_or(0),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    crate::sync::files::create_private_dir(&dir)?;
    Ok(Scratch(dir))
}

fn parse_at(at: &str) -> Result<DateTime<Utc>> {
    Ok(DateTime::parse_from_rfc3339(at)
        .with_context(|| format!("invalid fixture time {at:?}"))?
        .with_timezone(&Utc))
}

/// Run a fixture. `embedder_name` is recorded in the report (`fake` or `real`).
pub fn run_fixture(
    fixture: &Fixture,
    embedder: &dyn EmbeddingProvider,
    embedder_name: &str,
) -> Result<Report> {
    if fixture.k == 0 || fixture.k > 20 {
        bail!("fixture k must be in [1, 20] (got {})", fixture.k);
    }
    let min_similarity = fixture
        .min_similarity
        .unwrap_or(crate::memory::search::DEFAULT_MIN_SIMILARITY);
    if !(min_similarity.is_finite() && (0.0..=1.0).contains(&min_similarity)) {
        bail!("min_similarity must be in [0, 1] (got {min_similarity})");
    }
    let mode = match fixture.group_visibility.as_deref() {
        None => crate::memory::visibility::Mode::Wall,
        Some(m) => crate::memory::visibility::Mode::parse(m)
            .ok_or_else(|| anyhow::anyhow!("group_visibility must be wall or rank (got {m:?})"))?,
    };
    if let Some(push) = &fixture.push {
        crate::config::LociConfig {
            push: push.clone(),
            ..Default::default()
        }
        .validate()
        .context("fixture push settings")?;
    }
    let visibility = |group: &str| {
        crate::memory::visibility::Visibility::new(group, mode, &fixture.isolated_groups)
    };
    let scratch = scratch_dir()?;
    let sync_dir = scratch.0.join("sync");
    let first = fixture
        .steps
        .first()
        .map(|s| parse_at(step_at(s)))
        .transpose()?
        .unwrap_or_default();
    let _pin = crate::clock::pin(first);

    let mut dbs: HashMap<String, rusqlite::Connection> = HashMap::new();
    let mut keys: HashMap<String, String> = HashMap::new();
    let mut keys_traced: std::collections::HashSet<String> = Default::default();
    // Keys in store order: when a dedup hit maps two keys to one ID, the first key
    // names it in reports, independent of HashMap order.
    let mut key_order: Vec<(String, String)> = Vec::new();
    let mut dedup_hits = Vec::new();
    let mut anchor_checks = Vec::new();
    let mut similar_checks = Vec::new();
    let mut review_checks = Vec::new();
    let mut previous_at: Option<DateTime<Utc>> = None;
    let mut queries = Vec::new();
    let mut latencies = Vec::new();
    let mut embed = |text: &str| embedder.embed(text);

    for step in &fixture.steps {
        let at = parse_at(step_at(step))?;
        if previous_at.is_some_and(|p| at < p) {
            bail!(
                "fixture steps must be in time order: {} comes after a later step",
                step_at(step)
            );
        }
        previous_at = Some(at);
        crate::clock::set(at);
        match step {
            Step::Store {
                db,
                key,
                content,
                memory_type,
                group,
                scope,
                confidence,
                supersedes,
                metadata,
                about,
                expect_similar,
                expect_not_similar,
                ..
            } => {
                let conn = open(&mut dbs, &scratch.0, db)?;
                let t: MemoryType = memory_type.parse().map_err(anyhow::Error::msg)?;
                let group_name = group.as_deref().unwrap_or("default");
                let vis = visibility(group_name);
                let about = about
                    .iter()
                    .map(|k| id_of(&keys, k))
                    .collect::<Result<Vec<_>>>()?;
                let scope = match scope {
                    Some(s) => s.parse::<Scope>().map_err(anyhow::Error::msg)?,
                    None => t.default_scope(),
                };
                let supersedes = supersedes.as_ref().map(|k| id_of(&keys, k)).transpose()?;
                let embedding = embed(content)?;
                let mut new = crate::memory::store::NewMemory::new(
                    content,
                    t,
                    scope,
                    Some(group_name),
                    confidence.unwrap_or(1.0),
                    metadata.as_ref(),
                );
                new.supersedes = supersedes.as_deref();
                new.dedup_filter = crate::memory::store::DedupFilter::Visible(&vis);
                new.visibility = Some(&vis);
                let retrieval = crate::config::RetrievalConfig::default();
                new.similar_threshold = Some(retrieval.similar_threshold);
                new.similar_lexical = Some(retrieval.similar_lexical_score);
                let (r, _) = crate::memory::store::store_with_links(
                    conn,
                    &new,
                    &embedding,
                    Some(crate::config::RetrievalConfig::default().dedup_threshold),
                    &about,
                    &vis,
                )
                .with_context(|| format!("store {key}"))?;
                if r.deduplicated
                    && let Some((into, _)) = key_order.iter().find(|(_, id)| *id == r.id)
                {
                    dedup_hits.push(DedupHit {
                        key: key.clone(),
                        into: into.clone(),
                    });
                }
                if !expect_similar.is_empty() || !expect_not_similar.is_empty() {
                    let found: Vec<String> = r
                        .similar
                        .iter()
                        .map(|m| key_name(&key_order, &m.id))
                        .collect();
                    similar_checks.push(SimilarCheck {
                        key: key.clone(),
                        ok: expect_similar.iter().all(|k| found.contains(k))
                            && !expect_not_similar.iter().any(|k| found.contains(k)),
                        got: r
                            .similar
                            .iter()
                            .zip(&found)
                            .map(|(m, k)| format!("{k} ({})", m.via))
                            .collect(),
                    });
                }
                keys.insert(key.clone(), r.id.clone());
                key_order.push((key.clone(), r.id));
            }
            Step::Relate {
                db,
                subject,
                predicate,
                object,
                ..
            } => {
                let conn = open(&mut dbs, &scratch.0, db)?;
                let spec = crate::memory::relations::RelationSpec {
                    subject_id: id_of(&keys, subject)?,
                    predicate: predicate.clone(),
                    object_id: id_of(&keys, object)?,
                };
                crate::memory::relations::store_relations(conn, &[spec], &visibility("default"))
                    .with_context(|| format!("relate {subject} {predicate} {object}"))?;
            }
            Step::Seed { db, snapshots, .. } => {
                let conn = open(&mut dbs, &scratch.0, db)?;
                let snaps: Vec<crate::memory::seed::Snapshot> = snapshots
                    .iter()
                    .map(|s| serde_json::from_value(s.clone()))
                    .collect::<Result<_, _>>()?;
                let embed_one = |t: &str| embedder.embed(t);
                let today = crate::clock::now().format("%Y-%m-%d").to_string();
                crate::memory::seed::seed(
                    conn,
                    &snaps,
                    &embed_one,
                    &fixture.isolated_groups,
                    &today,
                    false,
                )?;
                for s in &snaps {
                    for e in &s.entities {
                        let k = format!("{}:{}", s.source, e.key);
                        if let Some(h) = crate::memory::entities::key_heads(conn, &k)?
                            .into_iter()
                            .next()
                        {
                            keys.insert(k.clone(), h.clone());
                            key_order.push((k, h));
                        }
                    }
                }
            }
            Step::Anchors {
                db,
                dir,
                anchors,
                expect,
                ..
            } => {
                // Fixture paths stay inside the scratch tree.
                for p in std::iter::once(dir).chain(anchors.keys()) {
                    let path = Path::new(p);
                    if path.is_absolute()
                        || path
                            .components()
                            .any(|c| !matches!(c, std::path::Component::Normal(_)))
                    {
                        bail!("anchors: {p:?} must be a relative path without . or ..");
                    }
                }
                let conn = open(&mut dbs, &scratch.0, db)?;
                let root = scratch.0.join("tree");
                let target = root.join(dir);
                std::fs::create_dir_all(&target)?;
                let map: std::collections::BTreeMap<String, Vec<String>> = anchors
                    .iter()
                    .map(|(p, hs)| {
                        let hs = hs
                            .iter()
                            .map(|h| keys.get(h).cloned().unwrap_or_else(|| h.clone()))
                            .collect();
                        (root.join(p).display().to_string(), hs)
                    })
                    .collect();
                let cfg = crate::memory::map::AnchorConfig {
                    anchors: &map,
                    from_git: false,
                };
                let ids = crate::memory::map::anchors(conn, &cfg, &target, &visibility("default"))?;
                let got: Vec<String> = ids
                    .iter()
                    .map(|id| {
                        key_order
                            .iter()
                            .find(|(_, v)| v == id)
                            .map_or_else(|| id.clone(), |(k, _)| k.clone())
                    })
                    .collect();
                anchor_checks.push(AnchorCheck {
                    dir: dir.clone(),
                    ok: &got == expect,
                    expected: expect.clone(),
                    got,
                });
            }
            Step::Review {
                db,
                queue,
                group,
                expect,
                absent,
                ..
            } => {
                if queue != "duplicates" {
                    bail!("review steps check only the duplicates queue (got {queue:?})");
                }
                let conn = open(&mut dbs, &scratch.0, db)?;
                let vis = visibility(group.as_deref().unwrap_or("default"));
                let items = crate::memory::review::queue_items(
                    conn,
                    queue,
                    &vis,
                    &crate::memory::review::ReviewConfig::default(),
                )?;
                let pair = |a: &str, b: &str| {
                    let (a, b) = if a <= b { (a, b) } else { (b, a) };
                    format!("{a}+{b}")
                };
                let got: Vec<String> = items
                    .iter()
                    .map(|i| {
                        pair(
                            &key_name(&key_order, &i.id),
                            &key_name(&key_order, i.details["other"].as_str().unwrap_or("")),
                        )
                    })
                    .collect();
                review_checks.push(ReviewCheck {
                    queue: queue.clone(),
                    ok: expect.iter().all(|[a, b]| got.contains(&pair(a, b)))
                        && !absent.iter().any(|[a, b]| got.contains(&pair(a, b))),
                    got,
                });
            }
            Step::Forget { db, key, hard, .. } => {
                let conn = open(&mut dbs, &scratch.0, db)?;
                let id = id_of(&keys, key)?;
                crate::memory::forget::forget_memory(conn, &id, None, *hard)
                    .with_context(|| format!("forget {key}"))?;
            }
            Step::Sync { dbs: names, .. } => {
                for _ in 0..2 {
                    for name in names {
                        let conn = open(&mut dbs, &scratch.0, name)?;
                        crate::sync::run_sync(conn, &sync_dir, &mut embed)?;
                    }
                }
            }
            Step::Query {
                db,
                label,
                query,
                group,
                memory_type,
                include_superseded,
                min_confidence,
                about,
                expect,
                ..
            } => {
                let conn = open(&mut dbs, &scratch.0, db)?;
                let vis = visibility(group.as_deref().unwrap_or("default"));
                let about_ids = if about.is_empty() {
                    None
                } else {
                    let handles = about
                        .iter()
                        .map(|k| id_of(&keys, k))
                        .collect::<Result<Vec<_>>>()?;
                    Some(crate::memory::search::linked_set(
                        conn,
                        &handles,
                        &vis,
                        *include_superseded,
                    )?)
                };
                let filter = SearchFilter {
                    memory_type: memory_type
                        .as_deref()
                        .map(|t| t.parse::<MemoryType>().map_err(anyhow::Error::msg))
                        .transpose()?,
                    scope: None,
                    group: group.clone().unwrap_or_else(|| "default".into()),
                    min_confidence: min_confidence.unwrap_or(0.1),
                    include_superseded: *include_superseded,
                    expand_relations: false,
                    meta: Default::default(),
                    visibility: Some(vis),
                    about: about_ids,
                };
                let config = SearchConfig {
                    max_results: fixture.k,
                    track_access: false,
                    min_similarity,
                    ..SearchConfig::default()
                };
                let embedding = embed(query)?;
                let started = std::time::Instant::now();
                let r = recall_by_query_at(conn, &embedding, query, &filter, &config, at)?;
                latencies.push(started.elapsed().as_secs_f64() * 1000.0);
                let mut by_id: HashMap<&str, &str> = HashMap::new();
                for (k, id) in &key_order {
                    by_id.entry(id.as_str()).or_insert(k.as_str());
                }
                let ranked_keys = r
                    .results
                    .iter()
                    .map(|x| by_id.get(x.id.as_str()).unwrap_or(&"?").to_string())
                    .collect();
                let push_cfg = crate::memory::push::PushConfig {
                    group_visibility: mode,
                    isolated_groups: fixture.isolated_groups.clone(),
                    ..fixture
                        .push
                        .as_ref()
                        .map(|p| p.config())
                        .unwrap_or_default()
                };
                if std::env::var_os("LOCI_PUSH_DEBUG").is_some() {
                    for (k, id) in &keys {
                        if keys_traced.insert(k.clone()) {
                            eprintln!("push-key\t{id}\t{k}");
                        }
                    }
                    eprintln!("push-query\t{}", label.as_deref().unwrap_or(query));
                }
                let gate = if push_cfg.mode == crate::memory::push::PushMode::Fused {
                    Some(crate::memory::fused::gate(
                        conn,
                        query,
                        &filter.group,
                        &push_cfg,
                    )?)
                } else {
                    None
                };
                let push = match gate {
                    Some(None) => crate::memory::push::Push::default(),
                    terms => {
                        let mut prepared =
                            crate::memory::push::prepare(query, Some(embedder), &push_cfg);
                        prepared.fused = terms.flatten();
                        crate::memory::push::prompt_push(
                            conn,
                            &prepared,
                            "eval",
                            &filter.group,
                            &SearchConfig::default(),
                            &push_cfg,
                        )?
                    }
                };
                let pushed_keys = push
                    .ids
                    .iter()
                    .map(|id| by_id.get(id.as_str()).unwrap_or(&"?").to_string())
                    .collect();
                let expected = expect
                    .iter()
                    .map(|e| {
                        let id = id_of(&keys, &e.key)?;
                        let hit = r.results.iter().position(|x| x.id == id);
                        Ok(ExpectedReport {
                            key: e.key.clone(),
                            expected_state: e.state,
                            rank: hit.map(|i| i + 1),
                            state: hit.map(|i| {
                                if r.results[i].superseded_by.is_some() {
                                    ExpectedState::Superseded
                                } else {
                                    ExpectedState::Current
                                }
                            }),
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                queries.push(QueryReport {
                    label: label.clone().unwrap_or_else(|| query.clone()),
                    returned: r.results.len(),
                    top_score: r.results.first().map(|x| x.score),
                    tokens: r.token_estimate,
                    expected,
                    ranked_keys,
                    pushed_keys,
                });
            }
        }
    }
    drop(dbs);

    Ok(Report {
        fixture: fixture.name.clone(),
        k: fixture.k,
        embedder: embedder_name.to_string(),
        min_similarity,
        metrics: metrics(&queries),
        queries,
        dedup_hits,
        anchor_checks,
        similar_checks,
        review_checks,
        latency_ms: latency(&mut latencies),
    })
}

/// The fixture key naming `id` (the first stored), or `?`.
fn key_name(key_order: &[(String, String)], id: &str) -> String {
    key_order
        .iter()
        .find(|(_, v)| v == id)
        .map_or_else(|| "?".to_string(), |(k, _)| k.clone())
}

fn step_at(s: &Step) -> &str {
    match s {
        Step::Store { at, .. }
        | Step::Relate { at, .. }
        | Step::Seed { at, .. }
        | Step::Anchors { at, .. }
        | Step::Review { at, .. }
        | Step::Forget { at, .. }
        | Step::Sync { at, .. }
        | Step::Query { at, .. } => at,
    }
}

fn open<'a>(
    dbs: &'a mut HashMap<String, rusqlite::Connection>,
    dir: &Path,
    name: &str,
) -> Result<&'a mut rusqlite::Connection> {
    if !dbs.contains_key(name) {
        if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric()) {
            bail!("fixture database names must be alphanumeric (got {name:?})");
        }
        let conn = crate::db::open_database(dir.join(format!("{name}.db")))?;
        dbs.insert(name.to_string(), conn);
    }
    Ok(dbs.get_mut(name).expect("inserted above"))
}

fn id_of(keys: &HashMap<String, String>, key: &str) -> Result<String> {
    keys.get(key)
        .cloned()
        .with_context(|| format!("fixture key {key:?} used before it was stored"))
}

fn metrics(queries: &[QueryReport]) -> Metrics {
    let (answerable, unanswerable): (Vec<_>, Vec<_>) =
        queries.iter().partition(|q| !q.expected.is_empty());
    let mean = |xs: Vec<f64>| {
        if xs.is_empty() {
            0.0
        } else {
            xs.iter().sum::<f64>() / xs.len() as f64
        }
    };
    let recall = mean(
        answerable
            .iter()
            .map(|q| {
                let found = q.expected.iter().filter(|e| e.rank.is_some()).count();
                found as f64 / q.expected.len() as f64
            })
            .collect(),
    );
    let mrr = mean(
        answerable
            .iter()
            .map(|q| {
                q.expected
                    .iter()
                    .filter_map(|e| e.rank)
                    .min()
                    .map_or(0.0, |r| 1.0 / r as f64)
            })
            .collect(),
    );
    let found: Vec<&ExpectedReport> = answerable
        .iter()
        .flat_map(|q| q.expected.iter())
        .filter(|e| e.rank.is_some())
        .collect();
    let correct = found
        .iter()
        .filter(|e| e.state == Some(e.expected_state))
        .count();
    let fp = unanswerable.iter().filter(|q| q.returned > 0).count();
    let current = |q: &QueryReport| -> Vec<String> {
        q.expected
            .iter()
            .filter(|e| e.expected_state == ExpectedState::Current)
            .map(|e| e.key.clone())
            .collect()
    };
    let push_recall = mean(
        answerable
            .iter()
            .filter(|q| !current(q).is_empty())
            .map(|q| {
                let want = current(q);
                let hit = want.iter().filter(|k| q.pushed_keys.contains(k)).count();
                hit as f64 / want.len() as f64
            })
            .collect(),
    );
    let (pushed, relevant) = answerable.iter().fold((0usize, 0usize), |(p, r), q| {
        let want: Vec<String> = q.expected.iter().map(|e| e.key.clone()).collect();
        (
            p + q.pushed_keys.len(),
            r + q.pushed_keys.iter().filter(|k| want.contains(k)).count(),
        )
    });
    let push_fp = unanswerable
        .iter()
        .filter(|q| !q.pushed_keys.is_empty())
        .count();
    Metrics {
        answerable_queries: answerable.len(),
        unanswerable_queries: unanswerable.len(),
        recall_at_k: recall,
        mrr,
        correct_state_rate: if found.is_empty() {
            0.0
        } else {
            correct as f64 / found.len() as f64
        },
        false_positive_rate: if unanswerable.is_empty() {
            0.0
        } else {
            fp as f64 / unanswerable.len() as f64
        },
        tokens_returned: queries.iter().map(|q| q.tokens).sum(),
        push_recall,
        push_precision: if pushed == 0 {
            0.0
        } else {
            relevant as f64 / pushed as f64
        },
        push_false_positive_rate: if unanswerable.is_empty() {
            0.0
        } else {
            push_fp as f64 / unanswerable.len() as f64
        },
    }
}

fn latency(ms: &mut [f64]) -> Latency {
    if ms.is_empty() {
        return Latency::default();
    }
    ms.sort_by(f64::total_cmp);
    let pick = |p: f64| ms[((ms.len() - 1) as f64 * p).round() as usize];
    Latency {
        p50: pick(0.5),
        p95: pick(0.95),
    }
}

/// Render a report as plain text.
pub fn format_report(r: &Report) -> String {
    use std::fmt::Write;
    let m = &r.metrics;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Fixture {} ({} embedder, k = {}, min similarity {})",
        r.fixture, r.embedder, r.k, r.min_similarity
    );
    let _ = writeln!(
        out,
        "  Recall@{}: {:.3}   MRR: {:.3}   correct state: {:.3}   false positives: {:.3}",
        r.k, m.recall_at_k, m.mrr, m.correct_state_rate, m.false_positive_rate
    );
    let _ = writeln!(
        out,
        "  {} answerable, {} unanswerable queries; {} tokens returned; latency p50 {:.2} ms, p95 {:.2} ms",
        m.answerable_queries,
        m.unanswerable_queries,
        m.tokens_returned,
        r.latency_ms.p50,
        r.latency_ms.p95
    );
    let _ = writeln!(
        out,
        "  push (as a prompt hook): recall {:.3}   precision {:.3}   false positives {:.3}",
        m.push_recall, m.push_precision, m.push_false_positive_rate
    );
    for q in &r.queries {
        let marks: Vec<String> = q
            .expected
            .iter()
            .map(|e| match (e.rank, e.state) {
                (Some(rank), Some(s)) if s == e.expected_state => format!("{}@{rank}", e.key),
                (Some(rank), _) => format!("{}@{rank} (wrong state)", e.key),
                (None, _) => format!("{} missing", e.key),
            })
            .collect();
        let detail = if marks.is_empty() {
            match q.top_score {
                Some(s) => format!("unanswerable, {} returned (top score {s:.4})", q.returned),
                None => "unanswerable, nothing returned".to_string(),
            }
        } else {
            marks.join(", ")
        };
        let _ = writeln!(out, "  - {}: {detail}", q.label);
    }
    for c in &r.similar_checks {
        let _ = writeln!(
            out,
            "  similar on {}: [{}] {}",
            c.key,
            c.got.join(", "),
            if c.ok { "ok" } else { "FAILED" }
        );
    }
    for c in &r.review_checks {
        let _ = writeln!(
            out,
            "  {} queue: [{}] {}",
            c.queue,
            c.got.join(", "),
            if c.ok { "ok" } else { "FAILED" }
        );
    }
    out
}
