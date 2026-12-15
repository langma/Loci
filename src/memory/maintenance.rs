//! Memory lifecycle management — decay, compaction, promotion, and cleanup.
//!
//! - [`compact_episodic`]: Group old episodic memories by week into summaries
//! - [`promote_episodic_to_semantic`]: Cluster similar episodics into semantic knowledge
//! - [`cleanup_stale`]: Remove memories whose *effective* (wall-clock decayed)
//!   confidence is below the floor and that haven't been touched locally for a while
//!
//! Decay itself is not a maintenance pass any more: see [`super::decay`].

use anyhow::Result;
use rusqlite::{Connection, params};
use serde::Serialize;
use std::collections::HashSet;

use super::store::write_audit_log;
use crate::config::MaintenanceConfig;
use crate::embedding::EmbeddingProvider;

// ── Result types ─────────────────────────────────────────────────────────────

/// Result of episodic compaction.
#[derive(Debug, Serialize)]
pub struct CompactResult {
    /// Number of (source_group, week) groups that met the size threshold.
    pub groups_compacted: usize,
    /// Total number of individual episodic memories rolled up.
    pub memories_compacted: usize,
    /// Number of new summary memories created.
    pub summaries_created: usize,
    /// Groups skipped because an original stopped being active after it was selected
    /// (forgotten or superseded concurrently). They are retried on the next run.
    pub groups_skipped: usize,
}

/// Result of episodic-to-semantic promotion.
#[derive(Debug, Serialize)]
pub struct PromoteResult {
    /// Number of similarity clusters found above the threshold.
    pub clusters_found: usize,
    /// Number of new semantic memories created from clusters.
    pub semantics_created: usize,
}

/// Result of stale memory cleanup.
#[derive(Debug, Serialize)]
pub struct CleanupResult {
    /// Memories that matched the staleness criteria.
    pub candidates: Vec<CleanupCandidate>,
    /// Number of memories actually deleted (0 in dry-run mode).
    pub deleted: usize,
    /// `true` if this was a dry run (no deletions performed).
    pub dry_run: bool,
    /// IDs of old rows that were skipped because their timestamps don't parse. They are
    /// never deleted: an unreadable age is not evidence of staleness.
    pub skipped_invalid_timestamps: Vec<String>,
}

/// A memory identified as a candidate for cleanup.
#[derive(Debug, Serialize)]
pub struct CleanupCandidate {
    /// Memory UUID.
    pub id: String,
    /// Memory type.
    #[serde(rename = "type")]
    pub memory_type: String,
    /// Stored (base) confidence.
    pub confidence: f64,
    /// Effective confidence after wall-clock decay (below the cleanup floor).
    pub effective_confidence: f64,
    /// Truncated content preview (up to 80 chars).
    pub content_preview: String,
    /// Last local touch (recall, dedup hit or arrival), or `None` if never touched.
    pub last_accessed: Option<String>,
    /// ISO 8601 creation timestamp.
    pub created_at: String,
}

// ── Internal helpers ─────────────────────────────────────────────────────────

/// Row for an episodic memory eligible for compaction.
struct EpisodicRow {
    id: String,
    content: String,
    source_group: Option<String>,
    scope: String,
    /// ISO year-week string like "2026-W08"
    week_key: String,
}

/// Re-export the shared cosine-to-L2 conversion.
fn cosine_threshold_to_l2(cosine_threshold: f64) -> f64 {
    super::cosine_threshold_to_l2(cosine_threshold)
}

/// Truncate content to max_chars, appending "..." if truncated.
fn truncate(content: &str, max_chars: usize) -> String {
    if content.len() <= max_chars {
        content.to_string()
    } else {
        let end = content
            .char_indices()
            .take_while(|(i, _)| *i < max_chars)
            .last()
            .map(|(i, c)| i + c.len_utf8())
            .unwrap_or(max_chars);
        format!("{}...", &content[..end])
    }
}

// ── Episodic Compaction ──────────────────────────────────────────────────────

/// One (source_group, week) group that compaction would roll up.
#[derive(Debug, Clone, Serialize)]
pub struct CompactionGroup {
    /// Source group of the members (`None` for ungrouped memories).
    pub source_group: Option<String>,
    /// Year-week key, e.g. `"2026-W08"`.
    pub week: String,
    /// The originals that would be superseded, oldest first.
    pub member_ids: Vec<String>,
    /// Content of the summary memory that would be created.
    pub summary: String,
    /// Scope of the summary (taken from the first member).
    #[serde(skip)]
    scope: String,
}

/// Read-only: the groups compaction would roll up now, ordered by source group
/// (ungrouped first), then week. Shared by [`compact_episodic`] and the dry run.
pub fn select_compaction_groups(
    conn: &Connection,
    config: &MaintenanceConfig,
) -> Result<Vec<CompactionGroup>> {
    let cutoff = crate::clock::now() - chrono::Duration::days(config.compaction_age_days as i64);
    let rows: Vec<EpisodicRow> = {
        let mut stmt = conn.prepare(COMPACTION_CANDIDATES_SQL)?;
        stmt.query_map(params![cutoff.to_rfc3339()], |row| {
            Ok(EpisodicRow {
                id: row.get(0)?,
                content: row.get(1)?,
                source_group: row.get(2)?,
                scope: row.get(3)?,
                week_key: row.get(4)?,
            })
        })?
        .collect::<Result<Vec<_>, _>>()?
    };

    // Rows arrive sorted by (source_group, week, created_at, id), so consecutive rows
    // with the same key form a group and the output order is stable.
    let mut groups: Vec<CompactionGroup> = Vec::new();
    let mut members: Vec<EpisodicRow> = Vec::new();
    let mut flush = |members: &mut Vec<EpisodicRow>| {
        if members.len() >= config.compaction_min_group_size {
            let combined = members
                .iter()
                .map(|m| m.content.as_str())
                .collect::<Vec<_>>()
                .join("\n---\n");
            groups.push(CompactionGroup {
                source_group: members[0].source_group.clone(),
                week: members[0].week_key.clone(),
                member_ids: members.iter().map(|m| m.id.clone()).collect(),
                summary: truncate(&combined, 4000),
                scope: members[0].scope.clone(),
            });
        }
        members.clear();
    };
    for row in rows {
        if let Some(last) = members.last()
            && (last.source_group != row.source_group || last.week_key != row.week_key)
        {
            flush(&mut members);
        }
        members.push(row);
    }
    flush(&mut members);
    Ok(groups)
}

const COMPACTION_CANDIDATES_SQL: &str = "SELECT id, content, source_group, scope, \
     strftime('%Y-W%W', created_at) as week_key \
     FROM memories \
     WHERE type = 'episodic' \
       AND superseded_by IS NULL \
       AND created_at < ?1 \
     ORDER BY source_group, week_key, created_at, id";

/// Compact old episodic memories by grouping them by week + source_group,
/// concatenating their content, and creating a summary memory.
///
/// Originals are superseded by the new summary. Groups are selected afresh on every
/// run (never taken from an earlier preview).
pub fn compact_episodic(
    conn: &mut Connection,
    embedding_provider: &dyn EmbeddingProvider,
    config: &MaintenanceConfig,
) -> Result<CompactResult> {
    let groups = select_compaction_groups(conn, config)?;
    let mut result = CompactResult {
        groups_compacted: 0,
        memories_compacted: 0,
        summaries_created: 0,
        groups_skipped: 0,
    };

    for g in &groups {
        let embedding = embedding_provider.embed(&g.summary)?;
        let scope = match g.scope.as_str() {
            "group" => crate::memory::types::Scope::Group,
            _ => crate::memory::types::Scope::Global,
        };
        let metadata = serde_json::json!({"summary": true});

        // Store the summary and supersede every original in one transaction. Dedup is
        // off: the summary must be a new memory. With dedup on, a summary that embeds
        // like one of its members (a long first member fills the whole 256-token
        // window) matched that member, which then superseded itself.
        let tx = conn.transaction()?;
        // Rows were selected before this transaction; if one has since been forgotten or
        // superseded (by the MCP server or a sync), skip this group and keep going.
        if let Some(stale) = g
            .member_ids
            .iter()
            .find(|id| super::store::validate_supersede_target(&tx, id).is_err())
        {
            tracing::warn!(
                memory_id = %stale,
                "compaction: original is no longer active; skipping its group"
            );
            result.groups_skipped += 1;
            continue;
        }
        let new = super::store::NewMemory::new(
            &g.summary,
            crate::memory::types::MemoryType::Episodic,
            scope,
            g.source_group.as_deref(),
            1.0,
            Some(&metadata),
        );
        let store_result = super::store::store_new_memory_tx(&tx, &new, &embedding, None)?;
        let now = crate::clock::now().to_rfc3339();
        for member in &g.member_ids {
            // Same rule as any local supersession: the original must still be active.
            super::store::set_superseded(&tx, member, &store_result.id)?;
            tx.execute(
                "UPDATE memories SET updated_at = ?1 WHERE id = ?2",
                params![now, member],
            )?;
            crate::sync::log::emit(
                &tx,
                crate::sync::ops::Op::MemorySupersede {
                    old_id: member.clone(),
                    new_id: store_result.id.clone(),
                },
            )?;
        }
        let members: Vec<&str> = g.member_ids.iter().map(String::as_str).collect();
        super::relations::carry(&tx, &members, &store_result.id)?;
        write_audit_log(
            &tx,
            "compact",
            &store_result.id,
            Some(&serde_json::json!({
                "source_count": g.member_ids.len(),
                "summary_id": store_result.id,
            })),
        )?;
        tx.commit()?;

        result.groups_compacted += 1;
        result.memories_compacted += g.member_ids.len();
        result.summaries_created += 1;
    }

    Ok(result)
}

// ── Episodic-to-Semantic Promotion ───────────────────────────────────────────

/// One cluster of similar episodic memories that promotion would turn into a
/// semantic memory.
#[derive(Debug, Clone, Serialize)]
pub struct PromotionCluster {
    /// Cluster members, nearest to the seed first.
    pub member_ids: Vec<String>,
    /// The members' shared `source_group`.
    pub source_group: Option<String>,
    /// Scope of the promoted memory: `group` if any member is group-scoped.
    pub scope: crate::memory::types::Scope,
    /// The member whose content would be copied (the most accessed).
    pub source_id: String,
    /// The content that would be stored.
    pub content: String,
}

/// Read-only: the clusters promotion would act on now. Candidates are visited in ID
/// order (time order, for UUID v7) and each memory joins at most one cluster, so the
/// result is stable. Shared by [`promote_episodic_to_semantic`] and the dry run.
pub fn select_promotion_clusters(
    conn: &Connection,
    config: &MaintenanceConfig,
) -> Result<Vec<PromotionCluster>> {
    struct EpisodicCandidate {
        id: String,
        content: String,
        access_count: u32,
        embedding: Vec<f32>,
        source_group: Option<String>,
        scope: String,
    }

    let candidates: Vec<EpisodicCandidate> = {
        let mut stmt = conn.prepare(PROMOTION_CANDIDATES_SQL)?;
        stmt.query_map([], |row| {
            let embedding_bytes: Vec<u8> = row.get(3)?;
            Ok(EpisodicCandidate {
                id: row.get(0)?,
                content: row.get(1)?,
                access_count: row.get(2)?,
                embedding: bytes_to_embedding(&embedding_bytes),
                source_group: row.get(4)?,
                scope: row.get(5)?,
            })
        })?
        .collect::<Result<Vec<_>, _>>()?
    };

    let max_distance = cosine_threshold_to_l2(config.promotion_similarity);
    let mut knn_stmt = conn.prepare(
        "SELECT id, distance FROM memories_vec \
         WHERE embedding MATCH ?1 ORDER BY distance LIMIT 50",
    )?;
    let mut eligible_stmt = conn.prepare(
        "SELECT type = 'episodic' AND superseded_by IS NULL AND source_group IS ?2 \
         FROM memories WHERE id = ?1",
    )?;
    let mut processed: HashSet<String> = HashSet::new();
    let mut clusters = Vec::new();

    for candidate in &candidates {
        if processed.contains(&candidate.id) {
            continue;
        }
        let embedding_bytes = super::embedding_to_bytes(&candidate.embedding);
        let neighbors: Vec<(String, f64)> = knn_stmt
            .query_map(params![embedding_bytes], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, f64>(1)?))
            })?
            .collect::<Result<Vec<_>, _>>()?;

        let mut eligible_ids: Vec<String> = Vec::new();
        for (neighbor_id, distance) in &neighbors {
            if *distance > max_distance {
                break;
            }
            if processed.contains(neighbor_id) {
                continue;
            }
            let is_eligible: bool = eligible_stmt
                .query_row(params![neighbor_id, candidate.source_group], |row| {
                    row.get(0)
                })
                .unwrap_or(false);
            if is_eligible {
                eligible_ids.push(neighbor_id.clone());
            }
        }
        if eligible_ids.len() < config.promotion_threshold {
            continue;
        }

        // The most-accessed member's content is the distilled fact (first on ties).
        let best = candidates
            .iter()
            .filter(|c| eligible_ids.contains(&c.id))
            .fold(None::<&EpisodicCandidate>, |acc, c| match acc {
                Some(a) if a.access_count >= c.access_count => Some(a),
                _ => Some(c),
            })
            .unwrap_or(candidate);
        processed.extend(eligible_ids.iter().cloned());
        let scope = if candidates
            .iter()
            .any(|c| eligible_ids.contains(&c.id) && c.scope == "group")
        {
            crate::memory::types::Scope::Group
        } else {
            crate::memory::types::Scope::Global
        };
        clusters.push(PromotionCluster {
            source_group: candidate.source_group.clone(),
            scope,
            member_ids: eligible_ids,
            source_id: best.id.clone(),
            content: best.content.clone(),
        });
    }
    Ok(clusters)
}

const PROMOTION_CANDIDATES_SQL: &str = "SELECT m.id, m.content, m.access_count, v.embedding, \
     m.source_group, m.scope \
     FROM memories m \
     JOIN memories_vec v ON m.id = v.id \
     WHERE m.type = 'episodic' AND m.superseded_by IS NULL \
     ORDER BY m.id";

/// Find clusters of similar episodic memories and promote them to semantic.
///
/// Episodic memories with cosine similarity > promotion_similarity that appear
/// in clusters of >= promotion_threshold are distilled into a semantic memory.
/// The episodic sources are NOT superseded (they retain event context). Clusters are
/// selected afresh on every run.
pub fn promote_episodic_to_semantic(
    conn: &mut Connection,
    embedding_provider: &dyn EmbeddingProvider,
    config: &MaintenanceConfig,
) -> Result<PromoteResult> {
    let clusters = select_promotion_clusters(conn, config)?;
    let mut result = PromoteResult {
        clusters_found: clusters.len(),
        semantics_created: 0,
    };
    for cluster in &clusters {
        let embedding = embedding_provider.embed(&cluster.content)?;
        // Stays in the cluster's group; dedup only into the same group and scope.
        let meta = serde_json::json!({"promoted_from": "episodic"});
        let mut new = super::store::NewMemory::new(
            &cluster.content,
            crate::memory::types::MemoryType::Semantic,
            cluster.scope,
            cluster.source_group.as_deref(),
            1.0,
            Some(&meta),
        );
        new.dedup_filter = super::store::DedupFilter::SameGroup {
            group: cluster.source_group.as_deref(),
            scope: cluster.scope,
        };
        let store_result = super::store::store_new_memory(
            conn,
            &new,
            &embedding,
            Some(config.promotion_similarity),
        )?;
        if !store_result.deduplicated {
            write_audit_log(
                conn,
                "compact",
                &store_result.id,
                Some(&serde_json::json!({
                    "action": "promote",
                    "source_count": cluster.member_ids.len(),
                    "semantic_id": store_result.id,
                })),
            )?;
            result.semantics_created += 1;
        }
    }
    Ok(result)
}

// ── Consolidation candidates ─────────────────────────────────────────────────

/// A bundle of related memories an agent could consolidate.
#[derive(Debug, Clone, Serialize)]
pub struct CandidateBundle {
    /// `compaction` (an old episodic week) or `promotion` (a recurring cluster).
    pub kind: &'static str,
    /// Source group (compaction bundles).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_group: Option<String>,
    /// Week key (compaction bundles).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub week: Option<String>,
    /// Suggested type for the consolidated memory.
    pub suggested_type: &'static str,
    /// The members, in selection order.
    pub sources: Vec<CandidateSource>,
}

/// One member of a candidate bundle.
#[derive(Debug, Clone, Serialize)]
pub struct CandidateSource {
    pub id: String,
    pub content: String,
    pub scope: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_group: Option<String>,
}

/// The same selection `loci compact` uses, as bundles with full member content,
/// scope and group. Read-only. A promotion cluster can mix group-scoped members of
/// several groups; `consolidate_memories` only accepts sources visible to one group,
/// so split such a bundle by `source_group` (global members fit any group).
pub fn candidate_bundles(
    conn: &Connection,
    config: &MaintenanceConfig,
) -> Result<Vec<CandidateBundle>> {
    let sources = |ids: &[String]| -> Result<Vec<CandidateSource>> {
        ids.iter()
            .map(|id| {
                Ok(conn.query_row(
                    "SELECT content, scope, source_group FROM memories WHERE id = ?1",
                    [id],
                    |r| {
                        Ok(CandidateSource {
                            id: id.clone(),
                            content: r.get(0)?,
                            scope: r.get(1)?,
                            source_group: r.get(2)?,
                        })
                    },
                )?)
            })
            .collect()
    };
    let mut out = Vec::new();
    for g in select_compaction_groups(conn, config)? {
        out.push(CandidateBundle {
            kind: "compaction",
            source_group: g.source_group.clone(),
            week: Some(g.week.clone()),
            suggested_type: "episodic",
            sources: sources(&g.member_ids)?,
        });
    }
    for c in select_promotion_clusters(conn, config)? {
        out.push(CandidateBundle {
            kind: "promotion",
            source_group: None,
            week: None,
            suggested_type: "semantic",
            sources: sources(&c.member_ids)?,
        });
    }
    Ok(out)
}

// ── Dry run ──────────────────────────────────────────────────────────────────

/// What promotion would do with one cluster.
#[derive(Debug, Clone, Serialize)]
pub struct PromotionPreview {
    /// The cluster.
    #[serde(flatten)]
    pub cluster: PromotionCluster,
    /// The existing semantic memory the dedup gate would update instead of creating a
    /// new one, or `None` if a new semantic memory would be created (or an earlier
    /// cluster's, see `dedup_hit_cluster`).
    pub dedup_hit: Option<String>,
    /// The earlier cluster (1-based, in this preview) whose newly created semantic
    /// memory this one would update through dedup, if that is the nearest match.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dedup_hit_cluster: Option<usize>,
}

/// A read-only snapshot of what `loci compact` would do now. Each pass is previewed
/// against the current database: the promotion preview does not account for the
/// summaries compaction would create first, so it is not an exact prediction of a
/// full run. It does account for semantic memories created by earlier clusters of the
/// same promotion pass.
#[derive(Debug, Clone, Serialize)]
pub struct CompactPreview {
    /// Compaction groups, ordered by source group then week.
    pub compaction: Vec<CompactionGroup>,
    /// Promotion clusters, in selection order.
    pub promotion: Vec<PromotionPreview>,
}

/// Build a [`CompactPreview`]. Writes nothing and emits no ops; it embeds each
/// cluster's content to check the dedup gate, without storing anything.
pub fn preview_compact(
    conn: &Connection,
    embedding_provider: &dyn EmbeddingProvider,
    config: &MaintenanceConfig,
) -> Result<CompactPreview> {
    let compaction = select_compaction_groups(conn, config)?;
    let max_distance = cosine_threshold_to_l2(config.promotion_similarity);
    let mut promotion: Vec<PromotionPreview> = Vec::new();
    // Embeddings of the semantic memories earlier clusters would create: the real run
    // stores clusters one at a time, so a later cluster can dedup into one of them.
    let mut created: Vec<(usize, Vec<f32>, Option<String>, crate::memory::types::Scope)> =
        Vec::new();
    for cluster in select_promotion_clusters(conn, config)? {
        let embedding = embedding_provider.embed(&cluster.content)?;
        let existing = super::store::find_dedup_match(
            conn,
            &embedding,
            crate::memory::types::MemoryType::Semantic,
            config.promotion_similarity,
            &super::store::DedupFilter::SameGroup {
                group: cluster.source_group.as_deref(),
                scope: cluster.scope,
            },
        )?;
        let earlier = created
            .iter()
            .filter(|(_, _, g, s)| *g == cluster.source_group && *s == cluster.scope)
            .map(|(n, e, _, _)| (*n, l2(e, &embedding)))
            .filter(|(_, d)| *d <= max_distance)
            .min_by(|a, b| a.1.total_cmp(&b.1));
        let (dedup_hit, dedup_hit_cluster) = match (existing, earlier) {
            (Some((_, d_existing)), Some((n, d))) if d < d_existing => (None, Some(n)),
            (Some((id, _)), _) => (Some(id), None),
            (None, Some((n, _))) => (None, Some(n)),
            (None, None) => (None, None),
        };
        if dedup_hit.is_none() && dedup_hit_cluster.is_none() {
            created.push((
                promotion.len() + 1,
                embedding,
                cluster.source_group.clone(),
                cluster.scope,
            ));
        }
        promotion.push(PromotionPreview {
            cluster,
            dedup_hit,
            dedup_hit_cluster,
        });
    }
    Ok(CompactPreview {
        compaction,
        promotion,
    })
}

fn l2(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| f64::from(x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Convert raw bytes back to f32 embedding.
fn bytes_to_embedding(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

// ── Cleanup ──────────────────────────────────────────────────────────────────

/// Find and optionally delete stale, low-confidence memories.
///
/// Candidates are active memories not touched locally for `cleanup_no_access_days`
/// (SQL prefilter on age only) whose *effective* confidence, after wall-clock decay,
/// is below `cleanup_confidence_floor`. Rows with unparseable timestamps are never
/// candidates. In dry_run mode, returns candidates without deleting.
pub fn cleanup_stale(
    conn: &mut Connection,
    config: &MaintenanceConfig,
    dry_run: bool,
) -> Result<CleanupResult> {
    cleanup_stale_at(conn, config, dry_run, crate::clock::now())
}

/// [`cleanup_stale`] at an explicit `now` (tests and evaluation).
pub fn cleanup_stale_at(
    conn: &mut Connection,
    config: &MaintenanceConfig,
    dry_run: bool,
    now: chrono::DateTime<chrono::Utc>,
) -> Result<CleanupResult> {
    let threshold = now - chrono::Duration::days(config.cleanup_no_access_days as i64);
    let threshold_str = threshold.to_rfc3339();
    let clock = super::decay::DecayClock::load(conn, super::decay::HalfLives::from(config), now);

    struct Row {
        id: String,
        memory_type: String,
        confidence: f64,
        content: String,
        last_accessed: Option<String>,
        created_at: String,
    }
    // Coarse prefilter on age only. The floor is applied to effective confidence in
    // Rust: a stored confidence above the floor can still be effectively below it.
    let rows: Vec<Row> = {
        let mut stmt = conn.prepare(
            "SELECT id, type, confidence, content, last_accessed, created_at \
             FROM memories \
             WHERE superseded_by IS NULL \
               AND ( \
                   (last_accessed IS NULL AND created_at < ?1) \
                   OR (last_accessed IS NOT NULL AND last_accessed < ?1) \
               )",
        )?;
        stmt.query_map(params![threshold_str], |row| {
            Ok(Row {
                id: row.get(0)?,
                memory_type: row.get(1)?,
                confidence: row.get(2)?,
                content: row.get(3)?,
                last_accessed: row.get(4)?,
                created_at: row.get(5)?,
            })
        })?
        .collect::<Result<Vec<_>, _>>()?
    };

    // Pinned memories, and what each pin resolves to, are never cleaned up: building
    // the context is a no-touch read, so nothing else would keep them fresh.
    let exempt = super::context::cleanup_exempt(conn)?;
    let mut candidates = Vec::new();
    let mut skipped_invalid_timestamps = Vec::new();
    for r in rows {
        if exempt.contains(&r.id) {
            continue;
        }
        let eff = clock.effective(
            &r.memory_type,
            r.confidence,
            r.last_accessed.as_deref(),
            &r.created_at,
        );
        if !eff.timestamps_valid {
            skipped_invalid_timestamps.push(r.id);
            continue;
        }
        // The SQL prefilter compares RFC 3339 text, which is only exact for identical
        // offsets; re-check the age on parsed instants.
        let touch = r.last_accessed.as_deref().unwrap_or(&r.created_at);
        match super::decay::parse_ts(touch) {
            Some(t) if t < threshold => {}
            _ => continue,
        }
        if eff.value >= config.cleanup_confidence_floor {
            continue;
        }
        candidates.push(CleanupCandidate {
            id: r.id,
            memory_type: r.memory_type,
            confidence: r.confidence,
            effective_confidence: eff.value,
            content_preview: truncate(&r.content, 80),
            last_accessed: r.last_accessed,
            created_at: r.created_at,
        });
    }
    if !skipped_invalid_timestamps.is_empty() {
        tracing::warn!(
            count = skipped_invalid_timestamps.len(),
            "cleanup: skipped memories with unparseable timestamps"
        );
    }

    if dry_run {
        return Ok(CleanupResult {
            deleted: 0,
            dry_run: true,
            candidates,
            skipped_invalid_timestamps,
        });
    }

    let mut deleted = 0;
    for candidate in &candidates {
        hard_delete_memory(conn, &candidate.id)?;
        deleted += 1;
    }

    Ok(CleanupResult {
        deleted,
        dry_run: false,
        candidates,
        skipped_invalid_timestamps,
    })
}

/// Hard delete a single memory from all tables (memories, FTS, vec).
///
/// Replicates the pattern from forget.rs but without the existence check
/// (caller already verified the row exists via the candidate query).
fn hard_delete_memory(conn: &mut Connection, memory_id: &str) -> Result<()> {
    let tx = conn.transaction()?;

    // Fetch rowid, content, type for FTS cleanup
    let (rowid, content, memory_type): (i64, String, String) = tx.query_row(
        "SELECT rowid, content, type FROM memories WHERE id = ?1",
        params![memory_id],
        |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
    )?;

    // Remove from FTS5 (external content table requires special delete syntax)
    tx.execute(
        "INSERT INTO memories_fts(memories_fts, rowid, content, id, type) VALUES('delete', ?1, ?2, ?3, ?4)",
        params![rowid, content, memory_id, memory_type],
    )?;

    // Remove from vector table
    tx.execute("DELETE FROM memories_vec WHERE id = ?1", params![memory_id])?;

    // Audit log
    write_audit_log(
        &tx,
        "delete",
        memory_id,
        Some(&serde_json::json!({"reason": "cleanup", "hard_delete": true})),
    )?;

    // Delete from memories (cascades entity_relations via FK)
    tx.execute("DELETE FROM memories WHERE id = ?1", params![memory_id])?;

    // Cleanup is local, use-driven maintenance (it depends on locally decayed
    // confidence and access times), so it is NOT replicated as a forget op. We still
    // tombstone the ID locally so a replayed `memory.put` cannot resurrect it, and
    // scrub its content from the op log.
    crate::sync::log::record_tombstone(
        &tx,
        memory_id,
        true,
        &crate::clock::now().to_rfc3339(),
        None,
        None,
    )?;
    crate::sync::log::scrub_memory_ops(&tx, memory_id)?;

    tx.commit()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db;
    use crate::memory::store;
    use crate::memory::types::{MemoryType, Scope};

    fn test_db() -> Connection {
        db::load_sqlite_vec();
        let conn = Connection::open_in_memory().unwrap();
        conn.pragma_update(None, "foreign_keys", "ON").unwrap();
        crate::db::schema::init_schema(&conn).unwrap();
        crate::db::migrations::run_migrations(&conn).unwrap();
        conn
    }

    fn default_config() -> MaintenanceConfig {
        MaintenanceConfig::default()
    }

    fn embedding_a() -> Vec<f32> {
        let mut v = vec![0.0f32; 384];
        v[0] = 1.0;
        v
    }

    fn insert_memory(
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
            0.99, // high threshold to avoid test dedup
        )
        .unwrap()
        .id
    }

    /// Insert a memory with a backdated created_at timestamp.
    fn insert_old_memory(
        conn: &mut Connection,
        content: &str,
        memory_type: MemoryType,
        group: &str,
        confidence: f64,
        embedding: &[f32],
        days_ago: i64,
    ) -> String {
        let id = insert_memory(
            conn,
            content,
            memory_type,
            Scope::Group,
            group,
            confidence,
            embedding,
        );
        let old_date = (crate::clock::now() - chrono::Duration::days(days_ago)).to_rfc3339();
        conn.execute(
            "UPDATE memories SET created_at = ?1, updated_at = ?1 WHERE id = ?2",
            params![old_date, id],
        )
        .unwrap();
        id
    }

    // ── Cleanup tests ────────────────────────────────────────────────────────

    #[test]
    fn test_cleanup_stale_dry_run() {
        let mut conn = test_db();
        let config = default_config();

        // Insert a low-confidence, old memory
        let id = insert_old_memory(
            &mut conn,
            "Stale memory",
            MemoryType::Semantic,
            "default",
            0.01,
            &embedding_a(),
            120, // 120 days ago
        );

        let result = cleanup_stale(&mut conn, &config, true).unwrap();
        assert!(result.dry_run);
        assert_eq!(result.deleted, 0);
        assert_eq!(result.candidates.len(), 1);
        assert_eq!(result.candidates[0].id, id);

        // Verify memory still exists
        let count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM memories WHERE id = ?1",
                params![id],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(count, 1);
    }

    #[test]
    fn test_cleanup_stale_hard_delete() {
        let mut conn = test_db();
        let config = default_config();

        let id = insert_old_memory(
            &mut conn,
            "Stale to delete",
            MemoryType::Semantic,
            "default",
            0.01,
            &embedding_a(),
            120,
        );

        let result = cleanup_stale(&mut conn, &config, false).unwrap();
        assert!(!result.dry_run);
        assert_eq!(result.deleted, 1);

        // Verify memory is gone from all tables
        let count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM memories WHERE id = ?1",
                params![id],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(count, 0);

        let vec_count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM memories_vec WHERE id = ?1",
                params![id],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(vec_count, 0);
    }

    #[test]
    fn test_cleanup_skips_recent() {
        let mut conn = test_db();
        let config = default_config();

        // Low confidence but recent
        insert_memory(
            &mut conn,
            "Recent low confidence",
            MemoryType::Semantic,
            Scope::Global,
            "default",
            0.01,
            &embedding_a(),
        );

        let result = cleanup_stale(&mut conn, &config, true).unwrap();
        assert_eq!(result.candidates.len(), 0);
    }

    #[test]
    fn test_cleanup_skips_high_confidence() {
        let mut conn = test_db();
        let config = default_config();

        // Old but high confidence
        insert_old_memory(
            &mut conn,
            "Old but confident",
            MemoryType::Semantic,
            "default",
            0.5,
            &embedding_a(),
            120,
        );

        let result = cleanup_stale(&mut conn, &config, true).unwrap();
        assert_eq!(result.candidates.len(), 0);
    }

    // ── Compaction tests ─────────────────────────────────────────────────────

    /// Test embedding provider that returns a fixed embedding.
    struct TestEmbeddingProvider;

    impl EmbeddingProvider for TestEmbeddingProvider {
        fn embed(&self, _text: &str) -> Result<Vec<f32>> {
            // Return a unique embedding based on text hash to avoid dedup
            let mut v = vec![0.0f32; 384];
            let hash = _text.len() % 384;
            v[hash] = 1.0;
            Ok(v)
        }
    }

    #[test]
    fn test_compact_groups_by_week() {
        let mut conn = test_db();
        let mut config = default_config();
        config.compaction_min_group_size = 3;

        // Insert 4 old episodic memories (same group, will share a week)
        for i in 0..4 {
            let mut emb = vec![0.0f32; 384];
            emb[i + 1] = 1.0; // unique embeddings
            insert_old_memory(
                &mut conn,
                &format!("Episodic event {i} from the past"),
                MemoryType::Episodic,
                "project-a",
                1.0,
                &emb,
                45, // same day, 45 days ago
            );
        }

        let result = compact_episodic(&mut conn, &TestEmbeddingProvider, &config).unwrap();

        assert_eq!(result.groups_compacted, 1);
        assert_eq!(result.memories_compacted, 4);
        assert_eq!(result.summaries_created, 1);

        // Originals should be superseded
        let superseded_count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM memories WHERE type = 'episodic' AND superseded_by IS NOT NULL",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(superseded_count, 4);
    }

    #[test]
    fn test_compact_skips_small_groups() {
        let mut conn = test_db();
        let mut config = default_config();
        config.compaction_min_group_size = 5;

        // Insert only 3 old episodic memories (below threshold)
        for i in 0..3 {
            let mut emb = vec![0.0f32; 384];
            emb[i + 1] = 1.0;
            insert_old_memory(
                &mut conn,
                &format!("Small group event {i}"),
                MemoryType::Episodic,
                "project-b",
                1.0,
                &emb,
                45,
            );
        }

        let result = compact_episodic(&mut conn, &TestEmbeddingProvider, &config).unwrap();

        assert_eq!(result.groups_compacted, 0);
        assert_eq!(result.memories_compacted, 0);
    }

    #[test]
    fn test_compact_supersedes_originals() {
        let mut conn = test_db();
        let mut config = default_config();
        config.compaction_min_group_size = 2;

        let ids: Vec<String> = (0..3)
            .map(|i| {
                let mut emb = vec![0.0f32; 384];
                emb[i + 1] = 1.0;
                insert_old_memory(
                    &mut conn,
                    &format!("Compactable event {i}"),
                    MemoryType::Episodic,
                    "project-c",
                    1.0,
                    &emb,
                    45,
                )
            })
            .collect();

        compact_episodic(&mut conn, &TestEmbeddingProvider, &config).unwrap();

        // All originals should have superseded_by set to the same summary ID
        let superseded_bys: Vec<String> = ids
            .iter()
            .map(|id| {
                conn.query_row(
                    "SELECT superseded_by FROM memories WHERE id = ?1",
                    params![id],
                    |row| row.get::<_, String>(0),
                )
                .unwrap()
            })
            .collect();

        // All should point to the same summary
        assert!(superseded_bys.iter().all(|s| s == &superseded_bys[0]));

        // Summary should exist and have metadata.summary = true
        let metadata_str: String = conn
            .query_row(
                "SELECT metadata FROM memories WHERE id = ?1",
                params![superseded_bys[0]],
                |row| row.get(0),
            )
            .unwrap();
        let metadata: serde_json::Value = serde_json::from_str(&metadata_str).unwrap();
        assert_eq!(metadata["summary"], true);
    }

    // ── Promotion tests ──────────────────────────────────────────────────────

    #[test]
    fn test_promotion_creates_semantic() {
        let mut conn = test_db();
        let mut config = default_config();
        config.promotion_threshold = 3;
        config.promotion_similarity = 0.88;

        // Insert 3 episodic memories with embeddings that are:
        // - similar enough for promotion (pairwise cosine sim > 0.88)
        // - different enough to avoid dedup (pairwise cosine sim < 0.99)
        // Spread perturbations across different secondary dimensions to avoid dedup
        let embeddings: Vec<Vec<f32>> = vec![
            {
                let mut v = vec![0.0f32; 384];
                v[0] = 1.0;
                v // [1, 0, 0, ...] — cosine sim ~0.95 with others
            },
            {
                let mut v = vec![0.0f32; 384];
                v[0] = 0.95;
                v[1] = 0.31;
                let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                v.iter_mut().for_each(|x| *x /= n);
                v
            },
            {
                let mut v = vec![0.0f32; 384];
                v[0] = 0.95;
                v[2] = 0.31; // different secondary dimension
                let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                v.iter_mut().for_each(|x| *x /= n);
                v
            },
        ];
        for (i, emb) in embeddings.iter().enumerate() {
            insert_memory(
                &mut conn,
                &format!("Similar episodic fact #{i}"),
                MemoryType::Episodic,
                Scope::Group,
                "default",
                1.0,
                emb,
            );
        }

        let result =
            promote_episodic_to_semantic(&mut conn, &TestEmbeddingProvider, &config).unwrap();

        assert_eq!(result.clusters_found, 1);
        assert_eq!(result.semantics_created, 1);

        // Verify a semantic memory was created
        let sem_count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM memories WHERE type = 'semantic'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(sem_count, 1);

        // Episodics should NOT be superseded
        let epi_superseded: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM memories WHERE type = 'episodic' AND superseded_by IS NOT NULL",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(epi_superseded, 0);
    }

    #[test]
    fn test_promotion_skips_below_threshold() {
        let mut conn = test_db();
        let mut config = default_config();
        config.promotion_threshold = 5;

        // Insert only 2 similar episodics (below threshold of 5)
        for i in 0..2 {
            let mut emb = embedding_a();
            emb[1] = 0.01 * i as f32;
            let norm: f32 = emb.iter().map(|x| x * x).sum::<f32>().sqrt();
            emb.iter_mut().for_each(|x| *x /= norm);

            insert_memory(
                &mut conn,
                &format!("Too few similar #{i}"),
                MemoryType::Episodic,
                Scope::Group,
                "default",
                1.0,
                &emb,
            );
        }

        let result =
            promote_episodic_to_semantic(&mut conn, &TestEmbeddingProvider, &config).unwrap();

        assert_eq!(result.clusters_found, 0);
        assert_eq!(result.semantics_created, 0);
    }

    #[test]
    fn test_promotion_does_not_repromote() {
        let mut conn = test_db();
        let mut config = default_config();
        config.promotion_threshold = 3;
        config.promotion_similarity = 0.88;

        // Insert 4 episodic memories: similar enough for promotion, different enough to avoid dedup
        // Each uses a different secondary dimension to avoid pairwise dedup
        let embeddings: Vec<Vec<f32>> = (0..4)
            .map(|i| {
                let mut v = vec![0.0f32; 384];
                v[0] = 0.95;
                v[i + 1] = 0.31; // unique secondary dimension per memory
                let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                v.iter_mut().for_each(|x| *x /= n);
                v
            })
            .collect();
        for (i, emb) in embeddings.iter().enumerate() {
            insert_memory(
                &mut conn,
                &format!("Repeated fact variant #{i}"),
                MemoryType::Episodic,
                Scope::Group,
                "default",
                1.0,
                emb,
            );
        }

        // Run promotion — should create exactly 1 semantic (not multiple for overlapping clusters)
        let result =
            promote_episodic_to_semantic(&mut conn, &TestEmbeddingProvider, &config).unwrap();

        assert_eq!(result.clusters_found, 1);
        assert_eq!(result.semantics_created, 1);
    }
}
