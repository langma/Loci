//! CLI maintenance commands — `compact` and `cleanup` for memory lifecycle management.

use anyhow::Result;

use crate::config::LociConfig;
use crate::memory::maintenance;

/// Run the compaction cycle: compact + promote. (Decay is computed at read time from
/// wall-clock half-lives; there is no decay pass.) With `dry_run`, print a snapshot of
/// what each pass would do and change nothing.
///
/// Async because compaction and promotion need the embedding provider.
pub async fn compact(config: &LociConfig, dry_run: bool) -> Result<()> {
    let db_path = config.resolved_db_path();
    let mut conn = crate::db::open_database(&db_path)?;
    let embedding = crate::embedding::create_provider(&config.embedding)?;

    if dry_run {
        let preview = maintenance::preview_compact(&conn, embedding.as_ref(), &config.maintenance)?;
        print!("{}", format_preview(&preview));
        return Ok(());
    }

    // 1. Episodic compaction
    println!("Running episodic compaction...");
    let compact_result =
        maintenance::compact_episodic(&mut conn, embedding.as_ref(), &config.maintenance)?;

    if compact_result.groups_skipped > 0 {
        println!(
            "  Skipped {} group(s) whose originals changed during the run (retried next run).",
            compact_result.groups_skipped
        );
    }
    if compact_result.summaries_created > 0 {
        println!(
            "  Compacted {} memories across {} groups into {} summaries.",
            compact_result.memories_compacted,
            compact_result.groups_compacted,
            compact_result.summaries_created,
        );
    } else {
        println!("  No episodic groups eligible for compaction.");
    }

    // 2. Episodic-to-semantic promotion
    println!("Checking for episodic-to-semantic promotions...");
    let promote_result = maintenance::promote_episodic_to_semantic(
        &mut conn,
        embedding.as_ref(),
        &config.maintenance,
    )?;

    if promote_result.semantics_created > 0 {
        println!(
            "  Found {} clusters, created {} semantic memories.",
            promote_result.clusters_found, promote_result.semantics_created,
        );
    } else {
        println!("  No episodic clusters eligible for promotion.");
    }

    println!("Compaction complete.");
    Ok(())
}

/// Run cleanup of stale, low-confidence memories.
pub fn cleanup(config: &LociConfig, dry_run: bool) -> Result<()> {
    let db_path = config.resolved_db_path();
    let mut conn = crate::db::open_database(&db_path)?;

    let result = maintenance::cleanup_stale(&mut conn, &config.maintenance, dry_run)?;

    if !result.skipped_invalid_timestamps.is_empty() {
        println!(
            "Skipped {} memories with unparseable timestamps (never deleted):",
            result.skipped_invalid_timestamps.len()
        );
        for id in &result.skipped_invalid_timestamps {
            println!("  skipped: invalid timestamp  {id}");
        }
    }
    if result.candidates.is_empty() {
        println!("No stale memories found.");
        return Ok(());
    }

    if dry_run {
        println!(
            "Found {} candidate(s) for cleanup (dry run — nothing deleted):\n",
            result.candidates.len()
        );
        println!(
            "{:<38} {:<12} {:<10} {:<10} Preview",
            "ID", "Type", "Effective", "Stored"
        );
        println!("{}", "-".repeat(100));
        for c in &result.candidates {
            println!(
                "{:<38} {:<12} {:<10.4} {:<10.4} {}",
                c.id, c.memory_type, c.effective_confidence, c.confidence, c.content_preview
            );
        }
    } else {
        println!("Deleted {} stale memories.", result.deleted);
    }

    Ok(())
}

/// Render a compaction preview as stable plain text.
pub fn format_preview(p: &maintenance::CompactPreview) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Dry run: a snapshot of each pass against the current database. Nothing is changed.\n\
         Promotion is previewed before compaction runs, so a real run may differ."
    );
    let _ = writeln!(out, "\nCompaction: {} group(s)", p.compaction.len());
    for g in &p.compaction {
        let _ = writeln!(
            out,
            "  group {} week {}: {} memories would be superseded",
            g.source_group.as_deref().unwrap_or("(none)"),
            g.week,
            g.member_ids.len()
        );
        for id in &g.member_ids {
            let _ = writeln!(out, "    - {id}");
        }
        let _ = writeln!(out, "    summary ({} bytes):", g.summary.len());
        for line in g.summary.lines() {
            let _ = writeln!(out, "      | {line}");
        }
    }
    let _ = writeln!(out, "\nPromotion: {} cluster(s)", p.promotion.len());
    for (i, c) in p.promotion.iter().enumerate() {
        let outcome = match (&c.dedup_hit, c.dedup_hit_cluster) {
            (Some(id), _) => format!("would update existing semantic memory {id} (dedup)"),
            (None, Some(n)) => {
                format!("would update the semantic memory created by cluster {n} (dedup)")
            }
            (None, None) => "would create a new semantic memory".to_string(),
        };
        let _ = writeln!(
            out,
            "  cluster {}: {} memories, content from {}; {outcome}",
            i + 1,
            c.cluster.member_ids.len(),
            c.cluster.source_id
        );
        for id in &c.cluster.member_ids {
            let _ = writeln!(out, "    - {id}");
        }
    }
    out
}

/// Print candidate source bundles as JSON: each compaction group and promotion cluster
/// with its members' full content, for an agent to summarize and commit through
/// `consolidate_memories`. Read-only; needs no embedding model.
pub fn candidates(config: &LociConfig) -> Result<()> {
    let conn = crate::db::open_database(config.resolved_db_path())?;
    let bundles = maintenance::candidate_bundles(&conn, &config.maintenance)?;
    println!("{}", serde_json::to_string_pretty(&bundles)?);
    Ok(())
}
