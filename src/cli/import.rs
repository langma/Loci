//! CLI `import` command — restore memories from a JSON export file.
//!
//! Import is ID-preserving and idempotent: memory IDs, `superseded_by` chains and
//! relation IDs are kept exactly as exported, memories that already exist are skipped
//! without re-embedding, and running the same import twice changes nothing.

use anyhow::{Context, Result};
use rusqlite::{Connection, params};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use crate::cli::export::ExportData;
use crate::config::LociConfig;
use crate::memory::relations::{RelationInsert, store_relation_with_id};
use crate::memory::store::{NewMemory, store_new_memory};
use crate::sync::ops::{Op, PutRelation};

/// Counts reported by [`import_data`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ImportSummary {
    /// Memories inserted under their original ID.
    pub imported: u64,
    /// Memories skipped because the ID already exists (not re-embedded).
    pub skipped: u64,
    /// Memories skipped because the ID was hard-deleted locally (tombstone).
    pub tombstoned: u64,
    /// `superseded_by` links restored on newly imported memories.
    pub supersessions_applied: u64,
    /// Relations inserted under their original ID.
    pub relations_created: u64,
    /// Relations that already existed (same ID or same triple).
    pub relations_existing: u64,
    /// Relations skipped because an endpoint is missing or invalid.
    pub relations_skipped: u64,
    /// Relations whose endpoints are not here yet: published once, retried on sync.
    pub relations_deferred: u64,
}

/// Apply an export to `conn`. `embed` produces the embedding for a memory's content
/// and is only called for memories that are actually inserted.
pub fn import_data(
    conn: &mut Connection,
    data: &ExportData,
    embed: &mut dyn FnMut(&str) -> Result<Vec<f32>>,
) -> Result<ImportSummary> {
    let mut summary = ImportSummary::default();
    // One arrival time for the whole import.
    let arrived = crate::clock::now().to_rfc3339();
    // Chains are applied after every put so a target may appear later in the file.
    let mut pending_supersession: HashMap<&str, &str> = HashMap::new();

    for memory in &data.memories {
        let exists: bool = conn.query_row(
            "SELECT COUNT(*) > 0 FROM memories WHERE id = ?1",
            params![memory.id],
            |row| row.get(0),
        )?;
        if exists {
            summary.skipped += 1;
            continue;
        }

        let hard_deleted: bool = conn.query_row(
            "SELECT COUNT(*) > 0 FROM tombstones WHERE memory_id = ?1 AND hard = 1",
            params![memory.id],
            |row| row.get(0),
        )?;
        if hard_deleted {
            summary.tombstoned += 1;
            continue;
        }

        let embedding = embed(&memory.content)?;

        let mut new = NewMemory::new(
            &memory.content,
            memory.memory_type,
            memory.scope,
            memory.source_group.as_deref(),
            memory.confidence,
            memory.metadata.as_ref(),
        );
        new.id = Some(&memory.id);
        new.created_at = Some(&memory.created_at);
        new.updated_at = Some(&memory.updated_at);
        // Arrival is a local touch: decay counts from now on this machine.
        new.initial_last_accessed = Some(&arrived);
        // Dedup off: import preserves identity, it never merges.
        store_new_memory(conn, &new, &embedding, None)?;
        summary.imported += 1;

        if let Some(target) = memory.superseded_by.as_deref() {
            pending_supersession.insert(&memory.id, target);
        }
    }

    // Restore supersession (including soft-forgotten = "forgotten") for imported rows.
    for (id, target) in &pending_supersession {
        conn.execute(
            "UPDATE memories SET superseded_by = ?1 WHERE id = ?2",
            params![target, id],
        )?;
        let op = if *target == "forgotten" {
            crate::sync::log::record_tombstone(
                conn,
                id,
                false,
                &crate::clock::now().to_rfc3339(),
                None,
                None,
            )?;
            Op::MemoryForget {
                id: id.to_string(),
                hard: false,
            }
        } else {
            Op::MemorySupersede {
                old_id: id.to_string(),
                new_id: target.to_string(),
            }
        };
        crate::sync::log::emit(conn, op)?;
        summary.supersessions_applied += 1;
    }

    // Land earlier deferred intents first, so a relation repeated in this export finds
    // its row and is not published a second time.
    summary.relations_created += drain_deferred_relations(conn)?;
    for rel in &data.relations {
        let missing = [&rel.subject_id, &rel.object_id].into_iter().any(|id| {
            conn.query_row(
                "SELECT NOT EXISTS(SELECT 1 FROM memories WHERE id = ?1)",
                [id],
                |r| r.get::<_, bool>(0),
            )
            .unwrap_or(false)
        });
        if missing {
            if crate::sync::log::tombstone(conn, &crate::sync::log::relation_key(&rel.id))?
                .is_some()
            {
                summary.relations_skipped += 1;
            } else {
                defer_relation(conn, rel)?;
                summary.relations_deferred += 1;
            }
            continue;
        }
        match store_relation_with_id(
            conn,
            &rel.id,
            &rel.subject_id,
            &rel.predicate,
            &rel.object_id,
            &rel.created_at,
        ) {
            Ok(RelationInsert::Inserted) => {
                crate::sync::log::emit(
                    conn,
                    Op::RelationPut {
                        relation: PutRelation {
                            id: rel.id.clone(),
                            subject_id: rel.subject_id.clone(),
                            predicate: rel.predicate.clone(),
                            object_id: rel.object_id.clone(),
                            created_at: rel.created_at.clone(),
                        },
                    },
                )?;
                summary.relations_created += 1;
            }
            Ok(RelationInsert::Existing) => summary.relations_existing += 1,
            Ok(RelationInsert::Deleted) => summary.relations_skipped += 1,
            Err(e) => {
                tracing::warn!(relation = %rel.id, error = %e, "skipping relation on import");
                summary.relations_skipped += 1;
            }
        }
    }

    summary.relations_created += drain_deferred_relations(conn)?;
    Ok(summary)
}

/// Publish a relation whose endpoint is missing and keep the same envelope in
/// `deferred_ops`, atomically and once per relation ID: a repeated import reuses it.
fn defer_relation(conn: &mut Connection, rel: &crate::memory::types::EntityRelation) -> Result<()> {
    let tx = conn.transaction()?;
    let pending: bool = tx.query_row(
        "SELECT EXISTS(SELECT 1 FROM deferred_ops \
         WHERE json_extract(body, '$.op') = 'relation.put' \
           AND json_extract(body, '$.relation.id') = ?1)",
        [&rel.id],
        |r| r.get(0),
    )?;
    if !pending {
        let env = crate::sync::log::emit_envelope(
            &tx,
            Op::RelationPut {
                relation: PutRelation {
                    id: rel.id.clone(),
                    subject_id: rel.subject_id.clone(),
                    predicate: rel.predicate.clone(),
                    object_id: rel.object_id.clone(),
                    created_at: rel.created_at.clone(),
                },
            },
        )?;
        tx.execute(
            "INSERT INTO deferred_ops (op_id, ts, origin, body, reason, deferred_at) \
             VALUES (?1, ?2, ?3, ?4, 'import: relation endpoint not present yet', ?2)",
            rusqlite::params![env.op_id, env.ts, env.origin, serde_json::to_string(&env)?],
        )?;
    }
    tx.commit()?;
    Ok(())
}

/// Apply this machine's deferred relations whose endpoints are now present, without
/// emitting: their op was published when they were deferred. Returns how many landed.
fn drain_deferred_relations(conn: &mut Connection) -> Result<u64> {
    let me = crate::db::migrations::get_machine_id(conn)?;
    let rows: Vec<(String, String)> = conn
        .prepare(
            "SELECT op_id, body FROM deferred_ops \
             WHERE origin = ?1 AND json_extract(body, '$.op') = 'relation.put' ORDER BY ts, op_id",
        )?
        .query_map([&me], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<Result<_, _>>()?;
    let mut landed = 0;
    for (op_id, body) in rows {
        let Ok(env) = serde_json::from_str::<crate::sync::ops::OpEnvelope>(&body) else {
            continue;
        };
        let Op::RelationPut { relation: r } = env.op else {
            continue;
        };
        let present: bool = conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM memories WHERE id = ?1) \
               AND EXISTS(SELECT 1 FROM memories WHERE id = ?2)",
            rusqlite::params![r.subject_id, r.object_id],
            |row| row.get(0),
        )?;
        if !present {
            continue;
        }
        let tx = conn.transaction()?;
        match store_relation_with_id(
            &tx,
            &r.id,
            &r.subject_id,
            &r.predicate,
            &r.object_id,
            &r.created_at,
        ) {
            Ok(RelationInsert::Inserted) => landed += 1,
            Ok(_) => {}
            // A storage failure keeps the intent for a retry; only bad data is dropped.
            Err(e) if e.downcast_ref::<rusqlite::Error>().is_some() => return Err(e),
            Err(e) => {
                tracing::warn!(relation = %r.id, error = %e, "deferred relation invalid; dropped")
            }
        }
        tx.execute("DELETE FROM deferred_ops WHERE op_id = ?1", [&op_id])?;
        tx.commit()?;
    }
    Ok(landed)
}

/// Import memories from a JSON file.
///
/// Re-embeds each newly inserted memory using the local ONNX model. Existing IDs are
/// skipped without re-embedding. Relations keep their IDs and are created when both
/// endpoints exist.
pub async fn import(config: &LociConfig, file: &Path) -> Result<()> {
    let json = std::fs::read_to_string(file)
        .with_context(|| format!("failed to read import file: {}", file.display()))?;

    let data: ExportData = serde_json::from_str(&json).context("failed to parse import JSON")?;

    let db_path = config.resolved_db_path();
    let mut conn = crate::db::open_database(&db_path)?;

    let provider = crate::embedding::create_provider(&config.embedding)?;
    let embedding_provider: Arc<dyn crate::embedding::EmbeddingProvider> = Arc::from(provider);

    println!(
        "Importing {} memories and {} relations...",
        data.memories.len(),
        data.relations.len()
    );

    let summary = tokio::task::spawn_blocking(move || {
        import_data(&mut conn, &data, &mut |text| embedding_provider.embed(text))
    })
    .await??;

    println!("Import complete:");
    println!("  Memories imported: {}", summary.imported);
    println!("  Memories skipped:  {} (already exist)", summary.skipped);
    if summary.tombstoned > 0 {
        println!(
            "  Memories skipped:  {} (hard-deleted locally)",
            summary.tombstoned
        );
    }
    println!(
        "  Supersessions restored: {}",
        summary.supersessions_applied
    );
    println!("  Relations created: {}", summary.relations_created);
    if summary.relations_existing > 0 {
        println!(
            "  Relations already present: {}",
            summary.relations_existing
        );
    }
    if summary.relations_deferred > 0 {
        println!(
            "  Relations deferred (endpoint not present yet; retried on sync): {}",
            summary.relations_deferred
        );
    }
    if summary.relations_skipped > 0 {
        println!("  Relations skipped: {}", summary.relations_skipped);
    }

    Ok(())
}
