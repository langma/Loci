//! Caller-written consolidation: the agent writes the summary or lesson, Loci checks
//! the sources and commits it.
//!
//! In one transaction: every source exists, is active and is visible to the caller's
//! group; the new memory is inserted with dedup disabled and an immutable
//! `metadata.derived_from` list; and, if asked, each source is superseded through the
//! validated supersede path. The result's scope is the narrowest of the sources': any
//! group-scoped source (which, being visible, is in the caller's group) makes the
//! result group-scoped, so a group-scoped source never yields a global memory.
//! Replication: one `memory.put`, plus one `memory.supersede` per superseded source and
//! the `relation.put` / `relation.delete` ops of the carried edges and links.

use anyhow::{Result, bail};
use rusqlite::{Connection, OptionalExtension, params};
use serde::Serialize;
use std::collections::HashSet;

use super::store::{
    NewMemory, set_superseded, store_new_memory_tx, validate_supersede_target, write_audit_log,
};
use super::types::{MemoryType, Scope};

/// Most sources one consolidation may name.
pub const MAX_SOURCES: usize = 50;

/// What to consolidate.
pub struct ConsolidateRequest<'a> {
    pub source_ids: &'a [String],
    pub content: &'a str,
    pub memory_type: MemoryType,
    /// The caller's group; sources must be visible to it.
    pub group: &'a str,
    /// The caller's policy; `None` is the wall rule for `group`.
    pub visibility: Option<&'a crate::memory::visibility::Visibility>,
    pub confidence: f64,
    /// Extra caller metadata; `derived_from` is set by Loci and may not be supplied.
    pub metadata: Option<&'a serde_json::Value>,
    pub supersede_sources: bool,
}

/// The committed consolidation.
#[derive(Debug, Serialize)]
pub struct ConsolidateResult {
    pub id: String,
    #[serde(rename = "type")]
    pub memory_type: String,
    pub scope: String,
    pub derived_from: Vec<String>,
    /// Sources superseded by the new memory (empty unless `supersede_sources`).
    pub superseded: Vec<String>,
    /// With `supersede_sources`: the union of the sources' structural edges and `about`
    /// links carried to the new memory. Omitted otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub carried: Option<super::relations::Carried>,
}

/// Checks that need no database: run before embedding or opening a transaction.
pub fn precheck(req: &ConsolidateRequest<'_>) -> Result<()> {
    if req.source_ids.is_empty() {
        bail!("source_ids must not be empty");
    }
    if req.source_ids.len() > MAX_SOURCES {
        bail!(
            "at most {MAX_SOURCES} source_ids per consolidation (got {})",
            req.source_ids.len()
        );
    }
    let mut seen = HashSet::new();
    if let Some(dup) = req.source_ids.iter().find(|id| !seen.insert(id.as_str())) {
        bail!("duplicate source id {dup}");
    }
    if req.content.trim().is_empty() {
        bail!("content must not be empty");
    }
    if !(0.0..=1.0).contains(&req.confidence) {
        bail!("confidence must be between 0.0 and 1.0");
    }
    if let Some(m) = req.metadata {
        if !m.is_object() {
            bail!("metadata must be an object");
        }
        if m.get("derived_from").is_some() {
            bail!("metadata.derived_from is set by consolidate_memories; don't supply it");
        }
        if m.get("split_from").is_some() {
            bail!("metadata.split_from is set only by split_memory; don't supply it");
        }
    }
    Ok(())
}

const SOURCE_SQL: &str = "SELECT superseded_by, scope, source_group FROM memories WHERE id = ?1";

/// Validate and commit a consolidation. `embedding` is the embedding of `content`.
pub fn consolidate(
    conn: &mut Connection,
    req: &ConsolidateRequest<'_>,
    embedding: &[f32],
) -> Result<ConsolidateResult> {
    precheck(req)?;
    let tx = conn.transaction()?;

    let wall;
    let vis = match req.visibility {
        Some(v) => v,
        None => {
            wall = crate::memory::visibility::Visibility::wall(req.group);
            &wall
        }
    };
    // Revalidate every source inside the transaction that writes.
    let mut scope = Scope::Global;
    for id in req.source_ids {
        let row: Option<(Option<String>, String, Option<String>)> = tx
            .query_row(SOURCE_SQL, params![id], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?))
            })
            .optional()?;
        let Some((superseded_by, src_scope, src_group)) = row else {
            bail!("source {id} not found");
        };
        // Hidden sources look like missing ones, so nothing leaks about other groups.
        if !vis.sees(&src_scope, src_group.as_deref()) {
            bail!("source {id} not found");
        }
        // An isolated caller only consolidates its own group's memories.
        if vis.mode == crate::memory::visibility::Mode::Rank
            && vis.caller_isolated()
            && src_group.as_deref() != Some(req.group)
        {
            bail!(
                "source {id} belongs to another group; an isolated group consolidates only its own memories"
            );
        }
        if crate::memory::entities::key_of_row(&tx, id)?.is_some() {
            bail!("source {id} is a catalog row; catalog rows are not consolidated");
        }
        match superseded_by.as_deref() {
            None => {}
            Some("forgotten") => bail!("source {id} is forgotten"),
            Some(s) => bail!("source {id} is already superseded by {s}"),
        }
        if src_scope == "group" {
            scope = Scope::Group;
        }
    }

    let mut metadata = req
        .metadata
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    if metadata.get("catalog").is_some() {
        bail!("metadata.catalog is written only by `loci map seed`");
    }
    if req.memory_type == MemoryType::Entity {
        crate::memory::entities::validate_entity_metadata(Some(&metadata))?;
    }
    metadata["derived_from"] = serde_json::json!(req.source_ids);
    let new = NewMemory::new(
        req.content,
        req.memory_type,
        scope,
        Some(req.group),
        req.confidence,
        Some(&metadata),
    );
    // Dedup off: a consolidation is always a new memory and never one of its sources.
    let stored = store_new_memory_tx(&tx, &new, embedding, None)?;

    let mut superseded = Vec::new();
    if req.supersede_sources {
        let now = crate::clock::now().to_rfc3339();
        for old in req.source_ids {
            validate_supersede_target(&tx, old)?;
            set_superseded(&tx, old, &stored.id)?;
            tx.execute(
                "UPDATE memories SET updated_at = ?1 WHERE id = ?2",
                params![now, old],
            )?;
            write_audit_log(
                &tx,
                "supersede",
                old,
                Some(&serde_json::json!({"superseded_by": &stored.id})),
            )?;
            crate::sync::log::emit(
                &tx,
                crate::sync::ops::Op::MemorySupersede {
                    old_id: old.clone(),
                    new_id: stored.id.clone(),
                },
            )?;
            superseded.push(old.clone());
        }
    }
    let carried = if req.supersede_sources {
        let olds: Vec<&str> = req.source_ids.iter().map(String::as_str).collect();
        Some(super::relations::carry(&tx, &olds, &stored.id)?)
    } else {
        None
    };
    // Logged as a `compact` entry (the audit log's operations are fixed by a CHECK
    // constraint), like promotion.
    write_audit_log(
        &tx,
        "compact",
        &stored.id,
        Some(&serde_json::json!({
            "action": "consolidate",
            "source_count": req.source_ids.len(),
            "supersede_sources": req.supersede_sources,
        })),
    )?;
    tx.commit()?;
    Ok(ConsolidateResult {
        id: stored.id,
        memory_type: req.memory_type.as_str().to_string(),
        scope: scope.as_str().to_string(),
        derived_from: req.source_ids.to_vec(),
        superseded,
        carried,
    })
}
