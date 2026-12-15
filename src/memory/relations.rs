//! Entity relationship storage and deduplication.
//!
//! Stores directed (subject, predicate, object) triples between entity-type memories,
//! with automatic deduplication on the full triple.

use anyhow::{Result, bail};
use rusqlite::{Connection, OptionalExtension, params};
use serde::Serialize;

/// Result returned from a store_relation operation.
#[derive(Debug, Serialize)]
pub struct StoreRelationResult {
    /// UUID of the created (or existing) relation.
    pub id: String,
    /// `true` if this exact (subject, predicate, object) triple already existed.
    pub deduplicated: bool,
    /// For `about`: the current entity the link points at.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entity: Option<String>,
}

/// One relation to write: an `about` link (any subject, the object a handle) or a
/// structural edge between entities.
#[derive(Debug, Clone)]
pub struct RelationSpec {
    pub subject_id: String,
    pub predicate: String,
    pub object_id: String,
}

/// What a supersession moved to the new head.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct Carried {
    /// Structural edges created on the new head (an edge it already had is not counted).
    pub edges: usize,
    /// Outgoing `about` links of a replaced version linked again from the new head.
    pub links: usize,
}

/// Carry everything the replaced versions `olds` had to their successor `new`, inside
/// the caller's transaction:
///
/// - every structural edge with an old version as an endpoint moves to `new` (create,
///   then delete), deduplicated on the triple; an edge between two old versions would
///   become a self-edge and is only deleted (an old version's own self-edge carries).
///   The far endpoint moves to its current version. A `new` that is not an entity
///   cannot hold edges: the call fails if there are any to carry.
/// - every effective outgoing `about` link of an old version is linked again from
///   `new`, unless the pair is rejected for `new` or would point `new` at itself.
///   Rejections made on an old version already removed its links, so they stay gone.
///
/// Emits the usual `relation.put` / `relation.delete` ops, so the result replicates.
pub fn carry(conn: &Connection, olds: &[&str], new: &str) -> Result<Carried> {
    use crate::memory::visibility::{Mode, Visibility};
    let mut out = Carried::default();
    let new_is_entity: bool = conn.query_row(
        "SELECT type = 'entity' FROM memories WHERE id = ?1",
        params![new],
        |r| r.get(0),
    )?;
    let is_old = |id: &str| olds.contains(&id);
    let all = Visibility::new("", Mode::Rank, &[]);
    let mut stmt = conn.prepare(
        "SELECT id, subject_id, predicate, object_id FROM entity_relations \
         WHERE predicate <> 'about' AND (subject_id = ?1 OR object_id = ?1) \
         ORDER BY created_at, id",
    )?;
    if !new_is_entity {
        // A non-entity cannot hold edges: refuse rather than strand them as stale edges.
        let mut n = 0;
        for old in olds {
            n += stmt.query_map(params![old], |_| Ok(()))?.count();
        }
        if n > 0 {
            bail!(
                "the replaced entity has {n} structural relation(s), which a {} memory cannot hold; keep type entity, or delete_relation them first",
                conn.query_row(
                    "SELECT type FROM memories WHERE id = ?1",
                    params![new],
                    |r| r.get::<_, String>(0)
                )?
            );
        }
    } else {
        for old in olds {
            let edges: Vec<(String, String, String, String)> = stmt
                .query_map(params![old], |r| {
                    Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
                })?
                .collect::<Result<_, _>>()?;
            for (id, s, p, o) in edges {
                if s != o && is_old(&s) && is_old(&o) {
                    delete_structural_tx(conn, &id)?;
                    continue;
                }
                // The far endpoint moves to its own current version when it has one.
                let far = |x: String| -> Result<String> {
                    Ok(match crate::memory::entities::current(conn, &x, &all)? {
                        crate::memory::entities::Resolution::Resolved { id } => id,
                        _ => x,
                    })
                };
                let raw_self = s == o;
                let s = if is_old(&s) { new.to_string() } else { far(s)? };
                let o = if is_old(&o) { new.to_string() } else { far(o)? };
                if s == o && !raw_self {
                    // Both ends now lead to `new`: an edge within one identity.
                    delete_structural_tx(conn, &id)?;
                    continue;
                }
                if !insert_structural(conn, &s, &p, &o)?.deduplicated {
                    out.edges += 1;
                }
                delete_structural_tx(conn, &id)?;
            }
        }
    }
    let mut seen = std::collections::HashSet::new();
    for old in olds {
        for link in crate::memory::about::effective_links(conn, old, &all)? {
            let e = link.entity;
            if e == new || !seen.insert(e.clone()) {
                continue;
            }
            let lineage = crate::memory::entities::lineage(conn, &e)?;
            if crate::memory::about::rejected(conn, new, &lineage)? {
                continue;
            }
            if crate::memory::about::link_tx(conn, new, &e, &all)?.status == "created" {
                out.links += 1;
            }
        }
    }
    Ok(out)
}

/// Most relations one batch call takes.
pub const MAX_BATCH: usize = 100;

/// Write relations in one transaction, all or nothing. Errors name the item index.
pub fn store_relations(
    conn: &mut Connection,
    items: &[RelationSpec],
    vis: &crate::memory::visibility::Visibility,
) -> Result<Vec<StoreRelationResult>> {
    if items.is_empty() || items.len() > MAX_BATCH {
        bail!("relations must hold 1 to {MAX_BATCH} items");
    }
    let tx = conn.transaction()?;
    let mut out = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let r = store_relation_tx(&tx, item, vis)
            .map_err(|e| anyhow::anyhow!("relations[{i}]: {e}"))?;
        out.push(r);
    }
    tx.commit()?;
    Ok(out)
}

/// One relation inside the caller's transaction.
pub fn store_relation_tx(
    tx: &Connection,
    item: &RelationSpec,
    vis: &crate::memory::visibility::Visibility,
) -> Result<StoreRelationResult> {
    for (field, v) in [
        ("subject_id", &item.subject_id),
        ("predicate", &item.predicate),
        ("object_id", &item.object_id),
    ] {
        if v.is_empty() {
            bail!("{field} must not be empty");
        }
    }
    if item.predicate == crate::memory::about::ABOUT {
        let l = crate::memory::about::link_tx(tx, &item.subject_id, &item.object_id, vis)?;
        return Ok(StoreRelationResult {
            id: l.relation_id,
            deduplicated: l.status == "existing",
            entity: Some(l.entity),
        });
    }
    insert_structural(tx, &item.subject_id, &item.predicate, &item.object_id)
}

/// Store a relationship between two entity memories.
///
/// Validates both IDs exist and are entity-type. Deduplicates on the
/// (subject_id, predicate, object_id) tuple — storing the same relation
/// twice is idempotent.
pub fn store_relation(
    conn: &Connection,
    subject_id: &str,
    predicate: &str,
    object_id: &str,
) -> Result<StoreRelationResult> {
    if predicate == crate::memory::about::ABOUT {
        bail!("`about` links are written through the about writer");
    }
    let tx = conn.unchecked_transaction()?;
    let r = insert_structural(&tx, subject_id, predicate, object_id)?;
    tx.commit()?;
    Ok(r)
}

/// A structural edge between two entities, deduplicated on the triple.
pub(crate) fn insert_structural(
    conn: &Connection,
    subject_id: &str,
    predicate: &str,
    object_id: &str,
) -> Result<StoreRelationResult> {
    validate_entity(conn, subject_id, "subject")?;
    validate_entity(conn, object_id, "object")?;

    let existing_id: Option<String> = conn
        .query_row(
            "SELECT id FROM entity_relations \
             WHERE subject_id = ?1 AND predicate = ?2 AND object_id = ?3",
            params![subject_id, predicate, object_id],
            |row| row.get(0),
        )
        .optional()?;

    if let Some(id) = existing_id {
        return Ok(StoreRelationResult {
            id,
            deduplicated: true,
            entity: None,
        });
    }

    let id = crate::clock::new_id();
    let now = crate::clock::now().to_rfc3339();
    conn.execute(
        "INSERT INTO entity_relations (id, subject_id, predicate, object_id, created_at) \
         VALUES (?1, ?2, ?3, ?4, ?5)",
        params![id, subject_id, predicate, object_id, now],
    )?;
    crate::sync::log::emit(
        conn,
        crate::sync::ops::Op::RelationPut {
            relation: crate::sync::ops::PutRelation {
                id: id.clone(),
                subject_id: subject_id.to_string(),
                predicate: predicate.to_string(),
                object_id: object_id.to_string(),
                created_at: now,
            },
        },
    )?;
    Ok(StoreRelationResult {
        id,
        deduplicated: false,
        entity: None,
    })
}

/// Outcome of [`store_relation_with_id`].
#[derive(Debug, PartialEq, Eq)]
pub enum RelationInsert {
    /// Inserted under the supplied ID.
    Inserted,
    /// A relation with this ID, or with the same (subject, predicate, object), exists.
    Existing,
    /// This relation ID was deleted (it has a `rel:<id>` tombstone) and stays deleted.
    Deleted,
}

/// Insert a relation under an explicit ID (import, sync). Idempotent on both the
/// ID and the (subject, predicate, object) triple. Errors if an endpoint is missing
/// or is not an entity memory.
pub fn store_relation_with_id(
    conn: &Connection,
    id: &str,
    subject_id: &str,
    predicate: &str,
    object_id: &str,
    created_at: &str,
) -> Result<RelationInsert> {
    // A deleted relation never comes back, whether through re-import or a replayed
    // relation.put.
    if crate::sync::log::tombstone(conn, &crate::sync::log::relation_key(id))?.is_some() {
        return Ok(RelationInsert::Deleted);
    }
    if predicate == crate::memory::about::ABOUT {
        validate_exists(conn, subject_id, "subject")?;
    } else {
        validate_entity(conn, subject_id, "subject")?;
    }
    validate_entity(conn, object_id, "object")?;

    // `about` rows are raw claims kept by ID, so every delivery order keeps the same
    // set; structural edges keep the triple dedup.
    let exists: bool = conn.query_row(
        "SELECT COUNT(*) > 0 FROM entity_relations WHERE id = ?1 \
         OR (?3 <> 'about' AND subject_id = ?2 AND predicate = ?3 AND object_id = ?4)",
        params![id, subject_id, predicate, object_id],
        |row| row.get(0),
    )?;
    if exists {
        return Ok(RelationInsert::Existing);
    }

    conn.execute(
        "INSERT INTO entity_relations (id, subject_id, predicate, object_id, created_at) \
         VALUES (?1, ?2, ?3, ?4, ?5)",
        params![id, subject_id, predicate, object_id, created_at],
    )?;
    Ok(RelationInsert::Inserted)
}

/// Delete a relation by ID under the wall rule (structural edges; `about` rows prefer
/// [`delete_relations`] with the caller's policy). In one transaction, remove the row, write the same
/// `rel:<id>` tombstone that remote apply writes, and emit `relation.delete`. Errors if
/// no relation has this ID. Deleting one ID never touches another relation with the
/// same triple (two machines that each created it hold two IDs).
pub fn delete_relation(conn: &mut Connection, id: &str) -> Result<()> {
    let tx = conn.transaction()?;
    delete_relation_tx(
        &tx,
        &DeleteTarget::Id(id.to_string()),
        &crate::memory::visibility::Visibility::wall(""),
    )?;
    tx.commit()?;
    Ok(())
}

/// What `delete_relation` removes.
#[derive(Debug, Clone)]
pub enum DeleteTarget {
    /// A relation ID. An `about` row is deleted as its whole pair.
    Id(String),
    /// An `about` pair, whether or not a link exists.
    Pair {
        subject_id: String,
        object_id: String,
    },
}

/// Outcome of one deletion.
#[derive(Debug, Clone, Serialize)]
pub struct DeleteResult {
    /// Relation IDs tombstoned.
    pub deleted: Vec<String>,
    /// For an `about` pair: the entity the rejection is recorded against.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rejected_about: Option<String>,
}

/// Delete several targets in one transaction, all or nothing.
pub fn delete_relations(
    conn: &mut Connection,
    targets: &[DeleteTarget],
    vis: &crate::memory::visibility::Visibility,
) -> Result<Vec<DeleteResult>> {
    if targets.is_empty() || targets.len() > MAX_BATCH {
        bail!("relations must hold 1 to {MAX_BATCH} items");
    }
    let tx = conn.transaction()?;
    let mut out = Vec::new();
    for (i, t) in targets.iter().enumerate() {
        out.push(
            delete_relation_tx(&tx, t, vis).map_err(|e| anyhow::anyhow!("relations[{i}]: {e}"))?,
        );
    }
    tx.commit()?;
    Ok(out)
}

/// One deletion inside the caller's transaction.
pub fn delete_relation_tx(
    tx: &Connection,
    target: &DeleteTarget,
    vis: &crate::memory::visibility::Visibility,
) -> Result<DeleteResult> {
    let (subject, object) = match target {
        DeleteTarget::Pair {
            subject_id,
            object_id,
        } => (subject_id.clone(), object_id.clone()),
        DeleteTarget::Id(id) => {
            let row: Option<(String, String, String)> = tx
                .query_row(
                    "SELECT subject_id, predicate, object_id FROM entity_relations WHERE id = ?1",
                    params![id],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .optional()?;
            match row {
                Some((s, p, o)) if p == crate::memory::about::ABOUT => (s, o),
                Some(_) => {
                    delete_structural_tx(tx, id)?;
                    return Ok(DeleteResult {
                        deleted: vec![id.clone()],
                        rejected_about: None,
                    });
                }
                None => bail!("relation not found: {id}"),
            }
        }
    };
    let u = crate::memory::about::unlink_pair_tx(tx, &subject, &object, vis)?;
    Ok(DeleteResult {
        deleted: u.tombstoned,
        rejected_about: Some(u.entity),
    })
}

pub(crate) fn delete_structural_tx(tx: &Connection, id: &str) -> Result<()> {
    let n = tx.execute("DELETE FROM entity_relations WHERE id = ?1", params![id])?;
    if n == 0 {
        bail!("relation not found: {id}");
    }
    let now = crate::clock::now().to_rfc3339();
    crate::sync::log::record_tombstone(
        tx,
        &crate::sync::log::relation_key(id),
        true,
        &now,
        None,
        None,
    )?;
    crate::sync::log::emit(
        tx,
        crate::sync::ops::Op::RelationDelete { id: id.to_string() },
    )?;
    Ok(())
}

/// Validate that a memory ID exists, of any type.
fn validate_exists(conn: &Connection, memory_id: &str, role: &str) -> Result<()> {
    let n: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM memories WHERE id = ?1)",
        params![memory_id],
        |row| row.get(0),
    )?;
    if !n {
        bail!("{role} memory not found: {memory_id}");
    }
    Ok(())
}

/// Validate that a memory ID exists and is entity type.
fn validate_entity(conn: &Connection, memory_id: &str, role: &str) -> Result<()> {
    let row: Option<String> = conn
        .query_row(
            "SELECT type FROM memories WHERE id = ?1",
            params![memory_id],
            |row| row.get(0),
        )
        .optional()?;

    match row {
        None => bail!("{role} memory not found: {memory_id}"),
        Some(t) if t != "entity" => {
            bail!("{role} memory must be entity type, got: {t}")
        }
        Some(_) => Ok(()),
    }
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

    fn embedding_a() -> Vec<f32> {
        let mut v = vec![0.0f32; 384];
        v[0] = 1.0;
        v
    }

    fn embedding_b() -> Vec<f32> {
        let mut v = vec![0.0f32; 384];
        v[100] = 1.0;
        v
    }

    /// Helper: insert an entity memory and return its ID.
    fn insert_entity(conn: &mut Connection, content: &str, embedding: &[f32]) -> String {
        store::store_memory(
            conn,
            content,
            MemoryType::Entity,
            Scope::Global,
            Some("default"),
            1.0,
            None,
            None,
            embedding,
            0.92,
        )
        .unwrap()
        .id
    }

    #[test]
    fn test_store_relation_basic() {
        let mut conn = test_db();
        let id_a = insert_entity(&mut conn, "John Smith is an engineer", &embedding_a());
        let id_b = insert_entity(&mut conn, "Acme Corp is a company", &embedding_b());

        let result = store_relation(&conn, &id_a, "works_at", &id_b).unwrap();
        assert!(!result.deduplicated);

        // Verify in DB
        let (subj, pred, obj): (String, String, String) = conn
            .query_row(
                "SELECT subject_id, predicate, object_id FROM entity_relations WHERE id = ?1",
                params![result.id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap();
        assert_eq!(subj, id_a);
        assert_eq!(pred, "works_at");
        assert_eq!(obj, id_b);
    }

    #[test]
    fn test_store_relation_dedup() {
        let mut conn = test_db();
        let id_a = insert_entity(&mut conn, "John Smith is an engineer", &embedding_a());
        let id_b = insert_entity(&mut conn, "Acme Corp is a company", &embedding_b());

        let r1 = store_relation(&conn, &id_a, "works_at", &id_b).unwrap();
        assert!(!r1.deduplicated);

        let r2 = store_relation(&conn, &id_a, "works_at", &id_b).unwrap();
        assert!(r2.deduplicated);
        assert_eq!(r2.id, r1.id);

        // Only one row in DB
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM entity_relations", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(count, 1);
    }

    #[test]
    fn test_store_relation_not_entity() {
        let mut conn = test_db();
        let entity_id = insert_entity(&mut conn, "John Smith", &embedding_a());

        // Create a semantic (non-entity) memory
        let semantic_id = store::store_memory(
            &mut conn,
            "Rust is a language",
            MemoryType::Semantic,
            Scope::Global,
            Some("default"),
            1.0,
            None,
            None,
            &embedding_b(),
            0.92,
        )
        .unwrap()
        .id;

        // Entity → Semantic should fail
        let result = store_relation(&conn, &entity_id, "related_to", &semantic_id);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("must be entity type")
        );

        // Semantic → Entity should fail
        let result = store_relation(&conn, &semantic_id, "related_to", &entity_id);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("must be entity type")
        );
    }

    #[test]
    fn test_store_relation_not_found() {
        let mut conn = test_db();
        let entity_id = insert_entity(&mut conn, "John Smith", &embedding_a());

        let result = store_relation(&conn, &entity_id, "works_at", "nonexistent-id");
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("not found"));

        let result = store_relation(&conn, "nonexistent-id", "works_at", &entity_id);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("not found"));
    }

    #[test]
    fn test_cascade_delete() {
        let mut conn = test_db();
        let id_a = insert_entity(&mut conn, "John Smith", &embedding_a());
        let id_b = insert_entity(&mut conn, "Acme Corp", &embedding_b());

        store_relation(&conn, &id_a, "works_at", &id_b).unwrap();

        // Verify relation exists
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM entity_relations", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(count, 1);

        // Delete subject entity — cascade should remove the relation
        conn.execute("DELETE FROM memories WHERE id = ?1", params![id_a])
            .unwrap();

        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM entity_relations", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(count, 0);
    }
}
