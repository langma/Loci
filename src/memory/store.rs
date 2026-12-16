//! Write path — embedding, deduplication, storage, and audit logging.
//!
//! [`store_memory`] is the single entry point. It runs the full pipeline inside a
//! transaction: dedup check via vector similarity, insert into the memories table, sync
//! FTS5 index, insert embedding vector, handle supersession, and write an audit log.

use anyhow::{Result, bail};
use rusqlite::{Connection, Transaction, params};
use serde::Serialize;

use crate::memory::types::{MemoryType, Scope};
use crate::memory::visibility::Visibility;

/// Content longer than this (characters) gets a `too_long` hint: the embedding model
/// reads about 1,000 characters, and long memories were pushed far less often when helpful.
pub const LONG_CHARS: usize = 900;

/// Result returned from a store operation.
#[derive(Debug, Serialize)]
pub struct StoreMemoryResult {
    /// UUID of the stored (or deduplicated) memory.
    pub id: String,
    /// Memory type as a string (e.g. `"semantic"`).
    #[serde(rename = "type")]
    pub memory_type: String,
    /// `true` if an existing near-duplicate was updated instead of creating a new record.
    pub deduplicated: bool,
    /// ID of the memory that was superseded by this one, if any.
    pub superseded: Option<String>,
    /// `true` if an explicit `id` was supplied and a memory with that ID already
    /// existed; nothing was written. Internal only: never serialized to MCP clients.
    #[serde(skip)]
    pub already_exists: bool,
    /// Active memories of the same type, visible to the storing group, that are similar
    /// but not merged (at most 3, most similar first): by vector (cosine in
    /// `[similar_threshold, dedup_threshold)` among the 20 nearest vectors) or by
    /// lexical overlap of rare terms (see [`crate::memory::lexical`]). A hint to
    /// consolidate if one of them says the same thing. Omitted when empty.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub similar: Vec<SimilarMemory>,
    /// On a supersession: the structural edges and `about` links of the replaced
    /// memory carried to the new one. Omitted otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub carried: Option<crate::memory::relations::Carried>,
}

/// A near-duplicate reported by [`StoreMemoryResult::similar`].
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct SimilarMemory {
    pub id: String,
    /// About the first 100 bytes of content, cut on a character boundary.
    pub preview: String,
    /// Cosine similarity to the stored content.
    pub similarity: f64,
    /// What found it: `vector`, `lexical` or `both`.
    pub via: &'static str,
    /// Lexical score (IDF-weighted share of the new text's rare terms it contains),
    /// when the lexical channel matched.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lexical: Option<f64>,
    /// The match's group (`source_group`), when it has one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
}

/// Maximum entries in [`StoreMemoryResult::similar`].
pub const MAX_SIMILAR: usize = 3;
/// Nearest vectors scanned for dedup and similar warnings.
const NEIGHBOR_WINDOW: i64 = 20;

/// A memory to insert. `id`, `created_at` and `updated_at` are normally generated;
/// replication (import, sync) supplies them to preserve identity across machines.
#[derive(Debug, Clone)]
pub struct NewMemory<'a> {
    pub content: &'a str,
    pub memory_type: MemoryType,
    pub scope: Scope,
    pub group: Option<&'a str>,
    pub confidence: f64,
    pub metadata: Option<&'a serde_json::Value>,
    /// ID of an existing memory this one supersedes.
    pub supersedes: Option<&'a str>,
    /// Explicit memory ID (UUID v7 is generated when `None`).
    pub id: Option<&'a str>,
    /// RFC 3339 creation time (defaults to now).
    pub created_at: Option<&'a str>,
    /// RFC 3339 update time (defaults to `created_at`).
    pub updated_at: Option<&'a str>,
    /// Emit replication ops (`memory.put`, `memory.supersede`) for this insert. `true`
    /// for every local mutation; sync apply sets it to `false` so ops never echo.
    pub emit: bool,
    /// Local `last_accessed` for the new row. Import and sync apply set it to the
    /// arrival time, so a memory created long ago elsewhere doesn't arrive pre-aged
    /// (wall-clock decay counts from the last local touch). Local only; never
    /// replicated. Ignored when the ID already exists (nothing is written then).
    pub initial_last_accessed: Option<&'a str>,
    /// Report near-duplicates with cosine in `[similar_threshold, dedup_threshold)` in
    /// the result. `None` (import, sync, maintenance) skips the check.
    pub similar_threshold: Option<f64>,
    /// Also report memories whose lexical score reaches this (requires
    /// `similar_threshold`). `None` turns the lexical channel off.
    pub similar_lexical: Option<f64>,
    /// Which neighbours similarity dedup may update.
    pub dedup_filter: DedupFilter<'a>,
    /// The caller's policy, for name-based entity dedup. `None`: the wall rule.
    pub visibility: Option<&'a Visibility>,
    /// Agents may change only `metadata.local` on a catalog row.
    pub author: crate::memory::catalog::Author,
    /// Re-file without losing history: valid only with `supersedes` and the target's
    /// exact content and type. The successor takes the target's `created_at` (which
    /// replicates in `memory.put`), confidence, access count and last access, so its
    /// age and effective confidence are unchanged; group, scope and metadata may differ.
    pub keep_history: bool,
}

/// Which existing memories similarity dedup may update.
#[derive(Debug, Clone, Copy)]
pub enum DedupFilter<'a> {
    /// Any active memory of the same type.
    Any,
    /// Memories the caller can see.
    Visible(&'a Visibility),
    /// The same source group (NULL matches NULL) and scope: promotion.
    SameGroup {
        group: Option<&'a str>,
        scope: Scope,
    },
}

impl DedupFilter<'_> {
    fn admits(&self, n: &Neighbor) -> bool {
        match self {
            Self::Any => true,
            Self::Visible(v) => v.sees(&n.scope, n.source_group.as_deref()),
            Self::SameGroup { group, scope } => {
                n.source_group.as_deref() == *group && n.scope == scope.as_str()
            }
        }
    }
}

impl<'a> NewMemory<'a> {
    /// A new memory with a generated ID and timestamps, no supersession.
    pub fn new(
        content: &'a str,
        memory_type: MemoryType,
        scope: Scope,
        group: Option<&'a str>,
        confidence: f64,
        metadata: Option<&'a serde_json::Value>,
    ) -> Self {
        Self {
            content,
            memory_type,
            scope,
            group,
            confidence,
            metadata,
            supersedes: None,
            id: None,
            created_at: None,
            updated_at: None,
            emit: true,
            initial_last_accessed: None,
            similar_threshold: None,
            similar_lexical: None,
            dedup_filter: DedupFilter::Any,
            visibility: None,
            author: crate::memory::catalog::Author::System,
            keep_history: false,
        }
    }
}

/// Full write path: dedup check → insert or update → FTS sync → vec insert → audit log.
///
/// All operations run inside a transaction for atomicity. This is the public MCP
/// path: it always generates a fresh ID and runs similarity dedup.
#[allow(clippy::too_many_arguments)]
pub fn store_memory(
    conn: &mut Connection,
    content: &str,
    memory_type: MemoryType,
    scope: Scope,
    group: Option<&str>,
    confidence: f64,
    metadata: Option<&serde_json::Value>,
    supersedes: Option<&str>,
    embedding: &[f32],
    dedup_threshold: f64,
) -> Result<StoreMemoryResult> {
    let mut new = NewMemory::new(content, memory_type, scope, group, confidence, metadata);
    new.supersedes = supersedes;
    store_new_memory(conn, &new, embedding, Some(dedup_threshold))
}

/// Generalized write path used by [`store_memory`], import and sync.
///
/// `dedup_threshold = None` disables similarity dedup entirely. If `new.id` is set
/// and a memory with that ID already exists, nothing is written (idempotent) and the
/// result has `already_exists = true`.
pub fn store_new_memory(
    conn: &mut Connection,
    new: &NewMemory<'_>,
    embedding: &[f32],
    dedup_threshold: Option<f64>,
) -> Result<StoreMemoryResult> {
    let tx = conn.transaction()?;
    let result = store_new_memory_tx(&tx, new, embedding, dedup_threshold)?;
    tx.commit()?;
    Ok(result)
}

/// [`store_new_memory`] plus `about` links on the stored (or retained) memory, all in
/// one transaction: a bad link rolls back the store and any dedup bump.
pub fn store_with_links(
    conn: &mut Connection,
    new: &NewMemory<'_>,
    embedding: &[f32],
    dedup_threshold: Option<f64>,
    about: &[String],
    vis: &Visibility,
) -> Result<(StoreMemoryResult, Vec<crate::memory::about::LinkResult>)> {
    let tx = conn.transaction()?;
    let result = store_new_memory_tx(&tx, new, embedding, dedup_threshold)?;
    let mut links = Vec::with_capacity(about.len());
    for h in about {
        links.push(crate::memory::about::link_tx(&tx, &result.id, h, vis)?);
    }
    tx.commit()?;
    Ok((result, links))
}

/// Transaction-scoped body of [`store_new_memory`].
pub(crate) fn store_new_memory_tx(
    tx: &Transaction<'_>,
    new: &NewMemory<'_>,
    embedding: &[f32],
    dedup_threshold: Option<f64>,
) -> Result<StoreMemoryResult> {
    let merged;
    let owned;
    let new = match new.author {
        crate::memory::catalog::Author::Agent => {
            match crate::memory::catalog::check_agent_write(tx, new)? {
                Some(m) => {
                    merged = m;
                    owned = NewMemory {
                        metadata: Some(&merged),
                        ..new.clone()
                    };
                    &owned
                }
                None => new,
            }
        }
        crate::memory::catalog::Author::System => new,
    };
    // Re-filing keeps the target's age and local state.
    let history = if new.keep_history {
        Some(history_of(tx, new)?)
    } else {
        None
    };
    let now_ts = crate::clock::now().to_rfc3339();
    let kept;
    let new = match &history {
        Some(h) => {
            kept = NewMemory {
                created_at: Some(&h.created_at),
                updated_at: Some(&now_ts),
                confidence: h.confidence,
                ..new.clone()
            };
            &kept
        }
        None => new,
    };
    // A version of an atom stays an atom: a supersede (or re-file) inherits the target's
    // split_from, and a caller may only repeat it, never change it.
    let split_meta;
    let split_new;
    let new = match new
        .supersedes
        .map(|o| split_from_of(tx, o))
        .transpose()?
        .flatten()
    {
        Some(from) => {
            let mut m = new
                .metadata
                .cloned()
                .unwrap_or_else(|| serde_json::json!({}));
            if let Some(v) = m.get("split_from")
                && v.as_str() != Some(from.as_str())
            {
                bail!(
                    "metadata.split_from is set only by split_memory; a new version keeps {from}"
                );
            }
            m["split_from"] = serde_json::json!(from);
            split_meta = m;
            split_new = NewMemory {
                metadata: Some(&split_meta),
                ..new.clone()
            };
            &split_new
        }
        None => {
            if new.author == crate::memory::catalog::Author::Agent
                && new.metadata.is_some_and(|m| m.get("split_from").is_some())
            {
                bail!("metadata.split_from is set only by split_memory; don't supply it");
            }
            new
        }
    };
    // Agents' entity metadata is checked whatever the dedup setting.
    if new.author == crate::memory::catalog::Author::Agent && new.memory_type == MemoryType::Entity
    {
        crate::memory::entities::validate_entity_metadata(new.metadata)?;
    }
    // A local replacement keeps the replaced memory's edges and links on the new head.
    if let Some(o) = new.supersedes
        && new.emit
        && crate::memory::entities::key_of_row(tx, o)?.is_some()
    {
        crate::memory::catalog::check_bound(tx, o)?;
    }
    let memory_type = new.memory_type;

    // 0. Explicit ID that already exists: ignore (idempotent).
    if let Some(id) = new.id {
        let exists: bool = tx.query_row(
            "SELECT COUNT(*) > 0 FROM memories WHERE id = ?1",
            params![id],
            |row| row.get(0),
        )?;
        if exists {
            return Ok(StoreMemoryResult {
                id: id.to_string(),
                memory_type: memory_type.as_str().to_string(),
                deduplicated: false,
                superseded: None,
                already_exists: true,
                similar: Vec::new(),
                carried: None,
            });
        }
    }

    // 1. Explicit supersession: validate the target first, and never let similarity
    // dedup swallow the replacement (a correction is usually very similar to the fact
    // it corrects).
    if let Some(old_id) = new.supersedes {
        validate_supersede_target(tx, old_id)?;
    }

    // 1b. Named entities deduplicate by name, not by vector (local stores only).
    let names = if memory_type == MemoryType::Entity && dedup_threshold.is_some() {
        crate::memory::entities::validate_entity_metadata(new.metadata)?;
        crate::memory::entities::names_of(new.metadata)
    } else {
        Vec::new()
    };
    if !names.is_empty() {
        let wall;
        let vis = match new.visibility {
            Some(v) => v,
            None => {
                wall = Visibility::wall(new.group.unwrap_or_default());
                &wall
            }
        };
        let hits = crate::memory::entities::find_by_names(tx, &names, vis, new.supersedes)?;
        if new.supersedes.is_some() {
            if let Some(other) = hits.first() {
                bail!("name or alias collides with active entity {other}");
            }
        } else if hits.len() > 1 {
            bail!(
                "ambiguous entity name: matches {}; supersede one of them instead",
                hits.join(", ")
            );
        } else if let Some(existing_id) = hits.into_iter().next() {
            update_dedup_match(tx, &existing_id)?;
            write_audit_log(
                tx,
                "update",
                &existing_id,
                Some(&serde_json::json!({"reason": "name deduplication"})),
            )?;
            return Ok(StoreMemoryResult {
                id: existing_id,
                memory_type: memory_type.as_str().to_string(),
                deduplicated: true,
                superseded: None,
                already_exists: false,
                similar: Vec::new(),
                carried: None,
            });
        }
    }

    // 2. One KNN fetch serves both the dedup gate and the similar warnings.
    let neighbors = if dedup_threshold.is_some() || new.similar_threshold.is_some() {
        nearest_neighbors(tx, embedding)?
    } else {
        Vec::new()
    };

    // 3. Dedup gate (skipped for explicit replacements)
    if new.supersedes.is_none()
        && names.is_empty()
        && let Some(threshold) = dedup_threshold
        && let Some(existing_id) =
            dedup_match(&neighbors, memory_type, threshold, &new.dedup_filter)
    {
        update_dedup_match(tx, &existing_id)?;
        write_audit_log(
            tx,
            "update",
            &existing_id,
            Some(&serde_json::json!({"reason": "deduplication"})),
        )?;
        return Ok(StoreMemoryResult {
            id: existing_id,
            memory_type: memory_type.as_str().to_string(),
            deduplicated: true,
            superseded: None,
            already_exists: false,
            similar: Vec::new(),
            carried: None,
        });
    }

    // 4. Similar-but-distinct warnings (local hint only; nothing is written)
    let similar = match new.similar_threshold {
        Some(lo) => {
            let vis = new
                .visibility
                .cloned()
                .unwrap_or_else(|| Visibility::wall(new.group.unwrap_or_default()));
            let vector = similar_matches(
                &neighbors,
                memory_type,
                &vis,
                lo,
                dedup_threshold.unwrap_or(1.0),
                new.supersedes,
            );
            match new.similar_lexical {
                Some(min) => with_lexical(
                    tx,
                    vector,
                    new.content,
                    embedding,
                    memory_type,
                    &vis,
                    min,
                    new.supersedes,
                )?,
                None => {
                    let mut v = vector;
                    v.truncate(MAX_SIMILAR);
                    v
                }
            }
        }
        None => Vec::new(),
    };

    // 5. UUID v7 unless supplied
    let id = match new.id {
        Some(id) => id.to_string(),
        None => crate::clock::new_id(),
    };

    // 6. Insert into memories table
    let rowid = insert_memory(tx, &id, new)?;

    if let Some(h) = &history {
        tx.execute(
            "UPDATE memories SET access_count = ?1, last_accessed = ?2 WHERE id = ?3",
            params![h.access_count, h.last_accessed, id],
        )?;
    }

    // 7. Sync FTS5 index
    insert_fts(tx, rowid, new.content, &id, memory_type)?;

    // 8. Insert embedding vector
    insert_vec(tx, &id, embedding)?;

    // 9. Handle supersession
    let superseded = if let Some(old_id) = new.supersedes {
        set_superseded(tx, old_id, &id)?;
        write_audit_log(
            tx,
            "supersede",
            old_id,
            Some(&serde_json::json!({"superseded_by": &id})),
        )?;
        Some(old_id.to_string())
    } else {
        None
    };

    // 10. Audit log for the new memory
    write_audit_log(tx, "create", &id, None)?;

    // 11. Replication ops (same transaction as the state change)
    if new.emit {
        crate::sync::log::emit_put_for(tx, &id)?;
        if let Some(old_id) = new.supersedes {
            crate::sync::log::emit(
                tx,
                crate::sync::ops::Op::MemorySupersede {
                    old_id: old_id.to_string(),
                    new_id: id.clone(),
                },
            )?;
        }
    }

    // 12. Carry edges and links to the new head (local supersessions only: a replica
    // receives the carried relations as their own ops).
    let carried = match new.supersedes {
        Some(o) if new.emit => Some(crate::memory::relations::carry(tx, &[o], &id)?),
        _ => None,
    };

    Ok(StoreMemoryResult {
        id,
        memory_type: memory_type.as_str().to_string(),
        deduplicated: false,
        superseded,
        already_exists: false,
        similar,
        carried,
    })
}

/// The state a `keep_history` successor takes from its target.
struct History {
    created_at: String,
    confidence: f64,
    access_count: i64,
    last_accessed: Option<String>,
}

/// Check a `keep_history` request and read the target's state. Errors name the
/// mismatch; nothing has been written yet.
fn history_of(conn: &Connection, new: &NewMemory<'_>) -> Result<History> {
    use rusqlite::OptionalExtension;
    let Some(old) = new.supersedes else {
        bail!("keep_history needs supersedes: it re-files an existing memory");
    };
    validate_supersede_target(conn, old)?;
    let row: Option<(String, String, History)> = conn
        .query_row(
            "SELECT type, content, created_at, confidence, access_count, last_accessed \
             FROM memories WHERE id = ?1",
            params![old],
            |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    History {
                        created_at: r.get(2)?,
                        confidence: r.get(3)?,
                        access_count: r.get(4)?,
                        last_accessed: r.get(5)?,
                    },
                ))
            },
        )
        .optional()?;
    let Some((ty, content, h)) = row else {
        bail!("supersedes target not found: {old}");
    };
    if ty != new.memory_type.as_str() {
        bail!(
            "keep_history: type differs ({old} is {ty}, not {}); keep_history only re-files the same content and type",
            new.memory_type.as_str()
        );
    }
    if content != new.content {
        bail!(
            "keep_history: content differs from {old}; keep_history only re-files the same content and type (supersede without it to change the text)"
        );
    }
    Ok(h)
}

/// A neighbour of the stored embedding, with what dedup and warnings need.
struct Neighbor {
    id: String,
    distance: f64,
    memory_type: String,
    active: bool,
    scope: String,
    source_group: Option<String>,
    content: String,
}

/// Read-only: the active memory the dedup gate would update instead of storing this
/// embedding as a new memory of `memory_type`, if any, with its L2 distance. Used by
/// previews; the same window and predicate as the gate.
pub(crate) fn find_dedup_match(
    conn: &Connection,
    embedding: &[f32],
    memory_type: MemoryType,
    threshold: f64,
    filter: &DedupFilter<'_>,
) -> Result<Option<(String, f64)>> {
    let neighbors = nearest_neighbors(conn, embedding)?;
    Ok(
        dedup_match(&neighbors, memory_type, threshold, filter).and_then(|id| {
            neighbors
                .iter()
                .find(|n| n.id == id)
                .map(|n| (id.clone(), n.distance))
        }),
    )
}

/// The [`NEIGHBOR_WINDOW`] nearest vectors, nearest first, joined to their rows.
fn nearest_neighbors(conn: &Connection, embedding: &[f32]) -> Result<Vec<Neighbor>> {
    let embedding_bytes = embedding_to_bytes(embedding);
    let mut stmt = conn.prepare(
        "SELECT v.id, v.distance, m.type, m.superseded_by IS NULL, m.scope, m.source_group, m.content \
         FROM (SELECT id, distance FROM memories_vec WHERE embedding MATCH ?1 \
               ORDER BY distance LIMIT ?2) v \
         JOIN memories m ON m.id = v.id \
         ORDER BY v.distance",
    )?;
    let rows = stmt
        .query_map(params![embedding_bytes, NEIGHBOR_WINDOW], |row| {
            Ok(Neighbor {
                id: row.get(0)?,
                distance: row.get(1)?,
                memory_type: row.get(2)?,
                active: row.get(3)?,
                scope: row.get(4)?,
                source_group: row.get(5)?,
                content: row.get(6)?,
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

/// L2 distance between unit vectors to cosine similarity: `cos = 1 - d² / 2`.
pub(crate) fn l2_to_cosine(distance: f64) -> f64 {
    1.0 - distance * distance / 2.0
}

/// Dedup: the nearest active memory of the same type with cosine ≥ `threshold` that
/// `filter` admits.
fn dedup_match(
    neighbors: &[Neighbor],
    memory_type: MemoryType,
    threshold: f64,
    filter: &DedupFilter<'_>,
) -> Option<String> {
    let max_distance = super::cosine_threshold_to_l2(threshold);
    neighbors
        .iter()
        .take_while(|n| n.distance <= max_distance)
        .find(|n| n.active && n.memory_type == memory_type.as_str() && filter.admits(n))
        .map(|n| n.id.clone())
}

/// Warnings: active memories of the same type, visible to `group`, with cosine in
/// `[lo, hi)`, excluding the memory being superseded. Nearest first, at most
/// [`MAX_SIMILAR`].
fn similar_matches(
    neighbors: &[Neighbor],
    memory_type: MemoryType,
    vis: &Visibility,
    lo: f64,
    hi: f64,
    exclude: Option<&str>,
) -> Vec<SimilarMemory> {
    neighbors
        .iter()
        .filter(|n| n.active && n.memory_type == memory_type.as_str())
        .filter(|n| Some(n.id.as_str()) != exclude)
        .filter(|n| vis.sees(&n.scope, n.source_group.as_deref()))
        .map(|n| (n, l2_to_cosine(n.distance)))
        .filter(|(_, cos)| *cos >= lo && *cos < hi)
        .map(|(n, cos)| SimilarMemory {
            id: n.id.clone(),
            preview: crate::memory::search::truncate_preview(&n.content, 100),
            similarity: cos,
            via: "vector",
            lexical: None,
            group: n.source_group.clone(),
        })
        .collect()
}

/// Add the lexical channel to the vector warnings: active visible memories of the same
/// type sharing the new text's rare terms with a score of at least `min`. Merged by ID
/// (`via: both`), most similar (cosine) first, at most [`MAX_SIMILAR`].
#[allow(clippy::too_many_arguments)]
fn with_lexical(
    conn: &Connection,
    mut out: Vec<SimilarMemory>,
    content: &str,
    embedding: &[f32],
    memory_type: MemoryType,
    vis: &Visibility,
    min: f64,
    exclude: Option<&str>,
) -> Result<Vec<SimilarMemory>> {
    let mut corpus = crate::memory::lexical::Corpus::load(conn)?;
    let me = corpus.add("", memory_type.as_str(), content);
    for (j, score) in corpus.neighbours(me) {
        let c = &corpus.docs[j];
        if Some(c.id.as_str()) == exclude
            || !vis.sees(&c.scope, c.source_group.as_deref())
            || score < min
        {
            continue;
        }
        if let Some(v) = out.iter_mut().find(|v| v.id == c.id) {
            v.via = "both";
            v.lexical = Some(score);
            continue;
        }
        let Some(cos) = stored_cosine(conn, &c.id, embedding)? else {
            continue;
        };
        out.push(SimilarMemory {
            id: c.id.clone(),
            preview: crate::memory::search::truncate_preview(&c.content, 100),
            similarity: cos,
            via: "lexical",
            lexical: Some(score),
            group: c.source_group.clone(),
        });
    }
    out.sort_by(|a, b| {
        b.similarity
            .partial_cmp(&a.similarity)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.id.cmp(&b.id))
    });
    out.truncate(MAX_SIMILAR);
    Ok(out)
}

/// Cosine between `embedding` and a stored memory's vector (both unit length).
pub(crate) fn stored_cosine(conn: &Connection, id: &str, embedding: &[f32]) -> Result<Option<f64>> {
    use rusqlite::OptionalExtension;
    let blob: Option<Vec<u8>> = conn
        .query_row(
            "SELECT embedding FROM memories_vec WHERE id = ?1",
            params![id],
            |r| r.get(0),
        )
        .optional()?;
    Ok(blob.map(|b| {
        super::bytes_to_embedding(&b)
            .iter()
            .zip(embedding)
            .map(|(x, e)| f64::from(*x) * f64::from(*e))
            .sum()
    }))
}

/// Bump an existing memory's confidence and access count (dedup match). A dedup hit
/// is a local touch, so it also restarts the decay clock (`last_accessed`); without
/// that, re-storing a faded memory would raise its base but leave it effectively
/// decayed and eligible for cleanup. Local only: dedup emits no op.
fn update_dedup_match(conn: &Transaction, memory_id: &str) -> Result<()> {
    let now = crate::clock::now().to_rfc3339();
    conn.execute(
        "UPDATE memories SET updated_at = ?1, last_accessed = ?1, confidence = MIN(confidence + 0.1, 1.0), access_count = access_count + 1 WHERE id = ?2",
        params![now, memory_id],
    )?;
    Ok(())
}

/// Insert a new memory row. Returns the SQLite rowid for FTS5 sync.
fn insert_memory(conn: &Transaction, id: &str, new: &NewMemory<'_>) -> Result<i64> {
    let now = crate::clock::now().to_rfc3339();
    let created_at = new.created_at.unwrap_or(&now);
    let updated_at = new.updated_at.unwrap_or(created_at);
    let metadata_json = new.metadata.map(serde_json::to_string).transpose()?;

    conn.execute(
        "INSERT INTO memories (id, type, content, source_group, scope, confidence, access_count, created_at, updated_at, metadata, last_accessed) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, 0, ?7, ?8, ?9, ?10)",
        params![
            id,
            new.memory_type.as_str(),
            new.content,
            new.group,
            new.scope.as_str(),
            new.confidence,
            created_at,
            updated_at,
            metadata_json,
            new.initial_last_accessed,
        ],
    )?;

    Ok(conn.last_insert_rowid())
}

/// Sync the FTS5 index after inserting into the memories table.
///
/// Must use the same rowid as the corresponding `memories` row.
fn insert_fts(
    conn: &Transaction,
    rowid: i64,
    content: &str,
    id: &str,
    memory_type: MemoryType,
) -> Result<()> {
    conn.execute(
        "INSERT INTO memories_fts (rowid, content, id, type) VALUES (?1, ?2, ?3, ?4)",
        params![rowid, content, id, memory_type.as_str()],
    )?;
    Ok(())
}

/// Insert an embedding vector into the vec0 virtual table.
fn insert_vec(conn: &Transaction, id: &str, embedding: &[f32]) -> Result<()> {
    let embedding_bytes = embedding_to_bytes(embedding);
    conn.execute(
        "INSERT INTO memories_vec (id, embedding) VALUES (?1, ?2)",
        params![id, embedding_bytes],
    )?;
    Ok(())
}

/// Check that `old_id` exists and is still active, so a local supersession follows the
/// same rule as remote apply (the first supersession of a memory wins; forgetting wins
/// over everything). Errors name the current successor so the caller can supersede that
/// memory instead.
pub(crate) fn validate_supersede_target(conn: &Connection, old_id: &str) -> Result<()> {
    let current: Option<Option<String>> = conn
        .query_row(
            "SELECT superseded_by FROM memories WHERE id = ?1",
            params![old_id],
            |row| row.get(0),
        )
        .map(Some)
        .or_else(|e| match e {
            rusqlite::Error::QueryReturnedNoRows => Ok(None),
            e => Err(e),
        })?;
    match current {
        None => bail!("supersedes target not found: {old_id}"),
        Some(None) => Ok(()),
        Some(Some(s)) if s == "forgotten" => {
            bail!("supersedes target is forgotten: {old_id}")
        }
        Some(Some(successor)) => bail!(
            "supersedes target {old_id} is already superseded by {successor}; \
             supersede {successor} instead"
        ),
    }
}

/// Mark `old_id` as superseded by `new_id`. Only an active memory can be superseded;
/// callers validate first with [`validate_supersede_target`], and the guard here keeps
/// the update safe even if they don't.
pub(crate) fn set_superseded(conn: &Connection, old_id: &str, new_id: &str) -> Result<()> {
    let rows = conn.execute(
        "UPDATE memories SET superseded_by = ?1 WHERE id = ?2 AND superseded_by IS NULL",
        params![new_id, old_id],
    )?;
    if rows == 0 {
        validate_supersede_target(conn, old_id)?;
        bail!("supersedes target not found: {old_id}");
    }
    Ok(())
}

/// Write an entry to the memory_log audit table.
pub(crate) fn write_audit_log(
    conn: &Connection,
    operation: &str,
    memory_id: &str,
    details: Option<&serde_json::Value>,
) -> Result<()> {
    let now = crate::clock::now().to_rfc3339();
    let details_json = details.map(|d| d.to_string());
    conn.execute(
        "INSERT INTO memory_log (operation, memory_id, details, created_at) VALUES (?1, ?2, ?3, ?4)",
        params![operation, memory_id, details_json, now],
    )?;
    Ok(())
}

/// Re-export the shared embedding_to_bytes helper.
fn embedding_to_bytes(embedding: &[f32]) -> &[u8] {
    super::embedding_to_bytes(embedding)
}

/// `metadata.split_from` of a memory, if it is an atom.
pub(crate) fn split_from_of(conn: &Connection, id: &str) -> Result<Option<String>> {
    use rusqlite::OptionalExtension;
    Ok(conn
        .query_row(
            "SELECT CASE WHEN json_valid(metadata) THEN json_extract(metadata, '$.split_from') END \
             FROM memories WHERE id = ?1",
            params![id],
            |r| r.get::<_, Option<String>>(0),
        )
        .optional()?
        .flatten())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db;

    fn test_db() -> Connection {
        db::load_sqlite_vec();
        let conn = Connection::open_in_memory().unwrap();
        conn.pragma_update(None, "foreign_keys", "ON").unwrap();
        crate::db::schema::init_schema(&conn).unwrap();
        crate::db::migrations::run_migrations(&conn).unwrap();
        conn
    }

    /// Unit vector along dimension 0.
    fn embedding_a() -> Vec<f32> {
        let mut v = vec![0.0f32; 384];
        v[0] = 1.0;
        v
    }

    /// Very similar to embedding_a (cosine sim ~0.997).
    fn embedding_a_similar() -> Vec<f32> {
        let mut v = vec![0.0f32; 384];
        v[0] = 0.99;
        v[1] = 0.07;
        // L2-normalize
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter_mut().for_each(|x| *x /= norm);
        v
    }

    /// Orthogonal to embedding_a (cosine sim = 0.0).
    fn embedding_b() -> Vec<f32> {
        let mut v = vec![0.0f32; 384];
        v[100] = 1.0;
        v
    }

    #[test]
    fn test_store_new_memory() {
        let mut conn = test_db();
        let emb = embedding_a();

        let result = store_memory(
            &mut conn,
            "Rust is a systems language",
            MemoryType::Semantic,
            Scope::Global,
            Some("default"),
            1.0,
            None,
            None,
            &emb,
            0.92,
        )
        .unwrap();

        assert!(!result.deduplicated);
        assert_eq!(result.memory_type, "semantic");
        assert!(result.superseded.is_none());

        // Verify in memories table
        let content: String = conn
            .query_row(
                "SELECT content FROM memories WHERE id = ?1",
                params![result.id],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(content, "Rust is a systems language");

        // Verify in memories_vec
        let vec_id: String = conn
            .query_row(
                "SELECT id FROM memories_vec WHERE id = ?1",
                params![result.id],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(vec_id, result.id);

        // Verify in memories_fts
        let fts_id: String = conn
            .query_row(
                "SELECT id FROM memories_fts WHERE memories_fts MATCH 'rust'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(fts_id, result.id);
    }

    #[test]
    fn test_dedup_same_type_high_similarity() {
        let mut conn = test_db();

        // Store first memory
        let result1 = store_memory(
            &mut conn,
            "Rust is great",
            MemoryType::Semantic,
            Scope::Global,
            Some("default"),
            0.8,
            None,
            None,
            &embedding_a(),
            0.92,
        )
        .unwrap();
        assert!(!result1.deduplicated);

        // Store second with very similar embedding — should dedup
        let result2 = store_memory(
            &mut conn,
            "Rust is great indeed",
            MemoryType::Semantic,
            Scope::Global,
            Some("default"),
            1.0,
            None,
            None,
            &embedding_a_similar(),
            0.92,
        )
        .unwrap();

        assert!(result2.deduplicated);
        assert_eq!(result2.id, result1.id);

        // Verify confidence was boosted
        let confidence: f64 = conn
            .query_row(
                "SELECT confidence FROM memories WHERE id = ?1",
                params![result1.id],
                |row| row.get(0),
            )
            .unwrap();
        assert!((confidence - 0.9).abs() < 0.01);

        // Verify access_count was incremented
        let access_count: u32 = conn
            .query_row(
                "SELECT access_count FROM memories WHERE id = ?1",
                params![result1.id],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(access_count, 1);
    }

    #[test]
    fn test_dedup_different_type_no_dedup() {
        let mut conn = test_db();

        let result1 = store_memory(
            &mut conn,
            "Rust is great",
            MemoryType::Semantic,
            Scope::Global,
            Some("default"),
            1.0,
            None,
            None,
            &embedding_a(),
            0.92,
        )
        .unwrap();

        // Same embedding but different type — should NOT dedup
        let result2 = store_memory(
            &mut conn,
            "Learning Rust today",
            MemoryType::Episodic,
            Scope::Group,
            Some("default"),
            1.0,
            None,
            None,
            &embedding_a(),
            0.92,
        )
        .unwrap();

        assert!(!result2.deduplicated);
        assert_ne!(result2.id, result1.id);
    }

    #[test]
    fn test_dedup_same_type_low_similarity_no_dedup() {
        let mut conn = test_db();

        let result1 = store_memory(
            &mut conn,
            "Rust is great",
            MemoryType::Semantic,
            Scope::Global,
            Some("default"),
            1.0,
            None,
            None,
            &embedding_a(),
            0.92,
        )
        .unwrap();

        // Orthogonal embedding — should NOT dedup
        let result2 = store_memory(
            &mut conn,
            "Python is fun",
            MemoryType::Semantic,
            Scope::Global,
            Some("default"),
            1.0,
            None,
            None,
            &embedding_b(),
            0.92,
        )
        .unwrap();

        assert!(!result2.deduplicated);
        assert_ne!(result2.id, result1.id);
    }

    #[test]
    fn test_supersession() {
        let mut conn = test_db();

        let result1 = store_memory(
            &mut conn,
            "Old fact",
            MemoryType::Semantic,
            Scope::Global,
            Some("default"),
            1.0,
            None,
            None,
            &embedding_a(),
            0.92,
        )
        .unwrap();

        let result2 = store_memory(
            &mut conn,
            "Updated fact",
            MemoryType::Semantic,
            Scope::Global,
            Some("default"),
            1.0,
            None,
            Some(&result1.id),
            &embedding_b(),
            0.92,
        )
        .unwrap();

        assert!(!result2.deduplicated);
        assert_eq!(result2.superseded.as_deref(), Some(result1.id.as_str()));

        // Verify old memory has superseded_by set
        let superseded_by: Option<String> = conn
            .query_row(
                "SELECT superseded_by FROM memories WHERE id = ?1",
                params![result1.id],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(superseded_by.as_deref(), Some(result2.id.as_str()));
    }

    #[test]
    fn test_audit_log_written() {
        let mut conn = test_db();

        let result = store_memory(
            &mut conn,
            "Test memory",
            MemoryType::Semantic,
            Scope::Global,
            Some("default"),
            1.0,
            None,
            None,
            &embedding_a(),
            0.92,
        )
        .unwrap();

        let (op, mid): (String, String) = conn
            .query_row(
                "SELECT operation, memory_id FROM memory_log WHERE memory_id = ?1",
                params![result.id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(op, "create");
        assert_eq!(mid, result.id);
    }

    #[test]
    fn test_confidence_cap() {
        let mut conn = test_db();

        // Store with confidence 0.95
        let result1 = store_memory(
            &mut conn,
            "Capped confidence",
            MemoryType::Semantic,
            Scope::Global,
            Some("default"),
            0.95,
            None,
            None,
            &embedding_a(),
            0.92,
        )
        .unwrap();

        // Dedup — should boost to 1.0 (capped), not 1.05
        let _ = store_memory(
            &mut conn,
            "Capped confidence again",
            MemoryType::Semantic,
            Scope::Global,
            Some("default"),
            1.0,
            None,
            None,
            &embedding_a_similar(),
            0.92,
        )
        .unwrap();

        let confidence: f64 = conn
            .query_row(
                "SELECT confidence FROM memories WHERE id = ?1",
                params![result1.id],
                |row| row.get(0),
            )
            .unwrap();
        assert!((confidence - 1.0).abs() < 0.001);
    }

    #[test]
    fn test_fts_search() {
        let mut conn = test_db();

        store_memory(
            &mut conn,
            "The quantum computer operates at very low temperatures",
            MemoryType::Semantic,
            Scope::Global,
            Some("default"),
            1.0,
            None,
            None,
            &embedding_a(),
            0.92,
        )
        .unwrap();

        let found: bool = conn
            .query_row(
                "SELECT COUNT(*) > 0 FROM memories_fts WHERE memories_fts MATCH 'quantum'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert!(found);
    }

    #[test]
    fn test_supersedes_nonexistent_fails() {
        let mut conn = test_db();

        let result = store_memory(
            &mut conn,
            "Replacing nothing",
            MemoryType::Semantic,
            Scope::Global,
            Some("default"),
            1.0,
            None,
            Some("nonexistent-id"),
            &embedding_a(),
            0.92,
        );

        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("supersedes target not found")
        );
    }

    #[test]
    fn test_dedup_skips_superseded_memories() {
        let mut conn = test_db();

        // Store memory A
        let result1 = store_memory(
            &mut conn,
            "Original fact",
            MemoryType::Semantic,
            Scope::Global,
            Some("default"),
            1.0,
            None,
            None,
            &embedding_a(),
            0.92,
        )
        .unwrap();

        // Supersede A with B (different embedding so no dedup)
        let result2 = store_memory(
            &mut conn,
            "Updated fact",
            MemoryType::Semantic,
            Scope::Global,
            Some("default"),
            1.0,
            None,
            Some(&result1.id),
            &embedding_b(),
            0.92,
        )
        .unwrap();
        assert_eq!(result2.superseded.as_deref(), Some(result1.id.as_str()));

        // Store C with same embedding as A — should NOT dedup against A (it's superseded)
        let result3 = store_memory(
            &mut conn,
            "Another similar fact",
            MemoryType::Semantic,
            Scope::Global,
            Some("default"),
            1.0,
            None,
            None,
            &embedding_a_similar(),
            0.92,
        )
        .unwrap();

        assert!(!result3.deduplicated);
        assert_ne!(result3.id, result1.id);
    }

    const FIXED_ID: &str = "0190aaaa-0000-7000-8000-000000000001";

    fn explicit<'a>(content: &'a str, id: &'a str) -> NewMemory<'a> {
        let mut m = NewMemory::new(
            content,
            MemoryType::Semantic,
            Scope::Global,
            Some("g"),
            0.7,
            None,
        );
        m.id = Some(id);
        m.created_at = Some("2026-01-01T00:00:00+00:00");
        m.updated_at = Some("2026-01-02T00:00:00+00:00");
        m
    }

    #[test]
    fn explicit_id_and_timestamps_are_kept() {
        let mut conn = test_db();
        let r = store_new_memory(
            &mut conn,
            &explicit("synthetic alpha", FIXED_ID),
            &embedding_a(),
            None,
        )
        .unwrap();
        assert_eq!(r.id, FIXED_ID);
        assert!(!r.already_exists);
        let (created, updated, conf): (String, String, f64) = conn
            .query_row(
                "SELECT created_at, updated_at, confidence FROM memories WHERE id = ?1",
                params![FIXED_ID],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap();
        assert_eq!(created, "2026-01-01T00:00:00+00:00");
        assert_eq!(updated, "2026-01-02T00:00:00+00:00");
        assert_eq!(conf, 0.7);
    }

    #[test]
    fn explicit_id_has_fts_and_vec_rows() {
        let mut conn = test_db();
        store_new_memory(
            &mut conn,
            &explicit("synthetic zebra", FIXED_ID),
            &embedding_a(),
            None,
        )
        .unwrap();
        let fts_id: String = conn
            .query_row(
                "SELECT id FROM memories_fts WHERE memories_fts MATCH 'zebra'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(fts_id, FIXED_ID);
        let vec_id: String = conn
            .query_row(
                "SELECT id FROM memories_vec WHERE id = ?1",
                params![FIXED_ID],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(vec_id, FIXED_ID);
    }

    #[test]
    fn existing_id_is_ignored_without_side_effects() {
        let mut conn = test_db();
        store_new_memory(
            &mut conn,
            &explicit("synthetic first", FIXED_ID),
            &embedding_a(),
            None,
        )
        .unwrap();
        let counts = |c: &Connection| -> (i64, i64, i64) {
            (
                c.query_row("SELECT COUNT(*) FROM memories", [], |r| r.get(0))
                    .unwrap(),
                c.query_row("SELECT COUNT(*) FROM memories_vec", [], |r| r.get(0))
                    .unwrap(),
                c.query_row("SELECT COUNT(*) FROM memory_log", [], |r| r.get(0))
                    .unwrap(),
            )
        };
        let before = counts(&conn);

        let r = store_new_memory(
            &mut conn,
            &explicit("synthetic second", FIXED_ID),
            &embedding_b(),
            None,
        )
        .unwrap();
        assert!(r.already_exists);
        assert_eq!(r.id, FIXED_ID);
        assert_eq!(counts(&conn), before);
        let content: String = conn
            .query_row(
                "SELECT content FROM memories WHERE id = ?1",
                params![FIXED_ID],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(content, "synthetic first");
    }

    #[test]
    fn dedup_off_inserts_near_duplicate_but_on_dedups() {
        let mut conn = test_db();
        store_new_memory(
            &mut conn,
            &explicit("synthetic one", FIXED_ID),
            &embedding_a(),
            None,
        )
        .unwrap();

        let other = "0190aaaa-0000-7000-8000-000000000002";
        let off = store_new_memory(
            &mut conn,
            &explicit("synthetic two", other),
            &embedding_a_similar(),
            None,
        )
        .unwrap();
        assert!(!off.deduplicated);
        assert_eq!(off.id, other);

        let third = "0190aaaa-0000-7000-8000-000000000003";
        let on = store_new_memory(
            &mut conn,
            &explicit("synthetic three", third),
            &embedding_a_similar(),
            Some(0.92),
        )
        .unwrap();
        assert!(on.deduplicated);
        assert_ne!(on.id, third);
    }

    #[test]
    fn public_path_still_generates_ids_and_hides_internal_field() {
        let mut conn = test_db();
        let r = store_memory(
            &mut conn,
            "synthetic plain",
            MemoryType::Semantic,
            Scope::Global,
            None,
            1.0,
            None,
            None,
            &embedding_a(),
            0.92,
        )
        .unwrap();
        assert_eq!(uuid::Uuid::parse_str(&r.id).unwrap().get_version_num(), 7);
        let json = serde_json::to_value(&r).unwrap();
        assert!(json.get("already_exists").is_none());
    }
}
