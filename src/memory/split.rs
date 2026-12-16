//! Caller-written split: one long memory becomes several atomic ones.
//!
//! In one transaction: the source exists, is active, visible and not an entity or a
//! catalog row; each atom is stored (dedup off) with `metadata.split_from` set to the
//! source, the source's `source` and `event_at` unless the atom gives its own, and its
//! own `about` links; any link of the source that no atom names goes to the first atom,
//! so no link is lost; then the source is superseded by the first atom. Atoms keep the
//! source's scope and group. Built from existing op kinds (`memory.put`,
//! `relation.put`, `memory.supersede`), so replicas apply it without an upgrade.

use anyhow::{Result, bail};
use rusqlite::{Connection, OptionalExtension, params};
use serde::Serialize;
use std::collections::{HashMap, HashSet};

use super::store::{
    NewMemory, set_superseded, store_new_memory_tx, validate_supersede_target, write_audit_log,
};
use super::types::{MemoryType, Scope};

/// Most atoms one split may write.
pub const MAX_ATOMS: usize = 12;

/// One atom to write.
pub struct Atom<'a> {
    pub content: &'a str,
    pub memory_type: MemoryType,
    /// Entities the atom is about: IDs, names or aliases.
    pub about: &'a [String],
    /// Extra caller metadata; `split_from` and `derived_from` are reserved.
    pub metadata: Option<&'a serde_json::Value>,
}

/// What to split.
pub struct SplitRequest<'a> {
    pub source_id: &'a str,
    pub atoms: &'a [Atom<'a>],
    /// The caller's group; the source must be visible to it.
    pub group: &'a str,
    /// The caller's policy; `None` is the wall rule for `group`.
    pub visibility: Option<&'a crate::memory::visibility::Visibility>,
}

/// One written atom.
#[derive(Debug, Serialize)]
pub struct SplitAtom {
    pub id: String,
    #[serde(rename = "type")]
    pub memory_type: String,
    /// Entities linked, the source's leftover links included on the first atom.
    pub about: Vec<String>,
    /// Characters over [`super::store::LONG_CHARS`], if the atom is still long.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub too_long: Option<usize>,
}

/// The committed split.
#[derive(Debug, Serialize)]
pub struct SplitResult {
    pub source: String,
    /// The atom that supersedes the source (the first).
    pub superseded_by: String,
    pub atoms: Vec<SplitAtom>,
    /// Links of the source that no atom named, moved to the first atom.
    pub carried_links: Vec<String>,
    /// Such links to entities the caller can't see, moved too but not named.
    #[serde(skip_serializing_if = "is_zero")]
    pub hidden_links: usize,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

/// Whether the caller may see memory `id`.
fn sees(conn: &Connection, id: &str, vis: &crate::memory::visibility::Visibility) -> Result<bool> {
    let row: Option<(String, Option<String>)> = conn
        .query_row(
            "SELECT scope, source_group FROM memories WHERE id = ?1",
            params![id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()?;
    Ok(row.is_some_and(|(scope, group)| vis.sees(&scope, group.as_deref())))
}

/// Checks that need no database: run before embedding or opening a transaction.
pub fn precheck(req: &SplitRequest<'_>) -> Result<()> {
    if req.atoms.len() < 2 {
        bail!("a split needs at least 2 atoms (to rewrite one memory, store it with supersedes)");
    }
    if req.atoms.len() > MAX_ATOMS {
        bail!(
            "at most {MAX_ATOMS} atoms per split (got {})",
            req.atoms.len()
        );
    }
    let mut seen = HashSet::new();
    for (i, a) in req.atoms.iter().enumerate() {
        if a.content.trim().is_empty() {
            bail!("atom {i}: content must not be empty");
        }
        if !seen.insert(a.content.trim()) {
            bail!("atom {i}: same content as an earlier atom");
        }
        if a.memory_type == MemoryType::Entity {
            bail!(
                "atom {i}: atoms are facts, procedures or episodes; enrich an entity with store_memory supersedes"
            );
        }
        if let Some(m) = a.metadata {
            if !m.is_object() {
                bail!("atom {i}: metadata must be an object");
            }
            for k in ["split_from", "derived_from", "catalog"] {
                if m.get(k).is_some() {
                    bail!("atom {i}: metadata.{k} is reserved");
                }
            }
        }
    }
    Ok(())
}

/// `superseded_by, scope, source_group, type, metadata, confidence` of the source.
type SourceRow = (
    Option<String>,
    String,
    Option<String>,
    String,
    Option<String>,
    f64,
);

const SOURCE_SQL: &str = "SELECT superseded_by, scope, source_group, type, metadata, confidence \
     FROM memories WHERE id = ?1";

/// Validate and commit a split. `embeddings[i]` is the embedding of atom `i`.
pub fn split(
    conn: &mut Connection,
    req: &SplitRequest<'_>,
    embeddings: &[Vec<f32>],
) -> Result<SplitResult> {
    precheck(req)?;
    if embeddings.len() != req.atoms.len() {
        bail!("one embedding per atom expected");
    }
    let tx = conn.transaction()?;
    let wall;
    let vis = match req.visibility {
        Some(v) => v,
        None => {
            wall = crate::memory::visibility::Visibility::wall(req.group);
            &wall
        }
    };
    let id = req.source_id;
    let row: Option<SourceRow> = tx
        .query_row(SOURCE_SQL, params![id], |r| {
            Ok((
                r.get(0)?,
                r.get(1)?,
                r.get(2)?,
                r.get(3)?,
                r.get(4)?,
                r.get(5)?,
            ))
        })
        .optional()?;
    let Some((superseded_by, scope, src_group, src_type, src_meta, confidence)) = row else {
        bail!("source {id} not found");
    };
    // Hidden sources look like missing ones, so nothing leaks about other groups.
    if !vis.sees(&scope, src_group.as_deref()) {
        bail!("source {id} not found");
    }
    if vis.mode == crate::memory::visibility::Mode::Rank
        && vis.caller_isolated()
        && src_group.as_deref() != Some(req.group)
    {
        bail!(
            "source {id} belongs to another group; an isolated group splits only its own memories"
        );
    }
    if src_type == "entity" {
        bail!("source {id} is an entity; entities are anchors and are not split");
    }
    match superseded_by.as_deref() {
        None => {}
        Some("forgotten") => bail!("source {id} is forgotten"),
        Some(s) => bail!("source {id} is already superseded by {s}"),
    }
    let scope: Scope = scope.parse().map_err(|e: String| anyhow::anyhow!(e))?;
    let src_meta: serde_json::Value = src_meta
        .and_then(|m| serde_json::from_str(&m).ok())
        .unwrap_or_else(|| serde_json::json!({}));

    let mut atoms = Vec::with_capacity(req.atoms.len());
    let mut named: HashSet<String> = HashSet::new();
    for (a, emb) in req.atoms.iter().zip(embeddings) {
        let mut metadata = a.metadata.cloned().unwrap_or_else(|| serde_json::json!({}));
        for k in ["source", "event_at"] {
            if metadata.get(k).is_none()
                && let Some(v) = src_meta.get(k)
            {
                metadata[k] = v.clone();
            }
        }
        metadata["split_from"] = serde_json::json!(id);
        let new = NewMemory::new(
            a.content,
            a.memory_type,
            scope,
            src_group.as_deref(),
            // Atoms are as certain as their source, not fresher.
            confidence,
            Some(&metadata),
        );
        let stored = store_new_memory_tx(&tx, &new, emb, None)?;
        let mut about = Vec::new();
        for h in a.about {
            let l = super::about::link_tx(&tx, &stored.id, h, vis)?;
            named.insert(l.entity.clone());
            about.push(l.entity);
        }
        let chars = a.content.chars().count();
        atoms.push(SplitAtom {
            id: stored.id,
            memory_type: a.memory_type.as_str().to_string(),
            about,
            too_long: (chars > super::store::LONG_CHARS).then_some(chars),
        });
    }
    let first = atoms[0].id.clone();
    // Every link moves, hidden ones too (as `relations::carry` does), so another group
    // never loses a link to its own entity; only visible ones are named back.
    let all =
        crate::memory::visibility::Visibility::new("", crate::memory::visibility::Mode::Rank, &[]);
    let mut carried_links = Vec::new();
    let mut hidden_links = 0;
    // Errors here may concern entities the caller can't see: logged in full, returned
    // without their IDs.
    let hidden = |e: anyhow::Error| {
        tracing::warn!(error = %e, source = id, "split: carrying the source's links failed");
        anyhow::anyhow!("a link of the source to an entity outside your group could not be carried")
    };
    let leftover = super::about::effective_links(&tx, id, &all).map_err(hidden)?;
    for l in leftover {
        if named.contains(&l.entity) {
            continue;
        }
        // An error about an entity the caller can't see must not name it.
        let visible = sees(&tx, &l.entity, vis)?;
        if let Err(e) = super::about::link_tx(&tx, &first, &l.entity, &all) {
            return Err(if visible { e } else { hidden(e) });
        }
        if visible {
            atoms[0].about.push(l.entity.clone());
            carried_links.push(l.entity);
        } else {
            hidden_links += 1;
        }
    }

    validate_supersede_target(&tx, id)?;
    set_superseded(&tx, id, &first)?;
    tx.execute(
        "UPDATE memories SET updated_at = ?1 WHERE id = ?2",
        params![crate::clock::now().to_rfc3339(), id],
    )?;
    write_audit_log(
        &tx,
        "supersede",
        id,
        Some(&serde_json::json!({"superseded_by": &first})),
    )?;
    crate::sync::log::emit(
        &tx,
        crate::sync::ops::Op::MemorySupersede {
            old_id: id.to_string(),
            new_id: first.clone(),
        },
    )?;
    write_audit_log(
        &tx,
        "compact",
        &first,
        Some(&serde_json::json!({"action": "split", "source": id, "atoms": atoms.len()})),
    )?;
    tx.commit()?;
    Ok(SplitResult {
        source: id.to_string(),
        superseded_by: first,
        atoms,
        carried_links,
        hidden_links,
    })
}

/// Atom IDs by the memory they were split from: one scan, for callers that look up
/// many sources.
pub fn split_map(conn: &Connection) -> Result<HashMap<String, Vec<String>>> {
    let mut stmt = conn.prepare_cached(
        "SELECT id, json_extract(metadata, '$.split_from') FROM memories \
         WHERE json_valid(metadata) AND json_type(metadata, '$.split_from') = 'text'",
    )?;
    let mut map: HashMap<String, Vec<String>> = HashMap::new();
    for row in stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
        let (id, from) = row?;
        map.entry(from).or_default().push(id);
    }
    Ok(map)
}

/// The current versions of the atoms split from `id`, for review queues: an atom
/// corrected, re-filed or split again later still counts, through its heads.
pub fn atoms_of(
    conn: &Connection,
    map: &HashMap<String, Vec<String>>,
    id: &str,
) -> Result<Vec<String>> {
    let mut chain = conn.prepare_cached("SELECT superseded_by FROM memories WHERE id = ?1")?;
    let mut seen: HashSet<String> = HashSet::from([id.to_string()]);
    let mut todo: Vec<String> = vec![id.to_string()];
    let mut heads = Vec::new();
    while let Some(at) = todo.pop() {
        if seen.len() > crate::memory::entities::MAX_CHAIN * MAX_ATOMS {
            break;
        }
        for a in map.get(&at).into_iter().flatten() {
            // Every version of the atom, so atoms split from any of them are found too.
            let mut v = Some(a.clone());
            let mut hops = 0;
            while let Some(cur) = v.take() {
                if !seen.insert(cur.clone()) || hops > crate::memory::entities::MAX_CHAIN {
                    break;
                }
                hops += 1;
                todo.push(cur.clone());
                let next: Option<String> = chain
                    .query_row(params![cur], |r| r.get(0))
                    .optional()?
                    .flatten();
                match next {
                    Some(n) if n != crate::memory::FORGOTTEN_MARKER => v = Some(n),
                    Some(_) => {}
                    None => {
                        if !heads.contains(&cur) {
                            heads.push(cur);
                        }
                    }
                }
            }
        }
    }
    Ok(heads)
}
