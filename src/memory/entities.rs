//! Entity names, kinds, handle resolution and supersession lineage.
//!
//! Resolution scans the active visible entity catalogue directly, never the text
//! index, so a name matches exactly after normalization or not at all.

use anyhow::{Result, bail};
use rusqlite::{Connection, OptionalExtension, params};
use serde::Serialize;
use serde_json::Value;
use unicode_normalization::UnicodeNormalization;

use super::visibility::Visibility;

/// Allowed `metadata.kind` values for entities.
pub const KINDS: [&str; 8] = [
    "org", "product", "repo", "service", "system", "person", "tool", "other",
];
const NO_ENTITY: &str = "no entity with that ID, name or alias";
const CREATE_HINT: &str = "If it names a real system, tool, repo, person or org that will be \
     referred to again, recall it first in case it has another name, then store it as an entity \
     (type \"entity\", metadata.name and metadata.kind) and retry; otherwise use an existing \
     entity or leave the link out.";
/// Hops `current` follows, and depth `lineage` walks back.
pub const MAX_CHAIN: usize = 64;
/// Ancestors `lineage` accepts before failing.
pub const MAX_FAN_IN: usize = 256;

/// NFKC, lowercase, trimmed, whitespace collapsed.
pub fn normalize(s: &str) -> String {
    let n: String = s.nfkc().collect::<String>().to_lowercase();
    n.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// `metadata.name`, as stored.
pub fn name_of(meta: Option<&Value>) -> Option<String> {
    meta?
        .get("name")?
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// `metadata.kind`, as stored.
pub fn kind_of(meta: Option<&Value>) -> Option<String> {
    meta?.get("kind")?.as_str().map(str::to_string)
}

/// Normalized name, aliases and `local.aliases`, deduplicated, name first.
pub fn names_of(meta: Option<&Value>) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(n) = name_of(meta) {
        out.push(normalize(&n));
    }
    for a in [
        meta.and_then(|m| m.get("aliases")),
        meta.and_then(|m| m.get("local"))
            .and_then(|l| l.get("aliases")),
    ]
    .into_iter()
    .flatten()
    .filter_map(Value::as_array)
    {
        for v in a.iter().filter_map(Value::as_str) {
            let n = normalize(v);
            if !n.is_empty() && !out.contains(&n) {
                out.push(n);
            }
        }
    }
    out
}

/// Check entity metadata written by an agent: a kind, if present, must be known.
pub fn validate_entity_metadata(meta: Option<&Value>) -> Result<()> {
    if let Some(k) = meta.and_then(|m| m.get("kind")) {
        match k.as_str() {
            Some(k) if KINDS.contains(&k) => {}
            _ => bail!("metadata.kind must be one of {}", KINDS.join(", ")),
        }
    }
    if let Some(n) = meta.and_then(|m| m.get("name"))
        && !n.is_string()
    {
        bail!("metadata.name must be a string");
    }
    super::catalog::validate_shape(meta)
}

/// Outcome of resolving a handle (an ID, a name or an alias).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "status", rename_all = "lowercase")]
pub enum Resolution {
    Resolved { id: String },
    Unresolved { reason: String },
    Ambiguous { candidates: Vec<String> },
}

impl Resolution {
    /// As `require`, for a link being written: an unknown name also says when the
    /// entity is worth creating, so the writer neither drops the link nor mislinks it.
    pub fn require_for_link(self, handle: &str) -> Result<String> {
        match self {
            Self::Unresolved { reason } if reason == NO_ENTITY => {
                bail!("unresolved handle {handle:?}: {reason}. {CREATE_HINT}")
            }
            other => other.require(handle),
        }
    }

    /// The resolved ID, or an error naming the handle.
    pub fn require(self, handle: &str) -> Result<String> {
        match self {
            Self::Resolved { id } => Ok(id),
            Self::Unresolved { reason } => bail!("unresolved handle {handle:?}: {reason}"),
            Self::Ambiguous { candidates } => bail!(
                "ambiguous handle {handle:?}: matches {}",
                candidates.join(", ")
            ),
        }
    }
}

struct CatalogueRow {
    id: String,
    metadata: Option<Value>,
}

/// Active entities visible to the caller, oldest first.
fn catalogue(conn: &Connection, vis: &Visibility) -> Result<Vec<CatalogueRow>> {
    let sql = format!(
        "SELECT m.id, m.metadata FROM memories m \
         WHERE m.type = 'entity' AND m.superseded_by IS NULL AND {} \
         ORDER BY m.created_at, m.id",
        vis.sql("m")
    );
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt
        .query_map([], |r| {
            let meta: Option<String> = r.get(1)?;
            Ok(CatalogueRow {
                id: r.get(0)?,
                metadata: meta.and_then(|s| serde_json::from_str(&s).ok()),
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

/// Active visible entities with any of these normalized names or aliases, except
/// `exclude`. Oldest first.
pub fn find_by_names(
    conn: &Connection,
    names: &[String],
    vis: &Visibility,
    exclude: Option<&str>,
) -> Result<Vec<String>> {
    if names.is_empty() {
        return Ok(Vec::new());
    }
    Ok(catalogue(conn, vis)?
        .into_iter()
        .filter(|row| Some(row.id.as_str()) != exclude)
        .filter(|row| {
            names_of(row.metadata.as_ref())
                .iter()
                .any(|n| names.contains(n))
        })
        .map(|row| row.id)
        .collect())
}

/// Resolve a handle: an ID resolves to itself, then forward; otherwise an exact
/// normalized name or alias match in the visible catalogue.
pub fn resolve(conn: &Connection, handle: &str, vis: &Visibility) -> Result<Resolution> {
    let is_id: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM memories WHERE id = ?1)",
        params![handle],
        |r| r.get(0),
    )?;
    if is_id {
        return current(conn, handle, vis);
    }
    let wanted = normalize(handle);
    if wanted.is_empty() {
        return Ok(Resolution::Unresolved {
            reason: "empty handle".into(),
        });
    }
    // A forked catalog row has two active rows; both name the same head, and a head
    // the caller can't see is no hit at all.
    let mut hits: Vec<String> = Vec::new();
    for h in find_by_names(conn, std::slice::from_ref(&wanted), vis, None)? {
        if let Resolution::Resolved { id: head } = current(conn, &h, vis)?
            && !hits.contains(&head)
        {
            hits.push(head);
        }
    }
    Ok(match hits.len() {
        0 => Resolution::Unresolved {
            reason: NO_ENTITY.into(),
        },
        1 => Resolution::Resolved {
            id: hits.into_iter().next().unwrap_or_default(),
        },
        _ => Resolution::Ambiguous { candidates: hits },
    })
}

/// Follow the winning `superseded_by` chain to an active visible entity.
pub fn current(conn: &Connection, id: &str, vis: &Visibility) -> Result<Resolution> {
    match current_memory(conn, id)? {
        Err(reason) => Ok(Resolution::Unresolved { reason }),
        Ok(end) => {
            let (ty, scope, group): (String, String, Option<String>) = conn.query_row(
                "SELECT type, scope, source_group FROM memories WHERE id = ?1",
                params![end],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )?;
            if ty != "entity" {
                return Ok(Resolution::Unresolved {
                    reason: format!("{end} is a {ty} memory, not an entity"),
                });
            }
            if !vis.sees(&scope, group.as_deref()) {
                return Ok(Resolution::Unresolved {
                    reason: format!("{end} is not visible to group {}", vis.group),
                });
            }
            Ok(Resolution::Resolved { id: end })
        }
    }
}

/// The active end of a memory's supersession chain, of any type, or why there is
/// none. See [`resolve_chain`].
pub fn current_memory(conn: &Connection, id: &str) -> Result<std::result::Result<String, String>> {
    Ok(match resolve_chain(conn, id)? {
        End::Active(end) => Ok(end),
        End::Missing(at) => Err(format!("{at} does not exist")),
        End::Forgotten(at) => Err(format!("{at} is forgotten")),
        End::Cycle(at) => Err(format!("supersession cycle at {at}")),
        End::TooLong => Err(format!(
            "supersession chain from {id} exceeds {MAX_CHAIN} hops"
        )),
    })
}

/// Where a supersession chain ends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum End {
    Active(String),
    Missing(String),
    Forgotten(String),
    Cycle(String),
    TooLong,
}

/// SQL for a row's catalog key; the v9 index is on exactly this expression, partial on
/// `type = 'entity'`. NULL for invalid JSON, so a bad row never fails a query.
pub const KEY_SQL: &str =
    "(CASE WHEN json_valid(metadata) THEN json_extract(metadata, '$.catalog.key') END)";

/// A well-formed catalog key: `<source>:<key>`, source `[a-z][a-z0-9-]*`, key non-empty.
pub fn valid_key(k: &str) -> bool {
    let Some((src, rest)) = k.split_once(':') else {
        return false;
    };
    let mut c = src.chars();
    c.next().is_some_and(|f| f.is_ascii_lowercase())
        && c.all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '-')
        && !rest.is_empty()
}

/// `metadata.catalog.key` when the whole `catalog` object is well-formed.
pub fn catalog_key_of(meta: Option<&Value>) -> Option<String> {
    let c = meta?.get("catalog")?;
    if !super::catalog::catalog_ok(c) {
        return None;
    }
    c.get("key")?.as_str().map(str::to_string)
}

/// The catalog key of an entity row, if it has a well-formed one.
pub fn key_of_row(conn: &Connection, id: &str) -> Result<Option<String>> {
    let row: Option<(String, Option<String>)> = conn
        .prepare_cached("SELECT type, metadata FROM memories WHERE id = ?1")?
        .query_row(params![id], |r| Ok((r.get(0)?, r.get(1)?)))
        .optional()?;
    Ok(match row {
        Some((ty, Some(meta))) if ty == "entity" => {
            catalog_key_of(serde_json::from_str::<Value>(&meta).ok().as_ref())
        }
        _ => None,
    })
}

/// Entity rows whose well-formed catalog carries `key`, in `order`.
fn keyed_rows(conn: &Connection, key: &str, active: bool, order: &str) -> Result<Vec<String>> {
    let sql = format!(
        "SELECT id, metadata FROM memories WHERE type = 'entity' AND {KEY_SQL} = ?1 {} ORDER BY {order}",
        if active {
            "AND superseded_by IS NULL"
        } else {
            ""
        }
    );
    let rows: Vec<(String, Option<String>)> = conn
        .prepare_cached(&sql)?
        .query_map(params![key], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<Result<_, _>>()?;
    Ok(rows
        .into_iter()
        .filter(|(_, m)| {
            catalog_key_of(
                m.as_deref()
                    .and_then(|m| serde_json::from_str(m).ok())
                    .as_ref(),
            )
            .is_some()
        })
        .map(|(id, _)| id)
        .collect())
}

/// Every entity row carrying `key`, in any state, oldest first.
pub fn key_members(conn: &Connection, key: &str) -> Result<Vec<String>> {
    keyed_rows(conn, key, false, "created_at, id")
}

/// Active entity rows carrying `key`, newest `(created_at, id)` first. More than one is
/// a fork; the first is the head on every machine.
pub fn key_heads(conn: &Connection, key: &str) -> Result<Vec<String>> {
    keyed_rows(conn, key, true, "created_at DESC, id DESC")
}

/// Follow the winning `superseded_by` chain from `id`, at most [`MAX_CHAIN`] edges. At
/// the first catalog row the walk jumps to its key's head: keyed identity has no depth.
pub fn resolve_chain(conn: &Connection, id: &str) -> Result<End> {
    let mut at = id.to_string();
    let mut seen = std::collections::HashSet::new();
    let mut stmt =
        conn.prepare_cached("SELECT superseded_by, type, metadata FROM memories WHERE id = ?1")?;
    for _ in 0..=MAX_CHAIN {
        if !seen.insert(at.clone()) {
            return Ok(End::Cycle(at));
        }
        let row: Option<(Option<String>, String, Option<String>)> = stmt
            .query_row(params![at], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .optional()?;
        let Some((next, ty, meta)) = row else {
            return Ok(End::Missing(at));
        };
        if ty == "entity"
            && let Some(key) = meta
                .as_deref()
                .and_then(|m| serde_json::from_str::<Value>(m).ok())
                .and_then(|m| catalog_key_of(Some(&m)))
        {
            return Ok(match key_heads(conn, &key)?.into_iter().next() {
                Some(head) => End::Active(head),
                None => End::Forgotten(at),
            });
        }
        match next {
            None => return Ok(End::Active(at)),
            Some(n) if n == crate::memory::FORGOTTEN_MARKER => return Ok(End::Forgotten(at)),
            Some(n) => at = n,
        }
    }
    Ok(End::TooLong)
}

/// Most members one catalog identity may be given (pre-catalog ancestry included).
pub const MAX_CATALOG_MEMBERS: usize = 256;

/// A lineage larger than the reader accepts: a checked state, never a storage failure.
#[derive(Debug)]
pub struct LineageOverflow {
    pub id: String,
    pub limit: usize,
}

impl std::fmt::Display for LineageOverflow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "lineage of {} has more than {} members",
            self.id, self.limit
        )
    }
}

impl std::error::Error for LineageOverflow {}

/// `roots` plus everything whose chain reaches one of them, walked back at most
/// [`MAX_CHAIN`] hops from each; `None` once more than `limit` members are found.
fn walk(conn: &Connection, roots: Vec<String>, limit: usize) -> Result<Option<Vec<String>>> {
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for r in &roots {
        if seen.insert(r.clone()) {
            out.push(r.clone());
        }
    }
    let mut stmt = conn.prepare_cached("SELECT id FROM memories WHERE superseded_by = ?1")?;
    for root in roots {
        let mut frontier = vec![root];
        for _ in 0..MAX_CHAIN {
            let mut next = Vec::new();
            for at in &frontier {
                for row in stmt.query_map(params![at], |r| r.get::<_, String>(0))? {
                    let prev = row?;
                    if seen.insert(prev.clone()) {
                        out.push(prev.clone());
                        next.push(prev);
                    }
                }
            }
            if out.len() > limit {
                return Ok(None);
            }
            if next.is_empty() {
                break;
            }
            frontier = next;
        }
    }
    Ok((out.len() <= limit).then_some(out))
}

/// `id` plus every memory whose chain reaches it, walked back on
/// `idx_memories_superseded`. For a catalog row: every row with its key, plus the walk
/// back from each. A [`LineageOverflow`] error above [`MAX_FAN_IN`] ancestors.
pub fn lineage(conn: &Connection, id: &str) -> Result<Vec<String>> {
    let mut roots = vec![id.to_string()];
    // A catalog identity reads up to the same bound it admits.
    let limit = match key_of_row(conn, id)? {
        Some(key) => {
            roots.extend(key_members(conn, &key)?);
            MAX_CATALOG_MEMBERS
        }
        None => MAX_FAN_IN + 1,
    };
    walk(conn, roots, limit)?.ok_or_else(|| {
        anyhow::Error::new(LineageOverflow {
            id: id.to_string(),
            limit,
        })
    })
}

/// Distinct well-formed textual catalog keys on entity rows (active ones only, or all).
/// A malformed value (a number, a bad key) is skipped, never an error.
pub fn catalog_keys(conn: &Connection, active_only: bool) -> Result<Vec<String>> {
    let sql = format!(
        "SELECT DISTINCT {KEY_SQL} FROM memories WHERE type = 'entity' AND {KEY_SQL} IS NOT NULL {} ORDER BY 1",
        if active_only {
            "AND superseded_by IS NULL"
        } else {
            ""
        }
    );
    let vals: Vec<rusqlite::types::Value> = conn
        .prepare_cached(&sql)?
        .query_map([], |r| r.get(0))?
        .collect::<Result<_, _>>()?;
    Ok(vals
        .into_iter()
        .filter_map(|v| match v {
            rusqlite::types::Value::Text(k) if valid_key(&k) => Some(k),
            _ => None,
        })
        .collect())
}

/// Members the identity of `key` would have with `extra` (an adoption candidate) and one
/// new row; `None` when that exceeds [`MAX_CATALOG_MEMBERS`].
pub fn admits(conn: &Connection, key: &str, extra: Option<&str>) -> Result<bool> {
    let mut roots = key_members(conn, key)?;
    roots.extend(extra.map(str::to_string));
    Ok(walk(conn, roots, MAX_CATALOG_MEMBERS - 1)?.is_some())
}

/// Every ID a subject's rejections may be recorded under: a catalog identity's members
/// (pre-catalog ancestry included), otherwise the subject alone.
pub fn subject_family(conn: &Connection, subject: &str) -> Result<Vec<String>> {
    // A forgotten catalog identity keeps its family, so old rejections still hold.
    let at = match resolve_chain(conn, subject)? {
        End::Active(head) => head,
        End::Forgotten(at) => at,
        _ => return Ok(vec![subject.to_string()]),
    };
    if key_of_row(conn, &at)?.is_some() {
        return lineage(conn, &at);
    }
    Ok(vec![subject.to_string()])
}

/// Members of catalog identities, pre-catalog ancestry included, split by whether the
/// identity is within [`MAX_CATALOG_MEMBERS`]. Small: one entry per catalog version.
#[derive(Debug, Default)]
pub struct KeyedIds {
    pub members: std::collections::HashSet<String>,
    /// Members of identities over the bound: reading them is a checked error.
    pub overflow: std::collections::HashSet<String>,
}

/// [`KeyedIds`] for every catalog key.
pub fn keyed_ids(conn: &Connection) -> Result<KeyedIds> {
    let mut out = KeyedIds::default();
    for k in catalog_keys(conn, false)? {
        let members = key_members(conn, &k)?;
        let all = walk(conn, members, usize::MAX)?.unwrap_or_default();
        if all.len() > MAX_CATALOG_MEMBERS {
            out.overflow.extend(all);
        } else {
            out.members.extend(all);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization() {
        assert_eq!(normalize("  Game   Safety\t"), "game safety");
        assert_eq!(normalize("ＲＭ３"), "rm3");
    }

    #[test]
    fn names_dedupe_and_keep_name_first() {
        let m = serde_json::json!({"name": "RM3", "aliases": ["rm3", "Realtime Moderation"]});
        assert_eq!(names_of(Some(&m)), vec!["rm3", "realtime moderation"]);
    }

    #[test]
    fn kind_validation() {
        assert!(validate_entity_metadata(Some(&serde_json::json!({"kind": "repo"}))).is_ok());
        assert!(validate_entity_metadata(Some(&serde_json::json!({"kind": "team"}))).is_err());
        assert!(validate_entity_metadata(None).is_ok());
    }
}
