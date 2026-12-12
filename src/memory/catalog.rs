//! Catalog rows: entities whose `metadata.catalog.key` ties them to an outside source.
//!
//! The source owns the whole row except `metadata.local`; only `loci map seed` writes the
//! rest. Every supersession of a catalog row carries its edges and links to the new head.

use anyhow::{Result, bail};
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::Value;

use super::entities;
use super::visibility::{Mode, Visibility};

/// Who is writing: agents through MCP, or the system (seed, import, sync apply).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Author {
    Agent,
    #[default]
    System,
}

/// A well-formed `catalog` object: a valid key, and only the known fields.
pub fn catalog_ok(c: &Value) -> bool {
    let Some(obj) = c.as_object() else {
        return false;
    };
    obj.get("key")
        .and_then(Value::as_str)
        .is_some_and(entities::valid_key)
        && obj.iter().all(|(k, v)| match k.as_str() {
            "key" => true,
            "missing_since" => v.is_string(),
            "claims" => valid_claims(v),
            _ => false,
        })
}

/// Shape of `catalog`, `local` and path entries on entity metadata.
pub fn validate_shape(meta: Option<&Value>) -> Result<()> {
    let Some(meta) = meta else { return Ok(()) };
    if let Some(c) = meta.get("catalog") {
        let Some(obj) = c.as_object() else {
            bail!("metadata.catalog must be an object");
        };
        match obj.get("key").and_then(Value::as_str) {
            Some(k) if entities::valid_key(k) => {}
            _ => bail!("metadata.catalog.key must be \"<source>:<key>\""),
        }
        for (k, v) in obj {
            match k.as_str() {
                "key" => {}
                "missing_since" if v.is_string() => {}
                "claims" if valid_claims(v) => {}
                _ => bail!("metadata.catalog.{k} is not allowed or malformed"),
            }
        }
    }
    if let Some(l) = meta.get("local") {
        let Some(obj) = l.as_object() else {
            bail!("metadata.local must be an object");
        };
        for (k, v) in obj {
            match k.as_str() {
                "aliases" if string_array(v) => {}
                "paths" if string_array(v) => check_paths(v, "metadata.local.paths")?,
                _ => bail!("metadata.local holds only aliases and paths (got {k})"),
            }
        }
    }
    if let Some(p) = meta.get("paths") {
        if !string_array(p) {
            bail!("metadata.paths must be an array of strings");
        }
        check_paths(p, "metadata.paths")?;
    }
    Ok(())
}

fn string_array(v: &Value) -> bool {
    v.as_array().is_some_and(|a| a.iter().all(Value::is_string))
}

fn valid_claims(v: &Value) -> bool {
    v.as_array().is_some_and(|a| {
        a.iter().all(|c| match c.as_array().map(Vec::as_slice) {
            Some([p, o]) => p.is_string() && o.as_str().is_some_and(entities::valid_key),
            _ => false,
        })
    })
}

fn check_paths(v: &Value, field: &str) -> Result<()> {
    for p in v.as_array().into_iter().flatten().filter_map(Value::as_str) {
        if !valid_path(p) {
            bail!("{field}: {p:?} must be <repo>/<relative path>, without . or ..");
        }
    }
    Ok(())
}

/// `<repo>/<relative path>`: at least two components, none empty, `.` or `..`.
pub fn valid_path(p: &str) -> bool {
    let parts: Vec<&str> = p.split('/').collect();
    parts.len() >= 2
        && parts
            .iter()
            .all(|c| !c.is_empty() && *c != "." && *c != "..")
}

/// Path entries of an entity: `paths` and `local.paths`, as components.
pub fn paths_of(meta: Option<&Value>) -> Vec<Vec<String>> {
    let mut out = Vec::new();
    for v in [
        meta.and_then(|m| m.get("paths")),
        meta.and_then(|m| m.get("local"))
            .and_then(|l| l.get("paths")),
    ]
    .into_iter()
    .flatten()
    {
        for p in v.as_array().into_iter().flatten().filter_map(Value::as_str) {
            if valid_path(p) {
                out.push(p.split('/').map(str::to_string).collect());
            }
        }
    }
    out
}

struct Row {
    ty: String,
    content: String,
    scope: String,
    group: Option<String>,
    metadata: Value,
}

fn row(conn: &Connection, id: &str) -> Result<Option<Row>> {
    Ok(conn
        .query_row(
            "SELECT type, content, scope, source_group, metadata FROM memories WHERE id = ?1",
            params![id],
            |r| {
                let meta: Option<String> = r.get(4)?;
                Ok(Row {
                    ty: r.get(0)?,
                    content: r.get(1)?,
                    scope: r.get(2)?,
                    group: r.get(3)?,
                    metadata: meta
                        .and_then(|m| serde_json::from_str(&m).ok())
                        .unwrap_or(Value::Null),
                })
            },
        )
        .optional()?)
}

/// What an agent write may do to the catalog. Returns the metadata to store when it
/// supersedes a catalog row (the old row's, with the caller's `local`).
pub fn check_agent_write(
    conn: &Connection,
    new: &super::store::NewMemory<'_>,
) -> Result<Option<Value>> {
    let catalog_old = match new.supersedes {
        Some(old) => entities::key_of_row(conn, old)?.map(|_| old),
        None => None,
    };
    let Some(old_id) = catalog_old else {
        if new.metadata.is_some_and(|m| m.get("catalog").is_some()) {
            bail!("metadata.catalog is written only by `loci map seed`");
        }
        return Ok(None);
    };
    let Some(old) = row(conn, old_id)? else {
        bail!("memory not found: {old_id}");
    };
    let refuse = |field: &str| -> Result<Option<Value>> {
        bail!(
            "{old_id} is a catalog row: only metadata.local may change ({field} differs); pass the current value or omit it"
        )
    };
    if new.memory_type.as_str() != old.ty {
        return refuse("type");
    }
    if new.content != old.content {
        return refuse("content");
    }
    if new.scope.as_str() != old.scope {
        return refuse("scope");
    }
    if new.group != old.group.as_deref() {
        return refuse("group");
    }
    let mut merged = old.metadata.clone();
    if let Some(Value::Object(given)) = new.metadata {
        for (k, v) in given {
            if k == "local" {
                merged["local"] = v.clone();
            } else if old.metadata.get(k) != Some(v) {
                return refuse(&format!("metadata.{k}"));
            }
        }
    }
    Ok(Some(merged))
}

/// Fail before a replacement would take a catalog identity past
/// [`entities::MAX_CATALOG_MEMBERS`].
pub fn check_bound(conn: &Connection, old_id: &str) -> Result<()> {
    if let Some(key) = entities::key_of_row(conn, old_id)?
        && !entities::admits(conn, &key, None)?
    {
        bail!(
            "versions_full: {key} already has {} versions, the most a catalog row may have",
            entities::MAX_CATALOG_MEMBERS
        );
    }
    Ok(())
}

/// Every effective structural edge with `old` as an endpoint, moved to `new` (create,
/// then delete); every outgoing `about` link of `old`, linked again from `new`. Returns
/// the number of edges moved.
pub fn carry_links(conn: &Connection, old: &str, new: &str) -> Result<usize> {
    let edges: Vec<(String, String, String, String)> = conn
        .prepare(
            "SELECT id, subject_id, predicate, object_id FROM entity_relations \
             WHERE predicate <> 'about' AND (subject_id = ?1 OR object_id = ?1) \
             ORDER BY created_at, id",
        )?
        .query_map(params![old], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
        })?
        .collect::<Result<_, _>>()?;
    let mut moved = 0;
    for (id, s, p, o) in edges {
        let s = if s == old { new.to_string() } else { s };
        let o = if o == old { new.to_string() } else { o };
        super::relations::insert_structural(conn, &s, &p, &o)?;
        super::relations::delete_structural_tx(conn, &id)?;
        moved += 1;
    }
    let outgoing: Vec<String> = conn
        .prepare(
            "SELECT object_id FROM entity_relations WHERE subject_id = ?1 AND predicate = 'about' \
             ORDER BY created_at, id",
        )?
        .query_map(params![old], |r| r.get(0))?
        .collect::<Result<_, _>>()?;
    let all = Visibility::new("", Mode::Rank, &[]);
    for object in outgoing {
        // A rejected or unresolvable pair stays where it is.
        if let entities::Resolution::Resolved { id } = entities::current(conn, &object, &all)?
            && id != new
            && !super::about::rejected(conn, new, &entities::lineage(conn, &id)?)?
        {
            super::about::link_tx(conn, new, &id, &all)?;
        }
    }
    Ok(moved)
}
