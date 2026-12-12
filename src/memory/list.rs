//! Deterministic, paginated browsing (`list_memories`, `loci list`).
//!
//! Memories visible to the caller's group, ordered by creation time (the derived UTC
//! key, so offsets don't matter) descending, then ID descending, with keyset
//! pagination. The cursor encodes the last row's `(created_utc, id)` plus a fingerprint
//! of the filters; a cursor reused with different filters is rejected. Keyset paging
//! never drifts like an offset would, but it is not a frozen snapshot: a backdated
//! import can appear on a later page. Listing reads only: it never touches access
//! stats and never needs the embedding model.

use anyhow::{Result, bail};
use rusqlite::Connection;
use serde::{Deserialize, Serialize};

use super::filters::MetaFilter;
use super::search::truncate_preview;
use super::types::{MemoryType, Scope};

/// Default page size.
pub const DEFAULT_LIST_LIMIT: usize = 20;
/// Largest page size.
pub const MAX_LIST_LIMIT: usize = 100;

/// Which lifecycle states to list.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StateFilter {
    /// Not superseded or forgotten (the default).
    #[default]
    Active,
    /// Replaced by another memory.
    Superseded,
    /// Soft-forgotten.
    Forgotten,
    /// All of the above.
    Any,
}

impl std::str::FromStr for StateFilter {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "active" => Ok(Self::Active),
            "superseded" => Ok(Self::Superseded),
            "forgotten" => Ok(Self::Forgotten),
            "any" => Ok(Self::Any),
            other => Err(format!(
                "invalid state {other:?}: expected active, superseded, forgotten or any"
            )),
        }
    }
}

/// What to list.
#[derive(Debug, Clone, Default)]
pub struct ListFilter {
    /// The caller's group: group-scoped memories of other groups are never listed.
    pub group: String,
    pub memory_type: Option<MemoryType>,
    pub scope: Option<Scope>,
    pub state: StateFilter,
    pub meta: MetaFilter,
    /// The caller's policy; `None` is the wall rule for `group`.
    pub visibility: Option<crate::memory::visibility::Visibility>,
    /// Only memories linked with `about` to these handles, re-resolved on every page.
    pub about: Option<Vec<String>>,
}

impl ListFilter {
    /// A stable fingerprint of the filters, bound into cursors.
    fn fingerprint(&self) -> String {
        let canonical = serde_json::json!({
            "group": self.group,
            "type": self.memory_type.as_ref().map(MemoryType::as_str),
            "scope": self.scope.as_ref().map(Scope::as_str),
            "state": self.state,
            "meta": self.meta,
            "visibility": self.visibility,
            "about": self.about,
        })
        .to_string();
        let h = canonical.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        });
        format!("{h:016x}")
    }
}

/// One listed memory.
#[derive(Debug, Clone, Serialize)]
pub struct ListItem {
    pub id: String,
    #[serde(rename = "type")]
    pub memory_type: String,
    /// `active`, `superseded` or `forgotten`.
    pub state: &'static str,
    pub scope: String,
    pub preview: String,
    pub created_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub event_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,
}

/// One page of results.
#[derive(Debug, Serialize)]
pub struct ListPage {
    pub items: Vec<ListItem>,
    /// Pass back as `cursor` with the same filters for the next page; absent on the
    /// last page.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_cursor: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct Cursor {
    c: String,
    i: String,
    f: String,
}

fn encode_cursor(c: &Cursor) -> String {
    serde_json::to_string(c)
        .unwrap_or_default()
        .bytes()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn decode_cursor(s: &str) -> Option<Cursor> {
    if !s.len().is_multiple_of(2) || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let bytes: Vec<u8> = (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16))
        .collect::<Result<_, _>>()
        .ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// List one page. `limit` is clamped to `[1, MAX_LIST_LIMIT]`.
pub fn list_memories(
    conn: &Connection,
    filter: &ListFilter,
    limit: usize,
    cursor: Option<&str>,
) -> Result<ListPage> {
    use rusqlite::types::Value as V;
    let limit = limit.clamp(1, MAX_LIST_LIMIT);
    let fingerprint = filter.fingerprint();

    let vis = filter
        .visibility
        .clone()
        .unwrap_or_else(|| crate::memory::visibility::Visibility::wall(&filter.group));
    let mut params: Vec<V> = Vec::new();
    let mut clauses = vec![vis.sql("m")];
    if let Some(handles) = &filter.about {
        if handles.is_empty() {
            bail!("about must not be empty");
        }
        let mut entities = Vec::with_capacity(handles.len());
        for h in handles {
            entities.push(crate::memory::entities::resolve(conn, h, &vis)?.require(h)?);
        }
        let lifecycle = match filter.state {
            StateFilter::Active => "m.superseded_by IS NULL",
            StateFilter::Superseded => {
                "m.superseded_by IS NOT NULL AND m.superseded_by <> 'forgotten'"
            }
            StateFilter::Forgotten => "m.superseded_by = 'forgotten'",
            StateFilter::Any => "1",
        };
        let cap = crate::memory::search::MAX_LINKED_SET;
        let ids = crate::memory::about::eligible_linked(conn, &entities, &vis, lifecycle, cap + 1)?;
        if ids.len() > cap {
            bail!("about selects more than {cap} memories; use a narrower entity");
        }
        clauses.push(format!(
            "m.id IN (SELECT value FROM json_each(?{}))",
            params.len() + 1
        ));
        params.push(V::Text(serde_json::to_string(&ids)?));
    }
    match filter.state {
        StateFilter::Active => clauses.push("m.superseded_by IS NULL".into()),
        StateFilter::Superseded => {
            clauses.push("m.superseded_by IS NOT NULL AND m.superseded_by <> 'forgotten'".into())
        }
        StateFilter::Forgotten => clauses.push("m.superseded_by = 'forgotten'".into()),
        StateFilter::Any => {}
    }
    if let Some(t) = &filter.memory_type {
        clauses.push(format!("m.type = ?{}", params.len() + 1));
        params.push(V::Text(t.as_str().into()));
    }
    if let Some(s) = &filter.scope {
        clauses.push(format!("m.scope = ?{}", params.len() + 1));
        params.push(V::Text(s.as_str().into()));
    }
    let (meta_clauses, meta_params) = filter.meta.sql();
    let mut meta_params = meta_params.into_iter();
    for c in meta_clauses {
        // Number the anonymous placeholders after the ones already bound.
        let mut numbered = String::new();
        for (i, part) in c.split('?').enumerate() {
            if i > 0 {
                numbered.push_str(&format!("?{}", params.len() + 1));
                params.push(meta_params.next().expect("one parameter per placeholder"));
            }
            numbered.push_str(part);
        }
        clauses.push(numbered);
    }
    if let Some(raw) = cursor {
        let Some(c) = decode_cursor(raw) else {
            bail!("invalid cursor");
        };
        if c.f != fingerprint {
            bail!("cursor does not match these filters; start again without a cursor");
        }
        let (a, b) = (params.len() + 1, params.len() + 2);
        clauses.push(format!(
            "(m.created_utc < ?{a} OR (m.created_utc = ?{a} AND m.id < ?{b}))"
        ));
        params.push(V::Text(c.c));
        params.push(V::Text(c.i));
    }
    let sql = format!(
        "SELECT m.id, m.type, m.superseded_by, m.scope, m.content, m.created_at, \
                m.metadata, m.created_utc \
         FROM memories m WHERE {} \
         ORDER BY m.created_utc DESC, m.id DESC LIMIT {}",
        clauses.join(" AND "),
        limit + 1
    );
    let mut stmt = conn.prepare(&sql)?;
    let mut rows: Vec<(ListItem, String)> = stmt
        .query_map(rusqlite::params_from_iter(params.iter()), |r| {
            let superseded_by: Option<String> = r.get(2)?;
            let content: String = r.get(4)?;
            let metadata: Option<serde_json::Value> = r
                .get::<_, Option<String>>(6)?
                .and_then(|s| serde_json::from_str(&s).ok());
            let event_at = metadata
                .as_ref()
                .and_then(|m| m.get("event_at"))
                .and_then(|v| v.as_str())
                .map(str::to_string);
            Ok((
                ListItem {
                    id: r.get(0)?,
                    memory_type: r.get(1)?,
                    state: match superseded_by.as_deref() {
                        None => "active",
                        Some("forgotten") => "forgotten",
                        Some(_) => "superseded",
                    },
                    scope: r.get(3)?,
                    preview: truncate_preview(&content, 80),
                    created_at: r.get(5)?,
                    source: super::metadata::source_of(metadata.as_ref()),
                    event_at,
                    superseded_by: superseded_by.filter(|s| s != "forgotten"),
                },
                r.get(7)?,
            ))
        })?
        .collect::<Result<_, _>>()?;
    let next_cursor = if rows.len() > limit {
        rows.truncate(limit);
        rows.last().map(|(item, key)| {
            encode_cursor(&Cursor {
                c: key.clone(),
                i: item.id.clone(),
                f: fingerprint.clone(),
            })
        })
    } else {
        None
    };
    Ok(ListPage {
        items: rows.into_iter().map(|(item, _)| item).collect(),
        next_cursor,
    })
}
