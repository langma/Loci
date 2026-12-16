//! `memory_review`: read-only maintenance queues for an agent session.
//!
//! Every queue is derived from the store on each call; a fix through the ordinary
//! write tools removes its item, so a session can stop and resume at any point.

use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::{Result, bail};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::about;
use super::entities::{self, KINDS, Resolution};
use super::visibility::Visibility;

/// Queues, in the order counts are reported.
pub const QUEUES: [&str; 8] = [
    "structure",
    "unlinked",
    "mentions",
    "orphaned",
    "duplicates",
    "misfiled",
    "recurring",
    "long",
];
/// Serialized page bound.
pub const PAGE_BYTES: usize = 16 * 1024;
/// Preview length per item.
pub const PREVIEW_CHARS: usize = 400;
/// Metadata larger than this is replaced by an inspect pointer.
const METADATA_BYTES: usize = 2048;

/// `owner -p-> owned`.
pub const OWNER_PREDICATES: [&str; 2] = ["owns", "owns_service"];
/// `owned -p-> owner`.
pub const OWNED_BY_PREDICATES: [&str; 1] = ["owned_by"];
/// `member -p-> parent`: placement, not ownership.
pub const MEMBER_PREDICATES: [&str; 1] = ["part_of"];

/// The fields an agent needs to supersede a memory faithfully.
#[derive(Debug, Clone, Serialize)]
pub struct WriteFields {
    #[serde(rename = "type")]
    pub memory_type: String,
    pub scope: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_group: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
    /// Metadata too large for a page: read it with `memory_inspect`.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub metadata_omitted: bool,
}

/// One actionable item.
#[derive(Debug, Clone, Serialize)]
pub struct ReviewItem {
    /// What is wrong, e.g. `unnamed_entity` or `stale_edge`.
    pub kind: &'static str,
    /// `error`, `warning` or `todo`.
    pub severity: &'static str,
    /// Raw ID of the memory or relation the item is about: always inspectable. Empty
    /// only for config items (`anchor_unresolved`).
    pub id: String,
    /// Unique, opaque item key for ordering and cursors.
    #[serde(skip)]
    pub key: String,
    pub created_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preview: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fields: Option<WriteFields>,
    /// Kind-specific data: endpoints, candidates, suggestions.
    #[serde(skip_serializing_if = "Value::is_null")]
    pub details: Value,
}

/// Counts per queue.
#[derive(Debug, Clone, Default, Serialize)]
pub struct QueueCount {
    pub errors: usize,
    pub warnings: usize,
    pub todo: usize,
}

/// `memory_review` without a queue.
#[derive(Debug, Serialize)]
pub struct ReviewSummary {
    pub counts: BTreeMap<&'static str, QueueCount>,
    pub policy: Visibility,
    /// Seeding is ready when this is true and the approved claims check out.
    pub structure_clean: bool,
}

/// One page of a queue.
#[derive(Debug, Serialize)]
pub struct ReviewPage {
    pub queue: String,
    pub policy: Visibility,
    pub items: Vec<ReviewItem>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_cursor: Option<String>,
    /// Items in the whole queue.
    pub total: usize,
}

#[derive(Serialize, Deserialize)]
struct Cursor {
    q: String,
    p: String,
    c: String,
    k: String,
    i: String,
}

fn fingerprint(vis: &Visibility) -> String {
    let s = serde_json::to_string(vis).unwrap_or_default();
    let h = s.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    });
    format!("{h:016x}")
}

fn encode(c: &Cursor) -> String {
    serde_json::to_string(c)
        .unwrap_or_default()
        .bytes()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn decode(s: &str) -> Option<Cursor> {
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

/// Settings the queues need.
#[derive(Debug, Clone)]
pub struct ReviewConfig {
    pub link_allow: Vec<String>,
    pub link_deny: Vec<String>,
    /// Every handle in `[map.anchors]`, checked from config alone.
    pub anchors: Vec<String>,
    /// `duplicates`: pairs with at least this cosine (`retrieval.similar_threshold`).
    pub similar_threshold: f64,
    /// `duplicates`: pairs with at least this lexical score
    /// (`retrieval.similar_lexical_score`; 0 turns the lexical channel off).
    pub similar_lexical_score: f64,
    /// `misfiled`: active linked memories an entity needs to vote for a group.
    pub misfiled_min_linked: usize,
    /// `misfiled`: the share of them that must be in that group.
    pub misfiled_share: f64,
    /// `recurring`: distinct earlier versions that make a procedure a recurring lesson.
    pub recurring_min_versions: usize,
}

impl Default for ReviewConfig {
    fn default() -> Self {
        let r = crate::config::RetrievalConfig::default();
        Self {
            link_allow: Vec::new(),
            link_deny: Vec::new(),
            anchors: Vec::new(),
            similar_threshold: r.similar_threshold,
            similar_lexical_score: r.similar_lexical_score,
            misfiled_min_linked: crate::config::ReviewSettings::default().misfiled_min_linked,
            misfiled_share: crate::config::ReviewSettings::default().misfiled_share,
            recurring_min_versions: crate::config::ReviewSettings::default().recurring_min_versions,
        }
    }
}

impl ReviewConfig {
    /// The queue settings of a loaded configuration.
    pub fn from_config(c: &crate::config::LociConfig) -> Self {
        Self {
            link_allow: c.map.link_allow.clone(),
            link_deny: c.map.link_deny.clone(),
            anchors: c.map.anchors.values().flatten().cloned().collect(),
            similar_threshold: c.retrieval.similar_threshold,
            similar_lexical_score: c.retrieval.similar_lexical_score,
            misfiled_min_linked: c.review.misfiled_min_linked,
            misfiled_share: c.review.misfiled_share,
            recurring_min_versions: c.review.recurring_min_versions,
        }
    }
}

#[derive(Clone)]
struct Mem {
    id: String,
    memory_type: String,
    content: String,
    scope: String,
    source_group: Option<String>,
    created_at: String,
    superseded_by: Option<String>,
    metadata: Option<Value>,
}

impl Mem {
    fn active(&self) -> bool {
        self.superseded_by.is_none()
    }

    fn fields(&self) -> WriteFields {
        let size = self.metadata.as_ref().map_or(0, |m| m.to_string().len());
        WriteFields {
            memory_type: self.memory_type.clone(),
            scope: self.scope.clone(),
            source_group: self.source_group.clone(),
            metadata: (size <= METADATA_BYTES)
                .then(|| self.metadata.clone())
                .flatten(),
            metadata_omitted: size > METADATA_BYTES,
        }
    }

    fn item(&self, kind: &'static str, severity: &'static str, details: Value) -> ReviewItem {
        ReviewItem {
            kind,
            severity,
            id: self.id.clone(),
            key: self.id.clone(),
            created_at: self.created_at.clone(),
            preview: Some(super::search::truncate_preview(
                &self.content,
                PREVIEW_CHARS,
            )),
            fields: Some(self.fields()),
            details,
        }
    }
}

/// A queue never shows another isolated group's memories, in any mode.
fn excluded(vis: &Visibility, group: Option<&str>) -> bool {
    group.is_some_and(|g| g != vis.group && vis.isolated.iter().any(|i| i == g))
}

/// Whether `id` is an active-or-not memory a queue may name.
fn eligible_id(conn: &Connection, vis: &Visibility, id: &str) -> Result<bool> {
    use rusqlite::OptionalExtension;
    let row: Option<(String, Option<String>)> = conn
        .query_row(
            "SELECT scope, source_group FROM memories WHERE id = ?1",
            params![id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()?;
    Ok(
        row.is_some_and(|(scope, g)| {
            vis.sees(&scope, g.as_deref()) && !excluded(vis, g.as_deref())
        }),
    )
}

/// Memories a queue may show: visible, and never another isolated group's.
fn load(conn: &Connection, vis: &Visibility) -> Result<Vec<Mem>> {
    let sql = format!(
        "SELECT m.id, m.type, m.content, m.scope, m.source_group, m.created_at, \
                m.superseded_by, m.metadata \
         FROM memories m WHERE {} ORDER BY m.created_at, m.id",
        vis.sql("m")
    );
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt
        .query_map([], |r| {
            let meta: Option<String> = r.get(7)?;
            Ok(Mem {
                id: r.get(0)?,
                memory_type: r.get(1)?,
                content: r.get(2)?,
                scope: r.get(3)?,
                source_group: r.get(4)?,
                created_at: r.get(5)?,
                superseded_by: r.get(6)?,
                metadata: meta.and_then(|m| serde_json::from_str(&m).ok()),
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows
        .into_iter()
        .filter(|m| !excluded(vis, m.source_group.as_deref()))
        .collect())
}

/// Every item of `queue`, sorted by `(created_at, kind, id)`.
pub fn queue_items(
    conn: &Connection,
    queue: &str,
    vis: &Visibility,
    cfg: &ReviewConfig,
) -> Result<Vec<ReviewItem>> {
    let mems = load(conn, vis)?;
    let mut items = match queue {
        "structure" => structure(conn, &mems, vis, cfg)?,
        "unlinked" => unlinked(conn, &mems, vis, cfg)?,
        "mentions" => mentions(conn, &mems, vis, cfg)?,
        "orphaned" => orphaned(conn, &mems, vis)?,
        "duplicates" => duplicates(conn, &mems, cfg)?,
        "misfiled" => misfiled(conn, &mems, vis, cfg)?,
        "recurring" => recurring(conn, &mems, cfg)?,
        "long" => long(conn, &mems, vis)?,
        other => bail!(
            "unknown queue {other:?}: expected one of {}",
            QUEUES.join(", ")
        ),
    };
    items.sort_by(|a, b| {
        (a.created_at.as_str(), a.kind, a.key.as_str()).cmp(&(
            b.created_at.as_str(),
            b.kind,
            b.key.as_str(),
        ))
    });
    Ok(items)
}

/// Counts per queue and the policy.
pub fn summary(conn: &Connection, vis: &Visibility, cfg: &ReviewConfig) -> Result<ReviewSummary> {
    let mut counts = BTreeMap::new();
    for q in QUEUES {
        let mut c = QueueCount::default();
        for i in queue_items(conn, q, vis, cfg)? {
            match i.severity {
                "error" => c.errors += 1,
                "warning" => c.warnings += 1,
                _ => c.todo += 1,
            }
        }
        counts.insert(q, c);
    }
    let structure_clean = counts.get("structure").is_none_or(|c| c.errors == 0);
    Ok(ReviewSummary {
        counts,
        policy: vis.clone(),
        structure_clean,
    })
}

/// One page of `queue`, at most [`PAGE_BYTES`] serialized; always at least one item.
pub fn page(
    conn: &Connection,
    queue: &str,
    cursor: Option<&str>,
    vis: &Visibility,
    cfg: &ReviewConfig,
) -> Result<ReviewPage> {
    let items = queue_items(conn, queue, vis, cfg)?;
    let total = items.len();
    let fp = fingerprint(vis);
    let start = match cursor {
        None => 0,
        Some(raw) => {
            let Some(c) = decode(raw) else {
                bail!("invalid cursor");
            };
            if c.q != queue || c.p != fp {
                bail!("cursor belongs to another queue or policy; start again without a cursor");
            }
            items
                .iter()
                .position(|i| {
                    (i.created_at.as_str(), i.kind, i.key.as_str())
                        > (c.c.as_str(), c.k.as_str(), c.i.as_str())
                })
                .unwrap_or(items.len())
        }
    };
    let cursor_after = |last: &ReviewItem| {
        encode(&Cursor {
            q: queue.to_string(),
            p: fp.clone(),
            c: last.created_at.clone(),
            k: last.kind.to_string(),
            i: last.key.clone(),
        })
    };
    let build = |items: Vec<ReviewItem>, more: bool| ReviewPage {
        queue: queue.to_string(),
        policy: vis.clone(),
        next_cursor: more.then(|| items.last().map(cursor_after)).flatten(),
        items,
        total,
    };
    let fits = |p: &ReviewPage| serde_json::to_string(p).is_ok_and(|s| s.len() <= PAGE_BYTES);
    if !fits(&build(Vec::new(), false)) {
        bail!("a review page cannot fit in {PAGE_BYTES} bytes; the visibility policy is too large");
    }
    let rest = &items[start..];
    let mut out: Vec<ReviewItem> = Vec::new();
    for (n, item) in rest.iter().enumerate() {
        let mut candidate = out.clone();
        candidate.push(item.clone());
        let more = n + 1 < rest.len();
        if fits(&build(candidate.clone(), more)) {
            out = candidate;
            continue;
        }
        if out.is_empty() {
            // A lone oversized item shrinks to a pointer, so the cursor still advances.
            let mut small = item.clone();
            small.details = shrink_details(&item.details);
            if let Some(f) = small.fields.as_mut() {
                f.metadata = None;
                f.metadata_omitted = true;
            }
            small.preview = small
                .preview
                .map(|p| super::search::truncate_preview(&p, 200));
            if !fits(&build(vec![small.clone()], n + 1 < rest.len())) {
                bail!(
                    "a review page cannot fit in {PAGE_BYTES} bytes; the visibility policy is too large"
                );
            }
            out.push(small);
        }
        break;
    }
    let more = start + out.len() < items.len();
    Ok(build(out, more))
}

struct Edge {
    id: String,
    subject: String,
    predicate: String,
    object: String,
    created_at: String,
}

fn structural_edges(conn: &Connection) -> Result<Vec<Edge>> {
    let mut stmt = conn.prepare(
        "SELECT id, subject_id, predicate, object_id, created_at FROM entity_relations \
         WHERE predicate <> 'about' ORDER BY created_at, id",
    )?;
    let rows = stmt
        .query_map([], |r| {
            Ok(Edge {
                id: r.get(0)?,
                subject: r.get(1)?,
                predicate: r.get(2)?,
                object: r.get(3)?,
                created_at: r.get(4)?,
            })
        })?
        .collect::<Result<_, _>>()?;
    Ok(rows)
}

fn structure(
    conn: &Connection,
    mems: &[Mem],
    vis: &Visibility,
    cfg: &ReviewConfig,
) -> Result<Vec<ReviewItem>> {
    let mut out = catalog_items(conn, mems, vis, cfg)?;
    let by_id: HashMap<&str, &Mem> = mems.iter().map(|m| (m.id.as_str(), m)).collect();
    let active_entities: Vec<&Mem> = mems
        .iter()
        .filter(|m| m.memory_type == "entity" && m.active())
        .collect();

    // Names and kinds.
    let mut by_name: BTreeMap<String, Vec<&Mem>> = BTreeMap::new();
    for e in &active_entities {
        let meta = e.metadata.as_ref();
        if entities::name_of(meta).is_none() {
            out.push(e.item(
                "unnamed_entity",
                "error",
                json!({
                    "fix": "supersede with metadata.name and metadata.kind"
                }),
            ));
        }
        match entities::kind_of(meta) {
            None => out.push(e.item("missing_kind", "error", json!({ "kinds": KINDS }))),
            Some(k) if !KINDS.contains(&k.as_str()) => out.push(e.item(
                "unknown_kind",
                "error",
                json!({ "kind": k, "kinds": KINDS }),
            )),
            Some(_) => {}
        }
        for n in entities::names_of(meta) {
            by_name.entry(n).or_default().push(e);
        }
    }
    for (name, list) in &by_name {
        let mut ids: Vec<&str> = list.iter().map(|m| m.id.as_str()).collect();
        ids.dedup();
        if ids.len() > 1
            && let Some(first) = list.first()
        {
            let mut item = first.item(
                "duplicate_name",
                "error",
                json!({
                    "name": name,
                    "entities": ids,
                    "fix": "consolidate or supersede so one active entity holds the name"
                }),
            );
            // One item per name: the cursor key must be unique.
            item.key = format!("{}#{:016x}", first.id, digest(name));
            out.push(item);
        }
    }

    // Edges: stale endpoints, owners.
    let edges = structural_edges(conn)?;
    let mut owners: HashMap<String, HashSet<String>> = HashMap::new();
    let mut parents: HashMap<String, HashSet<String>> = HashMap::new();
    for e in &edges {
        let (s, o) = (by_id.get(e.subject.as_str()), by_id.get(e.object.as_str()));
        let (Some(s), Some(o)) = (s, o) else { continue };
        if !s.active() || !o.active() {
            let cur = |id: &str| -> Result<Option<String>> {
                Ok(match entities::current(conn, id, vis)? {
                    Resolution::Resolved { id } if eligible_id(conn, vis, &id)? => Some(id),
                    _ => None,
                })
            };
            let (cs, co) = (cur(&e.subject)?, cur(&e.object)?);
            let replacement_exists = match (&cs, &co) {
                (Some(a), Some(b)) => conn.query_row(
                    "SELECT EXISTS(SELECT 1 FROM entity_relations \
                     WHERE subject_id = ?1 AND predicate = ?2 AND object_id = ?3)",
                    params![a, e.predicate, b],
                    |r| r.get::<_, bool>(0),
                )?,
                _ => false,
            };
            out.push(ReviewItem {
                kind: "stale_edge",
                severity: "error",
                id: e.id.clone(),
                key: e.id.clone(),
                created_at: e.created_at.clone(),
                preview: None,
                fields: None,
                details: json!({
                    "subject_id": e.subject,
                    "predicate": e.predicate,
                    "object_id": e.object,
                    "suggested": match (&cs, &co) {
                        (Some(a), Some(b)) => json!({"subject_id": a, "predicate": e.predicate, "object_id": b}),
                        _ => Value::Null,
                    },
                    "replacement_exists": replacement_exists,
                    "fix": if replacement_exists {
                        "delete_relation this edge"
                    } else {
                        "store_relation the suggested edge, then delete_relation this one"
                    },
                }),
            });
            continue;
        }
        if OWNER_PREDICATES.contains(&e.predicate.as_str()) {
            owners
                .entry(e.object.clone())
                .or_default()
                .insert(e.subject.clone());
        } else if OWNED_BY_PREDICATES.contains(&e.predicate.as_str()) {
            owners
                .entry(e.subject.clone())
                .or_default()
                .insert(e.object.clone());
        } else if MEMBER_PREDICATES.contains(&e.predicate.as_str()) {
            parents
                .entry(e.subject.clone())
                .or_default()
                .insert(e.object.clone());
        }
    }
    for e in &active_entities {
        let mine = owners.get(&e.id);
        match mine.map(HashSet::len).unwrap_or(0) {
            0 if entities::kind_of(e.metadata.as_ref()).as_deref() == Some("service") => {
                out.push(e.item("service_without_owner", "warning", Value::Null));
            }
            n if n > 1 => {
                let mut list: Vec<&String> = mine.into_iter().flatten().collect();
                list.sort();
                // Shared repos have several maintainers: worth a look, not an error.
                out.push(e.item("several_owners", "warning", json!({ "owners": list })));
            }
            _ => {}
        }
    }
    // Cycles in the full owner and membership graphs: several owners stay a warning,
    // a cycle through any of them is still an error.
    for (kind, graph) in [("owner_cycle", &owners), ("membership_cycle", &parents)] {
        for cycle in cycles(graph) {
            if let Some(m) = by_id.get(cycle[0].as_str()) {
                let mut item = m.item(kind, "error", json!({ "cycle": cycle }));
                // Fixed-size key: a large cycle must not inflate the cursor.
                let h = cycle
                    .join(",")
                    .bytes()
                    .fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
                        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
                    });
                item.key = format!("{}#{h:016x}", m.id);
                out.push(item);
            }
        }
    }
    Ok(out)
}

/// The repair-relevant identities of oversized details: short strings, and up to 20
/// short strings from each array, plus a note to inspect the item's `id`.
fn shrink_details(details: &Value) -> Value {
    let short = |v: &Value| v.as_str().is_some_and(|s| s.len() <= 64);
    let mut out = serde_json::Map::new();
    if let Value::Object(m) = details {
        for (k, v) in m {
            match v {
                Value::String(_) if short(v) => {
                    out.insert(k.clone(), v.clone());
                }
                Value::Array(a) => {
                    let kept: Vec<Value> =
                        a.iter().filter(|x| short(x)).take(20).cloned().collect();
                    if !kept.is_empty() {
                        out.insert(k.clone(), Value::Array(kept));
                    }
                }
                _ => {}
            }
        }
    }
    out.insert(
        "omitted".into(),
        json!("details too large for a page; memory_inspect the id"),
    );
    Value::Object(out)
}

/// Strongly connected groups of `graph` (child -> parents) with a cycle, each sorted,
/// in sorted order. Small graphs: reachability per node is enough.
fn cycles(graph: &HashMap<String, HashSet<String>>) -> Vec<Vec<String>> {
    let reach = |start: &str| -> HashSet<String> {
        let mut seen = HashSet::new();
        let mut stack: Vec<&str> = graph
            .get(start)
            .into_iter()
            .flatten()
            .map(String::as_str)
            .collect();
        while let Some(n) = stack.pop() {
            if seen.insert(n.to_string()) {
                stack.extend(graph.get(n).into_iter().flatten().map(String::as_str));
            }
        }
        seen
    };
    let reaches: HashMap<&str, HashSet<String>> =
        graph.keys().map(|k| (k.as_str(), reach(k))).collect();
    let mut found: std::collections::BTreeSet<Vec<String>> = Default::default();
    for (a, ra) in &reaches {
        if !ra.contains(*a) {
            continue;
        }
        let mut comp: Vec<String> = ra
            .iter()
            .filter(|b| reaches.get(b.as_str()).is_some_and(|rb| rb.contains(*a)))
            .cloned()
            .collect();
        comp.sort();
        found.insert(comp);
    }
    found.into_iter().collect()
}

/// Effective links of `id` to entities this queue may name.
fn eligible_links(
    conn: &Connection,
    vis: &Visibility,
    id: &str,
) -> Result<Vec<about::EffectiveLink>> {
    let mut out = Vec::new();
    for l in about::effective_links(conn, id, vis)? {
        if eligible_id(conn, vis, &l.entity)? {
            out.push(l);
        }
    }
    Ok(out)
}

/// FNV-1a of `s`: a fixed-size cursor key part for unbounded text.
fn digest(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// At most 200 characters of `s`, for details that locate a config entry.
fn bounded(s: &str) -> String {
    s.chars().take(200).collect()
}

/// Catalog checks: keys, shape, the row invariant, drift, version counts, path repos
/// and configured anchors.
fn catalog_items(
    conn: &Connection,
    mems: &[Mem],
    vis: &Visibility,
    cfg: &ReviewConfig,
) -> Result<Vec<ReviewItem>> {
    let mut out = Vec::new();
    let mut heads: BTreeMap<String, Vec<&Mem>> = BTreeMap::new();
    let mut repos: HashMap<String, bool> = HashMap::new();
    for e in mems
        .iter()
        .filter(|m| m.memory_type == "entity" && m.active())
    {
        let meta = e.metadata.as_ref();
        if let Err(err) = super::catalog::validate_shape(meta) {
            out.push(e.item(
                "malformed_catalog",
                "error",
                json!({ "error": err.to_string() }),
            ));
            continue;
        }
        for p in super::catalog::paths_of(meta) {
            let ok = match repos.get(&p[0]) {
                Some(v) => *v,
                None => {
                    let v = matches!(
                        entities::resolve(conn, &p[0], vis)?,
                        Resolution::Resolved { .. }
                    );
                    repos.insert(p[0].clone(), v);
                    v
                }
            };
            if !ok {
                let mut item = e.item(
                    "path_repo_unresolved",
                    "warning",
                    json!({ "path": bounded(&p.join("/")), "fix": "name the repository entity or add an alias" }),
                );
                item.key = format!("{}#{:016x}", e.id, digest(&p.join("/")));
                out.push(item);
            }
        }
        let Some(key) = entities::catalog_key_of(meta) else {
            continue;
        };
        if e.scope != "global" || e.source_group.is_some() {
            out.push(e.item(
                "catalog_row_scope",
                "error",
                json!({ "fix": "run loci map seed; catalog rows are global with no group" }),
            ));
        }
        if let Some(d) = meta.and_then(|m| m["catalog"]["missing_since"].as_str()) {
            out.push(e.item(
                "source_missing",
                "warning",
                json!({ "key": key, "since": d, "fix": "check the source; forget the row if it is gone for good" }),
            ));
        }
        match entities::lineage(conn, &e.id) {
            Ok(l) if l.len() > 200 => out.push(e.item(
                "many_versions",
                "warning",
                json!({ "versions": l.len(), "limit": entities::MAX_CATALOG_MEMBERS }),
            )),
            Ok(_) => {}
            Err(err) if err.downcast_ref::<entities::LineageOverflow>().is_some() => {
                out.push(e.item(
                    "identity_too_large",
                    "error",
                    json!({
                        "error": err.to_string(),
                        "fix": "none in Loci: the identity arrived over the bound, and reads of it fail until old versions are hard-deleted"
                    }),
                ))
            }
            Err(err) => return Err(err),
        }
        heads.entry(key).or_default().push(e);
    }
    for (key, list) in heads {
        if list.len() > 1 {
            let mut item = list[0].item(
                "duplicate_catalog_key",
                "error",
                json!({
                    "key": key,
                    "entities": list.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
                    "fix": "run loci map seed, which merges them, or forget the extra rows"
                }),
            );
            item.key = format!("{}#{:016x}", list[0].id, digest(&key));
            out.push(item);
        }
    }
    for h in &cfg.anchors {
        if !matches!(
            entities::resolve(conn, h, vis)?,
            Resolution::Resolved { .. }
        ) {
            out.push(ReviewItem {
                kind: "anchor_unresolved",
                severity: "warning",
                id: String::new(),
                key: format!("anchor#{:016x}", digest(h)),
                created_at: String::new(),
                preview: None,
                fields: None,
                details: json!({ "handle": bounded(h), "fix": "name an entity so, or fix [map.anchors]" }),
            });
        }
    }
    Ok(out)
}

/// Entities the memory names, eligible for this queue, with their pair status.
fn named(
    conn: &Connection,
    m: &Mem,
    vis: &Visibility,
    cfg: &ReviewConfig,
) -> Result<Vec<about::Mention>> {
    let all = about::all_mentions(
        conn,
        Some(&m.id),
        &m.content,
        m.metadata.as_ref(),
        vis,
        &cfg.link_allow,
        &cfg.link_deny,
    )?;
    let mut out = Vec::with_capacity(all.len());
    for x in all {
        if eligible_id(conn, vis, &x.id)? {
            out.push(x);
        }
    }
    Ok(out)
}

fn open_suggestions(named: &[about::Mention]) -> Vec<about::Suggestion> {
    named
        .iter()
        .filter(|x| x.pair == "none")
        .take(about::MAX_SUGGESTIONS)
        .map(|x| about::Suggestion {
            id: x.id.clone(),
            name: x.name.clone(),
        })
        .collect()
}

fn is_fact(m: &Mem) -> bool {
    m.active() && (m.memory_type == "semantic" || m.memory_type == "procedural")
}

fn unlinked(
    conn: &Connection,
    mems: &[Mem],
    vis: &Visibility,
    cfg: &ReviewConfig,
) -> Result<Vec<ReviewItem>> {
    let mut out = Vec::new();
    for m in mems.iter().filter(|m| is_fact(m)) {
        if !eligible_links(conn, vis, &m.id)?.is_empty() {
            continue;
        }
        let n = named(conn, m, vis, cfg)?;
        // Every named entity rejected: the agent decided, the item is done.
        if !n.is_empty() && n.iter().all(|x| x.pair == "rejected") {
            continue;
        }
        let s = open_suggestions(&n);
        out.push(m.item("unlinked", "todo", json!({ "suggested_about": s })));
    }
    Ok(out)
}

/// Most member memories listed per `mentions` item.
const MENTION_MEMBERS: usize = 20;

/// Entities above every linked entity of a memory in the org tree: owners (`owns`,
/// `owns_service`, `owned_by`) and parents (`part_of`), transitively.
fn ancestors(parents: &HashMap<String, Vec<String>>, from: &[String]) -> HashSet<String> {
    let mut seen = HashSet::new();
    let mut stack: Vec<&str> = from.iter().map(String::as_str).collect();
    while let Some(at) = stack.pop() {
        for p in parents.get(at).into_iter().flatten() {
            if seen.insert(p.clone()) {
                stack.push(p.as_str());
            }
        }
    }
    seen
}

/// Entities that linked memories name without a pair, one item per entity with the
/// memories that name it, most memories first. A mention is a whole-word match of the
/// entity's name or an alias of at least 4 characters (`map.link_allow` admits shorter,
/// `map.link_deny` never matches). Person entities, the configured map anchors, orgs
/// with orgs below them, and the org-tree ancestors of a memory's linked entities are
/// never suggested: they are context, not what the memory is about.
fn mentions(
    conn: &Connection,
    mems: &[Mem],
    vis: &Visibility,
    cfg: &ReviewConfig,
) -> Result<Vec<ReviewItem>> {
    let norm = |v: &[String]| -> Vec<String> { v.iter().map(|a| entities::normalize(a)).collect() };
    let (allow, deny) = (norm(&cfg.link_allow), norm(&cfg.link_deny));
    let mut anchors = HashSet::new();
    for h in &cfg.anchors {
        if let Resolution::Resolved { id } = entities::resolve(conn, h, vis)? {
            anchors.insert(id);
        }
    }
    let candidates: Vec<(&Mem, Vec<String>)> = mems
        .iter()
        .filter(|m| m.memory_type == "entity" && m.active() && !anchors.contains(&m.id))
        .filter(|m| entities::kind_of(m.metadata.as_ref()).as_deref() != Some("person"))
        .map(|m| {
            let names: Vec<String> = entities::names_of(m.metadata.as_ref())
                .into_iter()
                .filter(|n| !deny.contains(n) && (n.chars().count() >= 4 || allow.contains(n)))
                .collect();
            (m, names)
        })
        .filter(|(_, n)| !n.is_empty())
        .collect();
    let mut parents: HashMap<String, Vec<String>> = HashMap::new();
    for e in structural_edges(conn)? {
        let p = e.predicate.as_str();
        if OWNER_PREDICATES.contains(&p) {
            parents.entry(e.object).or_default().push(e.subject);
        } else if OWNED_BY_PREDICATES.contains(&p) || MEMBER_PREDICATES.contains(&p) {
            parents.entry(e.subject).or_default().push(e.object);
        }
    }
    // Orgs above other orgs (Enterprise, a division) are context for every memory.
    let kind: HashMap<&str, Option<String>> = mems
        .iter()
        .filter(|m| m.memory_type == "entity")
        .map(|m| (m.id.as_str(), entities::kind_of(m.metadata.as_ref())))
        .collect();
    let is_org = |id: &str| kind.get(id).is_some_and(|k| k.as_deref() == Some("org"));
    let org_tree: HashSet<String> = parents
        .iter()
        .filter(|(child, _)| is_org(child))
        .flat_map(|(_, ps)| ps.iter().cloned())
        .collect();
    let candidates: Vec<(&Mem, Vec<String>)> = candidates
        .into_iter()
        .filter(|(e, _)| !org_tree.contains(&e.id))
        .collect();
    let mut by_entity: HashMap<&str, Vec<&Mem>> = HashMap::new();
    for m in mems
        .iter()
        .filter(|m| m.active() && m.memory_type != "entity")
    {
        let links = eligible_links(conn, vis, &m.id)?;
        if links.is_empty() {
            continue;
        }
        let linked: Vec<String> = links.into_iter().map(|l| l.entity).collect();
        let above = ancestors(&parents, &linked);
        let text = entities::normalize(&m.content);
        for (e, names) in &candidates {
            if linked.contains(&e.id)
                || above.contains(&e.id)
                || !names.iter().any(|n| about::contains_word(&text, n))
                || about::has_pair(conn, &m.id, &e.id)?
            {
                continue;
            }
            by_entity.entry(e.id.as_str()).or_default().push(m);
        }
    }
    let mut out = Vec::new();
    for (e, names) in &candidates {
        let Some(list) = by_entity.get_mut(e.id.as_str()) else {
            continue;
        };
        list.sort_by(|a, b| {
            (b.created_at.as_str(), b.id.as_str()).cmp(&(a.created_at.as_str(), a.id.as_str()))
        });
        let members: Vec<Value> = list
            .iter()
            .take(MENTION_MEMBERS)
            .map(|m| json!({"id": m.id, "preview": super::search::truncate_preview(&m.content, 100)}))
            .collect();
        let mut item = e.item(
            "unlinked_mention",
            "todo",
            json!({
                "entity": e.id,
                "name": entities::name_of(e.metadata.as_ref()).or_else(|| names.first().cloned()),
                "memories": list.len(),
                "listed": members,
                "fix": "for each listed memory that is about this entity: store_relation about (batch with relations); otherwise delete_relation by pair to reject"
            }),
        );
        // Most memories first: the order lives in the key, under an empty created_at.
        item.created_at = String::new();
        item.key = format!(
            "{:010}:{}",
            u32::MAX as usize - list.len().min(u32::MAX as usize),
            e.id
        );
        out.push(item);
    }
    Ok(out)
}

fn orphaned(conn: &Connection, mems: &[Mem], vis: &Visibility) -> Result<Vec<ReviewItem>> {
    let mut out = Vec::new();
    let splits = super::split::split_map(conn)?;
    let superseded = mems.iter().filter(|m| {
        m.superseded_by
            .as_deref()
            .is_some_and(|s| s != crate::memory::FORGOTTEN_MARKER)
    });
    for m in superseded {
        let links = about::effective_links(conn, &m.id, vis)?;
        if links.is_empty() {
            continue;
        }
        let Ok(successor) = entities::current_memory(conn, &m.id)? else {
            continue;
        };
        // Only propose repairs the caller can author.
        if !eligible_id(conn, vis, &successor)? {
            continue;
        }
        // A split hands links to several atoms; one held by any atom is not orphaned.
        let atoms = super::split::atoms_of(conn, &splits, &m.id)?;
        for l in links {
            if !eligible_id(conn, vis, &l.entity)?
                || decided_downstream(conn, &m.id, &successor, &l.entity)?
            {
                continue;
            }
            let mut held = false;
            for a in &atoms {
                held |= about::has_pair(conn, a, &l.entity)?;
            }
            if held {
                continue;
            }
            let mut item = m.item("orphaned_link", "todo", json!({
                "superseded": m.id,
                "successor": successor,
                "entity": l.entity,
                "name": l.name,
                "fix": "store_relation about on the successor, or delete_relation by pair on the successor to reject"
            }));
            item.key = format!("{}:{}", m.id, l.entity);
            out.push(item);
        }
    }
    Ok(out)
}

/// Whether a version after `from`, up to and including `successor`, already has a pair
/// (linked or rejected) with `entity`: a link rejected on an intermediate version is a
/// decision, not an orphan, and must not be offered for re-linking on the head.
fn decided_downstream(
    conn: &Connection,
    from: &str,
    successor: &str,
    entity: &str,
) -> Result<bool> {
    use rusqlite::OptionalExtension;
    let mut stmt = conn.prepare_cached("SELECT superseded_by FROM memories WHERE id = ?1")?;
    let mut at = from.to_string();
    for _ in 0..entities::MAX_CHAIN {
        let next: Option<String> = stmt
            .query_row(params![at], |r| r.get(0))
            .optional()?
            .flatten();
        let Some(next) = next.filter(|n| n != crate::memory::FORGOTTEN_MARKER) else {
            break;
        };
        if about::has_pair(conn, &next, entity)? {
            return Ok(true);
        }
        if next == successor {
            return Ok(false);
        }
        at = next;
    }
    about::has_pair(conn, successor, entity)
}

/// Embedding of a memory, if it has one.
fn embedding_of(conn: &Connection, id: &str) -> Result<Option<Vec<f32>>> {
    use rusqlite::OptionalExtension;
    let blob: Option<Vec<u8>> = conn
        .prepare_cached("SELECT embedding FROM memories_vec WHERE id = ?1")?
        .query_row(params![id], |r| r.get(0))
        .optional()?;
    Ok(blob.map(|b| super::bytes_to_embedding(&b)))
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum()
}

/// `metadata.split_from`, on an atom.
fn split_from(m: &Mem) -> Option<&str> {
    m.metadata.as_ref()?.get("split_from")?.as_str()
}

/// IDs in `metadata.derived_from`.
fn derived_from(m: &Mem) -> Vec<&str> {
    m.metadata
        .as_ref()
        .and_then(|v| v.get("derived_from"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect()
}

/// Active same-type pairs (entities excepted: `structure` checks their names) with
/// cosine of at least `similar_threshold` or a lexical score of at least
/// `similar_lexical_score` in either direction. Each pair once, under its newer member,
/// most similar first. A consolidation and its own sources are not a pair.
fn duplicates(conn: &Connection, mems: &[Mem], cfg: &ReviewConfig) -> Result<Vec<ReviewItem>> {
    use super::lexical;
    let active: Vec<&Mem> = mems
        .iter()
        .filter(|m| m.active() && m.memory_type != "entity")
        .collect();
    let mut emb: Vec<Option<Vec<f32>>> = Vec::with_capacity(active.len());
    for m in &active {
        emb.push(embedding_of(conn, &m.id)?);
    }
    // (i, j) with i < j -> (cosine, lexical)
    let mut pairs: BTreeMap<(usize, usize), (f64, Option<f64>)> = BTreeMap::new();
    for i in 0..active.len() {
        let Some(a) = &emb[i] else { continue };
        for j in i + 1..active.len() {
            if active[i].memory_type != active[j].memory_type {
                continue;
            }
            let Some(b) = &emb[j] else { continue };
            let cos = dot(a, b);
            if cos >= cfg.similar_threshold {
                pairs.insert((i, j), (cos, None));
            }
        }
    }
    if cfg.similar_lexical_score > 0.0 {
        // Rarity counts over every active memory, visible or not, as on the store path.
        let mut corpus = lexical::Corpus::load(conn)?;
        let at: HashMap<&str, usize> = active
            .iter()
            .enumerate()
            .map(|(i, m)| (m.id.as_str(), i))
            .collect();
        let docs: Vec<(usize, usize)> = corpus
            .docs
            .iter()
            .enumerate()
            .filter_map(|(d, doc)| at.get(doc.id.as_str()).map(|&i| (d, i)))
            .collect();
        for (d, i) in docs {
            for (e, score) in corpus.neighbours(d) {
                let Some(&j) = at.get(corpus.docs[e].id.as_str()) else {
                    continue;
                };
                if j <= i || score < cfg.similar_lexical_score {
                    continue;
                }
                let cos = match (&emb[i], &emb[j]) {
                    (Some(a), Some(b)) => dot(a, b),
                    _ => 0.0,
                };
                pairs.entry((i, j)).or_insert((cos, None)).1 = Some(score);
            }
        }
    }
    let mut out = Vec::new();
    for ((i, j), (cos, lex)) in pairs {
        let (a, b) = (active[i], active[j]);
        if derived_from(a).contains(&b.id.as_str()) || derived_from(b).contains(&a.id.as_str()) {
            continue;
        }
        // Atoms of one split share their source's vocabulary by design; merging them
        // would undo the split.
        if split_from(a).is_some() && split_from(a) == split_from(b) {
            continue;
        }
        let (newer, older) =
            if (a.created_at.as_str(), a.id.as_str()) >= (b.created_at.as_str(), b.id.as_str()) {
                (a, b)
            } else {
                (b, a)
            };
        let via = match (cos >= cfg.similar_threshold, lex.is_some()) {
            (true, true) => "both",
            (true, false) => "vector",
            _ => "lexical",
        };
        let mut item = newer.item(
            "duplicate_pair",
            "todo",
            json!({
                "other": older.id,
                "other_preview": super::search::truncate_preview(&older.content, 100),
                "other_group": older.source_group,
                "similarity": cos,
                "lexical": lex,
                "via": via,
                "fix": "if they say the same thing: consolidate_memories with both IDs, the merged text and supersede_sources true"
            }),
        );
        // Most similar first: the order lives in the key, under an empty created_at.
        let rank = ((1.0 - cos.clamp(-1.0, 1.0)) * 1e8) as u64;
        item.created_at = String::new();
        item.key = format!("{rank:010}:{}:{}", newer.id, older.id);
        out.push(item);
    }
    Ok(out)
}

/// The group most of an entity's active group-scoped linked memories are in: `(group,
/// in it, all)`, when there are at least `misfiled_min_linked` of them and at least
/// `misfiled_share` are in that one group. Global memories don't vote (their group
/// doesn't limit who sees them), nor do isolated groups' memories; other hidden ones do.
fn majority_group(
    conn: &Connection,
    entity: &str,
    vis: &Visibility,
    cfg: &ReviewConfig,
) -> Result<Vote> {
    use rusqlite::OptionalExtension;
    let mut stmt = conn.prepare_cached(
        "SELECT source_group FROM memories WHERE id = ?1 AND superseded_by IS NULL \
         AND scope = 'group'",
    )?;
    let mut total = 0;
    let mut by_group: BTreeMap<String, usize> = BTreeMap::new();
    for s in about::linked_subjects(conn, &[entity.to_string()])? {
        let Some(g) = stmt
            .query_row(params![s], |r| r.get::<_, Option<String>>(0))
            .optional()?
        else {
            continue;
        };
        // Other isolated groups neither vote nor show: a memory is never sent into one.
        if excluded(vis, g.as_deref()) {
            continue;
        }
        total += 1;
        if let Some(g) = g {
            *by_group.entry(g).or_default() += 1;
        }
    }
    if total < cfg.misfiled_min_linked {
        return Ok(Vote::Abstain);
    }
    let Some((g, n)) = by_group
        .into_iter()
        .max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0)))
    else {
        return Ok(Vote::Mixed);
    };
    Ok(if n as f64 >= cfg.misfiled_share * total as f64 {
        Vote::Group(g, n, total)
    } else {
        Vote::Mixed
    })
}

/// What one linked entity says about where a memory belongs.
#[derive(Clone)]
enum Vote {
    /// Too few group-scoped linked memories to say.
    Abstain,
    /// Enough, but no group has the share.
    Mixed,
    /// `(group, in it, all)`.
    Group(String, usize, usize),
}

/// Active group-scoped memories in group G whose linked entities point at one other
/// group H: at least one entity has most of its group-scoped linked memories in H, and
/// every other linked entity either agrees or has too few to say (any entity with
/// enough that points elsewhere, at G, or nowhere clear rules it out). Probably written
/// from a session outside H's directories. Suggests re-filing with `keep_history`.
fn misfiled(
    conn: &Connection,
    mems: &[Mem],
    vis: &Visibility,
    cfg: &ReviewConfig,
) -> Result<Vec<ReviewItem>> {
    let mut cache: HashMap<String, Vote> = HashMap::new();
    let mut out = Vec::new();
    for m in mems
        .iter()
        .filter(|m| m.active() && m.scope == "group" && m.memory_type != "entity")
    {
        let Some(g) = m.source_group.as_deref() else {
            continue;
        };
        // An isolated group's memories are never suggested for moving out of it.
        if vis.isolated.iter().any(|i| i == g) {
            continue;
        }
        let links = eligible_links(conn, vis, &m.id)?;
        if links.is_empty() {
            continue;
        }
        let mut target: Option<String> = None;
        let mut votes = Vec::new();
        let mut agreed = true;
        for l in &links {
            let v = match cache.get(&l.entity) {
                Some(v) => v.clone(),
                None => {
                    let v = majority_group(conn, &l.entity, vis, cfg)?;
                    cache.insert(l.entity.clone(), v.clone());
                    v
                }
            };
            match v {
                Vote::Abstain => {}
                Vote::Group(h, n, total) if h != g && target.as_ref().is_none_or(|t| *t == h) => {
                    votes.push(
                        json!({"entity": l.entity, "name": l.name, "in_group": n, "linked": total}),
                    );
                    target = Some(h);
                }
                _ => {
                    agreed = false;
                    break;
                }
            }
        }
        let (true, Some(h)) = (agreed, target) else {
            continue;
        };
        out.push(m.item(
            "misfiled_group",
            "todo",
            json!({
                "group": g,
                "suggested_group": h,
                "entities": votes,
                "fix": format!("if it belongs to {h}: store_memory with supersedes {}, the same content and type, group {h:?} and keep_history true", m.id),
            }),
        ));
    }
    Ok(out)
}

/// Most earlier versions walked per memory.
const MAX_HISTORY: usize = 256;

/// Active procedures with at least `recurring_min_versions` distinct earlier versions:
/// supersession predecessors and `metadata.derived_from` sources, followed back
/// transitively, counting each distinct text once (a re-file with the same content is
/// not a new lesson). A lesson stored that often may belong in config, a hook or a
/// guard. Informational.
fn recurring(conn: &Connection, mems: &[Mem], cfg: &ReviewConfig) -> Result<Vec<ReviewItem>> {
    // Every memory, visible or not: history is counted, never shown.
    let mut preds: HashMap<String, Vec<String>> = HashMap::new();
    let mut content: HashMap<String, String> = HashMap::new();
    let mut stmt = conn.prepare("SELECT id, superseded_by, content, metadata FROM memories")?;
    let rows = stmt.query_map([], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, Option<String>>(1)?,
            r.get::<_, String>(2)?,
            r.get::<_, Option<String>>(3)?,
        ))
    })?;
    // A split's source is not an earlier version of its first atom: the edge is skipped,
    // so splitting a procedure doesn't count as learning it again.
    let mut split_edges: Vec<(String, String)> = Vec::new();
    for row in rows {
        let (id, by, text, meta) = row?;
        let meta: Option<Value> = meta.and_then(|m| serde_json::from_str::<Value>(&m).ok());
        if let Some(from) = meta
            .as_ref()
            .and_then(|m| m.get("split_from"))
            .and_then(Value::as_str)
        {
            split_edges.push((from.to_string(), id.clone()));
        }
        if let Some(by) = by.filter(|b| b != crate::memory::FORGOTTEN_MARKER) {
            preds.entry(by).or_default().push(id.clone());
        }
        let sources = meta
            .and_then(|m| m.get("derived_from").cloned())
            .and_then(|d| d.as_array().cloned())
            .unwrap_or_default();
        for src in sources.iter().filter_map(Value::as_str) {
            preds.entry(id.clone()).or_default().push(src.to_string());
        }
        content.insert(id, text);
    }
    for (from, atom) in &split_edges {
        if let Some(p) = preds.get_mut(atom) {
            p.retain(|x| x != from);
        }
    }
    let mut out = Vec::new();
    for m in mems
        .iter()
        .filter(|m| m.active() && m.memory_type == "procedural")
    {
        let mut seen: HashSet<&str> = HashSet::from([m.id.as_str()]);
        let mut stack: Vec<&str> = vec![m.id.as_str()];
        let mut texts: HashSet<&str> = HashSet::new();
        while let Some(at) = stack.pop() {
            for p in preds.get(at).into_iter().flatten() {
                if seen.len() > MAX_HISTORY || !seen.insert(p.as_str()) {
                    continue;
                }
                stack.push(p.as_str());
                if let Some(t) = content.get(p)
                    && *t != m.content
                {
                    texts.insert(t.as_str());
                }
            }
        }
        let n = texts.len();
        if n >= cfg.recurring_min_versions {
            out.push(m.item(
                "recurring_lesson",
                "todo",
                json!({
                    "versions": n,
                    "hint": format!("re-learned {n} times; consider enforcing it outside memory (config, hook, guard)"),
                }),
            ));
        }
    }
    Ok(out)
}

/// Active facts, procedures and episodes longer than [`super::store::LONG_CHARS`], most
/// in demand first (pushes plus accesses): the ones agents reach most get split first.
fn long(conn: &Connection, mems: &[Mem], vis: &Visibility) -> Result<Vec<ReviewItem>> {
    let limit = super::store::LONG_CHARS;
    let mut pushes = conn.prepare_cached("SELECT COUNT(*) FROM push_log WHERE memory_id = ?1")?;
    let mut access = conn.prepare_cached("SELECT access_count FROM memories WHERE id = ?1")?;
    let mut out = Vec::new();
    for m in mems.iter().filter(|m| {
        m.active() && m.memory_type != "entity" && vis.sees(&m.scope, m.source_group.as_deref())
    }) {
        let chars = m.content.chars().count();
        if chars <= limit {
            continue;
        }
        let p: i64 = pushes.query_row(params![m.id], |r| r.get(0))?;
        let a: i64 = access.query_row(params![m.id], |r| r.get(0))?;
        let mut item = m.item(
            "long_memory",
            "todo",
            json!({
                "chars": chars,
                "limit": limit,
                "pushes": p,
                "accesses": a,
                "fix": if m.memory_type == "episodic" {
                    "a session log or status: store_memory supersedes with one or two sentences (what happened, the outcome), linked with about; or split_memory if it holds lasting facts"
                } else {
                    "split_memory into atoms (one claim each, entities as about links), or store_memory supersedes with a shorter text"
                },
            }),
        );
        // Most in demand first: the order lives in the key, under an empty created_at.
        let demand = (p + a).clamp(0, 999_999_999) as u64;
        item.created_at = String::new();
        item.key = format!("{:010}:{}", 999_999_999 - demand, m.id);
        out.push(item);
    }
    Ok(out)
}
