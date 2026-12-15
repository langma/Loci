//! `about` links: memory → entity annotations with deterministic IDs.
//!
//! A raw link `D(M, x)` belongs to the effective pair `(M, lineage(current(x)))`. The
//! pair is rejected if any of its raw IDs is tombstoned; every read applies that rule.

use anyhow::{Result, bail};
use rusqlite::{Connection, OptionalExtension, params};
use serde::Serialize;
use sha2::{Digest, Sha256};

use super::entities::{self, Resolution};
use super::visibility::Visibility;
use crate::sync::log::{record_tombstone, relation_key, tombstone};
use crate::sync::ops::{Op, PutRelation};

/// The reserved annotation predicate.
pub const ABOUT: &str = "about";

/// Frozen namespace for `about` IDs; changing it splits every pair across versions.
const NAMESPACE: [u8; 16] = *b"loci:about:v1\0\0\0";

/// UUIDv8 from the first 16 bytes of `SHA-256(namespace ‖ subject ‖ 0x00 ‖ object)`.
pub fn about_id(subject: &str, object: &str) -> String {
    let mut h = Sha256::new();
    h.update(NAMESPACE);
    h.update(subject.as_bytes());
    h.update([0u8]);
    h.update(object.as_bytes());
    let digest = h.finalize();
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    uuid::Builder::from_custom_bytes(bytes)
        .into_uuid()
        .to_string()
}

/// The later of the two endpoints' `created_at`, so equal pairs are equal rows.
fn pair_created_at(conn: &Connection, subject: &str, object: &str) -> Result<String> {
    let mut stmt = conn.prepare_cached("SELECT created_at FROM memories WHERE id = ?1")?;
    let mut best: Option<(chrono::DateTime<chrono::Utc>, String)> = None;
    for id in [subject, object] {
        let raw: String = stmt.query_row(params![id], |r| r.get(0))?;
        let parsed = chrono::DateTime::parse_from_rfc3339(&raw)
            .map(|d| d.with_timezone(&chrono::Utc))
            .unwrap_or_default();
        if best.as_ref().is_none_or(|(t, _)| parsed > *t) {
            best = Some((parsed, raw));
        }
    }
    Ok(best.map(|(_, raw)| raw).unwrap_or_default())
}

/// Whether the pair `(subject, lineage)` was rejected: any raw ID tombstoned. A catalog
/// subject counts rejections made by any version of it.
pub fn rejected(conn: &Connection, subject: &str, lineage: &[String]) -> Result<bool> {
    let family = entities::subject_family(conn, subject)?;
    for s in &family {
        for y in lineage {
            if tombstone(conn, &relation_key(&about_id(s, y)))?.is_some() {
                return Ok(true);
            }
        }
    }
    let mut stmt = conn.prepare_cached(
        "SELECT id FROM entity_relations WHERE subject_id = ?1 AND predicate = 'about' AND object_id = ?2",
    )?;
    for y in lineage {
        for id in stmt.query_map(params![subject, y], |r| r.get::<_, String>(0))? {
            if tombstone(conn, &relation_key(&id?))?.is_some() {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Rejection test for the bulk readers, against a preloaded tombstone set: the same rule
/// as [`rejected`], with `raw` the subject's own raw rows into `lineage`.
struct BulkRejection {
    tombstoned: std::collections::HashSet<String>,
    keyed: entities::KeyedIds,
}

impl BulkRejection {
    fn load(conn: &Connection) -> Result<Self> {
        let tombstoned = conn
            .prepare_cached("SELECT memory_id FROM tombstones WHERE memory_id LIKE 'rel:%'")?
            .query_map([], |r| r.get::<_, String>(0))?
            .collect::<Result<_, _>>()?;
        Ok(Self {
            tombstoned,
            keyed: entities::keyed_ids(conn)?,
        })
    }

    fn dead(&self, id: &str) -> bool {
        self.tombstoned.contains(&relation_key(id))
    }

    fn rejected(
        &self,
        conn: &Connection,
        subject: &str,
        raw: &[String],
        lineage: &[String],
    ) -> Result<bool> {
        if raw.iter().any(|id| self.dead(id)) {
            return Ok(true);
        }
        if self.keyed.overflow.contains(subject) {
            return Err(anyhow::Error::new(entities::LineageOverflow {
                id: subject.to_string(),
                limit: entities::MAX_CATALOG_MEMBERS,
            }));
        }
        let family = if self.keyed.members.contains(subject) {
            entities::subject_family(conn, subject)?
        } else {
            vec![subject.to_string()]
        };
        Ok(family
            .iter()
            .any(|s| lineage.iter().any(|y| self.dead(&about_id(s, y)))))
    }
}

/// Raw `about` rows from `subject` into any member of `lineage`.
fn raw_rows(conn: &Connection, subject: &str, lineage: &[String]) -> Result<Vec<String>> {
    let mut stmt = conn.prepare_cached(
        "SELECT id FROM entity_relations WHERE subject_id = ?1 AND predicate = 'about' AND object_id = ?2 ORDER BY id",
    )?;
    let mut out = Vec::new();
    for y in lineage {
        for id in stmt.query_map(params![subject, y], |r| r.get::<_, String>(0))? {
            out.push(id?);
        }
    }
    Ok(out)
}

/// Outcome of authoring one link.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LinkResult {
    /// The current entity the link points at.
    pub entity: String,
    /// Raw relation ID.
    pub relation_id: String,
    /// `created` or `existing`.
    pub status: &'static str,
}

/// Author `subject about handle` inside the caller's transaction. The subject must be
/// active and visible; the object resolves to its current entity. A rejected pair fails.
pub fn link_tx(
    tx: &Connection,
    subject: &str,
    handle: &str,
    vis: &Visibility,
) -> Result<LinkResult> {
    check_subject(tx, subject, vis)?;
    let object = entities::resolve(tx, handle, vis)?.require_for_link(handle)?;
    if object == subject {
        bail!("a memory cannot be about itself ({subject})");
    }
    let lineage = entities::lineage(tx, &object)?;
    if rejected(tx, subject, &lineage)? {
        bail!(
            "rejected earlier: {subject} about {object} was deleted and cannot be re-linked; supersede the memory to link it again"
        );
    }
    if let Some(existing) = raw_rows(tx, subject, &lineage)?.into_iter().next() {
        return Ok(LinkResult {
            entity: object,
            relation_id: existing,
            status: "existing",
        });
    }
    let id = about_id(subject, &object);
    let created_at = pair_created_at(tx, subject, &object)?;
    tx.execute(
        "INSERT INTO entity_relations (id, subject_id, predicate, object_id, created_at) \
         VALUES (?1, ?2, 'about', ?3, ?4)",
        params![id, subject, object, created_at],
    )?;
    crate::sync::log::emit(
        tx,
        Op::RelationPut {
            relation: PutRelation {
                id: id.clone(),
                subject_id: subject.to_string(),
                predicate: ABOUT.to_string(),
                object_id: object.clone(),
                created_at,
            },
        },
    )?;
    Ok(LinkResult {
        entity: object,
        relation_id: id,
        status: "created",
    })
}

fn check_subject(conn: &Connection, subject: &str, vis: &Visibility) -> Result<()> {
    let row: Option<(Option<String>, String, Option<String>)> = conn
        .query_row(
            "SELECT superseded_by, scope, source_group FROM memories WHERE id = ?1",
            params![subject],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .optional()?;
    match row {
        None => bail!("subject memory not found: {subject}"),
        Some((Some(by), _, _)) => bail!("subject {subject} is not active (superseded by {by})"),
        Some((None, scope, group)) if !vis.sees(&scope, group.as_deref()) => {
            bail!("subject {subject} is not visible to group {}", vis.group)
        }
        Some(_) => Ok(()),
    }
}

/// What a pair deletion tombstoned.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct UnlinkResult {
    pub subject_id: String,
    /// The entity the rejection is recorded against (current when it resolves).
    pub entity: String,
    /// Raw relation IDs tombstoned, including the canonical one when no row existed.
    pub tombstoned: Vec<String>,
}

/// Delete and reject `subject about object`, whatever state either endpoint is in.
/// Emits one `relation.delete` per tombstoned ID.
pub fn unlink_pair_tx(
    tx: &Connection,
    subject: &str,
    object: &str,
    vis: &Visibility,
) -> Result<UnlinkResult> {
    if subject.is_empty() || object.is_empty() {
        bail!("subject_id and object_id must not be empty");
    }
    let (entity, lineage) = match entities::resolve(tx, object, vis)? {
        Resolution::Resolved { id } => {
            let l = entities::lineage(tx, &id)?;
            (id, l)
        }
        Resolution::Ambiguous { candidates } => {
            bail!(
                "ambiguous object {object:?}: matches {}",
                candidates.join(", ")
            )
        }
        Resolution::Unresolved { reason } => {
            // A raw ID may name an endpoint that has not arrived yet; a name may not.
            let known: bool = uuid::Uuid::parse_str(object).is_ok()
                || tx.query_row(
                    "SELECT EXISTS(SELECT 1 FROM memories WHERE id = ?1) \
                     OR EXISTS(SELECT 1 FROM tombstones WHERE memory_id = ?1)",
                    params![object],
                    |r| r.get(0),
                )?;
            if !known {
                bail!("unresolved object {object:?}: {reason}");
            }
            (object.to_string(), vec![object.to_string()])
        }
    };
    let mut ids = vec![about_id(subject, &entity)];
    for id in raw_rows(tx, subject, &lineage)? {
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    let now = crate::clock::now().to_rfc3339();
    for id in &ids {
        record_tombstone(tx, &relation_key(id), true, &now, None, None)?;
        tx.execute("DELETE FROM entity_relations WHERE id = ?1", params![id])?;
        crate::sync::log::emit(tx, Op::RelationDelete { id: id.clone() })?;
    }
    Ok(UnlinkResult {
        subject_id: subject.to_string(),
        entity,
        tombstoned: ids,
    })
}

/// An effective link of a memory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EffectiveLink {
    /// Current entity.
    pub entity: String,
    /// `metadata.name` of the entity, when set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Raw relation IDs carrying the pair.
    pub relation_ids: Vec<String>,
}

/// The effective, unrejected links of `subject`, by current visible entity.
pub fn effective_links(
    conn: &Connection,
    subject: &str,
    vis: &Visibility,
) -> Result<Vec<EffectiveLink>> {
    let mut stmt = conn.prepare_cached(
        "SELECT id, object_id FROM entity_relations WHERE subject_id = ?1 AND predicate = 'about' \
         ORDER BY created_at, id",
    )?;
    let rows: Vec<(String, String)> = stmt
        .query_map(params![subject], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<Result<_, _>>()?;
    let mut out: Vec<EffectiveLink> = Vec::new();
    let mut dropped: Vec<String> = Vec::new();
    for (rel, obj) in rows {
        let Resolution::Resolved { id: entity } = entities::current(conn, &obj, vis)? else {
            continue;
        };
        if dropped.contains(&entity) {
            continue;
        }
        if let Some(link) = out.iter_mut().find(|l| l.entity == entity) {
            link.relation_ids.push(rel);
            continue;
        }
        let lineage = entities::lineage(conn, &entity)?;
        if rejected(conn, subject, &lineage)? {
            dropped.push(entity);
            continue;
        }
        let name = entity_name(conn, &entity)?;
        out.push(EffectiveLink {
            entity,
            name,
            relation_ids: vec![rel],
        });
    }
    Ok(out)
}

/// Whether `subject` has an effective or rejected pair with `entity` (current).
pub fn has_pair(conn: &Connection, subject: &str, entity: &str) -> Result<bool> {
    let lineage = entities::lineage(conn, entity)?;
    Ok(rejected(conn, subject, &lineage)? || !raw_rows(conn, subject, &lineage)?.is_empty())
}

fn entity_name(conn: &Connection, id: &str) -> Result<Option<String>> {
    let meta: Option<String> = conn
        .query_row(
            "SELECT metadata FROM memories WHERE id = ?1",
            params![id],
            |r| r.get(0),
        )
        .optional()?
        .flatten();
    let meta = meta.and_then(|m| serde_json::from_str::<serde_json::Value>(&m).ok());
    Ok(entities::name_of(meta.as_ref()))
}

/// Subjects with an effective, unrejected link into the lineage of any of `entities`
/// (current IDs). Lifecycle and visibility are left to the caller. Sorted, distinct.
pub fn linked_subjects(conn: &Connection, entities_: &[String]) -> Result<Vec<String>> {
    let rej = BulkRejection::load(conn)?;
    let mut out = std::collections::BTreeSet::new();
    let mut stmt = conn.prepare_cached(
        "SELECT subject_id, id FROM entity_relations WHERE predicate = 'about' AND object_id = ?1",
    )?;
    for e in entities_ {
        let lineage = entities::lineage(conn, e)?;
        let mut rows: std::collections::BTreeMap<String, Vec<String>> = Default::default();
        for y in &lineage {
            for r in stmt.query_map(params![y], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })? {
                let (s, id) = r?;
                rows.entry(s).or_default().push(id);
            }
        }
        for (subject, ids) in rows {
            if !rej.rejected(conn, &subject, &ids, &lineage)? {
                out.insert(subject);
            }
        }
    }
    Ok(out.into_iter().collect())
}

/// Distinct subjects with an effective, unrejected link into any of `entities_`
/// (current IDs) that pass `vis` and the `lifecycle` SQL predicate on alias `m`.
/// Streams rows and stops once `limit` subjects are found. Sorted.
pub fn eligible_linked(
    conn: &Connection,
    entities_: &[String],
    vis: &Visibility,
    lifecycle: &str,
    limit: usize,
) -> Result<Vec<String>> {
    let rej = BulkRejection::load(conn)?;
    let sql = format!(
        "SELECT er.subject_id, er.id FROM entity_relations er JOIN memories m ON m.id = er.subject_id \
         WHERE er.predicate = 'about' AND er.object_id IN (SELECT value FROM json_each(?1)) \
           AND {} AND ({lifecycle}) \
         ORDER BY er.subject_id, er.id",
        vis.sql("m")
    );
    let mut out = std::collections::BTreeSet::new();
    let mut stmt = conn.prepare(&sql)?;
    for e in entities_ {
        let lineage = entities::lineage(conn, e)?;
        let mut rows = stmt.query(params![serde_json::to_string(&lineage)?])?;
        let mut current: Option<(String, Vec<String>)> = None;
        let flush = |cur: Option<(String, Vec<String>)>,
                     out: &mut std::collections::BTreeSet<String>|
         -> Result<()> {
            if let Some((subject, raw)) = cur
                && !rej.rejected(conn, &subject, &raw, &lineage)?
            {
                out.insert(subject);
            }
            Ok(())
        };
        while let Some(row) = rows.next()? {
            let (subject, id): (String, String) = (row.get(0)?, row.get(1)?);
            match &mut current {
                Some((s, raw)) if *s == subject => raw.push(id),
                _ => {
                    flush(current.take(), &mut out)?;
                    if out.len() >= limit {
                        return Ok(out.into_iter().collect());
                    }
                    current = Some((subject, vec![id]));
                }
            }
        }
        flush(current.take(), &mut out)?;
        if out.len() >= limit {
            break;
        }
    }
    Ok(out.into_iter().take(limit).collect())
}

/// Number of distinct active memories visible to `vis` with an effective link to
/// `entity`.
pub fn link_count(conn: &Connection, entity: &str, vis: &Visibility) -> Result<usize> {
    let subjects = linked_subjects(conn, &[entity.to_string()])?;
    let mut stmt = conn.prepare_cached(
        "SELECT superseded_by IS NULL, scope, source_group FROM memories WHERE id = ?1",
    )?;
    let mut n = 0;
    for s in subjects {
        let row: Option<(bool, String, Option<String>)> = stmt
            .query_row(params![s], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .optional()?;
        if let Some((true, scope, group)) = row
            && vis.sees(&scope, group.as_deref())
        {
            n += 1;
        }
    }
    Ok(n)
}

/// A suggested link: an entity the content names, with no pair yet.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Suggestion {
    pub id: String,
    pub name: String,
}

/// Most suggestions returned.
pub const MAX_SUGGESTIONS: usize = 5;

/// An entity the content names, and the pair it already has with the subject.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mention {
    pub id: String,
    pub name: String,
    /// `none`, `linked` or `rejected`.
    pub pair: &'static str,
}

/// Active visible entities whose normalized name or alias appears as a whole word in
/// `content`. Names shorter than 4 characters need `allow`; `deny` never matches.
pub fn mentions(
    conn: &Connection,
    subject: Option<&str>,
    content: &str,
    vis: &Visibility,
    allow: &[String],
    deny: &[String],
) -> Result<Vec<Mention>> {
    let text = entities::normalize(content);
    let allow: Vec<String> = allow.iter().map(|a| entities::normalize(a)).collect();
    let deny: Vec<String> = deny.iter().map(|a| entities::normalize(a)).collect();
    let sql = format!(
        "SELECT m.id, m.metadata FROM memories m WHERE m.type = 'entity' \
         AND m.superseded_by IS NULL AND {} ORDER BY m.created_at, m.id",
        vis.sql("m")
    );
    let mut stmt = conn.prepare(&sql)?;
    let rows: Vec<(String, Option<String>)> = stmt
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<Result<_, _>>()?;
    let mut out = Vec::new();
    for (id, meta) in rows {
        if Some(id.as_str()) == subject {
            continue;
        }
        let meta = meta.and_then(|m| serde_json::from_str::<serde_json::Value>(&m).ok());
        let hit = entities::names_of(meta.as_ref()).into_iter().any(|n| {
            !deny.contains(&n)
                && (n.chars().count() >= 4 || allow.contains(&n))
                && contains_word(&text, &n)
        });
        if !hit {
            continue;
        }
        let pair = pair_status(conn, subject, &id)?;
        let name = entities::name_of(meta.as_ref()).unwrap_or_default();
        out.push(Mention { id, name, pair });
    }
    Ok(out)
}

/// Name mentions, then [`provenance`], with no pair yet, at most [`MAX_SUGGESTIONS`].
pub fn suggest(
    conn: &Connection,
    subject: Option<&str>,
    content: &str,
    meta: Option<&serde_json::Value>,
    vis: &Visibility,
    allow: &[String],
    deny: &[String],
) -> Result<Vec<Suggestion>> {
    Ok(
        all_mentions(conn, subject, content, meta, vis, allow, deny)?
            .into_iter()
            .filter(|m| m.pair == "none")
            .take(MAX_SUGGESTIONS)
            .map(|m| Suggestion {
                id: m.id,
                name: m.name,
            })
            .collect(),
    )
}

/// [`mentions`] followed by [`provenance`], one entry per entity.
pub fn all_mentions(
    conn: &Connection,
    subject: Option<&str>,
    content: &str,
    meta: Option<&serde_json::Value>,
    vis: &Visibility,
    allow: &[String],
    deny: &[String],
) -> Result<Vec<Mention>> {
    let mut out = mentions(conn, subject, content, vis, allow, deny)?;
    for m in provenance(conn, subject, content, meta, vis, deny)? {
        if !out.iter().any(|x| x.id == m.id) {
            out.push(m);
        }
    }
    Ok(out)
}

fn pair_status(conn: &Connection, subject: Option<&str>, entity: &str) -> Result<&'static str> {
    Ok(match subject {
        None => "none",
        Some(s) => {
            let lineage = entities::lineage(conn, entity)?;
            if rejected(conn, s, &lineage)? {
                "rejected"
            } else if raw_rows(conn, s, &lineage)?.is_empty() {
                "none"
            } else {
                "linked"
            }
        }
    })
}

/// Entities a memory points at by provenance: tags equal to an entity's name or alias,
/// and `<repo>/<path>` or `github.rbx.com/<org>/<repo>` references in `metadata.source` or
/// content (the deepest entity whose path entry matches, then the repo entity).
pub fn provenance(
    conn: &Connection,
    subject: Option<&str>,
    content: &str,
    meta: Option<&serde_json::Value>,
    vis: &Visibility,
    deny: &[String],
) -> Result<Vec<Mention>> {
    let deny: Vec<String> = deny.iter().map(|a| entities::normalize(a)).collect();
    let mut ids: Vec<String> = Vec::new();
    let tags: Vec<String> = meta
        .and_then(|m| m.get("tags"))
        .and_then(serde_json::Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(serde_json::Value::as_str)
        .map(entities::normalize)
        .filter(|t| !t.is_empty() && !deny.contains(t))
        .collect();
    for t in &tags {
        if let Resolution::Resolved { id } = entities::resolve(conn, t, vis)? {
            ids.push(id);
        }
    }
    let source = meta
        .and_then(|m| m.get("source"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default();
    for (repo, rest) in path_refs(&format!("{source} {content}")) {
        // A denied name never suggests, whichever spelling the reference used.
        if deny.contains(&entities::normalize(&repo)) {
            continue;
        }
        let Resolution::Resolved { id: r } = entities::resolve(conn, &repo, vis)? else {
            continue;
        };
        if let Some(deepest) = deepest_path_entity(conn, &r, &rest, vis)? {
            ids.push(deepest);
        }
        ids.push(r);
    }
    let mut out = Vec::new();
    for id in ids {
        if Some(id.as_str()) == subject || out.iter().any(|m: &Mention| m.id == id) {
            continue;
        }
        let name = entity_name(conn, &id)?.unwrap_or_default();
        if deny.contains(&entities::normalize(&name)) {
            continue;
        }
        let pair = pair_status(conn, subject, &id)?;
        out.push(Mention { id, name, pair });
    }
    Ok(out)
}

/// `(repo, path components)` for every `<repo>/<path>` or GitHub URL token in `text`.
fn path_refs(text: &str) -> Vec<(String, Vec<String>)> {
    let mut out = Vec::new();
    for raw in text.split(|c: char| c.is_whitespace() || "`'\"()[]<>,;".contains(c)) {
        let tok = raw.trim_end_matches(['.', ':', '!', '?']);
        let parts: Vec<&str> =
            if let Some(i) = tok.find("github.rbx.com/").or(tok.find("github.com/")) {
                let after = &tok[i..];
                let p: Vec<&str> = after.split('/').skip(1).collect();
                // org/repo[/tree|blob/<ref>/path...]
                match p.as_slice() {
                    [_, repo, kind, _, rest @ ..] if *kind == "tree" || *kind == "blob" => {
                        std::iter::once(*repo).chain(rest.iter().copied()).collect()
                    }
                    [_, repo, ..] => vec![repo.trim_end_matches(".git")],
                    _ => continue,
                }
            } else if tok.contains('/')
                && !tok.contains("://")
                && !tok.starts_with('/')
                && !tok.starts_with('~')
            {
                tok.split('/').collect()
            } else {
                continue;
            };
        let parts: Vec<String> = parts
            .into_iter()
            .filter(|c| !c.is_empty() && *c != "." && *c != "..")
            .map(str::to_string)
            .collect();
        if let Some((repo, rest)) = parts.split_first()
            && !out
                .iter()
                .any(|(r, p): &(String, Vec<String>)| r == repo && p.as_slice() == rest)
        {
            out.push((repo.clone(), rest.to_vec()));
        }
    }
    out
}

/// The entity with the deepest path entry under repo entity `r` that `rest` falls in.
fn deepest_path_entity(
    conn: &Connection,
    r: &str,
    rest: &[String],
    vis: &Visibility,
) -> Result<Option<String>> {
    let sql = format!(
        "SELECT m.id, m.metadata FROM memories m WHERE m.type = 'entity' \
         AND m.superseded_by IS NULL AND m.metadata LIKE '%paths%' AND {} \
         ORDER BY m.created_at, m.id",
        vis.sql("m")
    );
    let rows: Vec<(String, Option<String>)> = conn
        .prepare_cached(&sql)?
        .query_map([], |x| Ok((x.get(0)?, x.get(1)?)))?
        .collect::<Result<_, _>>()?;
    let mut best: Option<(usize, String)> = None;
    let mut repo_of: std::collections::HashMap<String, bool> = Default::default();
    for (id, meta) in rows {
        let meta: Option<serde_json::Value> = meta.and_then(|m| serde_json::from_str(&m).ok());
        for p in super::catalog::paths_of(meta.as_ref()) {
            let first_is_r = match repo_of.get(&p[0]) {
                Some(v) => *v,
                None => {
                    let v = matches!(
                        entities::resolve(conn, &p[0], vis)?,
                        Resolution::Resolved { id } if id == r
                    );
                    repo_of.insert(p[0].clone(), v);
                    v
                }
            };
            let tail = &p[1..];
            if first_is_r
                && tail.len() <= rest.len()
                && tail.iter().zip(rest).all(|(a, b)| a == b)
                && best.as_ref().is_none_or(|(d, _)| tail.len() > *d)
            {
                best = Some((tail.len(), id.clone()));
            }
        }
    }
    Ok(best.map(|(_, id)| id))
}

/// `needle` occurs in `hay` bounded by non-alphanumeric characters or the ends.
pub(crate) fn contains_word(hay: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let mut from = 0;
    while let Some(off) = hay[from..].find(needle) {
        let start = from + off;
        let end = start + needle.len();
        let before = hay[..start].chars().next_back();
        let after = hay[end..].chars().next();
        let bounded = |c: Option<char>| c.is_none_or(|c| !c.is_alphanumeric());
        if bounded(before) && bounded(after) {
            return true;
        }
        from = start + hay[start..].chars().next().map_or(1, char::len_utf8);
    }
    false
}

#[cfg(test)]
mod tests {
    #[test]
    fn whole_words_only() {
        assert!(contains_word(
            "fix in rm3-scene-automod today",
            "rm3-scene-automod"
        ));
        assert!(!contains_word("loci-plus", "loci-p"));
        assert!(contains_word("the toolbox.", "toolbox"));
        assert!(!contains_word("toolboxes", "toolbox"));
    }

    use super::*;

    #[test]
    fn about_id_is_frozen() {
        // Test vectors: changing these splits every pair across versions.
        let a = about_id(
            "01a2616d-909e-7000-8000-000000000001",
            "01a2616d-909e-7000-8000-000000000002",
        );
        let u = uuid::Uuid::parse_str(&a).unwrap();
        assert_eq!(u.get_version_num(), 8);
        assert_eq!(u.get_variant(), uuid::Variant::RFC4122);
        assert_eq!(a, FROZEN_VECTOR);
        assert_ne!(
            about_id("ab", "c"),
            about_id("a", "bc"),
            "the separator keeps pairs apart"
        );
    }

    const FROZEN_VECTOR: &str = "ea477c27-0080-8617-a3d9-4e197261f52d";
}
