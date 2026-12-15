//! `loci map seed`: catalog rows from source snapshots, in one transaction.
//!
//! The source owns the whole row except `metadata.local`. Matching is by key, then by
//! name (adoption). Claims are ensured on every run and never deleted.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use anyhow::{Result, bail};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::catalog::{self, Author};
use super::entities::{self, KINDS, normalize};
use super::store::{NewMemory, set_superseded, store_new_memory_tx};
use super::types::{MemoryType, Scope};

/// One snapshot file.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Snapshot {
    pub source: String,
    #[serde(default)]
    pub complete: bool,
    pub entities: Vec<SnapEntity>,
    #[serde(default)]
    pub relations: Vec<SnapRelation>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnapEntity {
    pub key: String,
    pub name: String,
    pub kind: String,
    pub content: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub paths: Vec<String>,
    #[serde(default)]
    pub extra: Map<String, Value>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SnapRelation {
    pub subject: String,
    pub predicate: String,
    pub object: String,
}

/// What a run did, by class. `unchanged` is a count only.
#[derive(Debug, Default, Serialize)]
pub struct Report {
    pub created: Vec<String>,
    pub adopted: Vec<Adopted>,
    pub updated: Vec<String>,
    pub unchanged: usize,
    pub missing: Vec<String>,
    pub restored: Vec<String>,
    pub ambiguous: Vec<Skipped>,
    pub conflict: Vec<Skipped>,
    pub private_conflict: Vec<Skipped>,
    pub versions_full: Vec<String>,
    pub unresolved: Vec<String>,
    pub withdrawn: Vec<String>,
    pub edges_repointed: usize,
    pub claims_created: Vec<String>,
    pub dry_run: bool,
}

#[derive(Debug, Serialize)]
pub struct Adopted {
    pub key: String,
    pub id: String,
    pub from: String,
    /// Characters of the adopted row's content replaced by the source's.
    pub replaced_content_chars: usize,
}

#[derive(Debug, Serialize)]
pub struct Skipped {
    pub key: String,
    pub detail: String,
}

/// The source-owned part of a row, canonical so ordering never makes a version.
#[derive(Debug, Clone, PartialEq)]
struct Projection {
    name: String,
    kind: String,
    content: String,
    aliases: Vec<String>,
    paths: Vec<String>,
    extra: Map<String, Value>,
    claims: Vec<(String, String)>,
}

/// One spelling per normalized name (the smallest, so input order never matters),
/// sorted by normalized name.
fn canonical_names(v: &[String]) -> Vec<String> {
    let mut seen: BTreeMap<String, String> = BTreeMap::new();
    for a in v {
        let n = normalize(a);
        if n.is_empty() {
            continue;
        }
        let a = a.trim().to_string();
        match seen.get(&n) {
            Some(cur) if *cur <= a => {}
            _ => {
                seen.insert(n, a);
            }
        }
    }
    seen.into_values().collect()
}

fn canonical_paths(v: &[String]) -> Vec<String> {
    v.iter()
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn strings(v: Option<&Value>) -> Vec<String> {
    v.and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect()
}

fn claims_of(meta: &Value) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = meta["catalog"]["claims"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|c| Some((c[0].as_str()?.to_string(), c[1].as_str()?.to_string())))
        .collect();
    out.sort();
    out.dedup();
    out
}

impl Projection {
    fn of_row(content: &str, meta: &Value) -> Self {
        Self {
            name: entities::name_of(Some(meta)).unwrap_or_default(),
            kind: entities::kind_of(Some(meta)).unwrap_or_default(),
            content: content.to_string(),
            aliases: canonical_names(&strings(meta.get("aliases"))),
            paths: canonical_paths(&strings(meta.get("paths"))),
            extra: meta
                .get("extra")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default(),
            claims: claims_of(meta),
        }
    }

    fn names(&self) -> Vec<String> {
        let mut n = vec![normalize(&self.name)];
        for a in &self.aliases {
            let a = normalize(a);
            if !n.contains(&a) {
                n.push(a);
            }
        }
        n
    }

    /// Row metadata: the projection, the key, the drift state and the agent's `local`.
    fn metadata(&self, key: &str, missing_since: Option<&str>, local: Option<&Value>) -> Value {
        let mut m = json!({"name": self.name, "kind": self.kind});
        if !self.aliases.is_empty() {
            m["aliases"] = json!(self.aliases);
        }
        if !self.paths.is_empty() {
            m["paths"] = json!(self.paths);
        }
        if !self.extra.is_empty() {
            m["extra"] = Value::Object(self.extra.clone());
        }
        let mut c = json!({"key": key});
        if !self.claims.is_empty() {
            c["claims"] = json!(
                self.claims
                    .iter()
                    .map(|(p, o)| json!([p, o]))
                    .collect::<Vec<_>>()
            );
        }
        if let Some(d) = missing_since {
            c["missing_since"] = json!(d);
        }
        m["catalog"] = c;
        if let Some(l) = local.filter(|l| l.as_object().is_some_and(|o| !o.is_empty())) {
            m["local"] = l.clone();
        }
        m
    }
}

struct Current {
    id: String,
    content: String,
    scope: String,
    group: Option<String>,
    meta: Value,
}

fn load(conn: &Connection, id: &str) -> Result<Current> {
    Ok(conn.query_row(
        "SELECT id, content, scope, source_group, metadata FROM memories WHERE id = ?1",
        params![id],
        |r| {
            let meta: Option<String> = r.get(4)?;
            Ok(Current {
                id: r.get(0)?,
                content: r.get(1)?,
                scope: r.get(2)?,
                group: r.get(3)?,
                meta: meta
                    .and_then(|m| serde_json::from_str(&m).ok())
                    .unwrap_or_else(|| json!({})),
            })
        },
    )?)
}

/// Check every file before anything is written.
fn validate(snaps: &[Snapshot]) -> Result<()> {
    let mut sources = HashSet::new();
    for s in snaps {
        let mut c = s.source.chars();
        let ok = c.next().is_some_and(|f| f.is_ascii_lowercase())
            && c.all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '-');
        if !ok {
            bail!("source {:?} must match [a-z][a-z0-9-]*", s.source);
        }
        if !sources.insert(&s.source) {
            bail!("two files declare source {:?}", s.source);
        }
        let mut keys = HashSet::new();
        for e in &s.entities {
            let full = format!("{}:{}", s.source, e.key);
            if !entities::valid_key(&full) {
                bail!("{full:?} is not a valid catalog key");
            }
            if !keys.insert(&e.key) {
                bail!("{full:?} appears twice in its file");
            }
            if e.name.trim().is_empty() || e.content.trim().is_empty() {
                bail!("{full:?}: name and content are required");
            }
            if !KINDS.contains(&e.kind.as_str()) {
                bail!("{full:?}: kind must be one of {}", KINDS.join(", "));
            }
            for p in &e.paths {
                if !catalog::valid_path(p) {
                    bail!("{full:?}: path {p:?} must be <repo>/<relative path>");
                }
            }
        }
        let prefix = format!("{}:", s.source);
        for r in &s.relations {
            if !r.subject.starts_with(&prefix) {
                bail!(
                    "relation subject {:?} is not an entity of source {:?}",
                    r.subject,
                    s.source
                );
            }
            if !entities::valid_key(&r.object) {
                bail!("relation object {:?} is not a catalog key", r.object);
            }
            if r.predicate.trim().is_empty() || r.predicate == super::about::ABOUT {
                bail!("relation predicate {:?} is not allowed", r.predicate);
            }
        }
    }
    Ok(())
}

/// A planned row write.
enum Plan {
    New,
    Adopt(Current),
    Replace(Vec<Current>),
}

struct Item {
    key: String,
    proj: Projection,
    plan: Plan,
}

impl Item {
    /// Rows this item replaces.
    fn current(&self) -> Vec<&Current> {
        match &self.plan {
            Plan::New => Vec::new(),
            Plan::Adopt(c) => vec![c],
            Plan::Replace(cs) => cs.iter().collect(),
        }
    }

    /// The agent's `local` the new version keeps.
    fn local(&self) -> Option<Value> {
        match &self.plan {
            Plan::New => None,
            Plan::Adopt(c) => Some(adopted_local(&c.meta)),
            Plan::Replace(cs) => cs[0].meta.get("local").cloned(),
        }
    }

    /// Normalized names the row will have.
    fn final_names(&self) -> Vec<String> {
        let mut n = self.proj.names();
        for a in strings(self.local().as_ref().and_then(|l| l.get("aliases"))) {
            let a = normalize(&a);
            if !n.contains(&a) {
                n.push(a);
            }
        }
        n
    }
}

fn row_names(c: &Current) -> Vec<String> {
    entities::names_of(Some(&c.meta))
}

/// Seed the catalog from `snaps`. `embed` turns content into a vector; `isolated` are the
/// isolated groups, whose rows are never adopted. Rolls back when `dry_run`.
pub fn seed(
    conn: &mut Connection,
    snaps: &[Snapshot],
    embed: &dyn Fn(&str) -> Result<Vec<f32>>,
    isolated: &[String],
    today: &str,
    dry_run: bool,
) -> Result<Report> {
    validate(snaps)?;
    let mut snaps: Vec<&Snapshot> = snaps.iter().collect();
    snaps.sort_by(|a, b| a.source.cmp(&b.source));
    let tx = conn.transaction()?;
    let mut report = Report {
        dry_run,
        ..Default::default()
    };

    // Claims per subject key, from the subject's own file.
    let mut claims: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    for s in &snaps {
        for r in &s.relations {
            claims
                .entry(r.subject.clone())
                .or_default()
                .push((r.predicate.clone(), r.object.clone()));
        }
    }
    for c in claims.values_mut() {
        c.sort();
        c.dedup();
    }

    // 1. Match every snapshot entity.
    let mut items: Vec<Item> = Vec::new();
    for s in &snaps {
        for e in &s.entities {
            let key = format!("{}:{}", s.source, e.key);
            let proj = Projection {
                name: e.name.trim().to_string(),
                kind: e.kind.clone(),
                content: e.content.clone(),
                aliases: canonical_names(&e.aliases),
                paths: canonical_paths(&e.paths),
                extra: e.extra.clone(),
                claims: claims.get(&key).cloned().unwrap_or_default(),
            };
            let heads = entities::key_heads(&tx, &key)?;
            let plan = if !heads.is_empty() {
                Plan::Replace(heads.iter().map(|h| load(&tx, h)).collect::<Result<_>>()?)
            } else {
                let candidates = adoption_candidates(&tx, &proj.names())?;
                let (private, public): (Vec<Current>, Vec<Current>) =
                    candidates.into_iter().partition(|c| {
                        c.group
                            .as_deref()
                            .is_some_and(|g| isolated.iter().any(|i| i == g))
                    });
                match (public.len(), private.is_empty()) {
                    (0, true) => Plan::New,
                    (0, false) => {
                        report.private_conflict.push(Skipped {
                            key,
                            detail: format!("named like {} in an isolated group", private[0].id),
                        });
                        continue;
                    }
                    (1, _) => Plan::Adopt(public.into_iter().next().expect("one")),
                    _ => {
                        report.ambiguous.push(Skipped {
                            key,
                            detail: public
                                .iter()
                                .map(|c| c.id.as_str())
                                .collect::<Vec<_>>()
                                .join(", "),
                        });
                        continue;
                    }
                }
            };
            items.push(Item { key, proj, plan });
        }
    }

    // 2. Capacity: an item whose identity is full is skipped, its rows left as they are.
    let mut skip = vec![false; items.len()];
    for (i, it) in items.iter().enumerate() {
        if writes(it) {
            let extra = match &it.plan {
                Plan::Adopt(c) => Some(c.id.as_str()),
                _ => None,
            };
            if !entities::admits(&tx, &it.key, extra)? {
                skip[i] = true;
                report.versions_full.push(it.key.clone());
            }
        }
    }

    // 3. Name conflicts against the final state, to a fixed point: a skipped item keeps
    // its current names, which can make another item conflict.
    let matched: HashSet<String> = items
        .iter()
        .flat_map(|it| it.current().into_iter().map(|c| c.id.clone()))
        .collect();
    let others = other_names(&tx, &matched, isolated)?;
    let finals: Vec<Vec<String>> = items.iter().map(Item::final_names).collect();
    loop {
        // Each round judges every item against the previous round's skips, so the
        // outcome never depends on item order.
        let before = skip.clone();
        let mut changed = false;
        for i in 0..items.len() {
            if before[i] {
                continue;
            }
            let held_by = |n: &String| -> Option<String> {
                if let Some(id) = others.get(n) {
                    return Some(id.clone());
                }
                for j in (0..items.len()).filter(|&j| j != i) {
                    let names: Vec<String> = if before[j] {
                        items[j]
                            .current()
                            .iter()
                            .flat_map(|c| row_names(c))
                            .collect()
                    } else {
                        finals[j].clone()
                    };
                    if names.contains(n) {
                        return Some(items[j].key.clone());
                    }
                }
                None
            };
            if let Some((n, by)) = finals[i].iter().find_map(|n| held_by(n).map(|b| (n, b))) {
                skip[i] = true;
                report.conflict.push(Skipped {
                    key: items[i].key.clone(),
                    detail: format!("name {n:?} is also {by}"),
                });
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // 4. Write rows.
    let present: HashSet<&str> = items.iter().map(|it| it.key.as_str()).collect();
    for (it, skipped) in items.iter().zip(&skip) {
        if !*skipped {
            write_item(&tx, it, embed, &mut report)?;
        }
    }

    // 5. Drift, for complete sources only: every head of an absent key.
    for s in snaps.iter().filter(|s| s.complete) {
        for (key, heads) in heads_of_source(&tx, &s.source)? {
            if present.contains(key.as_str()) {
                continue;
            }
            let cs: Vec<Current> = heads.iter().map(|h| load(&tx, h)).collect::<Result<_>>()?;
            let flagged = cs[0].meta["catalog"]
                .get("missing_since")
                .and_then(Value::as_str)
                .map(str::to_string);
            if flagged.is_some() && cs.len() == 1 {
                continue;
            }
            if !entities::admits(&tx, &key, None)? {
                report.versions_full.push(key);
                continue;
            }
            let mut proj = Projection::of_row(&cs[0].content, &cs[0].meta);
            for (p, o) in &proj.claims {
                report.withdrawn.push(format!("{key} {p} {o}"));
            }
            proj.claims.clear();
            let since = flagged.as_deref().unwrap_or(today);
            let meta = proj.metadata(&key, Some(since), cs[0].meta.get("local"));
            replace_heads(&tx, &cs, &proj, &meta, embed, &mut report)?;
            if flagged.is_none() {
                report.missing.push(key);
            }
        }
    }

    // 6. Late structural edges on any older member of a supplied source's identities.
    for s in &snaps {
        for (key, heads) in heads_of_source(&tx, &s.source)? {
            let head = &heads[0];
            let members = match entities::lineage(&tx, head) {
                Ok(m) => m,
                Err(e) if e.downcast_ref::<entities::LineageOverflow>().is_some() => {
                    report.versions_full.push(key);
                    continue;
                }
                Err(e) => return Err(e),
            };
            for m in members.iter().filter(|m| *m != head) {
                report.edges_repointed += catalog::carry_links(&tx, m, head)?;
            }
        }
    }

    // 7. Claims: ensured on every run, never deleted.
    for s in &snaps {
        for r in &s.relations {
            let (Some(sub), Some(obj)) = (
                entities::key_heads(&tx, &r.subject)?.into_iter().next(),
                entities::key_heads(&tx, &r.object)?.into_iter().next(),
            ) else {
                report
                    .unresolved
                    .push(format!("{} {} {}", r.subject, r.predicate, r.object));
                continue;
            };
            let exists: bool = tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM entity_relations \
                 WHERE subject_id = ?1 AND predicate = ?2 AND object_id = ?3)",
                params![sub, r.predicate, obj],
                |row| row.get(0),
            )?;
            if !exists {
                super::relations::insert_structural(&tx, &sub, &r.predicate, &obj)?;
                report
                    .claims_created
                    .push(format!("{} {} {}", r.subject, r.predicate, r.object));
            }
        }
    }

    if dry_run {
        tx.rollback()?;
    } else {
        tx.commit()?;
    }
    Ok(report)
}

/// Whether an item writes a version (as opposed to finding its row unchanged).
fn writes(it: &Item) -> bool {
    match &it.plan {
        Plan::New | Plan::Adopt(_) => true,
        Plan::Replace(cs) => {
            let c = &cs[0];
            let was = Projection::of_row(&c.content, &c.meta);
            let flagged = c.meta["catalog"].get("missing_since").is_some();
            !(was == it.proj
                && !flagged
                && cs.len() == 1
                && c.scope == "global"
                && c.group.is_none())
        }
    }
}

/// A pre-catalog entity's names and paths, all kept as the agent's `local`.
fn adopted_local(meta: &Value) -> Value {
    let mut aliases = strings(meta.get("aliases"));
    aliases.extend(strings(meta.get("local").and_then(|l| l.get("aliases"))));
    if let Some(n) = entities::name_of(Some(meta)) {
        aliases.push(n);
    }
    let mut paths = strings(meta.get("paths"));
    paths.extend(strings(meta.get("local").and_then(|l| l.get("paths"))));
    paths.retain(|p| catalog::valid_path(p));
    let mut l = Map::new();
    let aliases = canonical_names(&aliases);
    if !aliases.is_empty() {
        l.insert("aliases".into(), json!(aliases));
    }
    let paths = canonical_paths(&paths);
    if !paths.is_empty() {
        l.insert("paths".into(), json!(paths));
    }
    Value::Object(l)
}

fn write_item(
    tx: &rusqlite::Transaction<'_>,
    it: &Item,
    embed: &dyn Fn(&str) -> Result<Vec<f32>>,
    report: &mut Report,
) -> Result<()> {
    match &it.plan {
        Plan::New => {
            let meta = it.proj.metadata(&it.key, None, None);
            let (id, _) = insert(tx, &it.proj.content, &meta, None, embed)?;
            report.created.push(id);
        }
        Plan::Adopt(c) => {
            let meta = it.proj.metadata(&it.key, None, it.local().as_ref());
            let (id, _) = insert(tx, &it.proj.content, &meta, Some(&c.id), embed)?;
            // The adopted row had no key, so the store's catalog carry didn't run.
            report.edges_repointed += catalog::carry_links(tx, &c.id, &id)?;
            report.adopted.push(Adopted {
                key: it.key.clone(),
                id,
                from: c.id.clone(),
                replaced_content_chars: c.content.chars().count(),
            });
        }
        Plan::Replace(heads) => {
            let c = &heads[0];
            let was = Projection::of_row(&c.content, &c.meta);
            for (p, o) in &was.claims {
                if !it.proj.claims.contains(&(p.clone(), o.clone())) {
                    report.withdrawn.push(format!("{} {p} {o}", it.key));
                }
            }
            if !writes(it) {
                report.unchanged += 1;
                return Ok(());
            }
            let flagged = c.meta["catalog"].get("missing_since").is_some();
            let meta = it.proj.metadata(&it.key, None, it.local().as_ref());
            let id = replace_heads(tx, heads, &it.proj, &meta, embed, report)?;
            if flagged {
                report.restored.push(it.key.clone());
            } else {
                report.updated.push(id);
            }
        }
    }
    Ok(())
}

/// Supersede the first head with a version carrying `meta`; every other head (a fork)
/// joins it. The caller has checked capacity.
fn replace_heads(
    tx: &rusqlite::Transaction<'_>,
    heads: &[Current],
    proj: &Projection,
    meta: &Value,
    embed: &dyn Fn(&str) -> Result<Vec<f32>>,
    report: &mut Report,
) -> Result<String> {
    let (id, carried) = insert(tx, &proj.content, meta, Some(&heads[0].id), embed)?;
    report.edges_repointed += carried;
    for other in &heads[1..] {
        report.edges_repointed += catalog::carry_links(tx, &other.id, &id)?;
        set_superseded(tx, &other.id, &id)?;
        crate::sync::log::emit(
            tx,
            crate::sync::ops::Op::MemorySupersede {
                old_id: other.id.clone(),
                new_id: id.clone(),
            },
        )?;
    }
    Ok(id)
}

fn insert(
    tx: &rusqlite::Transaction<'_>,
    content: &str,
    meta: &Value,
    supersedes: Option<&str>,
    embed: &dyn Fn(&str) -> Result<Vec<f32>>,
) -> Result<(String, usize)> {
    let embedding = embed(content)?;
    let mut new = NewMemory::new(
        content,
        MemoryType::Entity,
        Scope::Global,
        None,
        1.0,
        Some(meta),
    );
    new.supersedes = supersedes;
    new.author = Author::System;
    let r = store_new_memory_tx(tx, &new, &embedding, None)?;
    Ok((r.id, r.carried.map_or(0, |c| c.edges)))
}

/// Active entities with no catalog key named by any of `names`.
fn adoption_candidates(conn: &Connection, names: &[String]) -> Result<Vec<Current>> {
    let ids = entities::find_by_names(
        conn,
        names,
        &super::visibility::Visibility::new("", super::visibility::Mode::Rank, &[]),
        None,
    )?;
    let mut out = Vec::new();
    for id in ids {
        if entities::key_of_row(conn, &id)?.is_none() {
            out.push(load(conn, &id)?);
        }
    }
    Ok(out)
}

/// Normalized names of every active entity outside `matched` and isolated groups.
fn other_names(
    conn: &Connection,
    matched: &HashSet<String>,
    isolated: &[String],
) -> Result<BTreeMap<String, String>> {
    let mut stmt = conn.prepare(
        "SELECT id, source_group, metadata FROM memories \
         WHERE type = 'entity' AND superseded_by IS NULL ORDER BY created_at, id",
    )?;
    let rows: Vec<(String, Option<String>, Option<String>)> = stmt
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
        .collect::<Result<_, _>>()?;
    let mut out = BTreeMap::new();
    for (id, group, meta) in rows {
        if matched.contains(&id)
            || group
                .as_deref()
                .is_some_and(|g| isolated.iter().any(|i| i == g))
        {
            continue;
        }
        let meta: Option<Value> = meta.and_then(|m| serde_json::from_str(&m).ok());
        for n in entities::names_of(meta.as_ref()) {
            out.entry(n).or_insert_with(|| id.clone());
        }
    }
    Ok(out)
}

/// Every key of `source` with active rows, and its heads (newest first).
fn heads_of_source(conn: &Connection, source: &str) -> Result<Vec<(String, Vec<String>)>> {
    let prefix = format!("{source}:");
    let keys: Vec<String> = entities::catalog_keys(conn, true)?
        .into_iter()
        .filter(|k| k.starts_with(&prefix))
        .collect();
    let mut out = Vec::new();
    for k in keys {
        let heads = entities::key_heads(conn, &k)?;
        if !heads.is_empty() {
            out.push((k, heads));
        }
    }
    Ok(out)
}
