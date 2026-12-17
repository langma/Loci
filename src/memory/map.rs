//! Anchors for a working directory, and the map shown for them at session start.
//!
//! Anchors come from `[map.anchors]` prefixes and from the git checkout (the repo entity
//! and entities with matching path entries), deepest first, at most [`MAX_ANCHORS`].

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::Result;
use rusqlite::{Connection, params};
use serde::Serialize;
use serde_json::Value;

use super::entities::{self, Resolution};
use super::visibility::Visibility;

/// Most anchors per working directory.
pub const MAX_ANCHORS: usize = 3;
/// Hops the owner chain follows.
const MAX_HOPS: usize = 5;
/// Children shown per owner branch, and in total.
const PER_BRANCH: usize = 3;
const MAX_CONTAINS: usize = 9;
/// Uses and calls shown, each.
const MAX_LIST: usize = 5;
/// Memberships shown.
const MAX_MEMBERS: usize = 3;

/// `[map]` settings anchors need.
pub struct AnchorConfig<'a> {
    pub anchors: &'a BTreeMap<String, Vec<String>>,
    pub from_git: bool,
}

/// Where a candidate came from; at equal depth, earlier wins.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Rule {
    Config,
    Repo,
    Path,
}

/// Where a session works, reduced to what anchoring needs. A client resolves it from its
/// own filesystem (its `[map.anchors]` prefixes, its git checkout), so a server that
/// can't see that filesystem can anchor the same way.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, serde::Deserialize)]
pub struct Place {
    /// `[map.anchors]` entries whose prefix contains the directory: (depth, handles).
    #[serde(default)]
    pub config: Vec<(usize, Vec<String>)>,
    /// The git checkout containing it, with `map.anchor_from_git`.
    #[serde(default)]
    pub repo: Option<RepoPlace>,
}

/// A git checkout as anchoring sees it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, serde::Deserialize)]
pub struct RepoPlace {
    /// The repository's name (a linked worktree names its main repository).
    pub identity: String,
    /// Path components of the working tree's top level.
    pub root_depth: usize,
    /// The directory's path below that top level, when it lies inside it.
    pub rel: Option<Vec<String>>,
}

impl Place {
    /// The place of `cwd` on this machine.
    pub fn from_cwd(cwd: &Path, cfg: &AnchorConfig<'_>) -> Self {
        let config = crate::config::prefixes_containing(cwd, cfg.anchors)
            .into_iter()
            .map(|(depth, handles)| (depth, handles.clone()))
            .collect();
        let repo = cfg
            .from_git
            .then(|| crate::config::git_repo(cwd))
            .flatten()
            .map(|repo| RepoPlace {
                root_depth: repo.root.components().count(),
                rel: repo.relative(cwd),
                identity: repo.identity,
            });
        Self { config, repo }
    }
}

/// Anchor entity IDs for `cwd`, deepest first. See [`anchors_at`].
pub fn anchors(
    conn: &Connection,
    cfg: &AnchorConfig<'_>,
    cwd: &Path,
    vis: &Visibility,
) -> Result<Vec<String>> {
    anchors_at(conn, &Place::from_cwd(cwd, cfg), vis)
}

/// Anchor entity IDs for a place, deepest first. Every candidate is resolved to its
/// current visible head and deduplicated at its deepest before ties count; two path
/// entries naming different entities at one depth are ambiguous and both dropped. A
/// config list keeps its order. Unresolved handles are logged and skipped.
pub fn anchors_at(conn: &Connection, place: &Place, vis: &Visibility) -> Result<Vec<String>> {
    // (depth, rule, order within the rule, head id)
    let mut cands: Vec<(usize, Rule, usize, String)> = Vec::new();
    let mut suppress = None::<usize>;
    for (depth, handles) in &place.config {
        if handles.is_empty() {
            suppress = suppress.max(Some(*depth));
        }
        for (i, h) in handles.iter().enumerate() {
            match entities::resolve(conn, h, vis)? {
                Resolution::Resolved { id } => cands.push((*depth, Rule::Config, i, id)),
                other => tracing::warn!(handle = %h, ?other, "map anchor skipped"),
            }
        }
    }
    if let Some(repo) = &place.repo {
        git_anchors(conn, repo, vis, &mut cands)?;
    }
    if let Some(s) = suppress {
        cands.retain(|c| c.0 > s);
    }
    // One entry per entity, at its deepest (then the earlier rule and position).
    let mut best: HashMap<String, (usize, Rule, usize)> = HashMap::new();
    for (d, r, i, id) in cands {
        let e = best.entry(id).or_insert((d, r, i));
        if (std::cmp::Reverse(d), r, i) < (std::cmp::Reverse(e.0), e.1, e.2) {
            *e = (d, r, i);
        }
    }
    // Ambiguous path entries: several entities claim the same depth.
    let mut paths_at: HashMap<usize, usize> = HashMap::new();
    for (d, r, _) in best.values() {
        if *r == Rule::Path {
            *paths_at.entry(*d).or_default() += 1;
        }
    }
    let mut out: Vec<(usize, Rule, usize, String)> = best
        .into_iter()
        .filter(|(id, (d, r, _))| {
            let tie = *r == Rule::Path && paths_at.get(d).copied().unwrap_or(0) > 1;
            if tie {
                tracing::warn!(entity = %id, depth = d, "several entities claim this path; none anchors");
            }
            !tie
        })
        .map(|(id, (d, r, i))| (d, r, i, id))
        .collect();
    out.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then(a.1.cmp(&b.1))
            .then(a.2.cmp(&b.2))
            .then(a.3.cmp(&b.3))
    });
    Ok(out.into_iter().take(MAX_ANCHORS).map(|c| c.3).collect())
}

fn git_anchors(
    conn: &Connection,
    repo: &RepoPlace,
    vis: &Visibility,
    cands: &mut Vec<(usize, Rule, usize, String)>,
) -> Result<()> {
    let Resolution::Resolved { id: r } = entities::resolve(conn, &repo.identity, vis)? else {
        tracing::warn!(repo = %repo.identity, "repository does not resolve to one entity");
        return Ok(());
    };
    let root_depth = repo.root_depth;
    cands.push((root_depth, Rule::Repo, 0, r.clone()));
    let Some(rel) = &repo.rel else {
        return Ok(());
    };
    // Path entries match through the repo entity, so an aliased checkout still matches.
    let mut repo_of: HashMap<String, Option<String>> = HashMap::new();
    let sql = format!(
        "SELECT m.id, m.metadata FROM memories m WHERE m.type = 'entity' \
         AND m.superseded_by IS NULL AND m.metadata LIKE '%paths%' AND {}",
        vis.sql("m")
    );
    let rows: Vec<(String, Option<String>)> = conn
        .prepare(&sql)?
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
        .collect::<Result<_, _>>()?;
    for (id, meta) in rows {
        let meta: Option<Value> = meta.and_then(|m| serde_json::from_str(&m).ok());
        let mut deepest = None::<usize>;
        for p in super::catalog::paths_of(meta.as_ref()) {
            let first = &p[0];
            let resolved = match repo_of.get(first) {
                Some(v) => v.clone(),
                None => {
                    let v = match entities::resolve(conn, first, vis)? {
                        Resolution::Resolved { id } => Some(id),
                        _ => None,
                    };
                    repo_of.insert(first.clone(), v.clone());
                    v
                }
            };
            if resolved.as_deref() != Some(r.as_str()) {
                continue;
            }
            let rest = &p[1..];
            if rest.len() <= rel.len() && rest.iter().zip(rel).all(|(a, b)| a == b) {
                deepest = deepest.max(Some(root_depth + rest.len()));
            }
        }
        if let Some(d) = deepest
            && let Resolution::Resolved { id: head } = entities::current(conn, &id, vis)?
        {
            cands.push((d, Rule::Path, 0, head));
        }
    }
    Ok(())
}

/// An entity named in the map.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Ref {
    pub id: String,
    pub name: String,
    /// Active visible memories linked to it, where shown.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub linked: Option<usize>,
}

/// Contained entities under one owner (`None`: unowned).
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Branch {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub owner: Option<Ref>,
    pub members: Vec<Ref>,
    #[serde(skip_serializing_if = "is_zero")]
    pub more: usize,
}

/// One anchor and what surrounds it.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct MapEntry {
    pub id: String,
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    pub linked: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub missing_since: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub member_of: Vec<Ref>,
    /// Owner first, then each owner's owner (or first membership), at most 5 hops.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub owner_chain: Vec<Ref>,
    /// `conflict` (several owners at a hop) or `cycle`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub owner_note: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub contains: Vec<Branch>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub uses: Vec<Ref>,
    #[serde(skip_serializing_if = "is_zero")]
    pub uses_more: usize,
    /// Contained entities the uses came from, when not all are direct.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub uses_via: Vec<Ref>,
    #[serde(skip_serializing_if = "is_zero")]
    pub uses_via_more: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub calls: Vec<Ref>,
    #[serde(skip_serializing_if = "is_zero")]
    pub calls_more: usize,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

struct Graph<'a> {
    conn: &'a Connection,
    vis: &'a Visibility,
    names: HashMap<String, (String, Option<String>, Option<String>)>,
}

impl Graph<'_> {
    /// Name, kind and drift date of a current entity.
    fn info(&mut self, id: &str) -> Result<(String, Option<String>, Option<String>)> {
        if let Some(v) = self.names.get(id) {
            return Ok(v.clone());
        }
        let meta: Option<String> = self.conn.query_row(
            "SELECT metadata FROM memories WHERE id = ?1",
            params![id],
            |r| r.get(0),
        )?;
        let meta: Option<Value> = meta.and_then(|m| serde_json::from_str(&m).ok());
        let v = (
            entities::name_of(meta.as_ref()).unwrap_or_else(|| id.to_string()),
            entities::kind_of(meta.as_ref()),
            meta.as_ref()
                .and_then(|m| m["catalog"]["missing_since"].as_str())
                .map(str::to_string),
        );
        self.names.insert(id.to_string(), v.clone());
        Ok(v)
    }

    fn r#ref(&mut self, id: &str, counted: bool) -> Result<Ref> {
        let name = self.info(id)?.0;
        let linked = if counted {
            Some(super::about::link_count(self.conn, id, self.vis)?)
        } else {
            None
        };
        Ok(Ref {
            id: id.to_string(),
            name,
            linked,
        })
    }

    /// Current visible entities on the other end of `id`'s structural edges.
    fn edges(&self, id: &str) -> Result<Vec<(bool, String, String)>> {
        let rows: Vec<(String, String, String)> = self
            .conn
            .prepare_cached(
                "SELECT subject_id, predicate, object_id FROM entity_relations \
                 WHERE predicate <> 'about' AND (subject_id = ?1 OR object_id = ?1)",
            )?
            .query_map(params![id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
            .collect::<Result<_, _>>()?;
        let mut out = Vec::new();
        for (s, p, o) in rows {
            // A self-edge is both outgoing and incoming.
            if s == id && o == id {
                out.push((false, p.clone(), id.to_string()));
            }
            let (outgoing, other) = if s == id { (true, o) } else { (false, s) };
            // Self-edges stay, so a self-owner shows as a cycle; neighbour lists drop them.
            if let Resolution::Resolved { id: cur } =
                entities::current(self.conn, &other, self.vis)?
            {
                out.push((outgoing, p, cur));
            }
        }
        Ok(out)
    }

    fn sorted(&mut self, mut ids: Vec<String>) -> Result<Vec<String>> {
        ids.sort();
        ids.dedup();
        let mut named = Vec::new();
        for id in ids {
            named.push((self.info(&id)?.0.to_lowercase(), id));
        }
        named.sort();
        Ok(named.into_iter().map(|(_, id)| id).collect())
    }

    fn owners(&mut self, id: &str) -> Result<Vec<String>> {
        let ids = self
            .edges(id)?
            .into_iter()
            .filter(|(out, p, _)| {
                (*out && p == "owned_by") || (!*out && (p == "owns" || p == "owns_service"))
            })
            .map(|(_, _, o)| o)
            .collect();
        self.sorted(ids)
    }

    fn memberships(&mut self, id: &str) -> Result<Vec<String>> {
        let ids = self
            .edges(id)?
            .into_iter()
            .filter(|(out, p, o)| *out && p == "part_of" && o != id)
            .map(|(_, _, o)| o)
            .collect();
        self.sorted(ids)
    }

    fn children(&mut self, id: &str) -> Result<Vec<String>> {
        let ids = self
            .edges(id)?
            .into_iter()
            .filter(|(out, p, o)| {
                o != id && ((*out && p == "contains_service") || (!*out && p == "part_of"))
            })
            .map(|(_, _, o)| o)
            .collect();
        self.sorted(ids)
    }

    fn outgoing(&mut self, id: &str, preds: &[&str]) -> Result<Vec<String>> {
        let ids = self
            .edges(id)?
            .into_iter()
            .filter(|(out, p, o)| *out && preds.contains(&p.as_str()) && o != id)
            .map(|(_, _, o)| o)
            .collect();
        self.sorted(ids)
    }
}

/// Build the map for `anchors`, untruncated beyond the fixed per-list caps.
pub fn build(conn: &Connection, anchors: &[String], vis: &Visibility) -> Result<Vec<MapEntry>> {
    let mut g = Graph {
        conn,
        vis,
        names: HashMap::new(),
    };
    let mut out = Vec::new();
    for id in anchors {
        out.push(entry(&mut g, id)?);
    }
    Ok(out)
}

fn by_count(mut refs: Vec<Ref>) -> Vec<Ref> {
    refs.sort_by(|a, b| {
        b.linked
            .cmp(&a.linked)
            .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
    });
    refs
}

fn entry(g: &mut Graph<'_>, id: &str) -> Result<MapEntry> {
    let (name, kind, missing_since) = g.info(id)?;
    let linked = super::about::link_count(g.conn, id, g.vis)?;

    let owners = g.owners(id)?;
    let members = g.memberships(id)?;
    let mut owner_chain = Vec::new();
    let mut owner_note = None;
    // With an owner the chain starts there; without, it climbs the first membership.
    let mut next = owners.first().or(members.first()).cloned();
    if owners.len() > 1 {
        owner_note = Some("conflict".to_string());
    }
    let mut visited = vec![id.to_string()];
    while let Some(at) = next.take() {
        if visited.contains(&at) {
            owner_note = Some("cycle".to_string());
            break;
        }
        if owner_chain.len() >= MAX_HOPS {
            break;
        }
        visited.push(at.clone());
        owner_chain.push(g.r#ref(&at, false)?);
        let o = g.owners(&at)?;
        if o.len() > 1 && owner_note.is_none() {
            owner_note = Some("conflict".to_string());
        }
        next = match o.first() {
            Some(x) => Some(x.clone()),
            None => g.memberships(&at)?.first().cloned(),
        };
    }
    let chain_ids: Vec<&str> = owner_chain.iter().map(|r| r.id.as_str()).collect();
    let mut member_of = Vec::new();
    for m in members
        .iter()
        .filter(|m| !chain_ids.contains(&m.as_str()))
        .take(MAX_MEMBERS)
    {
        member_of.push(g.r#ref(m, false)?);
    }

    // Contained entities, grouped by their owner; a slot for every branch first.
    let kids = g.children(id)?;
    let mut branches: BTreeMap<Option<String>, Vec<Ref>> = BTreeMap::new();
    for k in &kids {
        let owner = g.owners(k)?.into_iter().next();
        let r = g.r#ref(k, true)?;
        branches.entry(owner).or_default().push(r);
    }
    let mut contains: Vec<Branch> = Vec::new();
    for (owner, refs) in branches {
        let owner = match owner {
            Some(o) => Some(g.r#ref(&o, false)?),
            None => None,
        };
        contains.push(Branch {
            owner,
            members: by_count(refs),
            more: 0,
        });
    }
    // Unowned last; then round-robin fill.
    contains.sort_by_key(|b| b.owner.is_none());
    let mut shown = vec![0usize; contains.len()];
    let mut total = 0;
    'fill: for round in 0..PER_BRANCH {
        for (i, b) in contains.iter().enumerate() {
            if total >= MAX_CONTAINS {
                break 'fill;
            }
            if b.members.len() > round {
                shown[i] += 1;
                total += 1;
            }
        }
    }
    for (b, n) in contains.iter_mut().zip(shown) {
        b.more = b.members.len() - n;
        b.members.truncate(n);
    }

    // Uses: direct, then via contained entities.
    let mut uses_ids = g.outgoing(id, &["depends_on", "uses"])?;
    let mut uses_via = Vec::new();
    for k in &kids {
        let via = g.outgoing(k, &["depends_on", "uses"])?;
        if via.iter().any(|v| !uses_ids.contains(v)) {
            uses_via.push(g.r#ref(k, false)?);
        }
        uses_ids.extend(via);
    }
    uses_ids.sort();
    uses_ids.dedup();
    uses_ids.retain(|u| u != id);
    let mut uses = Vec::new();
    for u in &uses_ids {
        uses.push(g.r#ref(u, true)?);
    }
    let mut uses = by_count(uses);
    let uses_more = uses.len().saturating_sub(MAX_LIST);
    uses.truncate(MAX_LIST);
    let uses_via_more = uses_via.len().saturating_sub(MAX_LIST);
    uses_via.truncate(MAX_LIST);

    let mut calls = Vec::new();
    for c in g.outgoing(id, &["calls"])? {
        calls.push(g.r#ref(&c, true)?);
    }
    let mut calls = by_count(calls);
    let calls_more = calls.len().saturating_sub(MAX_LIST);
    calls.truncate(MAX_LIST);

    Ok(MapEntry {
        id: id.to_string(),
        name,
        kind,
        linked,
        missing_since,
        member_of,
        owner_chain,
        owner_note,
        contains,
        uses,
        uses_more,
        uses_via,
        uses_via_more,
        calls,
        calls_more,
    })
}

/// The map cut to truncation level `level`: 0 is whole; then calls go, then uses, then
/// contained entities beyond one per branch, then anchors from the last.
pub fn truncated(map: &[MapEntry], level: usize) -> Vec<MapEntry> {
    let mut m: Vec<MapEntry> = map.to_vec();
    for e in &mut m {
        if level >= 1 {
            e.calls_more += e.calls.len();
            e.calls.clear();
        }
        if level >= 2 {
            e.uses_more += e.uses.len();
            e.uses.clear();
            e.uses_via_more += e.uses_via.len();
            e.uses_via.clear();
        }
        if level >= 3 {
            for b in &mut e.contains {
                if b.members.len() > 1 {
                    b.more += b.members.len() - 1;
                    b.members.truncate(1);
                }
            }
        }
    }
    if level >= 4 {
        let keep = m.len().saturating_sub(level - 3);
        m.truncate(keep);
    }
    m
}

/// Truncation levels that exist for a map of `n` anchors (the last is empty).
pub fn levels(n: usize) -> usize {
    4 + n
}

/// Header line of the rendered map.
pub const HEADER: &str = "## Loci map: pull with recall_memory(query, about=[id]); store with about=[anchor id]; memory_inspect an id for its relations\n";

fn fmt_ref(r: &Ref) -> String {
    match r.linked {
        Some(n) => format!("{} ({}) {n}", r.name, r.id),
        None => format!("{} ({})", r.name, r.id),
    }
}

fn joined(refs: &[Ref], more: usize) -> String {
    let mut parts: Vec<String> = refs.iter().map(fmt_ref).collect();
    if more > 0 {
        parts.push(format!("+{more}"));
    }
    parts.join(" · ")
}

/// Render as text, header included; empty for an empty map.
pub fn render(map: &[MapEntry]) -> String {
    use std::fmt::Write;
    if map.is_empty() {
        return String::new();
    }
    let mut out = String::from(HEADER);
    for e in map {
        let kind = e
            .kind
            .as_deref()
            .map(|k| format!(" {k},"))
            .unwrap_or_default();
        let _ = write!(out, "{} ({}){kind} {} linked", e.name, e.id, e.linked);
        if let Some(d) = &e.missing_since {
            let _ = write!(out, " (source missing since {d})");
        }
        out.push('\n');
        let chain = e
            .owner_chain
            .iter()
            .map(fmt_ref)
            .collect::<Vec<_>>()
            .join(" → ");
        let note = e
            .owner_note
            .as_deref()
            .map(|n| format!(" ({n})"))
            .unwrap_or_default();
        match (e.member_of.is_empty(), chain.is_empty()) {
            (true, true) => {
                if !note.is_empty() {
                    let _ = writeln!(out, "  owner:{note}");
                }
            }
            (false, true) => {
                let _ = writeln!(out, "  in: {}", joined(&e.member_of, 0));
            }
            (true, false) => {
                let _ = writeln!(out, "  in: {chain}{note}");
            }
            (false, false) => {
                let _ = writeln!(out, "  in: {} · {chain}{note}", joined(&e.member_of, 0));
            }
        }
        if !e.contains.is_empty() {
            let branches: Vec<String> = e
                .contains
                .iter()
                .map(|b| {
                    let label = b
                        .owner
                        .as_ref()
                        .map_or("unowned".to_string(), |o| o.name.clone());
                    format!("{label}: {}", joined(&b.members, b.more))
                })
                .collect();
            let _ = writeln!(out, "  contains, by owner: {}", branches.join(" | "));
        }
        if !e.uses.is_empty() || e.uses_more > 0 {
            let label = if e.uses_via.is_empty() {
                "uses".to_string()
            } else {
                format!("uses (also via {})", joined(&e.uses_via, e.uses_via_more))
            };
            let _ = writeln!(out, "  {label}: {}", joined(&e.uses, e.uses_more));
        }
        if !e.calls.is_empty() || e.calls_more > 0 {
            let _ = writeln!(out, "  calls: {}", joined(&e.calls, e.calls_more));
        }
    }
    out
}

/// Estimated tokens of text: bytes / 4, rounded up.
pub fn text_tokens(s: &str) -> usize {
    s.len().div_ceil(4)
}

/// The largest truncation of `map` whose rendered text fits `budget` tokens.
pub fn fit_text(map: &[MapEntry], budget: usize) -> Vec<MapEntry> {
    for level in 0..=levels(map.len()) {
        let m = truncated(map, level);
        if text_tokens(&render(&m)) <= budget {
            return m;
        }
    }
    Vec::new()
}

/// The largest truncation of `map` whose JSON fits `budget` tokens.
pub fn fit_json(map: &[MapEntry], budget: usize) -> Vec<MapEntry> {
    for level in 0..=levels(map.len()) {
        let m = truncated(map, level);
        if m.is_empty() || super::search::estimate_tokens(&m) <= budget {
            return m;
        }
    }
    Vec::new()
}

/// Anchors for `cwd`, their map and the memories linked to them; `None` without anchors.
pub fn session_map(
    conn: &Connection,
    cfg: &AnchorConfig<'_>,
    share: f64,
    cwd: &Path,
    vis: &Visibility,
) -> Result<Option<super::push::SessionMap>> {
    session_map_at(conn, share, &Place::from_cwd(cwd, cfg), vis)
}

/// As [`session_map`], for a place a client resolved on its own machine.
pub fn session_map_at(
    conn: &Connection,
    share: f64,
    place: &Place,
    vis: &Visibility,
) -> Result<Option<super::push::SessionMap>> {
    let ids = anchors_at(conn, place, vis)?;
    if ids.is_empty() {
        return Ok(None);
    }
    let entries = build(conn, &ids, vis)?;
    // Only facts and procedures rank in `top`, so only they count against the cap.
    let linked: std::collections::HashSet<String> = super::about::eligible_linked(
        conn,
        &ids,
        vis,
        "m.superseded_by IS NULL AND m.type IN ('semantic', 'procedural')",
        super::search::MAX_LINKED_SET,
    )?
    .into_iter()
    .collect();
    if linked.len() >= super::search::MAX_LINKED_SET {
        tracing::warn!(
            cap = super::search::MAX_LINKED_SET,
            "anchor-linked set capped; ranking uses part of it"
        );
    }
    Ok(Some(super::push::SessionMap {
        entries,
        share,
        linked,
    }))
}

/// The `memory_context` block with the map: the map takes at most `share` of `budget`,
/// measured as JSON; pins and top get the rest. Empty containers are not charged.
pub fn context_with_map(
    conn: &Connection,
    vis: &Visibility,
    budget: usize,
    half_lives: super::decay::HalfLives,
    now: chrono::DateTime<chrono::Utc>,
    map: Option<&super::push::SessionMap>,
) -> Result<super::context::ContextBlock> {
    let (entries, cost) = match map {
        Some(m) if !m.entries.is_empty() => {
            let cap = ((budget as f64) * m.share).floor() as usize;
            let e = fit_json(&m.entries, cap);
            let c = if e.is_empty() {
                0
            } else {
                super::search::estimate_tokens(&e)
            };
            (e, c)
        }
        _ => (Vec::new(), 0),
    };
    let empty = std::collections::HashSet::new();
    let prefer = map.map_or(&empty, |m| &m.linked);
    let mut block = super::context::context_at_pref(
        conn,
        vis,
        budget.saturating_sub(cost),
        None,
        half_lives,
        now,
        prefer,
    )?;
    block.map = entries;
    block.token_estimate += cost;
    Ok(block)
}
