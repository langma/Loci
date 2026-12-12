//! Pins and the working-set context block (`memory_context`, `loci context`).
//!
//! Pins live in a local `pins` table (schema v7) and are never replicated. A pin names
//! a memory; it *resolves* by following `superseded_by` to the active successor, and is
//! broken if that chain reaches a missing or forgotten memory or loops. The context
//! block is pinned memories first (resolved), then the top active semantic and
//! procedural memories visible to the group, the group's own before the rest, by
//! effective confidence, packed into a token budget. Building it is a no-touch read. Cleanup never deletes a pinned memory
//! or the memory a pin resolves to (no-touch context never refreshes it).

use anyhow::{Result, bail};
use rusqlite::{Connection, OptionalExtension, params};
use serde::Serialize;
use std::collections::HashSet;

/// Default context budget, in estimated tokens.
pub const DEFAULT_CONTEXT_BUDGET: usize = 2000;

/// How a pin resolves.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Resolution {
    /// Resolves to this active memory.
    Ok { id: String },
    /// The chain reached a memory that doesn't exist here.
    Missing { at: String },
    /// The chain reached a forgotten memory.
    Forgotten { at: String },
    /// The chain loops.
    Cycle,
    /// The chain is longer than the resolver follows (64 edges).
    TooLong,
}

impl std::fmt::Display for Resolution {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ok { id } => write!(f, "resolves to {id}"),
            Self::Missing { at } => write!(f, "missing at {at}"),
            Self::Forgotten { at } => write!(f, "forgotten at {at}"),
            Self::Cycle => write!(f, "cycle"),
            Self::TooLong => write!(f, "chain too long"),
        }
    }
}

/// Follow `superseded_by` from `id` to the active memory it resolves to, through
/// [`crate::memory::entities::resolve_chain`] so a pin on a catalog row follows its key.
pub fn resolve(conn: &Connection, id: &str) -> Result<Resolution> {
    use crate::memory::entities::End;
    Ok(match crate::memory::entities::resolve_chain(conn, id)? {
        End::Active(id) => Resolution::Ok { id },
        End::Missing(at) => Resolution::Missing { at },
        End::Forgotten(at) => Resolution::Forgotten { at },
        End::Cycle(_) => Resolution::Cycle,
        End::TooLong => Resolution::TooLong,
    })
}

/// A pin and how it resolves now.
#[derive(Debug, Clone, Serialize)]
pub struct PinInfo {
    pub memory_id: String,
    pub pinned_at: String,
    #[serde(flatten)]
    pub resolution: Resolution,
}

/// Pin a memory (it must exist here). Pinning twice is a no-op. Local only.
pub fn pin(conn: &Connection, id: &str) -> Result<()> {
    let exists: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM memories WHERE id = ?1)",
        params![id],
        |r| r.get(0),
    )?;
    if !exists {
        bail!("memory not found: {id}");
    }
    conn.execute(
        "INSERT OR IGNORE INTO pins (memory_id, pinned_at) VALUES (?1, ?2)",
        params![id, crate::clock::now().to_rfc3339()],
    )?;
    Ok(())
}

/// Remove a pin. Errors if it isn't pinned.
pub fn unpin(conn: &Connection, id: &str) -> Result<()> {
    if conn.execute("DELETE FROM pins WHERE memory_id = ?1", params![id])? == 0 {
        bail!("not pinned: {id}");
    }
    Ok(())
}

/// All pins, oldest first, with their current resolution.
pub fn pins(conn: &Connection) -> Result<Vec<PinInfo>> {
    let rows: Vec<(String, String)> = conn
        .prepare("SELECT memory_id, pinned_at FROM pins ORDER BY pinned_at, memory_id")?
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<Result<_, _>>()?;
    rows.into_iter()
        .map(|(memory_id, pinned_at)| {
            Ok(PinInfo {
                resolution: resolve(conn, &memory_id)?,
                memory_id,
                pinned_at,
            })
        })
        .collect()
}

/// IDs cleanup must not delete: every pinned ID and every memory a pin resolves to.
pub fn cleanup_exempt(conn: &Connection) -> Result<HashSet<String>> {
    let mut out = HashSet::new();
    for p in pins(conn)? {
        if let Resolution::Ok { id } = &p.resolution {
            out.insert(id.clone());
        }
        out.insert(p.memory_id);
    }
    Ok(out)
}

/// One entry of the context block.
#[derive(Debug, Clone, Serialize)]
pub struct ContextEntry {
    pub id: String,
    #[serde(rename = "type")]
    pub memory_type: String,
    pub content: String,
    pub effective_confidence: f64,
    /// For pinned entries: the pinned ID, when it differs from the resolved one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pinned_as: Option<String>,
}

/// The working-set block.
#[derive(Debug, Serialize)]
pub struct ContextBlock {
    /// Resolved pins visible to the group, in pin order.
    pub pinned: Vec<ContextEntry>,
    /// The map for the caller's working directory (`memory_context` with `cwd`).
    pub map: Vec<super::map::MapEntry>,
    /// Top active semantic and procedural memories, by effective confidence.
    pub top: Vec<ContextEntry>,
    /// Pins that didn't resolve (shown so they can be fixed; never in `pinned`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub broken_pins: Vec<PinInfo>,
    /// Broken pins on memories hidden from the caller's group (counted, not named).
    #[serde(skip_serializing_if = "is_zero")]
    pub hidden_broken_pins: usize,
    /// Estimated tokens of `map`, `pinned` and `top` (serialized bytes / 4); empty
    /// containers are not charged.
    pub token_estimate: usize,
    /// Entries left out because the budget was reached.
    pub omitted: usize,
}

struct Row {
    id: String,
    memory_type: String,
    content: String,
    confidence: f64,
    last_accessed: Option<String>,
    created_at: String,
    scope: String,
    source_group: Option<String>,
}

fn row(conn: &Connection, id: &str) -> Result<Option<Row>> {
    Ok(conn
        .query_row(
            "SELECT id, type, content, confidence, last_accessed, created_at, scope, source_group \
             FROM memories WHERE id = ?1",
            params![id],
            row_from,
        )
        .optional()?)
}

fn row_from(r: &rusqlite::Row<'_>) -> rusqlite::Result<Row> {
    Ok(Row {
        id: r.get(0)?,
        memory_type: r.get(1)?,
        content: r.get(2)?,
        confidence: r.get(3)?,
        last_accessed: r.get(4)?,
        created_at: r.get(5)?,
        scope: r.get(6)?,
        source_group: r.get(7)?,
    })
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

/// Entries are added while they fit; one that doesn't is skipped (and counted), and a
/// smaller later one may still fit.
struct Budget {
    budget: usize,
    used: usize,
    omitted: usize,
}

impl Budget {
    fn fits(&mut self, e: &ContextEntry) -> bool {
        // One token more than the entry's own JSON covers its array separator.
        let t = super::search::estimate_tokens(e) + 1;
        if self.used + t > self.budget {
            self.omitted += 1;
            false
        } else {
            self.used += t;
            true
        }
    }
}

/// Build the context block for `group` within `budget` tokens, as of `now`. With
/// `preview`, top entries are cut to that many bytes before they are budgeted; pins
/// stay whole. Reads only: no access stats change.
pub fn context_at(
    conn: &Connection,
    group: &str,
    budget: usize,
    preview: Option<usize>,
    half_lives: super::decay::HalfLives,
    now: chrono::DateTime<chrono::Utc>,
) -> Result<ContextBlock> {
    let vis = super::visibility::Visibility::wall(group);
    context_at_vis(conn, &vis, budget, preview, half_lives, now)
}

/// [`context_at`] under an explicit policy.
pub fn context_at_vis(
    conn: &Connection,
    vis: &super::visibility::Visibility,
    budget: usize,
    preview: Option<usize>,
    half_lives: super::decay::HalfLives,
    now: chrono::DateTime<chrono::Utc>,
) -> Result<ContextBlock> {
    context_at_pref(conn, vis, budget, preview, half_lives, now, &HashSet::new())
}

/// [`context_at_vis`] with `prefer` (memories linked to the map's anchors) ranked first.
pub fn context_at_pref(
    conn: &Connection,
    vis: &super::visibility::Visibility,
    budget: usize,
    preview: Option<usize>,
    half_lives: super::decay::HalfLives,
    now: chrono::DateTime<chrono::Utc>,
    prefer: &HashSet<String>,
) -> Result<ContextBlock> {
    let group = vis.group.as_str();
    let clock = super::decay::DecayClock::load(conn, half_lives, now);
    let entry = |r: Row, pinned_as: Option<String>| ContextEntry {
        effective_confidence: clock
            .effective(
                &r.memory_type,
                r.confidence,
                r.last_accessed.as_deref(),
                &r.created_at,
            )
            .value,
        pinned_as,
        id: r.id,
        memory_type: r.memory_type,
        content: r.content,
    };
    let mut pack = Budget {
        budget,
        used: 0,
        omitted: 0,
    };

    let mut seen = HashSet::new();
    let mut pinned = Vec::new();
    let mut broken_pins = Vec::new();
    let mut hidden_broken_pins = 0usize;
    for p in pins(conn)? {
        let Resolution::Ok { id } = &p.resolution else {
            // Only name broken pins the caller could see: the pinned row is gone, or is
            // visible to the group. Others are counted.
            let visible = match row(conn, &p.memory_id)? {
                None => true,
                Some(r) => vis.sees(&r.scope, r.source_group.as_deref()),
            };
            if visible {
                broken_pins.push(p);
            } else {
                hidden_broken_pins += 1;
            }
            continue;
        };
        let Some(r) = row(conn, id)? else { continue };
        // A pin never shows another group's group-scoped memory.
        if !vis.sees(&r.scope, r.source_group.as_deref()) || !seen.insert(id.clone()) {
            continue;
        }
        let pinned_as = (p.memory_id != *id).then(|| p.memory_id.clone());
        let e = entry(r, pinned_as);
        if pack.fits(&e) {
            pinned.push(e);
        }
    }

    let sql = format!(
        "SELECT id, type, content, confidence, last_accessed, created_at, scope, source_group \
         FROM memories m \
         WHERE m.superseded_by IS NULL AND m.type IN ('semantic', 'procedural') \
           AND ?1 IS NOT NULL AND ?2 IS NOT NULL AND {}",
        vis.sql("m")
    );
    let candidates: Vec<Row> = conn
        .prepare(&sql)?
        .query_map(params![1, group], row_from)?
        .collect::<Result<_, _>>()?;
    let mut ranked: Vec<((bool, bool), ContextEntry)> = candidates
        .into_iter()
        .filter(|r| !seen.contains(&r.id))
        .map(|mut r| {
            let own = (
                prefer.contains(&r.id),
                r.source_group.as_deref() == Some(group),
            );
            if let Some(n) = preview {
                r.content = super::search::truncate_preview(&one_line(&r.content), n);
            }
            (own, entry(r, None))
        })
        .collect();
    // The group's own memories first, then higher effective confidence; ties go to the
    // higher (newer, for UUID v7) ID. Without this, recent global memories of other
    // projects fill every session's block.
    ranked.sort_by(|(own_a, a), (own_b, b)| {
        own_b
            .cmp(own_a)
            .then_with(|| b.effective_confidence.total_cmp(&a.effective_confidence))
            .then_with(|| b.id.cmp(&a.id))
    });
    let ranked: Vec<ContextEntry> = ranked.into_iter().map(|(_, e)| e).collect();
    // No entry is smaller than its fixed fields: once less than that is left, stop
    // serializing candidates and count the rest as omitted.
    let floor = super::search::estimate_tokens(&ContextEntry {
        id: String::new(),
        memory_type: String::new(),
        content: String::new(),
        effective_confidence: 0.0,
        pinned_as: None,
    });
    let total = ranked.len();
    let mut top = Vec::new();
    let mut previews = HashSet::new();
    for (i, e) in ranked.into_iter().enumerate() {
        if pack.budget.saturating_sub(pack.used) < floor {
            pack.omitted += total - i;
            break;
        }
        // Copies that preview identically are shown once.
        if preview.is_some() && !previews.insert(e.content.clone()) {
            continue;
        }
        if pack.fits(&e) {
            top.push(e);
        }
    }
    Ok(ContextBlock {
        pinned,
        map: Vec::new(),
        top,
        broken_pins,
        hidden_broken_pins,
        token_estimate: pack.used,
        omitted: pack.omitted,
    })
}

/// Render the block as plain text for a session-start hook.
pub fn format_context(b: &ContextBlock) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    if !b.pinned.is_empty() {
        let _ = writeln!(out, "## Pinned");
        for e in &b.pinned {
            let _ = writeln!(
                out,
                "- [{}] {} ({})",
                e.memory_type,
                one_line(&e.content),
                e.id
            );
        }
    }
    if !b.top.is_empty() {
        let _ = writeln!(out, "## Known facts and procedures");
        for e in &b.top {
            let _ = writeln!(
                out,
                "- [{}] {} ({})",
                e.memory_type,
                one_line(&e.content),
                e.id
            );
        }
    }
    for p in &b.broken_pins {
        let _ = writeln!(out, "(broken pin {}: {})", p.memory_id, p.resolution);
    }
    if b.omitted > 0 {
        let _ = writeln!(
            out,
            "({} more omitted to stay within the budget)",
            b.omitted
        );
    }
    out
}

fn one_line(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}
