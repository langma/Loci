//! F2: re-filing a memory (group, scope or metadata change) with `keep_history` keeps
//! its age, local state and list position. All content is synthetic.

mod helpers;

use helpers::{test_db, test_embedding};
use loci::memory::decay::{DecayClock, HalfLives};
use loci::memory::list::{ListFilter, list_memories};
use loci::memory::store::{NewMemory, StoreMemoryResult, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use loci::memory::visibility::{Mode, Visibility};
use loci::sync::run_sync;
use rusqlite::{Connection, params};

fn at(ts: &str) -> chrono::DateTime<chrono::Utc> {
    chrono::DateTime::parse_from_rfc3339(ts)
        .unwrap()
        .with_timezone(&chrono::Utc)
}

#[allow(clippy::too_many_arguments)]
fn store(
    conn: &mut Connection,
    text: &str,
    t: MemoryType,
    group: &str,
    scope: Scope,
    seed: u8,
    sup: Option<&str>,
    keep: bool,
) -> anyhow::Result<StoreMemoryResult> {
    store_at(conn, text, t, group, scope, seed, sup, keep, None)
}

#[allow(clippy::too_many_arguments)]
fn store_at(
    conn: &mut Connection,
    text: &str,
    t: MemoryType,
    group: &str,
    scope: Scope,
    seed: u8,
    sup: Option<&str>,
    keep: bool,
    created_at: Option<&str>,
) -> anyhow::Result<StoreMemoryResult> {
    let mut new = NewMemory::new(text, t, scope, Some(group), 0.8, None);
    new.supersedes = sup;
    new.created_at = created_at;
    new.keep_history = keep;
    store_new_memory(conn, &new, &test_embedding(seed), Some(0.92))
}

struct Row {
    created_at: String,
    confidence: f64,
    access_count: i64,
    last_accessed: Option<String>,
    group: Option<String>,
    scope: String,
}

fn row(conn: &Connection, id: &str) -> Row {
    conn.query_row(
        "SELECT created_at, confidence, access_count, last_accessed, source_group, scope \
         FROM memories WHERE id = ?1",
        params![id],
        |r| {
            Ok(Row {
                created_at: r.get(0)?,
                confidence: r.get(1)?,
                access_count: r.get(2)?,
                last_accessed: r.get(3)?,
                group: r.get(4)?,
                scope: r.get(5)?,
            })
        },
    )
    .unwrap()
}

fn effective(conn: &Connection, id: &str) -> f64 {
    let r = row(conn, id);
    DecayClock::load(conn, HalfLives::default(), at("2026-12-15T12:00:00Z"))
        .effective(
            "semantic",
            r.confidence,
            r.last_accessed.as_deref(),
            &r.created_at,
        )
        .value
}

fn listed(conn: &Connection) -> Vec<String> {
    let f = ListFilter {
        group: "rm3".into(),
        visibility: Some(Visibility::new("rm3", Mode::Rank, &[])),
        ..Default::default()
    };
    list_memories(conn, &f, 50, None)
        .unwrap()
        .items
        .into_iter()
        .map(|i| i.preview)
        .collect()
}

fn count(conn: &Connection, sql: &str) -> i64 {
    conn.query_row(sql, [], |r| r.get(0)).unwrap()
}

/// Three memories in August, then a re-file in December.
fn seeded() -> (Connection, String) {
    let mut conn = test_db();
    let old = store_at(
        &mut conn,
        "rm3 august fact",
        MemoryType::Semantic,
        "default",
        Scope::Group,
        1,
        None,
        false,
        Some("2026-08-01T10:00:00+00:00"),
    )
    .unwrap()
    .id;
    store_at(
        &mut conn,
        "rm3 later fact",
        MemoryType::Semantic,
        "rm3",
        Scope::Group,
        2,
        None,
        false,
        Some("2026-08-02T10:00:00+00:00"),
    )
    .unwrap();
    // A local touch in September.
    conn.execute(
        "UPDATE memories SET access_count = 4, last_accessed = '2026-09-01T00:00:00+00:00' WHERE id = ?1",
        params![old],
    )
    .unwrap();
    (conn, old)
}

#[test]
fn refiling_keeps_age_decay_and_list_order() {
    let (mut conn, old) = seeded();
    let before = row(&conn, &old);
    let eff = effective(&conn, &old);
    // Rank mode: both groups are listed, newest first.
    let order_before = listed(&conn);
    assert_eq!(order_before, ["rm3 later fact", "rm3 august fact"]);
    let r = store(
        &mut conn,
        "rm3 august fact",
        MemoryType::Semantic,
        "rm3",
        Scope::Group,
        1,
        Some(&old),
        true,
    )
    .unwrap();
    assert_eq!(r.superseded.as_deref(), Some(old.as_str()));
    let after = row(&conn, &r.id);
    assert_eq!(after.created_at, before.created_at);
    assert_eq!(after.confidence, before.confidence);
    assert_eq!(after.access_count, before.access_count);
    assert_eq!(after.last_accessed, before.last_accessed);
    assert_eq!(after.group.as_deref(), Some("rm3"));
    assert_eq!(after.scope, "group");
    assert!((effective(&conn, &r.id) - eff).abs() < 1e-9);
    assert_eq!(listed(&conn), order_before);
    // The put carries the original created_at.
    let put: String = conn
        .query_row(
            "SELECT body FROM op_log WHERE kind = 'memory.put' ORDER BY rowid DESC LIMIT 1",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert!(put.contains(&before.created_at), "{put}");
}

#[test]
fn a_mismatch_is_an_error_and_writes_nothing() {
    let (mut conn, old) = seeded();
    let state = |c: &Connection| {
        (
            count(c, "SELECT COUNT(*) FROM memories"),
            count(c, "SELECT COUNT(*) FROM op_log"),
            count(
                c,
                "SELECT COUNT(*) FROM memories WHERE superseded_by IS NOT NULL",
            ),
        )
    };
    let before = state(&conn);
    let err = store(
        &mut conn,
        "rm3 august fact, edited",
        MemoryType::Semantic,
        "rm3",
        Scope::Group,
        1,
        Some(&old),
        true,
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("content differs"), "{err}");
    let err = store(
        &mut conn,
        "rm3 august fact",
        MemoryType::Procedural,
        "rm3",
        Scope::Group,
        1,
        Some(&old),
        true,
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("type differs"), "{err}");
    let err = store(
        &mut conn,
        "rm3 august fact",
        MemoryType::Semantic,
        "rm3",
        Scope::Group,
        1,
        None,
        true,
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("needs supersedes"), "{err}");
    assert_eq!(state(&conn), before);
}

fn embed(text: &str) -> anyhow::Result<Vec<f32>> {
    let seed = text
        .bytes()
        .fold(0u32, |a, b| a.wrapping_mul(31).wrapping_add(u32::from(b)));
    Ok(test_embedding((seed % 251) as u8))
}

#[test]
fn the_replica_gets_the_original_created_at() {
    let dir = tempfile::tempdir().unwrap();
    let (mut a, old) = seeded();
    let mut b = test_db();
    let created = row(&a, &old).created_at;
    run_sync(&mut a, dir.path(), &mut embed).unwrap();
    run_sync(&mut b, dir.path(), &mut embed).unwrap();
    // On the replica, the old version was last touched in October, four times.
    b.execute(
        "UPDATE memories SET last_accessed = '2026-10-01T00:00:00+00:00', access_count = 4 WHERE id = ?1",
        params![old],
    )
    .unwrap();
    let r = store(
        &mut a,
        "rm3 august fact",
        MemoryType::Semantic,
        "rm3",
        Scope::Group,
        1,
        Some(&old),
        true,
    )
    .unwrap();
    for _ in 0..2 {
        run_sync(&mut a, dir.path(), &mut embed).unwrap();
        run_sync(&mut b, dir.path(), &mut embed).unwrap();
    }
    let on_b = row(&b, &r.id);
    assert_eq!(on_b.created_at, created);
    // The replica's own local state of the old version carries over too.
    assert_eq!(
        on_b.last_accessed.as_deref(),
        Some("2026-10-01T00:00:00+00:00")
    );
    assert_eq!(on_b.access_count, 4);
    assert_eq!(on_b.group.as_deref(), Some("rm3"));
    let superseded: Option<String> = b
        .query_row(
            "SELECT superseded_by FROM memories WHERE id = ?1",
            params![old],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(superseded.as_deref(), Some(r.id.as_str()));
}
