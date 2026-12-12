//! Cross-cutting tests from the plan: local state (access stats, decay, derived
//! indexes, pins, explain) never replicates, reads emit no ops, the `memory.put` wire
//! shape stays v1, and backfill/cleanup/import keep the replication contract. All
//! content is synthetic.

mod helpers;

use chrono::{DateTime, Duration, Utc};
use helpers::{test_db, test_embedding};
use loci::config::MaintenanceConfig;
use loci::memory::relations::store_relation;
use loci::memory::search::{
    RetrievalMode, SearchConfig, SearchFilter, inspect_memory, recall_by_ids, recall_by_query_at,
    recall_summary_by_query,
};
use loci::memory::store::{NewMemory, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use rusqlite::Connection;
use std::path::Path;

const OLD: &str = "2024-01-01T00:00:00+00:00";

fn embed(_: &str) -> anyhow::Result<Vec<f32>> {
    Ok(test_embedding(9))
}

fn sync(conn: &mut Connection, dir: &Path) {
    loci::sync::run_sync(conn, dir, &mut embed).unwrap();
}

fn cycle(a: &mut Connection, b: &mut Connection, dir: &Path) {
    for _ in 0..2 {
        sync(a, dir);
        sync(b, dir);
    }
}

fn put(
    conn: &mut Connection,
    content: &str,
    t: MemoryType,
    conf: f64,
    seed: u8,
    created: Option<&str>,
) -> String {
    let mut new = NewMemory::new(content, t, Scope::Global, Some("g"), conf, None);
    new.created_at = created;
    store_new_memory(conn, &new, &test_embedding(seed), None)
        .unwrap()
        .id
}

fn op_count(conn: &Connection) -> i64 {
    conn.query_row("SELECT COUNT(*) FROM op_log", [], |r| r.get(0))
        .unwrap()
}

fn filter() -> SearchFilter {
    SearchFilter {
        memory_type: None,
        scope: None,
        group: "g".into(),
        min_confidence: 0.0,
        include_superseded: false,
        expand_relations: true,
        meta: Default::default(),
        visibility: None,
        about: None,
    }
}

fn lexical() -> SearchConfig {
    SearchConfig {
        mode: RetrievalMode::Lexical,
        ..SearchConfig::default()
    }
}

fn effective(conn: &Connection, id: &str, at: DateTime<Utc>) -> f64 {
    let cfg = SearchConfig {
        track_access: false,
        ..lexical()
    };
    recall_by_query_at(conn, &[], "synthetic", &filter(), &cfg, at)
        .unwrap()
        .results
        .into_iter()
        .find(|r| r.id == id)
        .map(|r| r.effective_confidence)
        .unwrap()
}

#[test]
fn local_recalls_make_rankings_differ_and_syncs_keep_the_difference() {
    let dir = tempfile::tempdir().unwrap();
    let (mut a, mut b) = (test_db(), test_db());
    let m1 = put(
        &mut a,
        "synthetic shared one",
        MemoryType::Episodic,
        1.0,
        1,
        Some(OLD),
    );
    let m2 = put(
        &mut a,
        "synthetic shared two",
        MemoryType::Episodic,
        1.0,
        2,
        Some(OLD),
    );
    cycle(&mut a, &mut b, dir.path());
    // A recalls m2 (a local touch); B never recalls anything.
    recall_by_ids(&a, std::slice::from_ref(&m2), "g", &SearchConfig::default()).unwrap();
    let at = Utc::now() + Duration::days(200);
    let snapshot = |a: &Connection, b: &Connection| {
        [&m1, &m2].map(|id| (effective(a, id, at), effective(b, id, at)))
    };
    let before = snapshot(&a, &b);
    // On A, m1 has never been touched (decayed since 2024) and m2 was just recalled; on
    // B both arrived at sync time.
    assert!(
        before[0].0 < before[1].0,
        "A: recalled m2 beats untouched m1"
    );
    assert!(before[0].0 < before[0].1, "m1 differs between machines");
    for _ in 0..3 {
        cycle(&mut a, &mut b, dir.path());
    }
    assert_eq!(snapshot(&a, &b), before, "access stats never replicate");
}

#[test]
fn reads_decay_warnings_expansion_and_context_emit_no_ops() {
    let mut conn = test_db();
    let e1 = put(
        &mut conn,
        "synthetic entity one",
        MemoryType::Entity,
        1.0,
        1,
        None,
    );
    let e2 = put(
        &mut conn,
        "synthetic entity two",
        MemoryType::Entity,
        1.0,
        2,
        None,
    );
    store_relation(&conn, &e1, "knows", &e2).unwrap();
    // A neighbour that no lexical query for "synthetic" matches: only expansion reaches it.
    let e3 = put(
        &mut conn,
        "plain neighbour",
        MemoryType::Entity,
        1.0,
        3,
        None,
    );
    store_relation(&conn, &e1, "knows", &e3).unwrap();
    let before = op_count(&conn);
    let now = Utc::now();
    let hits = recall_by_query_at(
        &conn,
        &test_embedding(1),
        "synthetic",
        &filter(),
        &SearchConfig::default(),
        now,
    )
    .unwrap()
    .results;
    assert!(!hits.is_empty());
    let expanded = recall_by_query_at(&conn, &[], "synthetic", &filter(), &lexical(), now)
        .unwrap()
        .results;
    assert!(
        expanded.iter().any(|r| r.id == e3 && r.via.is_some()),
        "the neighbour came in through expansion"
    );
    let explained = SearchConfig {
        explain: true,
        ..SearchConfig::default()
    };
    let r = recall_by_query_at(
        &conn,
        &test_embedding(1),
        "synthetic",
        &filter(),
        &explained,
        now,
    )
    .unwrap();
    assert!(r.explain.is_some() && !r.results.is_empty());
    recall_summary_by_query(&conn, &[], "synthetic", &filter(), &lexical()).unwrap();
    recall_by_ids(
        &conn,
        &[e1.clone(), e2.clone()],
        "g",
        &SearchConfig::default(),
    )
    .unwrap();
    inspect_memory(&conn, &e1, true, true, Default::default()).unwrap();
    loci::memory::decay::DecayClock::load(&conn, Default::default(), now)
        .effective("entity", 1.0, None, OLD);
    // A store with similar warnings emits exactly its own put. Same type as e1, cosine
    // about 0.89 to it: a warning, below the dedup gate.
    let mut new = NewMemory::new(
        "synthetic entity three",
        MemoryType::Entity,
        Scope::Global,
        Some("g"),
        1.0,
        None,
    );
    new.similar_threshold = Some(0.5);
    let mut near = test_embedding(1);
    near[5] = 0.5;
    let n = near.iter().map(|a| a * a).sum::<f32>().sqrt();
    near.iter_mut().for_each(|a| *a /= n);
    let stored = store_new_memory(&mut conn, &new, &near, Some(0.99)).unwrap();
    assert!(!stored.deduplicated, "stored, not deduplicated");
    assert!(
        stored.similar.iter().any(|s| s.id == e1),
        "a warning was produced: {:?}",
        stored.similar
    );
    assert_eq!(op_count(&conn), before + 1);
    let before = op_count(&conn);
    loci::memory::context::context_at(&conn, "g", 1000, None, Default::default(), now).unwrap();
    loci::memory::list::list_memories(
        &conn,
        &loci::memory::list::ListFilter {
            group: "g".into(),
            ..Default::default()
        },
        10,
        None,
    )
    .unwrap();
    loci::memory::context::pin(&conn, &e1).unwrap();
    assert_eq!(op_count(&conn), before);
}

#[test]
fn memory_put_keeps_the_v1_field_set() {
    let mut conn = test_db();
    let meta = serde_json::json!({"source": "PROJ-1", "tags": ["x"]});
    let mut new = NewMemory::new(
        "synthetic wire shape",
        MemoryType::Semantic,
        Scope::Global,
        Some("g"),
        0.8,
        Some(&meta),
    );
    new.created_at = Some(OLD);
    store_new_memory(&mut conn, &new, &test_embedding(1), None).unwrap();
    let body: String = conn
        .query_row(
            "SELECT body FROM op_log WHERE kind = 'memory.put'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    let mut keys: Vec<&str> = v["memory"]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort();
    assert_eq!(
        keys,
        [
            "confidence",
            "content",
            "created_at",
            "id",
            "metadata",
            "scope",
            "source_group",
            "type",
            "updated_at"
        ]
    );
    for local in [
        "last_accessed",
        "access_count",
        "created_utc",
        "event_utc",
        "effective_confidence",
    ] {
        assert!(!body.contains(local), "{local} leaked into the op");
    }
}

#[test]
fn local_cleanup_emits_no_forget_tombstones_scrubs_and_spares_the_other_copy() {
    let dir = tempfile::tempdir().unwrap();
    let (mut a, mut b) = (test_db(), test_db());
    let faint = put(
        &mut a,
        "synthetic faint",
        MemoryType::Episodic,
        0.01,
        1,
        Some(OLD),
    );
    cycle(&mut a, &mut b, dir.path());
    // On A it is long untouched and below the floor; B's copy arrived just now.
    let r = loci::memory::maintenance::cleanup_stale(&mut a, &MaintenanceConfig::default(), false)
        .unwrap();
    assert_eq!(r.deleted, 1);
    let kinds: Vec<String> = a
        .prepare("SELECT kind FROM op_log WHERE memory_id = ?1")
        .unwrap()
        .query_map([&faint], |r| r.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert!(!kinds.iter().any(|k| k == "memory.forget"), "{kinds:?}");
    assert!(
        !kinds.iter().any(|k| k == "memory.put"),
        "own puts scrubbed: {kinds:?}"
    );
    let hard: i64 = a
        .query_row(
            "SELECT hard FROM tombstones WHERE memory_id = ?1",
            [&faint],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(hard, 1);
    cycle(&mut a, &mut b, dir.path());
    let on_b: bool = b
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM memories WHERE id = ?1)",
            [&faint],
            |r| r.get(0),
        )
        .unwrap();
    assert!(on_b, "the other machine keeps its copy");
}

#[test]
fn export_import_keeps_base_confidence() {
    let mut a = test_db();
    let id = put(
        &mut a,
        "synthetic base",
        MemoryType::Semantic,
        0.37,
        1,
        Some(OLD),
    );
    let data = loci::cli::export::collect_export(&a).unwrap();
    let mut b = test_db();
    loci::cli::import::import_data(&mut b, &data, &mut |_| Ok(test_embedding(1))).unwrap();
    let c: f64 = b
        .query_row(
            "SELECT confidence FROM memories WHERE id = ?1",
            [&id],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(c, 0.37);
}

#[test]
fn first_sync_backfills_a_one_time_v1_snapshot_of_legacy_values() {
    let dir = tempfile::tempdir().unwrap();
    let mut conn = test_db();
    // A row from before replication: no op, and a stored confidence already lowered by
    // the old per-run decay.
    let mut legacy = NewMemory::new(
        "synthetic legacy",
        MemoryType::Semantic,
        Scope::Global,
        Some("g"),
        1.0,
        None,
    );
    legacy.emit = false;
    let lid = store_new_memory(&mut conn, &legacy, &test_embedding(1), None)
        .unwrap()
        .id;
    conn.execute(
        "UPDATE memories SET confidence = 0.42 WHERE id = ?1",
        [&lid],
    )
    .unwrap();
    put(
        &mut conn,
        "synthetic modern",
        MemoryType::Semantic,
        1.0,
        2,
        None,
    );
    let existing: Vec<(String, String)> = conn
        .prepare("SELECT op_id, body FROM op_log ORDER BY seq")
        .unwrap()
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(existing.len(), 1, "only the modern put");

    sync(&mut conn, dir.path());
    let puts: Vec<String> = conn
        .prepare("SELECT body FROM op_log WHERE kind = 'memory.put' AND memory_id = ?1")
        .unwrap()
        .query_map([&lid], |r| r.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(puts.len(), 1);
    let v: serde_json::Value = serde_json::from_str(&puts[0]).unwrap();
    assert_eq!(
        v["memory"]["confidence"], 0.42,
        "the stored legacy value, not the original"
    );
    assert_eq!(v["memory"].as_object().unwrap().len(), 9, "v1 shape");
    // Existing ops are untouched, and a second sync emits nothing new.
    for (op_id, body) in &existing {
        let now: String = conn
            .query_row("SELECT body FROM op_log WHERE op_id = ?1", [op_id], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(&now, body);
    }
    let n = op_count(&conn);
    sync(&mut conn, dir.path());
    assert_eq!(op_count(&conn), n);
}
