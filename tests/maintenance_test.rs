#![allow(clippy::field_reassign_with_default)]
mod helpers;

use helpers::{test_db, test_embedding};
use loci::config::MaintenanceConfig;
use loci::memory::maintenance::cleanup_stale;
use loci::memory::store::store_memory;
use loci::memory::types::{MemoryType, Scope};
use rusqlite::params;

/// Backdate a memory's created_at and last_accessed to simulate aging.
fn backdate_memory(conn: &rusqlite::Connection, id: &str, days_ago: i64) {
    let old_date = (chrono::Utc::now() - chrono::Duration::days(days_ago)).to_rfc3339();
    conn.execute(
        "UPDATE memories SET created_at = ?1, updated_at = ?1, last_accessed = ?1 WHERE id = ?2",
        params![old_date, id],
    )
    .unwrap();
}

#[test]
fn cleanup_stale_removes_low_confidence_old_memories() {
    let mut conn = test_db();
    let mut config = MaintenanceConfig::default();
    config.cleanup_confidence_floor = 0.1;
    config.cleanup_no_access_days = 30;

    let id = store_memory(
        &mut conn,
        "Very old and unimportant",
        MemoryType::Episodic,
        Scope::Group,
        Some("default"),
        0.05,
        None,
        None,
        &test_embedding(0),
        0.92,
    )
    .unwrap()
    .id;

    // Backdate so it's stale
    backdate_memory(&conn, &id, 60);

    // Dry run first
    let dry = cleanup_stale(&mut conn, &config, true).unwrap();
    assert_eq!(dry.candidates.len(), 1, "should find one stale candidate");
    assert_eq!(dry.deleted, 0, "dry run should not delete");

    // Now actually cleanup
    let result = cleanup_stale(&mut conn, &config, false).unwrap();
    assert_eq!(result.deleted, 1, "should hard-delete one stale memory");

    let count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM memories WHERE id = ?1",
            [&id],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(count, 0, "memory should be gone after cleanup");
}

#[test]
fn cleanup_skips_high_confidence_memories() {
    let mut conn = test_db();
    let mut config = MaintenanceConfig::default();
    config.cleanup_confidence_floor = 0.1;
    config.cleanup_no_access_days = 30;

    let id = store_memory(
        &mut conn,
        "Important memory",
        MemoryType::Semantic,
        Scope::Global,
        Some("default"),
        0.5,
        None,
        None,
        &test_embedding(10),
        0.92,
    )
    .unwrap()
    .id;

    backdate_memory(&conn, &id, 60);

    let result = cleanup_stale(&mut conn, &config, false).unwrap();
    assert_eq!(
        result.deleted, 0,
        "should not delete memory with confidence above floor"
    );
}
