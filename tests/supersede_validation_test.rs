//! Plan steps 0.1 and 0.2: an explicit `supersedes` is never swallowed by similarity
//! dedup, and a local supersession only targets an active memory (the same rule remote
//! apply uses), so machines converge. All content is synthetic.

mod helpers;

use helpers::{similar_embedding, test_db, test_embedding};
use loci::memory::forget::forget_memory;
use loci::memory::store::store_memory;
use loci::memory::types::{MemoryType, Scope};
use loci::sync::run_sync;
use rusqlite::Connection;
use std::path::Path;

fn put(
    conn: &mut Connection,
    content: &str,
    emb: &[f32],
    sup: Option<&str>,
) -> anyhow::Result<loci::memory::store::StoreMemoryResult> {
    store_memory(
        conn,
        content,
        MemoryType::Semantic,
        Scope::Global,
        Some("synthetic"),
        0.9,
        None,
        sup,
        emb,
        0.92,
    )
}

fn count(conn: &Connection, sql: &str) -> i64 {
    conn.query_row(sql, [], |r| r.get(0)).unwrap()
}

fn superseded_by(conn: &Connection, id: &str) -> Option<String> {
    conn.query_row(
        "SELECT superseded_by FROM memories WHERE id = ?1",
        [id],
        |r| r.get(0),
    )
    .unwrap()
}

fn embed(text: &str) -> anyhow::Result<Vec<f32>> {
    let seed = text
        .bytes()
        .fold(0u32, |a, b| a.wrapping_mul(31).wrapping_add(u32::from(b)));
    Ok(test_embedding((seed % 251) as u8))
}

fn full_cycle(a: &mut Connection, b: &mut Connection, dir: &Path) {
    for _ in 0..2 {
        run_sync(a, dir, &mut embed).unwrap();
        run_sync(b, dir, &mut embed).unwrap();
    }
}

#[test]
fn near_identical_correction_with_supersedes_is_stored() {
    let mut conn = test_db();
    let emb = test_embedding(7);
    let old = put(
        &mut conn,
        "synthetic: service listens on port 8080",
        &emb,
        None,
    )
    .unwrap();

    // The correction embeds almost identically (cosine well above 0.92).
    let fixed = put(
        &mut conn,
        "synthetic: service listens on port 8081",
        &similar_embedding(&emb),
        Some(&old.id),
    )
    .unwrap();

    assert!(
        !fixed.deduplicated,
        "an explicit replacement must not dedup"
    );
    assert_ne!(fixed.id, old.id);
    assert_eq!(fixed.superseded, Some(old.id.clone()));
    assert_eq!(superseded_by(&conn, &old.id), Some(fixed.id.clone()));
    // Exactly one put for each memory and one supersede.
    assert_eq!(
        count(&conn, "SELECT COUNT(*) FROM op_log WHERE kind='memory.put'"),
        2
    );
    assert_eq!(
        count(
            &conn,
            "SELECT COUNT(*) FROM op_log WHERE kind='memory.supersede'"
        ),
        1
    );
}

#[test]
fn near_identical_store_without_supersedes_still_dedups() {
    let mut conn = test_db();
    let emb = test_embedding(9);
    let a = put(&mut conn, "synthetic fact", &emb, None).unwrap();
    let b = put(
        &mut conn,
        "synthetic fact again",
        &similar_embedding(&emb),
        None,
    )
    .unwrap();
    assert!(b.deduplicated);
    assert_eq!(a.id, b.id);
}

#[test]
fn superseding_an_already_superseded_memory_is_rejected_and_names_the_successor() {
    let mut conn = test_db();
    let x = put(&mut conn, "synthetic x", &test_embedding(1), None).unwrap();
    let b = put(&mut conn, "synthetic b", &test_embedding(2), Some(&x.id)).unwrap();
    let ops_before = count(&conn, "SELECT COUNT(*) FROM op_log");
    let mems_before = count(&conn, "SELECT COUNT(*) FROM memories");

    let err = put(&mut conn, "synthetic c", &test_embedding(3), Some(&x.id))
        .unwrap_err()
        .to_string();
    assert!(err.contains("already superseded"), "{err}");
    assert!(
        err.contains(&b.id),
        "error should name the successor: {err}"
    );

    // Rolled back: nothing written.
    assert_eq!(superseded_by(&conn, &x.id), Some(b.id.clone()));
    assert_eq!(count(&conn, "SELECT COUNT(*) FROM op_log"), ops_before);
    assert_eq!(count(&conn, "SELECT COUNT(*) FROM memories"), mems_before);

    // Superseding the successor works.
    let c = put(&mut conn, "synthetic c", &test_embedding(3), Some(&b.id)).unwrap();
    assert_eq!(superseded_by(&conn, &b.id), Some(c.id));
}

#[test]
fn superseding_a_forgotten_memory_is_rejected() {
    let mut conn = test_db();
    let x = put(&mut conn, "synthetic to forget", &test_embedding(4), None).unwrap();
    forget_memory(&mut conn, &x.id, None, false).unwrap();
    let mems_before = count(&conn, "SELECT COUNT(*) FROM memories");

    let err = put(
        &mut conn,
        "synthetic replacement",
        &test_embedding(5),
        Some(&x.id),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("forgotten"), "{err}");
    assert_eq!(superseded_by(&conn, &x.id).as_deref(), Some("forgotten"));
    assert_eq!(count(&conn, "SELECT COUNT(*) FROM memories"), mems_before);
}

#[test]
fn repeated_local_supersession_cannot_make_machines_diverge() {
    let dir = tempfile::tempdir().unwrap();
    let (mut a, mut b) = (test_db(), test_db());
    let x = put(&mut a, "synthetic base", &test_embedding(10), None).unwrap();
    let first = put(&mut a, "synthetic first", &test_embedding(11), Some(&x.id)).unwrap();
    // The second local supersession of X is rejected, so A can't end up at X→C while
    // B (applying both ops in order) keeps X→B.
    assert!(put(&mut a, "synthetic second", &test_embedding(12), Some(&x.id)).is_err());
    full_cycle(&mut a, &mut b, dir.path());

    for c in [&a, &b] {
        assert_eq!(superseded_by(c, &x.id), Some(first.id.clone()));
        assert_eq!(count(c, "SELECT COUNT(*) FROM supersede_forks"), 0);
    }
}

#[test]
fn competing_replacements_on_two_machines_agree_in_both_delivery_orders() {
    for a_first in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let (mut a, mut b) = (test_db(), test_db());
        let x = put(&mut a, "synthetic shared", &test_embedding(20), None).unwrap();
        full_cycle(&mut a, &mut b, dir.path());

        put(&mut a, "synthetic from a", &test_embedding(21), Some(&x.id)).unwrap();
        put(&mut b, "synthetic from b", &test_embedding(22), Some(&x.id)).unwrap();
        if a_first {
            full_cycle(&mut a, &mut b, dir.path());
        } else {
            full_cycle(&mut b, &mut a, dir.path());
        }

        let (sa, sb) = (superseded_by(&a, &x.id), superseded_by(&b, &x.id));
        assert_eq!(sa, sb, "winner differs (a_first={a_first})");
        let forks = |c: &Connection| -> (String, String) {
            c.query_row("SELECT winner_id, other_id FROM supersede_forks", [], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })
            .unwrap()
        };
        assert_eq!(forks(&a), forks(&b));
    }
}
