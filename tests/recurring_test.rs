//! F5: procedures learned again and again surface in the `recurring` review queue.
//! All content is synthetic.

mod helpers;

use helpers::{test_db, test_embedding};
use loci::memory::consolidate::{ConsolidateRequest, consolidate};
use loci::memory::review::{ReviewConfig, queue_items};
use loci::memory::store::{NewMemory, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use loci::memory::visibility::Visibility;
use rusqlite::Connection;

fn store(conn: &mut Connection, text: &str, seed: u8, sup: Option<&str>, keep: bool) -> String {
    let mut new = NewMemory::new(
        text,
        MemoryType::Procedural,
        Scope::Global,
        Some("g"),
        1.0,
        None,
    );
    new.supersedes = sup;
    new.keep_history = keep;
    store_new_memory(conn, &new, &test_embedding(seed), None)
        .unwrap()
        .id
}

fn recurring(conn: &Connection) -> Vec<(String, u64)> {
    queue_items(
        conn,
        "recurring",
        &Visibility::wall("g"),
        &ReviewConfig::default(),
    )
    .unwrap()
    .into_iter()
    .map(|i| (i.id, i.details["versions"].as_u64().unwrap()))
    .collect()
}

#[test]
fn a_lesson_consolidated_from_five_sources_is_listed() {
    let mut conn = test_db();
    let ids: Vec<String> = (0..5u8)
        .map(|i| {
            store(
                &mut conn,
                &format!("worktree push lesson, take {i}"),
                i,
                None,
                false,
            )
        })
        .collect();
    let r = consolidate(
        &mut conn,
        &ConsolidateRequest {
            source_ids: &ids,
            content: "worktree push lesson",
            memory_type: MemoryType::Procedural,
            group: "g",
            visibility: None,
            confidence: 1.0,
            metadata: None,
            supersede_sources: true,
        },
        &test_embedding(9),
    )
    .unwrap();
    let got = recurring(&conn);
    assert_eq!(got, vec![(r.id.clone(), 5)]);
    // A later edit of the consolidation keeps the count (plus the edit's predecessor).
    let next = store(
        &mut conn,
        "worktree push lesson, v2",
        10,
        Some(&r.id),
        false,
    );
    assert_eq!(recurring(&conn), vec![(next, 6)]);
}

#[test]
fn a_memory_superseded_once_or_refiled_is_not() {
    let mut conn = test_db();
    let a = store(&mut conn, "diff lesson", 1, None, false);
    let b = store(&mut conn, "diff lesson, corrected", 2, Some(&a), false);
    assert!(recurring(&conn).is_empty());
    // Re-filing with the same content adds versions but no new lesson.
    let mut at = b;
    for i in 0..4u8 {
        at = store(&mut conn, "diff lesson, corrected", 3 + i, Some(&at), true);
    }
    assert!(recurring(&conn).is_empty());
}
