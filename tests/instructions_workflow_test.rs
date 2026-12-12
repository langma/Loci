//! The workflows the server instructions (src/tools/instructions.md) prescribe actually
//! do what they say. All content is synthetic.

mod helpers;

use helpers::{test_db, test_embedding};
use loci::memory::consolidate::{ConsolidateRequest, consolidate};
use loci::memory::search::{RetrievalMode, SearchConfig, SearchFilter, recall_by_query};
use loci::memory::store::{NewMemory, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use rusqlite::Connection;

fn active_with(conn: &Connection, content: &str) -> i64 {
    conn.query_row(
        "SELECT COUNT(*) FROM memories WHERE superseded_by IS NULL AND content = ?1",
        [content],
        |r| r.get(0),
    )
    .unwrap()
}

/// A unit vector with cosine `cos` to `test_embedding(seed)`.
fn near(seed: u8, cos: f32) -> Vec<f32> {
    let mut v = test_embedding(seed);
    v[seed as usize] = cos;
    v[383] = (1.0 - cos * cos).sqrt();
    v
}

#[test]
fn the_similar_memory_repair_leaves_exactly_one_active_memory() {
    let mut conn = test_db();
    let old = NewMemory::new(
        "synthetic port 8080",
        MemoryType::Semantic,
        Scope::Global,
        Some("g"),
        1.0,
        None,
    );
    let old_id = store_new_memory(&mut conn, &old, &test_embedding(1), None)
        .unwrap()
        .id;
    // A changed fact close enough to warn (0.85: above 0.80, below the 0.92 dedup gate).
    let mut new = NewMemory::new(
        "synthetic port 9090",
        MemoryType::Semantic,
        Scope::Global,
        Some("g"),
        1.0,
        None,
    );
    new.similar_threshold = Some(0.80);
    let stored = store_new_memory(&mut conn, &new, &near(1, 0.85), Some(0.92)).unwrap();
    assert!(!stored.deduplicated);
    assert!(
        stored.similar.iter().any(|s| s.id == old_id),
        "{:?}",
        stored.similar
    );
    // The prescribed repair: consolidate both into the current text, superseding them.
    let sources = [stored.id.clone(), old_id.clone()];
    consolidate(
        &mut conn,
        &ConsolidateRequest {
            source_ids: &sources,
            content: "synthetic port 9090",
            memory_type: MemoryType::Semantic,
            group: "g",
            visibility: None,
            confidence: 1.0,
            metadata: None,
            supersede_sources: true,
        },
        &near(1, 0.85),
    )
    .unwrap();
    assert_eq!(active_with(&conn, "synthetic port 9090"), 1);
    assert_eq!(active_with(&conn, "synthetic port 8080"), 0);
}

#[test]
fn group_scope_keeps_project_knowledge_out_of_other_projects() {
    let mut conn = test_db();
    let lexical = SearchConfig {
        mode: RetrievalMode::Lexical,
        track_access: false,
        ..SearchConfig::default()
    };
    let filter = |group: &str| SearchFilter {
        memory_type: None,
        scope: None,
        group: group.into(),
        min_confidence: 0.0,
        include_superseded: false,
        expand_relations: false,
        meta: Default::default(),
        visibility: None,
        about: None,
    };
    for (content, scope) in [
        ("zorblat build flag global", Scope::Global),
        ("zorblat build flag local", Scope::Group),
    ] {
        let m = NewMemory::new(content, MemoryType::Semantic, scope, Some("a"), 1.0, None);
        store_new_memory(&mut conn, &m, &test_embedding(1), None).unwrap();
    }
    let seen = |g: &str| -> Vec<String> {
        recall_by_query(&conn, &[], "zorblat", &filter(g), &lexical)
            .unwrap()
            .results
            .into_iter()
            .map(|r| r.content)
            .collect()
    };
    assert_eq!(seen("a").len(), 2);
    assert_eq!(seen("b"), vec!["zorblat build flag global".to_string()]);
}
