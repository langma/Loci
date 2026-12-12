//! The `wall` / `rank` policy across surfaces. All content is synthetic.

mod helpers;

use helpers::{test_db, test_embedding};
use loci::memory::consolidate::{ConsolidateRequest, consolidate};
use loci::memory::search::{SearchConfig, SearchFilter, recall_by_ids_vis, recall_by_query};
use loci::memory::store::{NewMemory, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use loci::memory::visibility::{Mode, Visibility};
use rusqlite::Connection;

fn put(conn: &mut Connection, text: &str, scope: Scope, group: &str, seed: u8) -> String {
    let new = NewMemory::new(text, MemoryType::Semantic, scope, Some(group), 1.0, None);
    store_new_memory(conn, &new, &test_embedding(seed), None)
        .unwrap()
        .id
}

fn rank(group: &str) -> Visibility {
    Visibility::new(group, Mode::Rank, &["diary".to_string()])
}

fn found(conn: &Connection, vis: Visibility, q: &str, seed: u8) -> Vec<String> {
    let filter = SearchFilter {
        memory_type: None,
        scope: None,
        group: vis.group.clone(),
        min_confidence: 0.0,
        include_superseded: false,
        expand_relations: false,
        meta: Default::default(),
        visibility: Some(vis),
        about: None,
    };
    let config = SearchConfig {
        min_similarity: 0.0,
        max_results: 20,
        ..Default::default()
    };
    recall_by_query(conn, &test_embedding(seed), q, &filter, &config)
        .unwrap()
        .results
        .into_iter()
        .map(|r| r.id)
        .collect()
}

#[test]
fn rank_mode_opens_groups_but_keeps_isolated_ones_walled() {
    let mut conn = test_db();
    let loci = put(&mut conn, "kafka consumer lag fix", Scope::Group, "loci", 1);
    let diary = put(&mut conn, "kafka diary entry", Scope::Global, "diary", 2);
    let rm3 = put(&mut conn, "kafka rm3 note", Scope::Group, "rm3", 3);

    // wall: only the caller's group-scoped memories, globals from anywhere.
    let w = found(&conn, Visibility::wall("rm3"), "kafka", 1);
    assert!(w.contains(&rm3) && w.contains(&diary) && !w.contains(&loci));
    // rank: other groups' group-scoped memories too, but never an isolated group's.
    let r = found(&conn, rank("rm3"), "kafka", 1);
    assert!(r.contains(&rm3) && r.contains(&loci) && !r.contains(&diary));
    // An isolated caller sees its own group and globals of non-isolated groups only.
    let d = found(&conn, rank("diary"), "kafka", 1);
    assert!(d.contains(&diary) && !d.contains(&loci) && !d.contains(&rm3));
}

#[test]
fn hydration_previews_follow_the_policy_but_ids_always_resolve() {
    let mut conn = test_db();
    let diary = put(&mut conn, "private entry", Scope::Group, "diary", 1);
    let r = recall_by_ids_vis(
        &conn,
        std::slice::from_ref(&diary),
        &rank("rm3"),
        &SearchConfig::default(),
    )
    .unwrap();
    assert_eq!(
        r.results.len(),
        1,
        "a known ID is administrative and always hydrates"
    );
}

#[test]
fn an_isolated_caller_cannot_consolidate_another_groups_sources() {
    let mut conn = test_db();
    let a = put(&mut conn, "shared global fact a", Scope::Global, "rm3", 1);
    let b = put(&mut conn, "shared global fact b", Scope::Global, "rm3", 2);
    let ids = vec![a, b];
    let vis = rank("diary");
    let req = ConsolidateRequest {
        source_ids: &ids,
        content: "synthetic summary",
        memory_type: MemoryType::Semantic,
        group: "diary",
        visibility: Some(&vis),
        confidence: 1.0,
        metadata: None,
        supersede_sources: false,
    };
    let err = consolidate(&mut conn, &req, &test_embedding(9)).unwrap_err();
    assert!(err.to_string().contains("another group"), "{err}");
    // A non-isolated caller in rank mode may.
    let vis = rank("loci");
    let req = ConsolidateRequest {
        group: "loci",
        visibility: Some(&vis),
        ..req
    };
    consolidate(&mut conn, &req, &test_embedding(9)).unwrap();
}

#[test]
fn dedup_only_updates_memories_the_caller_can_see() {
    use loci::memory::store::DedupFilter;
    let mut conn = test_db();
    let hidden = put(&mut conn, "group fact", Scope::Group, "other", 7);
    let vis = Visibility::wall("mine");
    let mut new = NewMemory::new(
        "group fact",
        MemoryType::Semantic,
        Scope::Group,
        Some("mine"),
        1.0,
        None,
    );
    new.dedup_filter = DedupFilter::Visible(&vis);
    let r = store_new_memory(&mut conn, &new, &test_embedding(7), Some(0.92)).unwrap();
    assert!(!r.deduplicated);
    assert_ne!(r.id, hidden);
}
