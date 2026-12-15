//! Plan step 0.3: relation previews attached to recall results only show active targets
//! visible to the caller's group, and are capped. `memory_inspect` keeps the full
//! administrative view. All content is synthetic.

mod helpers;

use helpers::{test_db, test_embedding};
use loci::memory::forget::forget_memory;
use loci::memory::relations::store_relation;
use loci::memory::search::{
    DEFAULT_RELATION_PREVIEW_LIMIT, SearchConfig, SearchFilter, inspect_memory, recall_by_ids,
    recall_by_query, to_summary,
};
use loci::memory::store::{NewMemory, store_memory, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use rusqlite::Connection;

fn entity(conn: &mut Connection, content: &str, scope: Scope, group: &str, seed: u8) -> String {
    store_memory(
        conn,
        content,
        MemoryType::Entity,
        scope,
        Some(group),
        1.0,
        None,
        None,
        &test_embedding(seed),
        0.92,
    )
    .unwrap()
    .id
}

fn filter(group: &str) -> SearchFilter {
    SearchFilter {
        memory_type: None,
        scope: None,
        group: group.to_string(),
        min_confidence: 0.0,
        include_superseded: false,
        expand_relations: false,
        meta: Default::default(),
        visibility: None,
        about: None,
    }
}

fn config() -> SearchConfig {
    SearchConfig {
        max_results: 10,
        token_budget: 100_000,
        rrf_k: 60,
        relation_preview_limit: DEFAULT_RELATION_PREVIEW_LIMIT,
        half_lives: Default::default(),
        confidence_weight: loci::memory::search::DEFAULT_CONFIDENCE_WEIGHT,
        candidate_limit: loci::memory::search::DEFAULT_CANDIDATE_LIMIT,
        track_access: true,
        explain: false,
        mode: Default::default(),
        min_similarity: loci::memory::search::DEFAULT_MIN_SIMILARITY,
        any_word: false,
    }
}

struct Fixture {
    seed: String,
    visible: Vec<String>,
    hidden: Vec<String>,
}

/// A global seed entity in group "alpha" with relations to visible and hidden targets.
fn fixture(conn: &mut Connection) -> Fixture {
    let seed = entity(
        conn,
        "synthetic seed entity zebra",
        Scope::Global,
        "alpha",
        1,
    );
    let global_ok = entity(
        conn,
        "synthetic visible global target",
        Scope::Global,
        "beta",
        2,
    );
    let group_ok = entity(
        conn,
        "synthetic visible alpha target",
        Scope::Group,
        "alpha",
        3,
    );
    let other_group = entity(
        conn,
        "synthetic HIDDEN beta-only target",
        Scope::Group,
        "beta",
        4,
    );
    let forgotten = entity(
        conn,
        "synthetic HIDDEN forgotten target",
        Scope::Global,
        "alpha",
        5,
    );
    let superseded = entity(
        conn,
        "synthetic HIDDEN superseded target",
        Scope::Global,
        "alpha",
        6,
    );
    for t in [&global_ok, &group_ok, &other_group, &forgotten] {
        store_relation(conn, &seed, "knows", t).unwrap();
    }
    forget_memory(conn, &forgotten, None, false).unwrap();
    let successor = store_memory(
        conn,
        "synthetic successor of superseded target",
        MemoryType::Entity,
        Scope::Global,
        Some("alpha"),
        1.0,
        None,
        Some(&superseded),
        &test_embedding(7),
        0.92,
    )
    .unwrap()
    .id;
    // Related only after its supersession (a supersession carries edges to the head).
    store_relation(conn, &seed, "knows", &superseded).unwrap();
    Fixture {
        seed,
        visible: vec![global_ok, group_ok],
        // The successor is not related to the seed, so it must not appear either.
        hidden: vec![other_group, forgotten, superseded, successor],
    }
}

fn assert_only_visible(json: &str, f: &Fixture) {
    for id in &f.visible {
        assert!(
            json.contains(id.as_str()),
            "visible target {id} missing: {json}"
        );
    }
    for id in &f.hidden {
        assert!(
            !json.contains(id.as_str()),
            "hidden target {id} leaked: {json}"
        );
    }
    assert!(!json.contains("HIDDEN"), "hidden content leaked: {json}");
}

#[test]
fn query_recall_previews_only_active_visible_targets() {
    let mut conn = test_db();
    let f = fixture(&mut conn);
    let resp = recall_by_query(
        &conn,
        &test_embedding(1),
        "zebra",
        &filter("alpha"),
        &config(),
    )
    .unwrap();
    assert!(resp.results.iter().any(|r| r.id == f.seed), "seed returned");
    // Across the whole response, no relations array names a hidden target. (The
    // unrelated successor can legitimately appear as a top-level result.)
    let all_previews: Vec<_> = resp
        .results
        .iter()
        .filter_map(|r| r.relations.as_ref())
        .flatten()
        .collect();
    assert_only_visible(&serde_json::to_string(&all_previews).unwrap(), &f);
    let whole = serde_json::to_string(&resp).unwrap();
    assert!(!whole.contains("HIDDEN"), "hidden content leaked: {whole}");
    // Summary mode carries no previews at all.
    let summary = serde_json::to_string(&to_summary(&resp)).unwrap();
    assert!(!summary.contains("HIDDEN"), "{summary}");
}

#[test]
fn id_hydration_previews_are_filtered_too() {
    let mut conn = test_db();
    let f = fixture(&mut conn);
    let resp = recall_by_ids(
        &conn,
        std::slice::from_ref(&f.seed),
        "alpha",
        &SearchConfig::default(),
    )
    .unwrap();
    assert_only_visible(&serde_json::to_string(&resp).unwrap(), &f);
    let summary = serde_json::to_string(&to_summary(&resp)).unwrap();
    assert!(!summary.contains("HIDDEN"), "{summary}");
}

#[test]
fn other_group_sees_its_own_group_target_but_not_alphas() {
    let mut conn = test_db();
    let f = fixture(&mut conn);
    let resp = recall_by_ids(
        &conn,
        std::slice::from_ref(&f.seed),
        "beta",
        &SearchConfig::default(),
    )
    .unwrap();
    let json = serde_json::to_string(&resp).unwrap();
    assert!(json.contains("beta-only target"), "{json}");
    assert!(!json.contains("visible alpha target"), "{json}");
}

#[test]
fn inspect_keeps_the_administrative_view() {
    let mut conn = test_db();
    let f = fixture(&mut conn);
    let resp = inspect_memory(&conn, &f.seed, true, false, Default::default()).unwrap();
    let rels = resp.relations.expect("relations");
    assert_eq!(rels.len(), 5, "inspect shows every relation");
}

#[test]
fn previews_are_capped_for_a_hub_entity() {
    let mut conn = test_db();
    let hub = entity(&mut conn, "synthetic hub entity", Scope::Global, "alpha", 0);
    for i in 0..1000u32 {
        let content = format!("synthetic spoke {i}");
        let new = NewMemory::new(
            &content,
            MemoryType::Entity,
            Scope::Global,
            Some("alpha"),
            1.0,
            None,
        );
        let emb = test_embedding((i % 383 + 1) as u8);
        let id = store_new_memory(&mut conn, &new, &emb, None).unwrap().id;
        store_relation(&conn, &hub, "links", &id).unwrap();
    }
    let resp = recall_by_ids(
        &conn,
        std::slice::from_ref(&hub),
        "alpha",
        &SearchConfig::default(),
    )
    .unwrap();
    let n = resp.results[0].relations.as_ref().map_or(0, Vec::len);
    assert_eq!(n, DEFAULT_RELATION_PREVIEW_LIMIT);
    let resp = recall_by_ids(
        &conn,
        std::slice::from_ref(&hub),
        "alpha",
        &SearchConfig {
            relation_preview_limit: 3,
            ..SearchConfig::default()
        },
    )
    .unwrap();
    assert_eq!(resp.results[0].relations.as_ref().map_or(0, Vec::len), 3);
}

#[test]
fn previews_are_not_filtered_by_min_confidence_and_newest_comes_first() {
    let mut conn = test_db();
    let seed = entity(
        &mut conn,
        "synthetic seed entity yak",
        Scope::Global,
        "alpha",
        1,
    );
    let low = store_memory(
        &mut conn,
        "synthetic low-confidence target",
        MemoryType::Entity,
        Scope::Global,
        Some("alpha"),
        0.1,
        None,
        None,
        &test_embedding(2),
        0.92,
    )
    .unwrap()
    .id;
    let newer = entity(
        &mut conn,
        "synthetic newer target",
        Scope::Global,
        "alpha",
        3,
    );
    store_relation(&conn, &seed, "knows", &low).unwrap();
    store_relation(&conn, &seed, "knows", &newer).unwrap();
    conn.execute(
        "UPDATE entity_relations SET created_at = '2025-01-01T00:00:00+00:00' WHERE object_id = ?1",
        [&low],
    )
    .unwrap();

    let mut f = filter("alpha");
    f.min_confidence = 0.5;
    let resp = recall_by_query(&conn, &test_embedding(1), "yak", &f, &config()).unwrap();
    let seed_result = resp.results.iter().find(|r| r.id == seed).expect("seed");
    let rels = seed_result.relations.as_ref().expect("previews");
    let ids: Vec<&str> = rels.iter().map(|r| r.object.id.as_str()).collect();
    assert_eq!(ids, vec![newer.as_str(), low.as_str()]);
    // The low-confidence target itself is filtered out of the results.
    assert!(!resp.results.iter().any(|r| r.id == low));
}
