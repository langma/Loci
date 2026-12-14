//! `about` links, named entities and rejection. All content is synthetic.

mod helpers;

use helpers::{test_db, test_embedding};
use loci::memory::about::{about_id, effective_links, link_count, linked_subjects};
use loci::memory::entities::{Resolution, lineage, resolve};
use loci::memory::forget::forget_memory;
use loci::memory::relations::{
    DeleteTarget, RelationSpec, delete_relations, store_relation, store_relations,
};
use loci::memory::store::{NewMemory, store_new_memory, store_with_links};
use loci::memory::types::{MemoryType, Scope};
use loci::memory::visibility::Visibility;
use loci::sync::run_sync;
use rusqlite::Connection;
use serde_json::json;

fn vis() -> Visibility {
    Visibility::wall("g")
}

fn entity(conn: &mut Connection, name: &str, seed: u8, sup: Option<&str>) -> String {
    let meta = json!({"name": name, "kind": "service"});
    let mut new = NewMemory::new(
        name,
        MemoryType::Entity,
        Scope::Global,
        Some("g"),
        1.0,
        Some(&meta),
    );
    new.supersedes = sup;
    store_new_memory(conn, &new, &test_embedding(seed), Some(0.92))
        .unwrap()
        .id
}

fn fact(conn: &mut Connection, text: &str, seed: u8, about: &[&str]) -> String {
    let new = NewMemory::new(
        text,
        MemoryType::Semantic,
        Scope::Global,
        Some("g"),
        1.0,
        None,
    );
    let about: Vec<String> = about.iter().map(|s| s.to_string()).collect();
    store_with_links(
        conn,
        &new,
        &test_embedding(seed),
        Some(0.92),
        &about,
        &vis(),
    )
    .unwrap()
    .0
    .id
}

fn about(subject: &str, object: &str) -> RelationSpec {
    RelationSpec {
        subject_id: subject.into(),
        predicate: "about".into(),
        object_id: object.into(),
    }
}

fn pair(subject: &str, object: &str) -> DeleteTarget {
    DeleteTarget::Pair {
        subject_id: subject.into(),
        object_id: object.into(),
    }
}

fn embed(text: &str) -> anyhow::Result<Vec<f32>> {
    let seed = text
        .bytes()
        .fold(0u32, |a, b| a.wrapping_mul(31).wrapping_add(u32::from(b)));
    Ok(test_embedding((seed % 251) as u8))
}

fn relations(conn: &Connection) -> Vec<(String, String, String, String, String)> {
    conn.prepare(
        "SELECT id, subject_id, predicate, object_id, created_at FROM entity_relations ORDER BY id",
    )
    .unwrap()
    .query_map([], |r| {
        Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
    })
    .unwrap()
    .collect::<Result<_, _>>()
    .unwrap()
}

#[test]
fn names_resolve_and_dedup() {
    let mut conn = test_db();
    let a = entity(&mut conn, "Scene Automod", 1, None);
    // Same name, different vector: a name hit, not a new entity.
    let again = entity(&mut conn, "  scene   AUTOMOD ", 2, None);
    assert_eq!(again, a);
    assert_eq!(
        resolve(&conn, "scene automod", &vis()).unwrap(),
        Resolution::Resolved { id: a.clone() }
    );
    // A replacement bypasses name dedup and resolves forward.
    let a2 = entity(&mut conn, "Scene Automod", 3, Some(&a));
    assert_ne!(a2, a);
    assert_eq!(
        resolve(&conn, &a, &vis()).unwrap(),
        Resolution::Resolved { id: a2.clone() }
    );
    assert_eq!(lineage(&conn, &a2).unwrap(), vec![a2.clone(), a.clone()]);
}

#[test]
fn ambiguous_names_and_replacement_collisions_fail() {
    let mut conn = test_db();
    let x = entity(&mut conn, "Alpha", 1, None);
    let _y = entity(&mut conn, "Beta", 2, None);
    // A replacement may not take another active entity's name.
    let meta = json!({"name": "Beta"});
    let mut new = NewMemory::new(
        "x",
        MemoryType::Entity,
        Scope::Global,
        Some("g"),
        1.0,
        Some(&meta),
    );
    new.supersedes = Some(&x);
    let err = store_new_memory(&mut conn, &new, &test_embedding(9), Some(0.92)).unwrap_err();
    assert!(err.to_string().contains("collides"), "{err}");
    // A new entity aliased to both names is ambiguous.
    let meta = json!({"name": "Alpha", "aliases": ["Beta"]});
    let new = NewMemory::new(
        "z",
        MemoryType::Entity,
        Scope::Global,
        Some("g"),
        1.0,
        Some(&meta),
    );
    let err = store_new_memory(&mut conn, &new, &test_embedding(10), Some(0.92)).unwrap_err();
    assert!(err.to_string().contains("ambiguous"), "{err}");
    // An unknown kind is refused.
    let meta = json!({"name": "Gamma", "kind": "team"});
    let new = NewMemory::new(
        "g",
        MemoryType::Entity,
        Scope::Global,
        Some("g"),
        1.0,
        Some(&meta),
    );
    assert!(store_new_memory(&mut conn, &new, &test_embedding(11), Some(0.92)).is_err());
}

#[test]
fn store_links_and_rolls_back_on_a_bad_handle() {
    let mut conn = test_db();
    let e = entity(&mut conn, "Evidence Filter", 1, None);
    let m = fact(
        &mut conn,
        "the evidence filter drops blurry frames",
        2,
        &["evidence filter"],
    );
    let links = effective_links(&conn, &m, &vis()).unwrap();
    assert_eq!(links.len(), 1);
    assert_eq!(links[0].entity, e);
    assert_eq!(links[0].relation_ids, vec![about_id(&m, &e)]);

    let before: i64 = conn
        .query_row("SELECT COUNT(*) FROM memories", [], |r| r.get(0))
        .unwrap();
    let new = NewMemory::new(
        "orphan fact",
        MemoryType::Semantic,
        Scope::Global,
        Some("g"),
        1.0,
        None,
    );
    let bad = vec!["no such entity".to_string()];
    let err = store_with_links(
        &mut conn,
        &new,
        &test_embedding(3),
        Some(0.92),
        &bad,
        &vis(),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("no such entity"), "{err}");
    assert!(err.contains("store it as an entity"), "{err}");
    let after: i64 = conn
        .query_row("SELECT COUNT(*) FROM memories", [], |r| r.get(0))
        .unwrap();
    assert_eq!(before, after, "the failed store rolled back");
}

#[test]
fn rejection_is_permanent_across_lineage() {
    let mut conn = test_db();
    let e1 = entity(&mut conn, "Collector", 1, None);
    let m = fact(&mut conn, "collector fact", 2, &[&e1]);
    // Reject, then supersede the entity: the successor inherits the rejection.
    delete_relations(&mut conn, &[pair(&m, &e1)], &vis()).unwrap();
    let e2 = entity(&mut conn, "Collector", 3, Some(&e1));
    let err = store_relations(&mut conn, &[about(&m, &e2)], &vis()).unwrap_err();
    assert!(err.to_string().contains("rejected earlier"), "{err}");
    assert!(
        linked_subjects(&conn, std::slice::from_ref(&e2))
            .unwrap()
            .is_empty()
    );
    // A new subject (supersession of the memory) may link again.
    let m2 = {
        let mut new = NewMemory::new(
            "collector fact v2",
            MemoryType::Semantic,
            Scope::Global,
            Some("g"),
            1.0,
            None,
        );
        new.supersedes = Some(&m);
        store_new_memory(&mut conn, &new, &test_embedding(4), Some(0.92))
            .unwrap()
            .id
    };
    store_relations(&mut conn, &[about(&m2, &e2)], &vis()).unwrap();
    assert_eq!(link_count(&conn, &e2, &vis()).unwrap(), 1);
}

#[test]
fn pair_delete_works_on_absent_links_and_forgotten_endpoints() {
    let mut conn = test_db();
    let e = entity(&mut conn, "Proxy", 1, None);
    let m = fact(&mut conn, "proxy fact", 2, &[]);
    // No link yet: the rejection is still recorded.
    let r = delete_relations(&mut conn, &[pair(&m, "proxy")], &vis()).unwrap();
    assert_eq!(r[0].deleted, vec![about_id(&m, &e)]);
    assert!(store_relations(&mut conn, &[about(&m, &e)], &vis()).is_err());
    // A forgotten entity: delete by raw IDs.
    let f = entity(&mut conn, "Old Proxy", 3, None);
    let n = fact(&mut conn, "old proxy fact", 4, &[&f]);
    forget_memory(&mut conn, &f, None, false).unwrap();
    let r = delete_relations(&mut conn, &[pair(&n, &f)], &vis()).unwrap();
    assert_eq!(r[0].deleted, vec![about_id(&n, &f)]);
    assert!(relations(&conn).iter().all(|r| r.0 != about_id(&n, &f)));
}

#[test]
fn hard_forgetting_an_ancestor_drops_its_rejections() {
    // The documented lifetime: rejection holds across the retained lineage.
    let mut conn = test_db();
    let e1 = entity(&mut conn, "Dispatcher", 1, None);
    let m = fact(&mut conn, "dispatcher fact", 2, &[&e1]);
    delete_relations(&mut conn, &[pair(&m, &e1)], &vis()).unwrap();
    let e2 = entity(&mut conn, "Dispatcher", 3, Some(&e1));
    forget_memory(&mut conn, &e1, None, true).unwrap();
    store_relations(&mut conn, &[about(&m, &e2)], &vis()).unwrap();
}

#[test]
fn structural_edges_still_need_entities() {
    let mut conn = test_db();
    let e = entity(&mut conn, "Repo", 1, None);
    let m = fact(&mut conn, "a fact", 2, &[]);
    assert!(store_relation(&conn, &m, "uses", &e).is_err());
    assert!(
        store_relation(&conn, &m, "about", &e).is_err(),
        "about goes through the writer"
    );
    let spec = RelationSpec {
        subject_id: e.clone(),
        predicate: "uses".into(),
        object_id: m.clone(),
    };
    let err = store_relations(&mut conn, &[about(&m, &e), spec], &vis()).unwrap_err();
    assert!(err.to_string().starts_with("relations[1]"), "{err}");
    assert!(
        effective_links(&conn, &m, &vis()).unwrap().is_empty(),
        "batch rolled back"
    );
}

/// Replicate `a`'s memories to `b` with no relations, so pair ops can arrive in any order.
fn two_machines() -> (tempfile::TempDir, Connection, Connection, String, String) {
    let dir = tempfile::tempdir().unwrap();
    let mut a = test_db();
    let mut b = test_db();
    let e = entity(&mut a, "Shared Entity", 1, None);
    let m = fact(&mut a, "shared fact", 2, &[]);
    run_sync(&mut a, dir.path(), &mut embed).unwrap();
    run_sync(&mut b, dir.path(), &mut embed).unwrap();
    (dir, a, b, e, m)
}

#[test]
fn equal_links_on_two_machines_are_equal_rows() {
    let (dir, mut a, mut b, e, m) = two_machines();
    store_relations(&mut a, &[about(&m, &e)], &vis()).unwrap();
    store_relations(&mut b, &[about(&m, &e)], &vis()).unwrap();
    for _ in 0..2 {
        run_sync(&mut a, dir.path(), &mut embed).unwrap();
        run_sync(&mut b, dir.path(), &mut embed).unwrap();
    }
    assert_eq!(relations(&a), relations(&b));
    assert_eq!(relations(&a).len(), 1);
}

#[test]
fn a_rejection_wins_in_both_delivery_orders() {
    for delete_first in [true, false] {
        let (dir, mut a, mut b, e, m) = two_machines();
        if delete_first {
            // b rejects before it ever sees a's link.
            delete_relations(&mut b, &[pair(&m, &e)], &vis()).unwrap();
            run_sync(&mut b, dir.path(), &mut embed).unwrap();
            store_relations(&mut a, &[about(&m, &e)], &vis()).unwrap();
        } else {
            store_relations(&mut a, &[about(&m, &e)], &vis()).unwrap();
            run_sync(&mut a, dir.path(), &mut embed).unwrap();
            run_sync(&mut b, dir.path(), &mut embed).unwrap();
            delete_relations(&mut b, &[pair(&m, &e)], &vis()).unwrap();
        }
        for _ in 0..2 {
            run_sync(&mut a, dir.path(), &mut embed).unwrap();
            run_sync(&mut b, dir.path(), &mut embed).unwrap();
        }
        for c in [&a, &b] {
            assert!(
                effective_links(c, &m, &vis()).unwrap().is_empty(),
                "delete_first={delete_first}"
            );
        }
    }
}

#[test]
fn a_stale_link_to_an_older_version_stays_rejected() {
    // a links m to e1; b, which has e1 superseded by e2, rejects m→e2 first.
    let (dir, mut a, mut b, e1, m) = two_machines();
    let e2 = entity(&mut b, "Shared Entity", 5, Some(&e1));
    delete_relations(&mut b, &[pair(&m, &e2)], &vis()).unwrap();
    store_relations(&mut a, &[about(&m, &e1)], &vis()).unwrap();
    for _ in 0..2 {
        run_sync(&mut a, dir.path(), &mut embed).unwrap();
        run_sync(&mut b, dir.path(), &mut embed).unwrap();
    }
    for c in [&a, &b] {
        assert!(effective_links(c, &m, &vis()).unwrap().is_empty());
        assert!(
            linked_subjects(c, std::slice::from_ref(&e2))
                .unwrap()
                .is_empty()
        );
    }
}

#[test]
fn replay_accepts_about_from_any_memory_and_keeps_structural_rules() {
    let (dir, mut a, mut b, e, m) = two_machines();
    store_relations(&mut a, &[about(&m, &e)], &vis()).unwrap();
    // A superseded subject still replays: replay permits historical endpoints.
    let mut new = NewMemory::new(
        "shared fact v2",
        MemoryType::Semantic,
        Scope::Global,
        Some("g"),
        1.0,
        None,
    );
    new.supersedes = Some(&m);
    store_new_memory(&mut a, &new, &test_embedding(7), Some(0.92)).unwrap();
    run_sync(&mut a, dir.path(), &mut embed).unwrap();
    run_sync(&mut b, dir.path(), &mut embed).unwrap();
    assert_eq!(relations(&a), relations(&b));
}

#[test]
fn an_imported_link_with_a_missing_endpoint_is_published_once_and_applied_later() {
    use loci::cli::export::ExportData;
    use loci::cli::import::import_data;
    let dir = tempfile::tempdir().unwrap();
    let mut src = test_db();
    let e = entity(&mut src, "Imported Entity", 1, None);
    let m = fact(&mut src, "imported fact", 2, &[&e]);
    let full = loci::cli::export::collect_export(&src).unwrap();
    // First import: the relation only, so both endpoints are missing.
    let rel_only = ExportData {
        memories: vec![],
        relations: full.relations.clone(),
    };
    let mut a = test_db();
    let s = import_data(&mut a, &rel_only, &mut |t| embed(t)).unwrap();
    assert_eq!(s.relations_deferred, 1);
    // Second import brings the memories; sync applies the deferred link.
    let mems_only = ExportData {
        memories: full.memories.clone(),
        relations: vec![],
    };
    import_data(&mut a, &mems_only, &mut |t| embed(t)).unwrap();
    run_sync(&mut a, dir.path(), &mut embed).unwrap();
    assert_eq!(effective_links(&a, &m, &vis()).unwrap().len(), 1);
    let puts: i64 = a
        .query_row(
            "SELECT COUNT(*) FROM op_log WHERE kind = 'relation.put'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(puts, 1, "one outbound intent, no echo");
    // A second machine gets it through sync.
    let mut b = test_db();
    for _ in 0..2 {
        run_sync(&mut b, dir.path(), &mut embed).unwrap();
        run_sync(&mut a, dir.path(), &mut embed).unwrap();
    }
    assert_eq!(effective_links(&b, &m, &vis()).unwrap().len(), 1);
    assert_eq!(relations(&a), relations(&b));
}

fn search_filter(about: Option<Vec<String>>) -> loci::memory::search::SearchFilter {
    loci::memory::search::SearchFilter {
        memory_type: None,
        scope: None,
        group: "g".into(),
        min_confidence: 0.0,
        include_superseded: false,
        expand_relations: false,
        meta: Default::default(),
        visibility: Some(vis()),
        about,
    }
}

#[test]
fn pull_restricts_every_channel_to_the_linked_set() {
    use loci::memory::search::{SearchConfig, linked_set, recall_by_query};
    let mut conn = test_db();
    let e = entity(&mut conn, "Scene Classifier", 1, None);
    let other = entity(&mut conn, "Text Filter", 2, None);
    let linked = fact(&mut conn, "threshold tuning for the classifier", 3, &[&e]);
    // Same words, same vector, alias tag: matches every channel, but not linked to e.
    let meta = json!({"tags": ["threshold"]});
    let new = NewMemory::new(
        "threshold tuning notes",
        MemoryType::Semantic,
        Scope::Global,
        Some("g"),
        1.0,
        Some(&meta),
    );
    let unlinked = store_with_links(
        &mut conn,
        &new,
        &test_embedding(3),
        None,
        std::slice::from_ref(&other),
        &vis(),
    )
    .unwrap()
    .0
    .id;
    let ids = linked_set(&conn, &["scene classifier".into()], &vis(), false).unwrap();
    assert_eq!(ids, vec![linked.clone()]);
    let config = SearchConfig {
        min_similarity: 0.0,
        ..Default::default()
    };
    for (q, emb) in [("threshold", test_embedding(3)), ("", Vec::new())] {
        let mut c = config.clone();
        if emb.is_empty() {
            c.mode = loci::memory::search::RetrievalMode::Lexical;
        }
        let r = recall_by_query(&conn, &emb, q, &search_filter(Some(ids.clone())), &c).unwrap();
        let got: Vec<&str> = r.results.iter().map(|x| x.id.as_str()).collect();
        assert_eq!(got, vec![linked.as_str()], "query {q:?}");
    }
    // Without about, both come back.
    let r = recall_by_query(
        &conn,
        &test_embedding(3),
        "threshold",
        &search_filter(None),
        &config,
    )
    .unwrap();
    assert!(r.results.iter().any(|x| x.id == unlinked));
}

#[test]
fn pull_with_an_unknown_handle_fails() {
    let conn = test_db();
    let err = loci::memory::search::linked_set(&conn, &["nothing".into()], &vis(), false)
        .unwrap_err()
        .to_string();
    assert!(
        !err.contains("store it as an entity"),
        "a read never asks for one: {err}"
    );
    assert!(loci::memory::search::linked_set(&conn, &[], &vis(), false).is_err());
}

#[test]
fn list_memories_about_pages_the_linked_set() {
    use loci::memory::list::{ListFilter, list_memories};
    let mut conn = test_db();
    let e = entity(&mut conn, "Lister", 1, None);
    let a = fact(&mut conn, "lister fact one", 2, &[&e]);
    let b = fact(&mut conn, "lister fact two", 3, &[&e]);
    let _c = fact(&mut conn, "unrelated fact", 4, &[]);
    let filter = ListFilter {
        group: "g".into(),
        about: Some(vec!["lister".into()]),
        ..Default::default()
    };
    let p1 = list_memories(&conn, &filter, 1, None).unwrap();
    let p2 = list_memories(&conn, &filter, 1, p1.next_cursor.as_deref()).unwrap();
    let mut got: Vec<String> = p1
        .items
        .iter()
        .chain(&p2.items)
        .map(|i| i.id.clone())
        .collect();
    got.sort();
    let mut want = vec![a, b];
    want.sort();
    assert_eq!(got, want);
    assert!(p2.next_cursor.is_none());
}

#[test]
fn expansion_under_about_stays_inside_the_linked_set_and_reads_write_nothing() {
    use loci::memory::search::{SearchConfig, linked_set, recall_by_query};
    let mut conn = test_db();
    let hub = entity(&mut conn, "Hub Service", 1, None);
    let inside = entity(&mut conn, "Inside Service", 2, None);
    let outside = entity(&mut conn, "Outside Service", 3, None);
    store_relation(&conn, &hub, "uses", &inside).unwrap();
    store_relation(&conn, &hub, "uses", &outside).unwrap();
    // The hub and `inside` are linked to the topic; `outside` is not.
    let topic = entity(&mut conn, "Topic", 4, None);
    store_relations(
        &mut conn,
        &[about(&hub, &topic), about(&inside, &topic)],
        &vis(),
    )
    .unwrap();
    let ids = linked_set(&conn, &["topic".into()], &vis(), false).unwrap();
    let mut f = search_filter(Some(ids));
    f.expand_relations = true;
    let ops_before: i64 = conn
        .query_row("SELECT COUNT(*) FROM op_log", [], |r| r.get(0))
        .unwrap();
    let access = |c: &Connection, id: &str| -> i64 {
        c.query_row(
            "SELECT access_count FROM memories WHERE id = ?1",
            [id],
            |r| r.get(0),
        )
        .unwrap()
    };
    let config = SearchConfig {
        min_similarity: 0.0,
        max_results: 1,
        ..Default::default()
    };
    let r = recall_by_query(&conn, &test_embedding(1), "hub", &f, &config).unwrap();
    assert_eq!(r.results.len(), 1, "max_results holds with expansion");
    let config = SearchConfig {
        min_similarity: 0.0,
        max_results: 10,
        ..Default::default()
    };
    let r = recall_by_query(&conn, &test_embedding(1), "hub", &f, &config).unwrap();
    let got: Vec<&str> = r.results.iter().map(|x| x.id.as_str()).collect();
    assert!(
        got.contains(&inside.as_str()) && !got.contains(&outside.as_str()),
        "{got:?}"
    );
    let ops_after: i64 = conn
        .query_row("SELECT COUNT(*) FROM op_log", [], |r| r.get(0))
        .unwrap();
    assert_eq!(ops_before, ops_after, "no read emits an op");
    assert_eq!(access(&conn, &outside), 0, "only returned rows are touched");
    assert_eq!(access(&conn, &topic), 0);
}

#[test]
fn the_linked_set_cap_counts_effective_memories() {
    let mut conn = test_db();
    let e = entity(&mut conn, "Big Hub", 1, None);
    let created: String = conn
        .query_row("SELECT created_at FROM memories WHERE id = ?1", [&e], |r| {
            r.get(0)
        })
        .unwrap();
    let tx = conn.transaction().unwrap();
    for i in 0..5001 {
        let id = format!("01900000-0000-7000-8000-{i:012}");
        tx.execute(
            "INSERT INTO memories (id, type, content, scope, source_group, created_at, updated_at) \
             VALUES (?1, 'semantic', 'bulk', 'global', 'g', ?2, ?2)",
            rusqlite::params![id, created],
        )
        .unwrap();
        tx.execute(
            "INSERT INTO entity_relations (id, subject_id, predicate, object_id, created_at) \
             VALUES (?1, ?2, 'about', ?3, ?4)",
            rusqlite::params![about_id(&id, &e), id, e, created],
        )
        .unwrap();
    }
    tx.commit().unwrap();
    let err = loci::memory::search::linked_set(&conn, std::slice::from_ref(&e), &vis(), false)
        .unwrap_err();
    assert!(err.to_string().contains("more than 5000"), "{err}");
    // One rejected pair brings it under the cap.
    let first = "01900000-0000-7000-8000-000000000000".to_string();
    delete_relations(&mut conn, &[pair(&first, &e)], &vis()).unwrap();
    let ids = loci::memory::search::linked_set(&conn, &[e], &vis(), false).unwrap();
    assert_eq!(ids.len(), 5000);
}
