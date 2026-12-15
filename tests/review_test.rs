//! `memory_review` queues: fixes remove their items. All content is synthetic.

mod helpers;

use helpers::{test_db, test_embedding};
use loci::memory::relations::{
    DeleteTarget, RelationSpec, delete_relations, store_relation, store_relations,
};
use loci::memory::review::{ReviewConfig, page, queue_items, summary};
use loci::memory::store::{NewMemory, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use loci::memory::visibility::Visibility;
use rusqlite::Connection;
use serde_json::json;

fn vis() -> Visibility {
    Visibility::wall("g")
}

fn cfg() -> ReviewConfig {
    ReviewConfig::default()
}

fn store(
    conn: &mut Connection,
    t: MemoryType,
    text: &str,
    meta: Option<serde_json::Value>,
    seed: u8,
    sup: Option<&str>,
) -> String {
    let mut new = NewMemory::new(text, t, Scope::Global, Some("g"), 1.0, meta.as_ref());
    new.supersedes = sup;
    store_new_memory(conn, &new, &test_embedding(seed), Some(0.92))
        .unwrap()
        .id
}

fn kinds(conn: &Connection, q: &str) -> Vec<(&'static str, String)> {
    queue_items(conn, q, &vis(), &cfg())
        .unwrap()
        .into_iter()
        .map(|i| (i.kind, i.id))
        .collect()
}

#[test]
fn naming_an_entity_clears_its_structure_errors() {
    let mut conn = test_db();
    let e = store(
        &mut conn,
        MemoryType::Entity,
        "the collector service",
        None,
        1,
        None,
    );
    let k = kinds(&conn, "structure");
    assert!(k.contains(&("unnamed_entity", e.clone())));
    assert!(k.contains(&("missing_kind", e.clone())));
    let meta = json!({"name": "Collector", "kind": "service"});
    let e2 = store(
        &mut conn,
        MemoryType::Entity,
        "the collector service",
        Some(meta),
        2,
        Some(&e),
    );
    let k = kinds(&conn, "structure");
    assert!(
        !k.iter().any(|(_, id)| *id == e),
        "the superseded entity left the queue"
    );
    assert_eq!(
        k,
        vec![("service_without_owner", e2)],
        "only the warning is left"
    );
    assert!(summary(&conn, &vis(), &cfg()).unwrap().structure_clean);
}

#[test]
fn a_stale_edge_suggests_its_replacement_and_create_before_delete_resumes() {
    let mut conn = test_db();
    let n = |name: &str, kind: &str| Some(json!({"name": name, "kind": kind}));
    let org = store(
        &mut conn,
        MemoryType::Entity,
        "org",
        n("Org", "org"),
        1,
        None,
    );
    let svc = store(
        &mut conn,
        MemoryType::Entity,
        "svc",
        n("Svc", "service"),
        2,
        None,
    );
    let svc2 = store(
        &mut conn,
        MemoryType::Entity,
        "svc v2",
        n("Svc", "service"),
        3,
        Some(&svc),
    );
    // An edge on the replaced version (a supersession carries its edges, so this is one
    // that arrived late, e.g. from a replica or an older binary).
    let edge = store_relation(&conn, &org, "owns_service", &svc)
        .unwrap()
        .id;
    let items = queue_items(&conn, "structure", &vis(), &cfg()).unwrap();
    let stale = items.iter().find(|i| i.kind == "stale_edge").unwrap();
    assert_eq!(stale.id, edge);
    assert_eq!(stale.details["suggested"]["object_id"], svc2);
    assert_eq!(stale.details["replacement_exists"], false);
    // Interrupted after creating the replacement: the item now says "only delete".
    store_relation(&conn, &org, "owns_service", &svc2).unwrap();
    let items = queue_items(&conn, "structure", &vis(), &cfg()).unwrap();
    let stale = items.iter().find(|i| i.kind == "stale_edge").unwrap();
    assert_eq!(stale.details["replacement_exists"], true);
    delete_relations(&mut conn, &[DeleteTarget::Id(edge)], &vis()).unwrap();
    assert!(kinds(&conn, "structure").is_empty());
}

#[test]
fn owners_are_separate_from_memberships() {
    let mut conn = test_db();
    let n = |name: &str, kind: &str| Some(json!({"name": name, "kind": kind}));
    let gs = store(
        &mut conn,
        MemoryType::Entity,
        "gs",
        n("Game Safety", "org"),
        1,
        None,
    );
    let asf = store(
        &mut conn,
        MemoryType::Entity,
        "as",
        n("Asset Safety", "org"),
        2,
        None,
    );
    let cs = store(
        &mut conn,
        MemoryType::Entity,
        "cs",
        n("Creator Safety", "org"),
        3,
        None,
    );
    let repo = store(
        &mut conn,
        MemoryType::Entity,
        "repo",
        n("content-safety-skills", "repo"),
        4,
        None,
    );
    let svc = store(
        &mut conn,
        MemoryType::Entity,
        "svc",
        n("Proxy", "service"),
        5,
        None,
    );
    // Memberships are placement, not ownership: a service in a repo and an org is fine.
    store_relation(&conn, &repo, "part_of", &cs).unwrap();
    store_relation(&conn, &svc, "part_of", &repo).unwrap();
    store_relation(&conn, &svc, "owned_by", &gs).unwrap();
    // A shared repo with two maintainers is a warning.
    store_relation(&conn, &gs, "owns", &repo).unwrap();
    store_relation(&conn, &asf, "owns", &repo).unwrap();
    let items = queue_items(&conn, "structure", &vis(), &cfg()).unwrap();
    let k: Vec<(&str, &str, &str)> = items
        .iter()
        .map(|i| (i.kind, i.severity, i.id.as_str()))
        .collect();
    assert_eq!(
        k,
        vec![("several_owners", "warning", repo.as_str())],
        "{k:?}"
    );
    assert!(summary(&conn, &vis(), &cfg()).unwrap().structure_clean);
}

#[test]
fn owner_and_membership_cycles_are_errors() {
    let n = |name: &str| Some(json!({"name": name, "kind": "org"}));
    let mut conn = test_db();
    let a = store(&mut conn, MemoryType::Entity, "a", n("A"), 1, None);
    let b = store(&mut conn, MemoryType::Entity, "b", n("B"), 2, None);
    store_relation(&conn, &a, "owns", &b).unwrap();
    store_relation(&conn, &a, "owned_by", &b).unwrap();
    assert!(
        kinds(&conn, "structure")
            .iter()
            .any(|(k, _)| *k == "owner_cycle")
    );
    let mut conn = test_db();
    let a = store(&mut conn, MemoryType::Entity, "a", n("A"), 1, None);
    let b = store(&mut conn, MemoryType::Entity, "b", n("B"), 2, None);
    store_relation(&conn, &a, "part_of", &b).unwrap();
    store_relation(&conn, &b, "part_of", &a).unwrap();
    assert!(
        kinds(&conn, "structure")
            .iter()
            .any(|(k, _)| *k == "membership_cycle")
    );
}

#[test]
fn duplicate_names_page_across_a_boundary_without_loss() {
    let mut conn = test_db();
    let aliases: Vec<String> = (0..60)
        .map(|i| format!("shared alias {i:02} {}", "x".repeat(200)))
        .collect();
    let m1 = json!({"name": "One", "kind": "org", "aliases": aliases});
    let m2 = json!({"name": "Two", "kind": "org"});
    store(&mut conn, MemoryType::Entity, "one", Some(m1), 1, None);
    let two = store(&mut conn, MemoryType::Entity, "two", Some(m2), 2, None);
    // A replacement of Two takes all of One's aliases: 60 duplicate names.
    let m3 = json!({"name": "Two", "kind": "org"});
    let _ = (two, m3);
    // Write the colliding aliases directly; the store path refuses collisions.
    conn.execute(
        "UPDATE memories SET metadata = json_set(metadata, '$.aliases', json(?1)) WHERE content = 'two'",
        [serde_json::to_string(&(0..60).map(|i| format!("shared alias {i:02} {}", "x".repeat(200))).collect::<Vec<_>>()).unwrap()],
    )
    .unwrap();
    let mut seen = 0;
    let mut cursor = None;
    loop {
        let p = page(&conn, "structure", cursor.as_deref(), &vis(), &cfg()).unwrap();
        assert!(serde_json::to_string(&p).unwrap().len() <= 16 * 1024);
        seen += p
            .items
            .iter()
            .filter(|i| i.kind == "duplicate_name")
            .count();
        match p.next_cursor {
            Some(c) => cursor = Some(c),
            None => break,
        }
    }
    assert_eq!(seen, 60);
}

#[test]
fn a_lone_oversized_item_shrinks_to_a_pointer() {
    let mut conn = test_db();
    let long = "n".repeat(20_000);
    let m1 = json!({"name": long, "kind": "org"});
    store(
        &mut conn,
        MemoryType::Entity,
        "one",
        Some(m1.clone()),
        1,
        None,
    );
    conn.execute(
        "INSERT INTO memories (id, type, content, scope, source_group, created_at, updated_at, metadata) \
         VALUES ('01900000-0000-7000-8000-0000000000ff', 'entity', 'dup', 'global', 'g', \
                 '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', ?1)",
        [m1.to_string()],
    )
    .unwrap();
    let p = page(&conn, "structure", None, &vis(), &cfg()).unwrap();
    assert!(serde_json::to_string(&p).unwrap().len() <= 16 * 1024);
    assert!(!p.items.is_empty());
}

#[test]
fn queues_never_name_another_isolated_groups_entities() {
    let mut conn = test_db();
    let iso = Visibility::new(
        "g",
        loci::memory::visibility::Mode::Wall,
        &["diary".to_string()],
    );
    let meta = json!({"name": "Secret Plan", "kind": "other"});
    let new = NewMemory::new(
        "secret",
        MemoryType::Entity,
        Scope::Global,
        Some("diary"),
        1.0,
        Some(&meta),
    );
    store_new_memory(&mut conn, &new, &test_embedding(1), Some(0.92)).unwrap();
    store(
        &mut conn,
        MemoryType::Semantic,
        "the secret plan matters",
        None,
        2,
        None,
    );
    let items = queue_items(&conn, "unlinked", &iso, &cfg()).unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].details["suggested_about"], json!([]));
}

#[test]
fn linking_or_rejecting_clears_unlinked_mentions_and_orphans() {
    let mut conn = test_db();
    let n = |name: &str| Some(json!({"name": name, "kind": "service"}));
    let a = store(
        &mut conn,
        MemoryType::Entity,
        "a",
        n("Alpha Service"),
        1,
        None,
    );
    let b = store(
        &mut conn,
        MemoryType::Entity,
        "b",
        n("Beta Service"),
        2,
        None,
    );
    let m = store(
        &mut conn,
        MemoryType::Semantic,
        "alpha service calls beta service",
        None,
        3,
        None,
    );
    let items = queue_items(&conn, "unlinked", &vis(), &cfg()).unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(
        items[0].details["suggested_about"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    let about = |s: &str, o: &str| RelationSpec {
        subject_id: s.into(),
        predicate: "about".into(),
        object_id: o.into(),
    };
    store_relations(&mut conn, &[about(&m, &a)], &vis()).unwrap();
    assert!(kinds(&conn, "unlinked").is_empty());
    // One item per mentioned entity, listing the memories that name it.
    let items = queue_items(&conn, "mentions", &vis(), &cfg()).unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].kind, "unlinked_mention");
    assert_eq!(items[0].id, b);
    assert_eq!(items[0].details["memories"], 1);
    assert_eq!(items[0].details["listed"][0]["id"], json!(m));
    // Rejecting the mention clears it too.
    delete_relations(
        &mut conn,
        &[DeleteTarget::Pair {
            subject_id: m.clone(),
            object_id: b.clone(),
        }],
        &vis(),
    )
    .unwrap();
    assert!(kinds(&conn, "mentions").is_empty());
    // Supersede twice: the orphan points at the terminal successor.
    let m2 = store(
        &mut conn,
        MemoryType::Semantic,
        "alpha v2",
        None,
        4,
        Some(&m),
    );
    let m3 = store(
        &mut conn,
        MemoryType::Semantic,
        "alpha v3",
        None,
        5,
        Some(&m2),
    );
    // Supersessions carry the link: nothing is orphaned.
    assert!(kinds(&conn, "orphaned").is_empty());
    assert_eq!(
        loci::memory::about::effective_links(&conn, &m3, &vis()).unwrap()[0].entity,
        a
    );
    // A successor without the link (written by an older binary): the orphan points at
    // the terminal successor.
    conn.execute(
        "DELETE FROM entity_relations WHERE subject_id IN (?1, ?2) AND predicate = 'about'",
        rusqlite::params![m2, m3],
    )
    .unwrap();
    let items = queue_items(&conn, "orphaned", &vis(), &cfg()).unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].details["successor"], m3);
    // Rejecting on the successor clears it, and stays cleared.
    delete_relations(
        &mut conn,
        &[DeleteTarget::Pair {
            subject_id: m3.clone(),
            object_id: a.clone(),
        }],
        &vis(),
    )
    .unwrap();
    assert!(kinds(&conn, "orphaned").is_empty());
    assert!(kinds(&conn, "orphaned").is_empty());
}

#[test]
fn pages_are_bounded_and_cursors_are_bound_to_queue_and_policy() {
    let mut conn = test_db();
    for i in 0..60u8 {
        store(
            &mut conn,
            MemoryType::Semantic,
            &format!("{} unlinked fact {i}", "x".repeat(600)),
            None,
            i,
            None,
        );
    }
    let mut seen = 0;
    let mut cursor = None;
    loop {
        let p = page(&conn, "unlinked", cursor.as_deref(), &vis(), &cfg()).unwrap();
        assert!(serde_json::to_string(&p).unwrap().len() <= 16 * 1024 + 512);
        seen += p.items.len();
        match p.next_cursor {
            Some(c) => {
                assert!(page(&conn, "structure", Some(&c), &vis(), &cfg()).is_err());
                assert!(
                    page(
                        &conn,
                        "unlinked",
                        Some(&c),
                        &Visibility::wall("other"),
                        &cfg()
                    )
                    .is_err()
                );
                cursor = Some(c);
            }
            None => break,
        }
    }
    assert_eq!(seen, 60);
}

#[test]
fn cycles_are_found_through_nodes_with_several_owners() {
    let n = |name: &str| Some(json!({"name": name, "kind": "org"}));
    for pred in ["owned_by", "part_of"] {
        let mut conn = test_db();
        let a = store(&mut conn, MemoryType::Entity, "a", n("A"), 1, None);
        let b = store(&mut conn, MemoryType::Entity, "b", n("B"), 2, None);
        let c = store(&mut conn, MemoryType::Entity, "c", n("C"), 3, None);
        store_relation(&conn, &a, pred, &b).unwrap();
        store_relation(&conn, &a, pred, &c).unwrap();
        store_relation(&conn, &b, pred, &a).unwrap();
        let k = kinds(&conn, "structure");
        let want = if pred == "owned_by" {
            "owner_cycle"
        } else {
            "membership_cycle"
        };
        assert!(k.iter().any(|(x, _)| *x == want), "{pred}: {k:?}");
        assert!(!summary(&conn, &vis(), &cfg()).unwrap().structure_clean);
    }
}

#[test]
fn an_oversized_duplicate_still_points_at_an_inspectable_memory() {
    let mut conn = test_db();
    let long = "n".repeat(20_000);
    let meta = json!({"name": long, "kind": "org"});
    store(
        &mut conn,
        MemoryType::Entity,
        "one",
        Some(meta.clone()),
        1,
        None,
    );
    conn.execute(
        "INSERT INTO memories (id, type, content, scope, source_group, created_at, updated_at, metadata) \
         VALUES ('01900000-0000-7000-8000-0000000000ff', 'entity', 'dup', 'global', 'g', \
                 '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', ?1)",
        [meta.to_string()],
    )
    .unwrap();
    let mut cursor = None;
    loop {
        let p = page(&conn, "structure", cursor.as_deref(), &vis(), &cfg()).unwrap();
        for i in &p.items {
            loci::memory::search::inspect_memory(&conn, &i.id, false, false, Default::default())
                .unwrap_or_else(|e| panic!("{} {}: {e}", i.kind, i.id));
            if i.kind == "duplicate_name" {
                assert_eq!(
                    i.details["entities"].as_array().unwrap().len(),
                    2,
                    "{}",
                    i.details
                );
            }
        }
        match p.next_cursor {
            Some(c) => cursor = Some(c),
            None => break,
        }
    }
}

#[test]
fn mentions_never_name_an_excluded_linked_entity() {
    let mut conn = test_db();
    let iso = Visibility::new(
        "g",
        loci::memory::visibility::Mode::Wall,
        &["diary".to_string()],
    );
    let meta = json!({"name": "Diary Thing", "kind": "other"});
    let new = NewMemory::new(
        "diary thing",
        MemoryType::Entity,
        Scope::Global,
        Some("diary"),
        1.0,
        Some(&meta),
    );
    let d = store_new_memory(&mut conn, &new, &test_embedding(1), Some(0.92))
        .unwrap()
        .id;
    let public = store(
        &mut conn,
        MemoryType::Entity,
        "pub",
        Some(json!({"name": "Public Service", "kind": "service"})),
        2,
        None,
    );
    let _ = public;
    let m = store(
        &mut conn,
        MemoryType::Semantic,
        "the public service and more",
        None,
        3,
        None,
    );
    store_relations(
        &mut conn,
        &[RelationSpec {
            subject_id: m,
            predicate: "about".into(),
            object_id: d.clone(),
        }],
        &Visibility::wall("g"),
    )
    .unwrap();
    let all = serde_json::to_string(&queue_items(&conn, "mentions", &iso, &cfg()).unwrap())
        .unwrap()
        + &serde_json::to_string(&queue_items(&conn, "unlinked", &iso, &cfg()).unwrap()).unwrap();
    assert!(!all.contains(&d), "{all}");
}

#[test]
fn a_policy_too_large_for_a_page_is_an_error_not_an_overflow() {
    let conn = test_db();
    let huge = Visibility::new(
        "g",
        loci::memory::visibility::Mode::Rank,
        &["x".repeat(20_000)],
    );
    assert!(page(&conn, "structure", None, &huge, &cfg()).is_err());
}

#[test]
fn a_large_cycle_pages_and_the_queue_continues_past_it() {
    let mut conn = test_db();
    let ids: Vec<String> = (0..230)
        .map(|i| {
            let meta = json!({"name": format!("Ring {i}"), "kind": "org"});
            let new = NewMemory::new(
                "ring",
                MemoryType::Entity,
                Scope::Global,
                Some("g"),
                1.0,
                Some(&meta),
            );
            store_new_memory(&mut conn, &new, &test_embedding((i % 250) as u8), None)
                .unwrap()
                .id
        })
        .collect();
    for i in 0..ids.len() {
        store_relation(&conn, &ids[i], "part_of", &ids[(i + 1) % ids.len()]).unwrap();
    }
    let solo = store(
        &mut conn,
        MemoryType::Entity,
        "solo",
        Some(json!({"name": "Solo", "kind": "org"})),
        251,
        None,
    );
    store_relation(&conn, &solo, "part_of", &solo).unwrap();
    let mut cycles = 0;
    let mut cursor = None;
    loop {
        let p = page(&conn, "structure", cursor.as_deref(), &vis(), &cfg()).unwrap();
        assert!(serde_json::to_string(&p).unwrap().len() <= 16 * 1024);
        for i in &p.items {
            loci::memory::search::inspect_memory(&conn, &i.id, false, false, Default::default())
                .unwrap();
            cycles += usize::from(i.kind == "membership_cycle");
        }
        match p.next_cursor {
            Some(c) => cursor = Some(c),
            None => break,
        }
    }
    assert_eq!(cycles, 2);
}
