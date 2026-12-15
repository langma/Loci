//! F1: a supersession carries the replaced memory's structural edges and `about` links to
//! the new head, in `store_memory` and in `consolidate_memories` with `supersede_sources`.
//! All content is synthetic.

mod helpers;

use helpers::{test_db, test_embedding};
use loci::memory::about::effective_links;
use loci::memory::consolidate::{ConsolidateRequest, consolidate};
use loci::memory::relations::{Carried, DeleteTarget, delete_relations, store_relation};
use loci::memory::review::{ReviewConfig, queue_items};
use loci::memory::store::{NewMemory, StoreMemoryResult, store_new_memory, store_with_links};
use loci::memory::types::{MemoryType, Scope};
use loci::memory::visibility::Visibility;
use loci::sync::run_sync;
use rusqlite::Connection;
use serde_json::json;

fn vis() -> Visibility {
    Visibility::wall("g")
}

fn entity(conn: &mut Connection, name: &str, seed: u8, sup: Option<&str>) -> StoreMemoryResult {
    let meta = json!({"name": name, "kind": "service"});
    let content = format!("{name} entity, seed {seed}");
    let mut new = NewMemory::new(
        &content,
        MemoryType::Entity,
        Scope::Global,
        Some("g"),
        1.0,
        Some(&meta),
    );
    new.supersedes = sup;
    store_new_memory(conn, &new, &test_embedding(seed), Some(0.92)).unwrap()
}

fn fact(
    conn: &mut Connection,
    text: &str,
    seed: u8,
    about: &[&str],
    sup: Option<&str>,
) -> StoreMemoryResult {
    let mut new = NewMemory::new(
        text,
        MemoryType::Semantic,
        Scope::Global,
        Some("g"),
        1.0,
        None,
    );
    new.supersedes = sup;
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
}

fn linked(conn: &Connection, id: &str) -> Vec<String> {
    let mut v: Vec<String> = effective_links(conn, id, &vis())
        .unwrap()
        .into_iter()
        .map(|l| l.entity)
        .collect();
    v.sort();
    v
}

fn sorted(ids: &[&str]) -> Vec<String> {
    let mut v: Vec<String> = ids.iter().map(|s| s.to_string()).collect();
    v.sort();
    v
}

fn queue(conn: &Connection, q: &str) -> Vec<&'static str> {
    queue_items(conn, q, &vis(), &ReviewConfig::default())
        .unwrap()
        .into_iter()
        .map(|i| i.kind)
        .collect()
}

fn stale_edges(conn: &Connection) -> usize {
    queue(conn, "structure")
        .into_iter()
        .filter(|k| *k == "stale_edge")
        .count()
}

fn edges(conn: &Connection) -> Vec<(String, String, String)> {
    conn.prepare(
        "SELECT subject_id, predicate, object_id FROM entity_relations \
         WHERE predicate <> 'about' ORDER BY 1, 2, 3",
    )
    .unwrap()
    .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
    .unwrap()
    .collect::<Result<_, _>>()
    .unwrap()
}

fn embed(text: &str) -> anyhow::Result<Vec<f32>> {
    let seed = text
        .bytes()
        .fold(0u32, |a, b| a.wrapping_mul(31).wrapping_add(u32::from(b)));
    Ok(test_embedding((seed % 251) as u8))
}

#[test]
fn entity_supersede_moves_edges_and_keeps_incoming_links() {
    let mut conn = test_db();
    let a = entity(&mut conn, "Alpha Org", 1, None).id;
    let b = entity(&mut conn, "Beta Service", 2, None).id;
    store_relation(&conn, &a, "owns", &b).unwrap();
    let f = fact(&mut conn, "alpha org runs beta", 3, &[&a], None).id;

    let a2 = entity(&mut conn, "Alpha Org", 4, Some(&a));
    assert_eq!(a2.carried, Some(Carried { edges: 1, links: 0 }));
    assert_eq!(
        edges(&conn),
        vec![(a2.id.clone(), "owns".into(), b.clone())]
    );
    assert_eq!(stale_edges(&conn), 0);
    assert_eq!(linked(&conn, &f), vec![a2.id.clone()]);
    let json = serde_json::to_value(&a2).unwrap();
    assert_eq!(json["carried"], json!({"edges": 1, "links": 0}));
}

#[test]
fn fact_supersede_carries_about_links() {
    let mut conn = test_db();
    let x = entity(&mut conn, "Xray Service", 1, None).id;
    let y = entity(&mut conn, "Yankee Service", 2, None).id;
    let v1 = fact(&mut conn, "xray calls yankee", 3, &[&x, &y], None).id;
    let v2 = fact(&mut conn, "xray calls yankee, v2", 4, &[], Some(&v1));
    assert_eq!(v2.carried, Some(Carried { edges: 0, links: 2 }));
    assert_eq!(linked(&conn, &v2.id), sorted(&[&x, &y]));
    assert!(queue(&conn, "orphaned").is_empty());
}

#[test]
fn explicit_about_is_unioned_with_the_carried_set() {
    let mut conn = test_db();
    let x = entity(&mut conn, "Xray Service", 1, None).id;
    let y = entity(&mut conn, "Yankee Service", 2, None).id;
    let z = entity(&mut conn, "Zulu Service", 5, None).id;
    let v1 = fact(&mut conn, "xray calls yankee", 3, &[&x, &y], None).id;
    let v2 = fact(
        &mut conn,
        "xray calls yankee and zulu",
        4,
        &[&z, &x],
        Some(&v1),
    )
    .id;
    assert_eq!(linked(&conn, &v2), sorted(&[&x, &y, &z]));
}

#[test]
fn plain_store_reports_no_carry() {
    let mut conn = test_db();
    let r = fact(&mut conn, "a lone fact", 1, &[], None);
    assert_eq!(r.carried, None);
    assert!(serde_json::to_value(&r).unwrap().get("carried").is_none());
}

#[test]
fn a_rejected_pair_is_not_resurrected() {
    let mut conn = test_db();
    let x = entity(&mut conn, "Xray Service", 1, None).id;
    let y = entity(&mut conn, "Yankee Service", 2, None).id;
    let v1 = fact(&mut conn, "xray calls yankee", 3, &[&x, &y], None).id;
    delete_relations(
        &mut conn,
        &[DeleteTarget::Pair {
            subject_id: v1.clone(),
            object_id: x.clone(),
        }],
        &vis(),
    )
    .unwrap();
    let v2 = fact(&mut conn, "xray calls yankee, v2", 4, &[], Some(&v1)).id;
    let v3 = fact(&mut conn, "xray calls yankee, v3", 5, &[], Some(&v2)).id;
    assert_eq!(linked(&conn, &v2), vec![y.clone()]);
    assert_eq!(linked(&conn, &v3), vec![y.clone()]);
    assert!(queue(&conn, "orphaned").is_empty());
}

#[test]
fn a_rejection_on_a_middle_version_is_not_offered_again() {
    let mut conn = test_db();
    let x = entity(&mut conn, "Xray Service", 1, None).id;
    let y = entity(&mut conn, "Yankee Service", 2, None).id;
    let v1 = fact(&mut conn, "xray calls yankee", 3, &[&x, &y], None).id;
    let v2 = fact(&mut conn, "xray calls yankee, v2", 4, &[], Some(&v1)).id;
    delete_relations(
        &mut conn,
        &[DeleteTarget::Pair {
            subject_id: v2.clone(),
            object_id: x.clone(),
        }],
        &vis(),
    )
    .unwrap();
    let v3 = fact(&mut conn, "xray calls yankee, v3", 5, &[], Some(&v2)).id;
    assert_eq!(linked(&conn, &v3), vec![y]);
    // v1 still holds the old link, but v2 rejected it: not an orphan.
    assert!(queue(&conn, "orphaned").is_empty());
}

fn req<'a>(
    ids: &'a [String],
    content: &'a str,
    t: MemoryType,
    sup: bool,
) -> ConsolidateRequest<'a> {
    ConsolidateRequest {
        source_ids: ids,
        content,
        memory_type: t,
        group: "g",
        visibility: None,
        confidence: 1.0,
        metadata: None,
        supersede_sources: sup,
    }
}

#[test]
fn consolidation_carries_the_union_of_links() {
    let mut conn = test_db();
    let x = entity(&mut conn, "Xray Service", 1, None).id;
    let y = entity(&mut conn, "Yankee Service", 2, None).id;
    let z = entity(&mut conn, "Zulu Service", 3, None).id;
    let s1 = fact(&mut conn, "lesson one", 10, &[&x], None).id;
    let s2 = fact(&mut conn, "lesson two", 20, &[&x, &y], None).id;
    let s3 = fact(&mut conn, "lesson three", 30, &[&z], None).id;
    let ids = vec![s1, s2, s3];

    // Without supersede_sources nothing moves.
    let keep = consolidate(
        &mut conn,
        &req(&ids, "summary", MemoryType::Semantic, false),
        &test_embedding(40),
    )
    .unwrap();
    assert!(keep.carried.is_none());
    assert!(linked(&conn, &keep.id).is_empty());

    let r = consolidate(
        &mut conn,
        &req(&ids, "lesson", MemoryType::Procedural, true),
        &test_embedding(50),
    )
    .unwrap();
    assert_eq!(r.carried, Some(Carried { edges: 0, links: 3 }));
    assert_eq!(linked(&conn, &r.id), sorted(&[&x, &y, &z]));
    assert!(queue(&conn, "orphaned").is_empty());
}

#[test]
fn consolidating_entities_moves_edges_and_drops_edges_between_sources() {
    let mut conn = test_db();
    let a = entity(&mut conn, "Alpha Service", 1, None).id;
    let b = entity(&mut conn, "Alpha Svc", 2, None).id;
    let c = entity(&mut conn, "Gamma Service", 3, None).id;
    store_relation(&conn, &a, "uses", &c).unwrap();
    store_relation(&conn, &b, "uses", &c).unwrap();
    store_relation(&conn, &a, "fronted_by", &b).unwrap();
    let ids = vec![a, b];
    let mut request = req(&ids, "Alpha Service, merged", MemoryType::Entity, true);
    let meta = json!({"name": "Alpha Service", "kind": "service"});
    request.metadata = Some(&meta);
    let r = consolidate(&mut conn, &request, &test_embedding(9)).unwrap();
    // Both sources `uses` Gamma: one edge on the result, counted once.
    assert_eq!(r.carried.map(|c| c.edges), Some(1));
    assert_eq!(edges(&conn), vec![(r.id.clone(), "uses".into(), c)]);
    assert_eq!(stale_edges(&conn), 0);
}

#[test]
fn carried_relations_replicate_without_forks() {
    let dir = tempfile::tempdir().unwrap();
    let mut a = test_db();
    let mut b = test_db();
    let org = entity(&mut a, "Alpha Org", 1, None).id;
    let svc = entity(&mut a, "Beta Service", 2, None).id;
    store_relation(&a, &org, "owns", &svc).unwrap();
    let f = fact(&mut a, "alpha org runs beta", 3, &[&org, &svc], None).id;
    run_sync(&mut a, dir.path(), &mut embed).unwrap();
    run_sync(&mut b, dir.path(), &mut embed).unwrap();

    let org2 = entity(&mut a, "Alpha Org", 4, Some(&org)).id;
    let f2 = fact(&mut a, "alpha org runs beta, v2", 5, &[], Some(&f)).id;
    let mut forks = 0;
    for _ in 0..2 {
        forks += run_sync(&mut a, dir.path(), &mut embed).unwrap().forks;
        forks += run_sync(&mut b, dir.path(), &mut embed).unwrap().forks;
    }
    assert_eq!(forks, 0);
    let rels = |c: &Connection| -> Vec<(String, String, String, String)> {
        c.prepare("SELECT id, subject_id, predicate, object_id FROM entity_relations ORDER BY id")
            .unwrap()
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    };
    assert_eq!(rels(&a), rels(&b));
    assert_eq!(edges(&b), vec![(org2.clone(), "owns".into(), svc.clone())]);
    assert_eq!(linked(&b, &f2), sorted(&[&org2, &svc]));
    assert_eq!(stale_edges(&b), 0);
    assert!(queue(&b, "orphaned").is_empty());
}

#[test]
fn superseding_an_entity_with_edges_by_a_fact_is_refused() {
    let mut conn = test_db();
    let a = entity(&mut conn, "Alpha Org", 1, None).id;
    let b = entity(&mut conn, "Beta Service", 2, None).id;
    store_relation(&conn, &a, "owns", &b).unwrap();
    let mut new = NewMemory::new(
        "alpha org was renamed",
        MemoryType::Semantic,
        Scope::Global,
        Some("g"),
        1.0,
        None,
    );
    new.supersedes = Some(&a);
    let err = store_new_memory(&mut conn, &new, &test_embedding(3), Some(0.92))
        .unwrap_err()
        .to_string();
    assert!(err.contains("structural relation"), "{err}");
    assert_eq!(edges(&conn), vec![(a, "owns".into(), b)]);
    assert_eq!(stale_edges(&conn), 0);
}

#[test]
fn a_carried_edge_follows_its_far_endpoint_to_the_current_version() {
    let mut conn = test_db();
    let a = entity(&mut conn, "Alpha Org", 1, None).id;
    let b = entity(&mut conn, "Beta Service", 2, None).id;
    store_relation(&conn, &a, "owns", &b).unwrap();
    let b2 = entity(&mut conn, "Beta Service", 3, Some(&b)).id;
    // A late edge onto the superseded b, then a's own supersession.
    store_relation(&conn, &a, "uses", &b).unwrap();
    let a2 = entity(&mut conn, "Alpha Org", 4, Some(&a)).id;
    let mut want = vec![
        (a2.clone(), "owns".to_string(), b2.clone()),
        (a2.clone(), "uses".to_string(), b2.clone()),
    ];
    want.sort();
    assert_eq!(edges(&conn), want);
    assert_eq!(stale_edges(&conn), 0);
}

#[test]
fn a_legacy_edge_between_sources_never_becomes_a_self_edge() {
    let mut conn = test_db();
    let s1 = entity(&mut conn, "Alpha Service", 1, None).id;
    let x = entity(&mut conn, "Alpha Svc", 2, None).id;
    let c = entity(&mut conn, "Gamma Service", 3, None).id;
    store_relation(&conn, &s1, "uses", &c).unwrap();
    // Legacy state: s1 -owns-> x, and x was superseded by s2 without carrying it.
    store_relation(&conn, &s1, "owns", &x).unwrap();
    conn.execute(
        "DELETE FROM entity_relations WHERE object_id = ?1",
        rusqlite::params![x],
    )
    .unwrap();
    let s2 = entity(&mut conn, "Alpha Svc", 4, Some(&x)).id;
    conn.execute(
        "INSERT INTO entity_relations (id, subject_id, predicate, object_id, created_at) \
         VALUES ('0190aaaa-0000-7000-8000-0000000000ff', ?1, 'owns', ?2, '2026-01-01T00:00:00+00:00')",
        rusqlite::params![s1, x],
    )
    .unwrap();
    let ids = vec![s1, s2];
    let mut request = req(&ids, "Alpha Service, merged", MemoryType::Entity, true);
    let meta = json!({"name": "Alpha Service", "kind": "service"});
    request.metadata = Some(&meta);
    let r = consolidate(&mut conn, &request, &test_embedding(9)).unwrap();
    assert_eq!(edges(&conn), vec![(r.id.clone(), "uses".into(), c)]);
}
