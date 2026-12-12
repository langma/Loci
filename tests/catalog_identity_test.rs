//! Catalog identity: every version with a catalog key is one entity, at any depth.
//! All content is synthetic.

mod helpers;

use helpers::{test_db, test_embedding};
use loci::memory::about::{
    about_id, effective_links, link_count, link_tx, linked_subjects, rejected,
};
use loci::memory::context::{self, Resolution as PinResolution};
use loci::memory::entities::{End, Resolution, current, lineage, resolve, resolve_chain};
use loci::memory::forget::forget_memory;
use loci::memory::relations::{DeleteTarget, delete_relations};
use loci::memory::store::{NewMemory, store_new_memory, store_with_links};
use loci::memory::types::{MemoryType, Scope};
use loci::memory::visibility::Visibility;
use rusqlite::{Connection, params};
use serde_json::{Value, json};

fn vis() -> Visibility {
    Visibility::wall("g")
}

fn put(conn: &mut Connection, ty: MemoryType, meta: &Value, seed: u8, sup: Option<&str>) -> String {
    let content = format!("v{seed}");
    let mut new = NewMemory::new(&content, ty, Scope::Global, None, 1.0, Some(meta));
    new.supersedes = sup;
    store_new_memory(conn, &new, &test_embedding(seed), None)
        .unwrap()
        .id
}

fn keyed(name: &str) -> Value {
    json!({"name": name, "kind": "repo", "catalog": {"key": format!("workspace:{name}")}})
}

/// `first`, then `n` keyed versions superseding it in a chain; returns every ID.
fn chain(conn: &mut Connection, first: &str, n: u8, meta: &Value) -> Vec<String> {
    let mut ids = vec![first.to_string()];
    for i in 0..n {
        let prev = ids.last().unwrap().clone();
        ids.push(put(conn, MemoryType::Entity, meta, 100 + i, Some(&prev)));
    }
    ids
}

fn fact(conn: &mut Connection, seed: u8, about: &[&str]) -> String {
    let content = format!("fact {seed}");
    let new = NewMemory::new(
        &content,
        MemoryType::Semantic,
        Scope::Global,
        None,
        1.0,
        None,
    );
    let about: Vec<String> = about.iter().map(|s| s.to_string()).collect();
    store_with_links(conn, &new, &test_embedding(seed), None, &about, &vis())
        .unwrap()
        .0
        .id
}

fn raw_about(conn: &Connection, subject: &str, object: &str) {
    conn.execute(
        "INSERT INTO entity_relations (id, subject_id, predicate, object_id, created_at) \
         VALUES (?1, ?2, 'about', ?3, '2026-01-01T00:00:00+00:00')",
        params![about_id(subject, object), subject, object],
    )
    .unwrap();
}

#[test]
fn seventy_keyed_versions_keep_links_on_the_first() {
    let mut conn = test_db();
    let meta = keyed("svc");
    let v1 = put(&mut conn, MemoryType::Entity, &meta, 1, None);
    let f = fact(&mut conn, 2, &[&v1]);
    let ids = chain(&mut conn, &v1, 70, &meta);
    let head = ids.last().unwrap().clone();
    assert_eq!(
        resolve_chain(&conn, &v1).unwrap(),
        End::Active(head.clone())
    );
    let links = effective_links(&conn, &f, &vis()).unwrap();
    assert_eq!(links.len(), 1);
    assert_eq!(links[0].entity, head);
    assert_eq!(
        linked_subjects(&conn, std::slice::from_ref(&head)).unwrap(),
        vec![f]
    );
    assert_eq!(link_count(&conn, &head, &vis()).unwrap(), 1);
}

#[test]
fn a_pre_catalog_id_enters_the_identity_through_its_forward_path() {
    let mut conn = test_db();
    let u = put(
        &mut conn,
        MemoryType::Entity,
        &json!({"name": "svc"}),
        1,
        None,
    );
    let f = fact(&mut conn, 2, &[&u]);
    let ids = chain(&mut conn, &u, 70, &keyed("svc"));
    let head = ids.last().unwrap().clone();
    assert_eq!(
        current(&conn, &u, &vis()).unwrap(),
        Resolution::Resolved { id: head.clone() }
    );
    assert!(lineage(&conn, &head).unwrap().contains(&u));
    assert_eq!(effective_links(&conn, &f, &vis()).unwrap()[0].entity, head);
    assert_eq!(link_count(&conn, &head, &vis()).unwrap(), 1);
}

#[test]
fn a_late_put_on_an_old_version_counts_when_it_lands() {
    let mut conn = test_db();
    let meta = keyed("svc");
    let v1 = put(&mut conn, MemoryType::Entity, &meta, 1, None);
    let f = fact(&mut conn, 2, &[]);
    let ids = chain(&mut conn, &v1, 70, &meta);
    let head = ids.last().unwrap().clone();
    raw_about(&conn, &f, &v1);
    assert_eq!(effective_links(&conn, &f, &vis()).unwrap()[0].entity, head);
    assert_eq!(linked_subjects(&conn, &[head]).unwrap(), vec![f]);
}

#[test]
fn a_rejection_on_an_old_version_holds_at_any_depth() {
    let mut conn = test_db();
    let meta = keyed("svc");
    let v1 = put(&mut conn, MemoryType::Entity, &meta, 1, None);
    let f = fact(&mut conn, 2, &[]);
    // A subject that doesn't exist yet: the tombstone is a bare hashed ID.
    let future = "01a26000-0000-7000-8000-00000000f00d";
    delete_relations(
        &mut conn,
        &[
            DeleteTarget::Pair {
                subject_id: f.clone(),
                object_id: v1.clone(),
            },
            DeleteTarget::Pair {
                subject_id: future.into(),
                object_id: v1.clone(),
            },
        ],
        &vis(),
    )
    .unwrap();
    let ids = chain(&mut conn, &v1, 70, &meta);
    let head = ids.last().unwrap().clone();
    let l = lineage(&conn, &head).unwrap();
    assert!(rejected(&conn, &f, &l).unwrap());
    assert!(rejected(&conn, future, &l).unwrap());
    let tx = conn.transaction().unwrap();
    assert!(link_tx(&tx, &f, &head, &vis()).is_err());
}

#[test]
fn a_catalog_subject_rejection_reaches_every_reader() {
    let mut conn = test_db();
    let t = put(
        &mut conn,
        MemoryType::Entity,
        &json!({"name": "target"}),
        1,
        None,
    );
    let meta = keyed("org");
    let o = put(&mut conn, MemoryType::Entity, &meta, 2, None);
    {
        let tx = conn.transaction().unwrap();
        link_tx(&tx, &o, &t, &vis()).unwrap();
        tx.commit().unwrap();
    }
    let n = put(&mut conn, MemoryType::Entity, &meta, 3, Some(&o));
    {
        let tx = conn.transaction().unwrap();
        link_tx(&tx, &n, &t, &vis()).unwrap();
        tx.commit().unwrap();
    }
    assert_eq!(link_count(&conn, &t, &vis()).unwrap(), 1);
    // A late rejection by the old version.
    delete_relations(
        &mut conn,
        &[DeleteTarget::Pair {
            subject_id: o.clone(),
            object_id: t.clone(),
        }],
        &vis(),
    )
    .unwrap();
    assert!(effective_links(&conn, &n, &vis()).unwrap().is_empty());
    assert!(
        linked_subjects(&conn, std::slice::from_ref(&t))
            .unwrap()
            .is_empty()
    );
    assert_eq!(link_count(&conn, &t, &vis()).unwrap(), 0);
    let tx = conn.transaction().unwrap();
    assert!(link_tx(&tx, &n, &t, &vis()).is_err());
}

#[test]
fn only_entities_join_a_key() {
    let mut conn = test_db();
    let meta = keyed("svc");
    let head = put(&mut conn, MemoryType::Entity, &meta, 1, None);
    let fake = put(&mut conn, MemoryType::Semantic, &meta, 2, None);
    assert_eq!(
        resolve_chain(&conn, &fake).unwrap(),
        End::Active(fake.clone())
    );
    assert_eq!(
        resolve_chain(&conn, &head).unwrap(),
        End::Active(head.clone())
    );
    assert!(!lineage(&conn, &head).unwrap().contains(&fake));
}

#[test]
fn a_forked_key_resolves_to_one_head() {
    let mut conn = test_db();
    let meta = keyed("svc");
    let a = put(&mut conn, MemoryType::Entity, &meta, 1, None);
    let b = put(&mut conn, MemoryType::Entity, &meta, 2, None);
    let newest: String = conn
        .query_row(
            "SELECT id FROM memories WHERE id IN (?1, ?2) ORDER BY created_at DESC, id DESC",
            params![a, b],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(
        resolve_chain(&conn, &a).unwrap(),
        End::Active(newest.clone())
    );
    assert_eq!(
        resolve(&conn, "svc", &vis()).unwrap(),
        Resolution::Resolved { id: newest }
    );
}

#[test]
fn forget_and_reseed_bring_links_and_pins_back() {
    let mut conn = test_db();
    let meta = keyed("svc");
    let v1 = put(&mut conn, MemoryType::Entity, &meta, 1, None);
    let f = fact(&mut conn, 2, &[&v1]);
    context::pin(&conn, &v1).unwrap();
    forget_memory(&mut conn, &v1, None, false).unwrap();
    assert!(matches!(
        resolve_chain(&conn, &v1).unwrap(),
        End::Forgotten(_)
    ));
    assert!(effective_links(&conn, &f, &vis()).unwrap().is_empty());
    let again = put(&mut conn, MemoryType::Entity, &meta, 3, None);
    assert_eq!(effective_links(&conn, &f, &vis()).unwrap()[0].entity, again);
    let pin = &context::pins(&conn).unwrap()[0];
    assert_eq!(pin.resolution, PinResolution::Ok { id: again });
}

#[test]
fn pins_follow_at_most_64_edges() {
    for (edges, ok) in [(63u8, true), (64, true), (65, false)] {
        let mut conn = test_db();
        let meta = json!({"note": "plain"});
        let first = put(&mut conn, MemoryType::Semantic, &meta, 1, None);
        let mut last = first.clone();
        for i in 0..edges {
            last = put(&mut conn, MemoryType::Semantic, &meta, 10 + i, Some(&last));
        }
        let r = context::resolve(&conn, &first).unwrap();
        if ok {
            assert_eq!(r, PinResolution::Ok { id: last }, "{edges} edges");
        } else {
            assert_eq!(r, PinResolution::TooLong, "{edges} edges");
        }
    }
}
