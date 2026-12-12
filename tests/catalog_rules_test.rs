//! Who may write a catalog row, and what a replacement carries. All content is synthetic.

mod helpers;

use helpers::{test_db, test_embedding};
use loci::memory::about::{effective_links, link_tx};
use loci::memory::catalog::Author;
use loci::memory::consolidate::{ConsolidateRequest, consolidate};
use loci::memory::entities::{Resolution, resolve};
use loci::memory::relations::store_relation;
use loci::memory::store::{NewMemory, StoreMemoryResult, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use loci::memory::visibility::Visibility;
use rusqlite::Connection;
use serde_json::{Value, json};

fn vis() -> Visibility {
    Visibility::wall("g")
}

fn row(name: &str) -> Value {
    json!({"name": name, "kind": "repo", "catalog": {"key": format!("workspace:{name}")}})
}

#[allow(clippy::too_many_arguments)]
fn write(
    conn: &mut Connection,
    content: &str,
    ty: MemoryType,
    meta: Option<&Value>,
    sup: Option<&str>,
    author: Author,
    seed: u8,
) -> anyhow::Result<StoreMemoryResult> {
    let mut new = NewMemory::new(content, ty, Scope::Global, None, 1.0, meta);
    new.supersedes = sup;
    new.author = author;
    store_new_memory(conn, &new, &test_embedding(seed), Some(0.99))
}

fn seeded(conn: &mut Connection, name: &str, seed: u8) -> String {
    write(
        conn,
        name,
        MemoryType::Entity,
        Some(&row(name)),
        None,
        Author::System,
        seed,
    )
    .unwrap()
    .id
}

#[test]
fn agents_cannot_create_catalog_rows() {
    let mut conn = test_db();
    for ty in [MemoryType::Entity, MemoryType::Semantic] {
        let err = write(&mut conn, "x", ty, Some(&row("x")), None, Author::Agent, 1)
            .unwrap_err()
            .to_string();
        assert!(err.contains("loci map seed"), "{err}");
    }
}

#[test]
fn agents_change_only_local() {
    let mut conn = test_db();
    let id = seeded(&mut conn, "svc", 1);
    let mut renamed = row("svc");
    renamed["name"] = json!("other");
    let mut tampered = row("svc");
    tampered["catalog"]["missing_since"] = json!("2026-01-01");
    for (content, meta, what) in [
        ("changed", row("svc"), "content"),
        ("svc", renamed, "metadata.name"),
        ("svc", tampered, "metadata.catalog"),
    ] {
        let err = write(
            &mut conn,
            content,
            MemoryType::Entity,
            Some(&meta),
            Some(&id),
            Author::Agent,
            2,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains(what), "{what}: {err}");
    }
    let local = json!({"local": {"aliases": ["nick"]}});
    let new = write(
        &mut conn,
        "svc",
        MemoryType::Entity,
        Some(&local),
        Some(&id),
        Author::Agent,
        2,
    )
    .unwrap()
    .id;
    assert_eq!(
        resolve(&conn, "nick", &vis()).unwrap(),
        Resolution::Resolved { id: new.clone() }
    );
    let meta: String = conn
        .query_row("SELECT metadata FROM memories WHERE id = ?1", [&new], |r| {
            r.get(0)
        })
        .unwrap();
    let meta: Value = serde_json::from_str(&meta).unwrap();
    assert_eq!(
        meta["catalog"]["key"], "workspace:svc",
        "protected fields carried over"
    );
}

#[test]
fn a_replacement_carries_edges_and_outgoing_links() {
    let mut conn = test_db();
    let owner = write(
        &mut conn,
        "team",
        MemoryType::Entity,
        Some(&json!({"name": "team", "kind": "org"})),
        None,
        Author::System,
        1,
    )
    .unwrap()
    .id;
    let target = write(
        &mut conn,
        "tool",
        MemoryType::Entity,
        Some(&json!({"name": "tool", "kind": "tool"})),
        None,
        Author::System,
        2,
    )
    .unwrap()
    .id;
    let id = seeded(&mut conn, "svc", 3);
    store_relation(&conn, &owner, "owns", &id).unwrap();
    {
        let tx = conn.transaction().unwrap();
        link_tx(&tx, &id, &target, &vis()).unwrap();
        tx.commit().unwrap();
    }
    let local = json!({"local": {"aliases": ["nick"]}});
    let new = write(
        &mut conn,
        "svc",
        MemoryType::Entity,
        Some(&local),
        Some(&id),
        Author::Agent,
        4,
    )
    .unwrap()
    .id;
    let on_new: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM entity_relations WHERE predicate = 'owns' AND object_id = ?1",
            [&new],
            |r| r.get(0),
        )
        .unwrap();
    let on_old: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM entity_relations WHERE predicate = 'owns' AND object_id = ?1",
            [&id],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!((on_new, on_old), (1, 0));
    assert_eq!(
        effective_links(&conn, &new, &vis()).unwrap()[0].entity,
        target
    );
}

#[test]
fn catalog_rows_are_not_consolidated() {
    let mut conn = test_db();
    let a = seeded(&mut conn, "a-svc", 1);
    let b = seeded(&mut conn, "b-svc", 2);
    let ids = [a, b];
    let req = ConsolidateRequest {
        source_ids: &ids,
        content: "merged",
        memory_type: MemoryType::Entity,
        confidence: 1.0,
        metadata: None,
        group: "g",
        supersede_sources: true,
        visibility: None,
    };
    let err = consolidate(&mut conn, &req, &test_embedding(3))
        .unwrap_err()
        .to_string();
    assert!(err.contains("catalog row"), "{err}");
}

#[test]
fn the_version_bound_holds_for_agent_edits() {
    let mut conn = test_db();
    let meta = row("svc");
    let mut last = seeded(&mut conn, "svc", 1);
    // 255 replacements make 256 members, the bound; the 257th is refused.
    for i in 0..255u32 {
        last = write(
            &mut conn,
            "svc",
            MemoryType::Entity,
            Some(&meta),
            Some(&last),
            Author::System,
            (i % 200) as u8 + 2,
        )
        .unwrap_or_else(|e| panic!("version {i}: {e}"))
        .id;
    }
    let local = json!({"local": {"aliases": ["nick"]}});
    let err = write(
        &mut conn,
        "svc",
        MemoryType::Entity,
        Some(&local),
        Some(&last),
        Author::Agent,
        3,
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("versions_full"), "{err}");
}
