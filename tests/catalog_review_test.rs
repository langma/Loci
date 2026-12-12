//! Suggestions from provenance and the catalog checks in `structure`. All content is
//! synthetic.

mod helpers;

use helpers::{test_db, test_embedding};
use loci::memory::about::suggest;
use loci::memory::catalog::Author;
use loci::memory::review::{ReviewConfig, queue_items};
use loci::memory::store::{NewMemory, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use loci::memory::visibility::Visibility;
use rusqlite::Connection;
use serde_json::{Value, json};

fn vis() -> Visibility {
    Visibility::wall("g")
}

fn put(
    conn: &mut Connection,
    ty: MemoryType,
    content: &str,
    meta: Value,
    author: Author,
    seed: u8,
) -> String {
    let mut new = NewMemory::new(content, ty, Scope::Global, Some("g"), 1.0, Some(&meta));
    new.author = author;
    store_new_memory(conn, &new, &test_embedding(seed), None)
        .unwrap()
        .id
}

fn repo_and_service(conn: &mut Connection) -> (String, String) {
    let repo = put(
        conn,
        MemoryType::Entity,
        "repo",
        json!({"name": "ts-asset-scanning", "kind": "repo", "aliases": ["tas"]}),
        Author::Agent,
        1,
    );
    let svc = put(
        conn,
        MemoryType::Entity,
        "svc",
        json!({"name": "automod-service", "kind": "service", "paths": ["ts-asset-scanning/services/automod"]}),
        Author::Agent,
        2,
    );
    (repo, svc)
}

#[test]
fn paths_urls_and_tags_suggest_entities() {
    let mut conn = test_db();
    let (repo, svc) = repo_and_service(&mut conn);
    let ids = |content: &str, meta: Value| -> Vec<String> {
        suggest(&conn, None, content, Some(&meta), &vis(), &[], &[])
            .unwrap()
            .into_iter()
            .map(|s| s.id)
            .collect()
    };
    assert_eq!(
        ids(
            "the fix in tas/services/automod/src/main.rs works",
            json!({})
        ),
        vec![svc.clone(), repo.clone()],
        "a path under an alias resolves through the repo entity"
    );
    assert_eq!(
        ids(
            "see it",
            json!({"source": "https://github.rbx.com/Roblox/ts-asset-scanning/blob/main/services/automod/x.py"})
        ),
        vec![svc.clone(), repo.clone()]
    );
    assert_eq!(
        ids("nothing here", json!({"tags": ["TAS"]})),
        vec![repo.clone()]
    );
    assert!(
        suggest(
            &conn,
            None,
            "x",
            Some(&json!({"tags": ["tas"]})),
            &vis(),
            &[],
            &["ts-asset-scanning".into()]
        )
        .unwrap()
        .is_empty(),
        "link_deny applies"
    );
}

#[test]
fn structure_reports_catalog_problems() {
    let mut conn = test_db();
    let (_repo, _svc) = repo_and_service(&mut conn);
    put(
        &mut conn,
        MemoryType::Entity,
        "bad",
        json!({"name": "orphan-service", "kind": "service", "paths": ["nowhere-repo/x"]}),
        Author::Agent,
        3,
    );
    let row = json!({"name": "rm3", "kind": "product", "catalog": {"key": "workspace:rm3", "missing_since": "2026-12-01"}});
    put(
        &mut conn,
        MemoryType::Entity,
        "a",
        row.clone(),
        Author::System,
        4,
    );
    put(&mut conn, MemoryType::Entity, "b", row, Author::System, 5);
    let cfg = ReviewConfig {
        anchors: vec!["No Such Thing".into(), "tas".into()],
        ..Default::default()
    };
    let items = queue_items(&conn, "structure", &vis(), &cfg).unwrap();
    let kinds: Vec<&str> = items.iter().map(|i| i.kind).collect();
    for k in [
        "path_repo_unresolved",
        "duplicate_catalog_key",
        "catalog_row_scope",
        "source_missing",
        "anchor_unresolved",
    ] {
        assert!(kinds.contains(&k), "{k} missing from {kinds:?}");
    }
    assert_eq!(
        kinds.iter().filter(|k| **k == "anchor_unresolved").count(),
        1
    );
}
