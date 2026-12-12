//! Plan step 8 (relation deletion): `delete_relation` removes the row, writes the
//! `rel:<id>` tombstone and emits `relation.delete` in one transaction; the relation
//! never comes back through a re-put, a replay or a re-import. All content is synthetic.

mod helpers;

use helpers::{test_db, test_embedding};
use loci::memory::relations::{
    RelationInsert, delete_relation, store_relation, store_relation_with_id,
};
use loci::memory::store::{NewMemory, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use rusqlite::Connection;
use std::path::Path;

fn entity(conn: &mut Connection, name: &str, seed: u8) -> String {
    let new = NewMemory::new(
        name,
        MemoryType::Entity,
        Scope::Global,
        Some("g"),
        1.0,
        None,
    );
    store_new_memory(conn, &new, &test_embedding(seed), None)
        .unwrap()
        .id
}

fn relations(conn: &Connection) -> Vec<String> {
    conn.prepare("SELECT id FROM entity_relations ORDER BY id")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap()
}

fn ops(conn: &Connection) -> Vec<String> {
    conn.prepare("SELECT kind FROM op_log ORDER BY seq")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap()
}

fn embed(_: &str) -> anyhow::Result<Vec<f32>> {
    Ok(test_embedding(9))
}

fn sync(conn: &mut Connection, dir: &Path) {
    loci::sync::run_sync(conn, dir, &mut embed).unwrap();
}

#[test]
fn delete_is_one_transaction_with_a_tombstone_and_an_op() {
    let mut conn = test_db();
    let (a, b) = (
        entity(&mut conn, "synthetic a", 1),
        entity(&mut conn, "synthetic b", 2),
    );
    let rel = store_relation(&conn, &a, "knows", &b).unwrap().id;
    let before = ops(&conn).len();
    delete_relation(&mut conn, &rel).unwrap();
    assert!(relations(&conn).is_empty());
    assert_eq!(&ops(&conn)[before..], &["relation.delete".to_string()]);
    let tomb: i64 = conn
        .query_row(
            "SELECT hard FROM tombstones WHERE memory_id = ?1",
            [format!("rel:{rel}")],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(tomb, 1);
    // Unknown IDs fail and write nothing.
    let n = ops(&conn).len();
    assert!(delete_relation(&mut conn, &rel).is_err());
    assert!(delete_relation(&mut conn, "missing").is_err());
    assert_eq!(ops(&conn).len(), n);
    // A re-put of the same ID is refused.
    let created = "2026-01-01T00:00:00Z";
    assert_eq!(
        store_relation_with_id(&conn, &rel, &a, "knows", &b, created).unwrap(),
        RelationInsert::Deleted
    );
    assert!(relations(&conn).is_empty());
}

#[test]
fn a_delete_replicates_and_stays_deleted_after_replay_and_reimport() {
    let dir = tempfile::tempdir().unwrap();
    let (mut a, mut b) = (test_db(), test_db());
    let (x, y) = (
        entity(&mut a, "synthetic x", 1),
        entity(&mut a, "synthetic y", 2),
    );
    let rel = store_relation(&a, &x, "works_with", &y).unwrap().id;
    // B gets the relation, and a copy of A's export is kept from before the delete.
    for _ in 0..2 {
        sync(&mut a, dir.path());
        sync(&mut b, dir.path());
    }
    assert_eq!(relations(&b), vec![rel.clone()]);
    let old_export = loci::cli::export::collect_export(&a).unwrap();

    delete_relation(&mut a, &rel).unwrap();
    for _ in 0..2 {
        sync(&mut a, dir.path());
        sync(&mut b, dir.path());
    }
    assert!(relations(&b).is_empty(), "the delete replicated");

    // Replay: B forgets its cursors and re-reads every file, including the put.
    b.execute("DELETE FROM sync_state", []).unwrap();
    b.execute("DELETE FROM applied_ops", []).unwrap();
    sync(&mut b, dir.path());
    assert!(
        relations(&b).is_empty(),
        "a replayed relation.put can't revive it"
    );

    // Re-import of the pre-delete export, on both machines.
    for conn in [&mut a, &mut b] {
        loci::cli::import::import_data(conn, &old_export, &mut |_| Ok(test_embedding(9))).unwrap();
        assert!(relations(conn).is_empty(), "a re-import can't revive it");
    }
}

#[test]
fn deleting_one_id_leaves_an_independently_created_twin() {
    let dir = tempfile::tempdir().unwrap();
    let (mut a, mut b) = (test_db(), test_db());
    let (x, y) = (
        entity(&mut a, "synthetic x", 1),
        entity(&mut a, "synthetic y", 2),
    );
    for _ in 0..2 {
        sync(&mut a, dir.path());
        sync(&mut b, dir.path());
    }
    // Each machine creates the same triple offline: two IDs.
    let ra = store_relation(&a, &x, "knows", &y).unwrap().id;
    let rb = store_relation(&b, &x, "knows", &y).unwrap().id;
    assert_ne!(ra, rb);
    for _ in 0..2 {
        sync(&mut a, dir.path());
        sync(&mut b, dir.path());
    }
    assert_eq!(relations(&a), vec![ra.clone()]);
    assert_eq!(relations(&b), vec![rb.clone()]);
    delete_relation(&mut a, &ra).unwrap();
    for _ in 0..2 {
        sync(&mut a, dir.path());
        sync(&mut b, dir.path());
    }
    // The triple dedups on apply, so each machine holds only the copy it created.
    // Deleting ra removes the triple on A only; B keeps rb, and A can't delete rb
    // (no local row). Documented: no unlink-by-triple.
    assert!(relations(&a).is_empty());
    assert_eq!(relations(&b), vec![rb.clone()]);
    assert!(delete_relation(&mut a, &rb).is_err());
}

#[tokio::test]
async fn the_tool_deletes_and_reports_unknown_ids() {
    use loci::config::LociConfig;
    use loci::tools::LociTools;
    use loci::tools::delete_relation::DeleteRelationParams;
    use rmcp::handler::server::wrapper::Parameters;
    use std::sync::{Arc, Mutex};
    struct NoModel;
    impl loci::embedding::EmbeddingProvider for NoModel {
        fn embed(&self, _: &str) -> anyhow::Result<Vec<f32>> {
            anyhow::bail!("unused")
        }
    }
    let mut conn = test_db();
    let (a, b) = (
        entity(&mut conn, "synthetic a", 1),
        entity(&mut conn, "synthetic b", 2),
    );
    let rel = store_relation(&conn, &a, "knows", &b).unwrap().id;
    let tools = LociTools::new(
        Arc::new(Mutex::new(conn)),
        Arc::new(NoModel),
        Arc::new(LociConfig::default()),
    );
    let ok = tools
        .delete_relation(Parameters(DeleteRelationParams {
            id: Some(rel.clone()),
            ..Default::default()
        }))
        .await
        .unwrap();
    assert!(ok.contains("\"deleted\":true"));
    let err = tools
        .delete_relation(Parameters(DeleteRelationParams {
            id: Some(rel),
            ..Default::default()
        }))
        .await
        .unwrap_err();
    assert!(err.contains("not found"), "{err}");
}

#[test]
fn inspect_shows_the_relation_id_that_delete_accepts() {
    let mut conn = test_db();
    let (a, b) = (
        entity(&mut conn, "synthetic a", 1),
        entity(&mut conn, "synthetic b", 2),
    );
    let rel = store_relation(&conn, &a, "knows", &b).unwrap().id;
    let inspected =
        loci::memory::search::inspect_memory(&conn, &a, true, false, Default::default()).unwrap();
    let rels = inspected.relations.unwrap();
    assert_eq!(rels[0].id, rel);
    let recalled = loci::memory::search::recall_by_ids(
        &conn,
        std::slice::from_ref(&a),
        "g",
        &loci::memory::search::SearchConfig::default(),
    )
    .unwrap();
    assert_eq!(recalled.results[0].relations.as_ref().unwrap()[0].id, rel);
    delete_relation(&mut conn, &rels[0].id).unwrap();
}

#[test]
fn the_cli_deletes_a_relation_and_fails_on_unknown_ids() {
    let home = tempfile::tempdir().unwrap();
    let db = home.path().join("memory.db");
    let rel = {
        let mut conn = loci::db::open_database(&db).unwrap();
        let (a, b) = (
            entity(&mut conn, "synthetic a", 1),
            entity(&mut conn, "synthetic b", 2),
        );
        store_relation(&conn, &a, "knows", &b).unwrap().id
    };
    let run = |id: &str| {
        std::process::Command::new(env!("CARGO_BIN_EXE_loci"))
            .env("HOME", home.path())
            .env("LOCI_DB", &db)
            .env("LOCI_LOG_LEVEL", "warn")
            .args(["relation", "rm", id])
            .output()
            .unwrap()
    };
    let ok = run(&rel);
    assert!(ok.status.success());
    assert!(String::from_utf8_lossy(&ok.stdout).contains(&rel));
    let again = run(&rel);
    assert!(!again.status.success());
    assert!(String::from_utf8_lossy(&again.stderr).contains("not found"));
}
