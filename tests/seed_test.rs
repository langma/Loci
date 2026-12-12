//! `loci map seed`. All content is synthetic.

mod helpers;

use helpers::{test_db, test_embedding};
use loci::memory::about::{effective_links, link_tx};
use loci::memory::catalog::Author;
use loci::memory::entities::{Resolution, key_heads, resolve};
use loci::memory::relations::store_relation;
use loci::memory::seed::{Report, Snapshot, seed};
use loci::memory::store::{NewMemory, store_new_memory, store_with_links};
use loci::memory::types::{MemoryType, Scope};
use loci::memory::visibility::Visibility;
use rusqlite::Connection;
use serde_json::{Value, json};

fn vis() -> Visibility {
    Visibility::wall("g")
}

fn embed(s: &str) -> anyhow::Result<Vec<f32>> {
    let seed = s
        .bytes()
        .fold(7u8, |a, b| a.wrapping_mul(31).wrapping_add(b));
    Ok(test_embedding(seed))
}

fn snap(v: Value) -> Snapshot {
    serde_json::from_value(v).unwrap()
}

fn workspace(extra_tier: &str, with_tas: bool) -> Snapshot {
    let mut entities = vec![
        json!({"key": "rm3", "name": "RM3", "kind": "product", "content": "The RM3 product."}),
    ];
    if with_tas {
        entities.push(json!({
            "key": "ts-asset-scanning", "name": "ts-asset-scanning", "kind": "repo",
            "aliases": ["TAS"], "content": "Control and inference planes.",
            "extra": {"tier": extra_tier}
        }));
    }
    let relations = if with_tas {
        vec![
            json!({"subject": "workspace:ts-asset-scanning", "predicate": "part_of", "object": "ros:org:2037"}),
        ]
    } else {
        vec![]
    };
    snap(
        json!({"source": "workspace", "complete": true, "entities": entities, "relations": relations}),
    )
}

fn ros() -> Snapshot {
    snap(json!({
        "source": "ros", "complete": false,
        "entities": [
            {"key": "org:2037", "name": "Creator Safety", "kind": "org", "content": "Creator Safety team."},
            {"key": "org:3513", "name": "Game Safety", "kind": "org", "content": "Game Safety pod."}
        ],
        "relations": [
            {"subject": "ros:org:3513", "predicate": "part_of", "object": "ros:org:2037"},
            {"subject": "ros:org:3513", "predicate": "owns", "object": "workspace:rm3"}
        ]
    }))
}

fn run(conn: &mut Connection, snaps: &[Snapshot], today: &str) -> Report {
    seed(conn, snaps, &embed, &["diary".to_string()], today, false).unwrap()
}

fn count(conn: &Connection, sql: &str) -> i64 {
    conn.query_row(sql, [], |r| r.get(0)).unwrap()
}

fn head(conn: &Connection, key: &str) -> String {
    key_heads(conn, key).unwrap().into_iter().next().unwrap()
}

fn meta(conn: &Connection, id: &str) -> Value {
    let m: String = conn
        .query_row("SELECT metadata FROM memories WHERE id = ?1", [id], |r| {
            r.get(0)
        })
        .unwrap();
    serde_json::from_str(&m).unwrap()
}

fn agent_entity(conn: &mut Connection, name: &str, meta: Value, group: Option<&str>) -> String {
    let mut new = NewMemory::new(
        name,
        MemoryType::Entity,
        Scope::Global,
        group,
        1.0,
        Some(&meta),
    );
    new.author = Author::Agent;
    store_new_memory(conn, &new, &embed(name).unwrap(), None)
        .unwrap()
        .id
}

#[test]
fn seeding_twice_writes_nothing_and_file_order_does_not_matter() {
    let mut a = test_db();
    let r = run(&mut a, &[workspace("core", true), ros()], "2026-12-11");
    assert_eq!(r.created.len(), 4);
    assert_eq!(r.claims_created.len(), 3);
    assert!(r.unresolved.is_empty(), "{:?}", r.unresolved);
    let ops = count(&a, "SELECT COUNT(*) FROM op_log");
    let r2 = run(&mut a, &[ros(), workspace("core", true)], "2026-12-12");
    assert_eq!(r2.unchanged, 4);
    assert!(r2.created.is_empty() && r2.updated.is_empty() && r2.claims_created.is_empty());
    assert_eq!(
        count(&a, "SELECT COUNT(*) FROM op_log"),
        ops,
        "no ops on an unchanged seed"
    );

    let mut b = test_db();
    run(&mut b, &[ros(), workspace("core", true)], "2026-12-11");
    let edges = |c: &Connection| {
        count(
            c,
            "SELECT COUNT(*) FROM entity_relations WHERE predicate <> 'about'",
        )
    };
    assert_eq!(edges(&a), edges(&b));
}

#[test]
fn a_cross_source_object_that_arrives_later_gets_its_edge() {
    let mut conn = test_db();
    let r = run(&mut conn, &[workspace("core", true)], "2026-12-11");
    assert_eq!(r.unresolved.len(), 1);
    let r = run(&mut conn, &[workspace("core", true), ros()], "2026-12-11");
    assert!(r.unresolved.is_empty());
    assert!(
        r.claims_created
            .iter()
            .any(|c| c.starts_with("workspace:ts-asset-scanning"))
    );
}

#[test]
fn an_agent_local_edit_survives_an_unchanged_seed() {
    let mut conn = test_db();
    run(&mut conn, &[workspace("core", true)], "2026-12-11");
    let id = head(&conn, "workspace:ts-asset-scanning");
    let local = json!({"local": {"aliases": ["tas-repo"]}});
    let mut new = NewMemory::new(
        "Control and inference planes.",
        MemoryType::Entity,
        Scope::Global,
        None,
        1.0,
        Some(&local),
    );
    new.supersedes = Some(&id);
    new.author = Author::Agent;
    let edited = store_new_memory(&mut conn, &new, &embed("x").unwrap(), Some(0.99))
        .unwrap()
        .id;
    let r = run(&mut conn, &[workspace("core", true)], "2026-12-12");
    assert_eq!(r.unchanged, 2);
    assert_eq!(head(&conn, "workspace:ts-asset-scanning"), edited);
    assert_eq!(meta(&conn, &edited)["local"]["aliases"][0], "tas-repo");
}

#[test]
fn adoption_keeps_links_edges_and_names_and_later_extras_install() {
    let mut conn = test_db();
    let old = agent_entity(
        &mut conn,
        "RM3",
        json!({"name": "RM3", "kind": "product", "aliases": ["realtime moderation"]}),
        Some("g"),
    );
    let team = agent_entity(
        &mut conn,
        "team",
        json!({"name": "some team", "kind": "org"}),
        Some("g"),
    );
    let tool = agent_entity(
        &mut conn,
        "tool",
        json!({"name": "some tool", "kind": "tool"}),
        Some("g"),
    );
    store_relation(&conn, &team, "owns", &old).unwrap();
    {
        let tx = conn.transaction().unwrap();
        link_tx(&tx, &old, &tool, &vis()).unwrap();
        tx.commit().unwrap();
    }
    let fact = {
        let new = NewMemory::new(
            "a fact",
            MemoryType::Semantic,
            Scope::Global,
            Some("g"),
            1.0,
            None,
        );
        store_with_links(
            &mut conn,
            &new,
            &test_embedding(9),
            None,
            std::slice::from_ref(&old),
            &vis(),
        )
        .unwrap()
        .0
        .id
    };
    let r = run(&mut conn, &[workspace("core", false)], "2026-12-11");
    assert_eq!(r.adopted.len(), 1, "{r:?}");
    let new = head(&conn, "workspace:rm3");
    assert_eq!(
        effective_links(&conn, &fact, &vis()).unwrap()[0].entity,
        new
    );
    assert_eq!(
        effective_links(&conn, &new, &vis()).unwrap()[0].entity,
        tool
    );
    assert_eq!(
        count(
            &conn,
            &format!(
                "SELECT COUNT(*) FROM entity_relations WHERE predicate = 'owns' AND object_id = '{new}'"
            )
        ),
        1
    );
    let m = meta(&conn, &new);
    assert!(
        m["local"]["aliases"]
            .as_array()
            .unwrap()
            .iter()
            .any(|a| a == "realtime moderation")
    );
    assert_eq!(
        resolve(&conn, "realtime moderation", &vis()).unwrap(),
        Resolution::Resolved { id: new }
    );

    run(&mut conn, &[workspace("core", true)], "2026-12-11");
    run(&mut conn, &[workspace("critical", true)], "2026-12-12");
    let tas = head(&conn, "workspace:ts-asset-scanning");
    assert_eq!(meta(&conn, &tas)["extra"]["tier"], "critical");
}

#[test]
fn drift_keeps_the_first_date_and_restoring_clears_it() {
    let mut conn = test_db();
    run(&mut conn, &[workspace("core", true)], "2026-12-11");
    let r = run(&mut conn, &[workspace("core", false)], "2026-12-12");
    assert_eq!(r.missing, vec!["workspace:ts-asset-scanning"]);
    let r = run(&mut conn, &[workspace("core", false)], "2026-12-13");
    assert!(r.missing.is_empty());
    let tas = head(&conn, "workspace:ts-asset-scanning");
    assert_eq!(meta(&conn, &tas)["catalog"]["missing_since"], "2026-12-12");
    let r = run(&mut conn, &[workspace("core", true)], "2026-12-14");
    assert_eq!(r.restored, vec!["workspace:ts-asset-scanning"]);
    let tas = head(&conn, "workspace:ts-asset-scanning");
    assert!(meta(&conn, &tas)["catalog"].get("missing_since").is_none());
}

#[test]
fn a_source_update_repoints_structural_edges() {
    let mut conn = test_db();
    run(&mut conn, &[workspace("core", true), ros()], "2026-12-11");
    let team = agent_entity(
        &mut conn,
        "owner",
        json!({"name": "owner team", "kind": "org"}),
        Some("g"),
    );
    let tas = head(&conn, "workspace:ts-asset-scanning");
    store_relation(&conn, &team, "owns", &tas).unwrap();
    run(
        &mut conn,
        &[workspace("critical", true), ros()],
        "2026-12-12",
    );
    let now = head(&conn, "workspace:ts-asset-scanning");
    assert_ne!(now, tas);
    assert_eq!(
        count(
            &conn,
            &format!(
                "SELECT COUNT(*) FROM entity_relations WHERE object_id = '{now}' AND predicate = 'owns'"
            )
        ),
        1
    );
    assert_eq!(
        count(
            &conn,
            &format!("SELECT COUNT(*) FROM entity_relations WHERE object_id = '{tas}'")
        ),
        0
    );
}

#[test]
fn a_withdrawn_claim_never_deletes_the_edge() {
    let mut conn = test_db();
    run(&mut conn, &[workspace("core", true), ros()], "2026-12-11");
    let mut no_owns = ros();
    no_owns.relations.retain(|r| r.predicate != "owns");
    let r = run(&mut conn, &[workspace("core", true), no_owns], "2026-12-12");
    assert_eq!(r.withdrawn, vec!["ros:org:3513 owns workspace:rm3"]);
    assert_eq!(
        count(
            &conn,
            "SELECT COUNT(*) FROM entity_relations WHERE predicate = 'owns'"
        ),
        1
    );
}

#[test]
fn private_ambiguous_and_conflicting_rows_are_skipped() {
    let mut conn = test_db();
    agent_entity(
        &mut conn,
        "Game Safety",
        json!({"name": "Game Safety", "kind": "org"}),
        Some("diary"),
    );
    agent_entity(
        &mut conn,
        "c1",
        json!({"name": "Creator Safety", "kind": "org"}),
        Some("g"),
    );
    agent_entity(
        &mut conn,
        "c2",
        json!({"name": "creator-safety", "kind": "org", "aliases": ["creator safety"]}),
        Some("h"),
    );
    let r = run(&mut conn, &[ros()], "2026-12-11");
    assert_eq!(r.private_conflict.len(), 1, "{r:?}");
    assert_eq!(r.ambiguous.len(), 1, "{r:?}");
    assert!(r.created.is_empty());

    let mut conn = test_db();
    let clash = snap(json!({"source": "a", "entities": [
        {"key": "x", "name": "Same", "kind": "org", "content": "one"}
    ]}));
    let clash2 = snap(json!({"source": "b", "entities": [
        {"key": "y", "name": "Other", "kind": "org", "content": "two", "aliases": ["same"]}
    ]}));
    let r = run(&mut conn, &[clash, clash2], "2026-12-11");
    assert_eq!(r.conflict.len(), 2, "{r:?}");
}

#[test]
fn two_files_for_one_source_are_rejected_and_dry_run_writes_nothing() {
    let mut conn = test_db();
    assert!(seed(&mut conn, &[ros(), ros()], &embed, &[], "d", false).is_err());
    let r = seed(&mut conn, &[ros()], &embed, &[], "d", true).unwrap();
    assert_eq!(r.created.len(), 2);
    assert_eq!(count(&conn, "SELECT COUNT(*) FROM memories"), 0);
}

#[test]
fn a_fork_is_merged_by_the_next_seed() {
    let mut conn = test_db();
    run(&mut conn, &[workspace("core", false)], "2026-12-11");
    let h = head(&conn, "workspace:rm3");
    let mut m = meta(&conn, &h);
    m["local"] = json!({"aliases": ["fork"]});
    // A second active row with the same key, as an unsynced edit elsewhere would leave.
    let new = NewMemory::new(
        "The RM3 product.",
        MemoryType::Entity,
        Scope::Global,
        None,
        1.0,
        Some(&m),
    );
    store_new_memory(&mut conn, &new, &embed("fork").unwrap(), None).unwrap();
    assert_eq!(key_heads(&conn, "workspace:rm3").unwrap().len(), 2);
    run(&mut conn, &[workspace("core", false)], "2026-12-12");
    assert_eq!(key_heads(&conn, "workspace:rm3").unwrap().len(), 1);
}
