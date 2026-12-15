//! F3: group-scoped writes filed in the fallback group are flagged on store, and the
//! `misfiled` review queue lists memories whose linked entities live in another group.
//! All content is synthetic.

mod helpers;

use helpers::{test_db, test_embedding};
use loci::config::LociConfig;
use loci::db;
use loci::embedding::EmbeddingProvider;
use loci::memory::review::{ReviewConfig, queue_items};
use loci::memory::store::{NewMemory, store_new_memory, store_with_links};
use loci::memory::types::{MemoryType, Scope};
use loci::memory::visibility::{Mode, Visibility};
use loci::tools::LociTools;
use loci::tools::store_memory::StoreMemoryParams;
use rmcp::handler::server::wrapper::Parameters;
use rusqlite::Connection;
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};

struct FakeEmbedding;

impl EmbeddingProvider for FakeEmbedding {
    fn embed(&self, text: &str) -> anyhow::Result<Vec<f32>> {
        let mut v = vec![0.0f32; 384];
        v[text.bytes().map(usize::from).sum::<usize>() % 384] = 1.0;
        Ok(v)
    }
}

fn tools(config: LociConfig) -> LociTools {
    db::load_sqlite_vec();
    let conn = Connection::open_in_memory().unwrap();
    conn.pragma_update(None, "foreign_keys", "ON").unwrap();
    db::schema::init_schema(&conn).unwrap();
    db::migrations::run_migrations(&conn).unwrap();
    LociTools::new(
        Arc::new(Mutex::new(conn)),
        Arc::new(FakeEmbedding),
        Arc::new(config),
    )
}

fn params(content: &str, t: &str, group: Option<&str>) -> StoreMemoryParams {
    StoreMemoryParams {
        keep_history: None,
        content: content.into(),
        r#type: t.into(),
        group: group.map(str::to_string),
        scope: None,
        confidence: None,
        metadata: None,
        supersedes: None,
        about: None,
    }
}

async fn store(t: &LociTools, p: StoreMemoryParams) -> Value {
    serde_json::from_str(&t.store_memory(Parameters(p)).await.unwrap()).unwrap()
}

#[tokio::test]
async fn fallback_group_scoped_writes_say_so() {
    let t = tools(LociConfig::default());
    let r = store(&t, params("an rm3 incident today", "episodic", None)).await;
    assert_eq!(r["group_source"], "fallback");
    let hint = r["hint"].as_str().unwrap();
    assert!(
        hint.contains("keep_history") && hint.contains("\"default\""),
        "{hint}"
    );
    // Global writes and explicit groups are not flagged.
    let r = store(&t, params("a global fact", "semantic", None)).await;
    assert!(r.get("group_source").is_none(), "{r}");
    let r = store(&t, params("another incident", "episodic", Some("rm3"))).await;
    assert!(r.get("group_source").is_none(), "{r}");
}

#[tokio::test]
async fn mapped_writes_are_not_flagged() {
    let mut config = LociConfig::default();
    config.storage.default_group = "rm3".into();
    config.storage.group_mapped = true;
    let t = tools(config);
    let r = store(&t, params("an rm3 incident today", "episodic", None)).await;
    assert!(r.get("group_source").is_none(), "{r}");

    let mut config = LociConfig::default();
    config.storage.group_from_env = true;
    let t = tools(config);
    let r = store(&t, params("an incident", "episodic", None)).await;
    assert!(r.get("group_source").is_none(), "{r}");
}

fn vis() -> Visibility {
    Visibility::new("default", Mode::Rank, &[])
}

fn entity(conn: &mut Connection, name: &str, seed: u8) -> String {
    let meta = json!({"name": name, "kind": "service"});
    let new = NewMemory::new(
        name,
        MemoryType::Entity,
        Scope::Global,
        None,
        1.0,
        Some(&meta),
    );
    store_new_memory(conn, &new, &test_embedding(seed), Some(0.92))
        .unwrap()
        .id
}

fn linked(conn: &mut Connection, text: &str, group: &str, seed: u8, about: &[&str]) -> String {
    let new = NewMemory::new(
        text,
        MemoryType::Episodic,
        Scope::Group,
        Some(group),
        1.0,
        None,
    );
    let about: Vec<String> = about.iter().map(|s| s.to_string()).collect();
    store_with_links(conn, &new, &test_embedding(seed), None, &about, &vis())
        .unwrap()
        .0
        .id
}

fn misfiled(conn: &Connection) -> Vec<(String, Value)> {
    queue_items(conn, "misfiled", &vis(), &ReviewConfig::default())
        .unwrap()
        .into_iter()
        .map(|i| (i.id, i.details))
        .collect()
}

#[test]
fn a_memory_whose_entities_live_elsewhere_is_listed() {
    let mut conn = test_db();
    let svc = entity(&mut conn, "Alpha Service", 1);
    let other = entity(&mut conn, "Beta Service", 2);
    // 12 of Alpha's 15 group-scoped memories end up in rm3: 80%.
    for i in 0..12u8 {
        linked(
            &mut conn,
            &format!("alpha incident {i}"),
            "rm3",
            60 + i,
            &[&svc],
        );
    }
    // Beta's memories are split between groups.
    for i in 0..3u8 {
        linked(
            &mut conn,
            &format!("beta rm3 note {i}"),
            "rm3",
            20 + i,
            &[&other],
        );
        linked(
            &mut conn,
            &format!("beta home note {i}"),
            "home",
            30 + i,
            &[&other],
        );
    }
    let lost = linked(
        &mut conn,
        "alpha incident, filed at home",
        "default",
        40,
        &[&svc],
    );
    let mixed = linked(
        &mut conn,
        "alpha and beta, filed at home",
        "default",
        41,
        &[&svc, &other],
    );
    // An entity with too few group-scoped links abstains.
    let quiet = entity(&mut conn, "Gamma Service", 3);
    let with_quiet = linked(
        &mut conn,
        "alpha and gamma, filed at home",
        "default",
        42,
        &[&svc, &quiet],
    );
    let got = misfiled(&conn);
    let ids: Vec<&str> = got.iter().map(|(id, _)| id.as_str()).collect();
    assert!(ids.contains(&lost.as_str()), "{got:?}");
    assert!(ids.contains(&with_quiet.as_str()), "{got:?}");
    assert!(!ids.contains(&mixed.as_str()), "{got:?}");
    assert_eq!(ids.len(), 2, "rm3's own memories are not misfiled: {got:?}");
    let (_, d) = got.iter().find(|(id, _)| *id == lost).unwrap();
    assert_eq!(d["group"], "default");
    assert_eq!(d["suggested_group"], "rm3");
    assert!(d["fix"].as_str().unwrap().contains("keep_history"));
}

#[test]
fn global_memories_do_not_vote_and_are_never_listed() {
    let mut conn = test_db();
    let svc = entity(&mut conn, "Alpha Service", 1);
    for i in 0..5u8 {
        linked(
            &mut conn,
            &format!("alpha incident {i}"),
            "rm3",
            10 + i,
            &[&svc],
        );
    }
    // Ten global facts about it in default: they don't change the vote.
    for i in 0..10u8 {
        let text = format!("alpha global fact {i}");
        let new = NewMemory::new(
            &text,
            MemoryType::Semantic,
            Scope::Global,
            Some("default"),
            1.0,
            None,
        );
        store_with_links(
            &mut conn,
            &new,
            &test_embedding(50 + i),
            None,
            std::slice::from_ref(&svc),
            &vis(),
        )
        .unwrap();
    }
    let lost = linked(
        &mut conn,
        "alpha incident, filed at home",
        "default",
        40,
        &[&svc],
    );
    let got = misfiled(&conn);
    assert_eq!(got.len(), 1, "{got:?}");
    assert_eq!(got[0].0, lost);
}

#[test]
fn isolated_groups_never_vote_or_receive() {
    let mut conn = test_db();
    let svc = entity(&mut conn, "Alpha Service", 1);
    for i in 0..6u8 {
        linked(
            &mut conn,
            &format!("ingested alpha note {i}"),
            "inbox",
            10 + i,
            &[&svc],
        );
    }
    linked(
        &mut conn,
        "alpha incident, filed at home",
        "default",
        40,
        &[&svc],
    );
    // Without isolation the inbox group wins the vote.
    assert_eq!(misfiled(&conn).len(), 1);
    let iso = Visibility::new("default", Mode::Rank, &["inbox".to_string()]);
    let got = queue_items(&conn, "misfiled", &iso, &ReviewConfig::default()).unwrap();
    assert!(got.is_empty(), "{got:?}");
}

#[test]
fn an_isolated_callers_own_memories_still_vote_and_never_move_out() {
    let mut conn = test_db();
    let svc = entity(&mut conn, "Alpha Service", 1);
    for i in 0..10u8 {
        linked(
            &mut conn,
            &format!("ingested alpha note {i}"),
            "inbox",
            10 + i,
            &[&svc],
        );
    }
    for i in 0..5u8 {
        linked(
            &mut conn,
            &format!("alpha incident {i}"),
            "rm3",
            30 + i,
            &[&svc],
        );
    }
    let iso = Visibility::new("inbox", Mode::Rank, &["inbox".to_string()]);
    let got = queue_items(&conn, "misfiled", &iso, &ReviewConfig::default()).unwrap();
    assert!(got.is_empty(), "{got:?}");
}
