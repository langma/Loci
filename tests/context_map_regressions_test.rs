//! Regressions from the step-1 code review (round 1). All content is synthetic.

mod helpers;

use helpers::{test_db, test_embedding};
use loci::config::LociConfig;
use loci::embedding::EmbeddingProvider;
use loci::memory::about::{about_id, effective_links};
use loci::memory::relations::{DeleteTarget, RelationSpec, delete_relations, store_relations};
use loci::memory::store::{NewMemory, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use loci::memory::visibility::{Mode, Visibility};
use loci::sync::ops::{OP_VERSION, Op, OpEnvelope, PutRelation};
use loci::tools::LociTools;
use rmcp::handler::server::wrapper::Parameters;
use rusqlite::Connection;
use serde_json::json;
use std::sync::{Arc, Mutex};

fn put(
    conn: &mut Connection,
    text: &str,
    t: MemoryType,
    scope: Scope,
    group: Option<&str>,
    meta: Option<serde_json::Value>,
    seed: u8,
) -> String {
    let new = NewMemory::new(text, t, scope, group, 1.0, meta.as_ref());
    store_new_memory(conn, &new, &test_embedding(seed), Some(0.92))
        .unwrap()
        .id
}

fn entity(conn: &mut Connection, name: &str, group: &str, scope: Scope, seed: u8) -> String {
    put(
        conn,
        name,
        MemoryType::Entity,
        scope,
        Some(group),
        Some(json!({"name": name, "kind": "service"})),
        seed,
    )
}

fn env(op_id: &str, op: Op) -> OpEnvelope {
    OpEnvelope {
        v: OP_VERSION,
        op_id: op_id.into(),
        ts: format!("2026-01-01T00:00:0{}Z", &op_id[op_id.len() - 1..]),
        origin: "remote".into(),
        op,
    }
}

fn apply(conn: &mut Connection, e: &OpEnvelope) {
    let tx = conn.transaction().unwrap();
    let mut stats = Default::default();
    loci::sync::apply::apply_op(&tx, e, &mut |_| Ok(vec![0.0; 384]), &mut stats).unwrap();
    tx.commit().unwrap();
}

#[test]
fn historical_and_canonical_about_rows_converge_in_both_orders() {
    let mut counts = Vec::new();
    for order in [[0usize, 1], [1, 0]] {
        let mut conn = test_db();
        let e = entity(&mut conn, "Svc", "g", Scope::Global, 1);
        let m = put(
            &mut conn,
            "fact",
            MemoryType::Semantic,
            Scope::Global,
            Some("g"),
            None,
            2,
        );
        let h = "01900000-0000-7000-8000-0000000000aa".to_string();
        let c = about_id(&m, &e);
        let rel = |id: &str| PutRelation {
            id: id.into(),
            subject_id: m.clone(),
            predicate: "about".into(),
            object_id: e.clone(),
            created_at: "2026-01-01T00:00:00Z".into(),
        };
        let puts = [
            env("op1", Op::RelationPut { relation: rel(&h) }),
            env("op2", Op::RelationPut { relation: rel(&c) }),
        ];
        for i in order {
            apply(&mut conn, &puts[i]);
        }
        apply(&mut conn, &env("op3", Op::RelationDelete { id: h.clone() }));
        counts.push(
            effective_links(&conn, &m, &Visibility::wall("g"))
                .unwrap()
                .len(),
        );
    }
    assert_eq!(counts[0], counts[1], "delivery order is not observable");
    // Received deletes stay raw: deleting H alone leaves C. A local pair delete emits both.
    assert_eq!(counts[0], 1);
}

struct Fake;
impl EmbeddingProvider for Fake {
    fn embed(&self, text: &str) -> anyhow::Result<Vec<f32>> {
        let mut v = vec![0.0f32; 384];
        v[text.bytes().map(usize::from).sum::<usize>() % 384] = 1.0;
        Ok(v)
    }
}

fn tools(config: LociConfig) -> (LociTools, Arc<Mutex<Connection>>) {
    let db = Arc::new(Mutex::new(test_db()));
    (
        LociTools::new(db.clone(), Arc::new(Fake), Arc::new(config)),
        db,
    )
}

fn store_params(
    content: &str,
    group: Option<&str>,
    supersedes: Option<String>,
    about: Option<Vec<String>>,
) -> loci::tools::store_memory::StoreMemoryParams {
    loci::tools::store_memory::StoreMemoryParams {
        keep_history: None,
        content: content.into(),
        r#type: "semantic".into(),
        group: group.map(str::to_string),
        scope: None,
        confidence: None,
        metadata: None,
        supersedes,
        about,
    }
}

#[tokio::test]
async fn a_replacement_keeps_the_callers_visibility_and_an_inherited_null_group() {
    let mut config = LociConfig::default();
    config.storage.default_group = "diary".into();
    config.storage.group_visibility = "rank".into();
    config.storage.isolated_groups = vec!["diary".into()];
    let (t, db) = tools(config);
    let (work, old, hidden) = {
        let mut c = db.lock().unwrap();
        let work = put(
            &mut c,
            "work global fact",
            MemoryType::Semantic,
            Scope::Global,
            Some("work"),
            None,
            5,
        );
        let old = put(
            &mut c,
            "null group fact",
            MemoryType::Semantic,
            Scope::Global,
            None,
            None,
            3,
        );
        let hidden = entity(&mut c, "Work Secret", "work", Scope::Group, 4);
        (work, old, hidden)
    };
    // The caller is diary (isolated): replacing a work fact does not make it a work
    // caller, so it cannot link a work-only entity.
    let r = t
        .store_memory(Parameters(store_params(
            "work global fact v2",
            None,
            Some(work),
            Some(vec![hidden]),
        )))
        .await;
    assert!(r.is_err(), "{r:?}");
    let r: serde_json::Value = serde_json::from_str(
        &t.store_memory(Parameters(store_params(
            "null group fact v2",
            None,
            Some(old),
            None,
        )))
        .await
        .unwrap(),
    )
    .unwrap();
    let c = db.lock().unwrap();
    let g: Option<String> = c
        .query_row(
            "SELECT source_group FROM memories WHERE id = ?1",
            [r["id"].as_str().unwrap()],
            |x| x.get(0),
        )
        .unwrap();
    assert_eq!(g, None, "the inherited NULL group stays NULL");
    let body: String = c
        .query_row(
            "SELECT body FROM op_log WHERE kind = 'memory.put' AND memory_id = ?1",
            [r["id"].as_str().unwrap()],
            |x| x.get(0),
        )
        .unwrap();
    assert!(
        body.contains("\"source_group\":null") || !body.contains("source_group\":\"diary"),
        "{body}"
    );
}

#[tokio::test]
async fn a_failing_suggestion_never_turns_a_committed_store_into_an_error() {
    let (t, db) = tools(LociConfig::default());
    {
        // An entity whose lineage is too deep makes suggestion lookup fail.
        let mut c = db.lock().unwrap();
        let mut prev = entity(&mut c, "Deep Service", "default", Scope::Global, 1);
        for i in 0..300u32 {
            let meta = json!({"name": "Deep Service", "kind": "service"});
            let mut new = NewMemory::new(
                "deep",
                MemoryType::Entity,
                Scope::Global,
                Some("default"),
                1.0,
                Some(&meta),
            );
            new.supersedes = Some(&prev);
            prev = store_new_memory(
                &mut c,
                &new,
                &test_embedding((i % 200) as u8 + 20),
                Some(0.92),
            )
            .unwrap()
            .id;
        }
    }
    let r = t
        .store_memory(Parameters(store_params(
            "the deep service is slow",
            None,
            None,
            None,
        )))
        .await;
    assert!(r.is_ok(), "{r:?}");
}

#[test]
fn import_deferral_is_idempotent_and_drains_at_import_completion() {
    use loci::cli::export::{ExportData, collect_export};
    use loci::cli::import::import_data;
    let mut src = test_db();
    let e = entity(&mut src, "Imported", "g", Scope::Global, 1);
    let m = put(
        &mut src,
        "imported fact",
        MemoryType::Semantic,
        Scope::Global,
        Some("g"),
        None,
        2,
    );
    store_relations(
        &mut src,
        &[RelationSpec {
            subject_id: m.clone(),
            predicate: "about".into(),
            object_id: e,
        }],
        &Visibility::wall("g"),
    )
    .unwrap();
    let full = collect_export(&src).unwrap();
    let rel_only = ExportData {
        memories: vec![],
        relations: full.relations.clone(),
    };
    let mut a = test_db();
    let embed = |t: &str| -> anyhow::Result<Vec<f32>> { Fake.embed(t) };
    for _ in 0..2 {
        import_data(&mut a, &rel_only, &mut |t| embed(t)).unwrap();
    }
    let count = |c: &Connection, sql: &str| -> i64 { c.query_row(sql, [], |r| r.get(0)).unwrap() };
    assert_eq!(
        count(
            &a,
            "SELECT COUNT(*) FROM op_log WHERE kind = 'relation.put'"
        ),
        1
    );
    assert_eq!(count(&a, "SELECT COUNT(*) FROM deferred_ops"), 1);
    let mems_only = ExportData {
        memories: full.memories.clone(),
        relations: vec![],
    };
    import_data(&mut a, &mems_only, &mut |t| embed(t)).unwrap();
    assert_eq!(
        effective_links(&a, &m, &Visibility::wall("g"))
            .unwrap()
            .len(),
        1,
        "landed without a sync"
    );
    assert_eq!(count(&a, "SELECT COUNT(*) FROM deferred_ops"), 0);
    assert_eq!(
        count(
            &a,
            "SELECT COUNT(*) FROM op_log WHERE kind = 'relation.put'"
        ),
        1
    );
}

#[test]
fn a_pair_can_be_rejected_before_its_entity_arrives() {
    let mut conn = test_db();
    let m = put(
        &mut conn,
        "fact",
        MemoryType::Semantic,
        Scope::Global,
        Some("g"),
        None,
        1,
    );
    let late = "01900000-0000-7000-8000-0000000000bb";
    delete_relations(
        &mut conn,
        &[DeleteTarget::Pair {
            subject_id: m.clone(),
            object_id: late.into(),
        }],
        &Visibility::wall("g"),
    )
    .unwrap();
    assert!(
        delete_relations(
            &mut conn,
            &[DeleteTarget::Pair {
                subject_id: m,
                object_id: "No Such Name".into()
            }],
            &Visibility::wall("g")
        )
        .is_err()
    );
}

#[test]
fn inspecting_a_superseded_entity_counts_like_pull() {
    let mut conn = test_db();
    let vis = Visibility::wall("g");
    let e1 = entity(&mut conn, "Hist", "g", Scope::Global, 1);
    let m = put(
        &mut conn,
        "fact",
        MemoryType::Semantic,
        Scope::Global,
        Some("g"),
        None,
        2,
    );
    store_relations(
        &mut conn,
        &[RelationSpec {
            subject_id: m.clone(),
            predicate: "about".into(),
            object_id: e1.clone(),
        }],
        &vis,
    )
    .unwrap();
    let meta = json!({"name": "Hist", "kind": "service"});
    let mut new = NewMemory::new(
        "hist v2",
        MemoryType::Entity,
        Scope::Global,
        Some("g"),
        1.0,
        Some(&meta),
    );
    new.supersedes = Some(&e1);
    let e2 = store_new_memory(&mut conn, &new, &test_embedding(3), Some(0.92))
        .unwrap()
        .id;
    delete_relations(
        &mut conn,
        &[DeleteTarget::Pair {
            subject_id: m,
            object_id: e2,
        }],
        &vis,
    )
    .unwrap();
    let r =
        loci::memory::search::inspect_with_links(&conn, &e1, true, false, Default::default(), &vis)
            .unwrap();
    assert_eq!(r.linked_memories, Some(0));
}

#[test]
fn list_about_has_the_same_cap_as_recall() {
    use loci::memory::list::{ListFilter, list_memories};
    let mut conn = test_db();
    let e = entity(&mut conn, "Big", "g", Scope::Global, 1);
    let tx = conn.transaction().unwrap();
    for i in 0..5001 {
        let id = format!("01900000-0000-7000-8000-{i:012}");
        tx.execute("INSERT INTO memories (id, type, content, scope, source_group, created_at, updated_at) VALUES (?1, 'semantic', 'bulk', 'global', 'g', '2027-01-01T00:00:00Z', '2027-01-01T00:00:00Z')", [&id]).unwrap();
        tx.execute("INSERT INTO entity_relations (id, subject_id, predicate, object_id, created_at) VALUES (?1, ?2, 'about', ?3, '2027-01-01T00:00:00Z')", rusqlite::params![about_id(&id, &e), id, e]).unwrap();
    }
    tx.commit().unwrap();
    let f = ListFilter {
        group: "g".into(),
        about: Some(vec![e]),
        ..Default::default()
    };
    assert!(list_memories(&conn, &f, 10, None).is_err());
}

#[test]
fn hidden_links_do_not_count_toward_the_cap() {
    let mut conn = test_db();
    let e = entity(&mut conn, "Busy", "g", Scope::Global, 1);
    let tx = conn.transaction().unwrap();
    for i in 0..5001 {
        let id = format!("01900000-0000-7000-8000-{i:012}");
        tx.execute("INSERT INTO memories (id, type, content, scope, source_group, created_at, updated_at) VALUES (?1, 'semantic', 'bulk', 'group', 'other', '2027-01-01T00:00:00Z', '2027-01-01T00:00:00Z')", [&id]).unwrap();
        tx.execute("INSERT INTO entity_relations (id, subject_id, predicate, object_id, created_at) VALUES (?1, ?2, 'about', ?3, '2027-01-01T00:00:00Z')", rusqlite::params![about_id(&id, &e), id, e]).unwrap();
    }
    tx.commit().unwrap();
    let ids = loci::memory::search::linked_set(&conn, &[e], &Visibility::wall("g"), false).unwrap();
    assert!(
        ids.is_empty(),
        "group-scoped memories of another group are not selected"
    );
}

#[test]
fn the_isolated_consolidation_guard_is_rank_only() {
    use loci::memory::consolidate::{ConsolidateRequest, consolidate};
    let mut conn = test_db();
    let a = put(
        &mut conn,
        "global a",
        MemoryType::Semantic,
        Scope::Global,
        Some("work"),
        None,
        1,
    );
    let b = put(
        &mut conn,
        "global b",
        MemoryType::Semantic,
        Scope::Global,
        Some("work"),
        None,
        2,
    );
    let ids = vec![a, b];
    let vis = Visibility::new("diary", Mode::Wall, &["diary".to_string()]);
    let req = ConsolidateRequest {
        source_ids: &ids,
        content: "summary",
        memory_type: MemoryType::Semantic,
        group: "diary",
        visibility: Some(&vis),
        confidence: 1.0,
        metadata: None,
        supersede_sources: false,
    };
    consolidate(&mut conn, &req, &test_embedding(9)).unwrap();
}

#[test]
fn queryless_about_orders_by_instant_with_and_without_expansion() {
    use loci::memory::search::{SearchConfig, SearchFilter, linked_set, recall_by_query};
    let mut conn = test_db();
    let vis = Visibility::wall("g");
    let e = entity(&mut conn, "Clock", "g", Scope::Global, 1);
    // -12:00 at noon is 00:00 next day UTC: later than 23:00 UTC on the same date.
    for (id, at) in [
        (
            "01900000-0000-7000-8000-00000000000a",
            "2027-01-01T12:00:00-12:00",
        ),
        (
            "01900000-0000-7000-8000-00000000000b",
            "2027-01-01T23:00:00+00:00",
        ),
    ] {
        conn.execute("INSERT INTO memories (id, type, content, scope, source_group, confidence, created_at, updated_at) VALUES (?1, 'semantic', 'x', 'global', 'g', 0.0, ?2, ?2)", rusqlite::params![id, at]).unwrap();
        conn.execute("INSERT INTO entity_relations (id, subject_id, predicate, object_id, created_at) VALUES (?1, ?2, 'about', ?3, ?4)", rusqlite::params![about_id(id, &e), id, e, at]).unwrap();
    }
    let ids = linked_set(&conn, &[e], &vis, false).unwrap();
    let mut firsts = Vec::new();
    for expand in [false, true] {
        let f = SearchFilter {
            memory_type: None,
            scope: None,
            group: "g".into(),
            min_confidence: 0.0,
            include_superseded: false,
            expand_relations: expand,
            meta: Default::default(),
            visibility: Some(vis.clone()),
            about: Some(ids.clone()),
        };
        let c = SearchConfig {
            max_results: 1,
            track_access: false,
            mode: loci::memory::search::RetrievalMode::Lexical,
            ..Default::default()
        };
        firsts.push(
            recall_by_query(&conn, &[], "", &f, &c).unwrap().results[0]
                .id
                .clone(),
        );
    }
    assert_eq!(firsts[0], "01900000-0000-7000-8000-00000000000a");
    assert_eq!(firsts[0], firsts[1]);
}

#[test]
fn cli_search_follows_the_configured_policy() {
    let home = tempfile::tempdir().unwrap();
    let db = home.path().join("memory.db");
    {
        let mut c = loci::db::open_database(&db).unwrap();
        put(
            &mut c,
            "zebra diary entry",
            MemoryType::Semantic,
            Scope::Global,
            Some("diary"),
            None,
            1,
        );
        put(
            &mut c,
            "zebra loci note",
            MemoryType::Semantic,
            Scope::Group,
            Some("loci"),
            None,
            2,
        );
    }
    std::fs::create_dir_all(home.path().join(".loci")).unwrap();
    std::fs::write(
        home.path().join(".loci/config.toml"),
        "[storage]\ndefault_group = \"rm3\"\ngroup_visibility = \"rank\"\nisolated_groups = [\"diary\"]\n",
    )
    .unwrap();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_loci"))
        .env("HOME", home.path())
        .env("LOCI_DB", &db)
        .env("LOCI_LOG_LEVEL", "warn")
        .args(["search", "--mode", "lexical", "zebra"])
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(text.contains("loci note"), "{text}");
    assert!(!text.contains("diary entry"), "{text}");
}

// ── Code review round 2 ─────────────────────────────────────────────────────

fn count(c: &Connection, sql: &str) -> i64 {
    c.query_row(sql, [], |r| r.get(0)).unwrap()
}

fn fake_embed(t: &str) -> anyhow::Result<Vec<f32>> {
    Fake.embed(t)
}

#[test]
fn a_deferred_relation_repeated_in_a_full_export_is_published_once() {
    use loci::cli::export::{ExportData, collect_export};
    use loci::cli::import::import_data;
    let mut src = test_db();
    let e = entity(&mut src, "Full", "g", Scope::Global, 1);
    let m = put(
        &mut src,
        "full fact",
        MemoryType::Semantic,
        Scope::Global,
        Some("g"),
        None,
        2,
    );
    store_relations(
        &mut src,
        &[RelationSpec {
            subject_id: m.clone(),
            predicate: "about".into(),
            object_id: e,
        }],
        &Visibility::wall("g"),
    )
    .unwrap();
    let full = collect_export(&src).unwrap();
    let mut a = test_db();
    import_data(
        &mut a,
        &ExportData {
            memories: vec![],
            relations: full.relations.clone(),
        },
        &mut |t| fake_embed(t),
    )
    .unwrap();
    for _ in 0..2 {
        import_data(&mut a, &full, &mut |t| fake_embed(t)).unwrap();
    }
    assert_eq!(
        count(
            &a,
            "SELECT COUNT(*) FROM op_log WHERE kind = 'relation.put'"
        ),
        1
    );
    assert_eq!(count(&a, "SELECT COUNT(*) FROM deferred_ops"), 0);
    assert_eq!(
        effective_links(&a, &m, &Visibility::wall("g"))
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn a_deferred_self_relation_lands_when_its_entity_arrives() {
    use loci::cli::export::{ExportData, collect_export};
    use loci::cli::import::import_data;
    let mut src = test_db();
    let e = entity(&mut src, "Loop", "g", Scope::Global, 1);
    loci::memory::relations::store_relation(&src, &e, "uses", &e).unwrap();
    let full = collect_export(&src).unwrap();
    let mut a = test_db();
    import_data(
        &mut a,
        &ExportData {
            memories: vec![],
            relations: full.relations.clone(),
        },
        &mut |t| fake_embed(t),
    )
    .unwrap();
    import_data(
        &mut a,
        &ExportData {
            memories: full.memories.clone(),
            relations: vec![],
        },
        &mut |t| fake_embed(t),
    )
    .unwrap();
    assert_eq!(count(&a, "SELECT COUNT(*) FROM entity_relations"), 1);
    assert_eq!(count(&a, "SELECT COUNT(*) FROM deferred_ops"), 0);
}

#[test]
fn a_storage_failure_keeps_the_deferred_intent_for_a_retry() {
    use loci::cli::export::{ExportData, collect_export};
    use loci::cli::import::import_data;
    let mut src = test_db();
    let e = entity(&mut src, "Fragile", "g", Scope::Global, 1);
    let m = put(
        &mut src,
        "fragile fact",
        MemoryType::Semantic,
        Scope::Global,
        Some("g"),
        None,
        2,
    );
    store_relations(
        &mut src,
        &[RelationSpec {
            subject_id: m.clone(),
            predicate: "about".into(),
            object_id: e,
        }],
        &Visibility::wall("g"),
    )
    .unwrap();
    let full = collect_export(&src).unwrap();
    let mut a = test_db();
    import_data(
        &mut a,
        &ExportData {
            memories: vec![],
            relations: full.relations.clone(),
        },
        &mut |t| fake_embed(t),
    )
    .unwrap();
    a.execute_batch("CREATE TEMP TRIGGER fail_rel BEFORE INSERT ON entity_relations BEGIN SELECT RAISE(ABORT, 'disk on fire'); END;").unwrap();
    let mems = ExportData {
        memories: full.memories.clone(),
        relations: vec![],
    };
    assert!(import_data(&mut a, &mems, &mut |t| fake_embed(t)).is_err());
    assert_eq!(
        count(&a, "SELECT COUNT(*) FROM deferred_ops"),
        1,
        "the intent survives"
    );
    a.execute_batch("DROP TRIGGER fail_rel;").unwrap();
    import_data(&mut a, &mems, &mut |t| fake_embed(t)).unwrap();
    assert_eq!(
        effective_links(&a, &m, &Visibility::wall("g"))
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        count(
            &a,
            "SELECT COUNT(*) FROM op_log WHERE kind = 'relation.put'"
        ),
        1,
        "no republish"
    );
}

#[tokio::test]
async fn a_suggestion_failure_from_too_many_ancestors_keeps_the_store() {
    let (t, db) = tools(LociConfig::default());
    {
        // 257 ancestors pointing at one entity: lineage refuses, suggestions fail.
        let mut c = db.lock().unwrap();
        let e = entity(&mut c, "Fan Service", "default", Scope::Global, 1);
        let tx = c.transaction().unwrap();
        for i in 0..257 {
            tx.execute(
                "INSERT INTO memories (id, type, content, scope, source_group, created_at, updated_at, superseded_by) \
                 VALUES (?1, 'entity', 'old', 'global', 'default', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', ?2)",
                rusqlite::params![format!("01900000-0000-7000-8000-{i:012}"), e],
            )
            .unwrap();
        }
        tx.commit().unwrap();
    }
    let r = t
        .store_memory(Parameters(store_params(
            "the fan service is slow",
            None,
            None,
            None,
        )))
        .await;
    assert!(r.is_ok(), "{r:?}");
    let c = db.lock().unwrap();
    assert_eq!(
        count(
            &c,
            "SELECT COUNT(*) FROM memories WHERE content = 'the fan service is slow'"
        ),
        1
    );
}
