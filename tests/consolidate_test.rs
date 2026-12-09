//! Plan step 8 (consolidation): the agent writes the summary, Loci validates the
//! sources and commits it in one transaction. All content is synthetic.

mod helpers;

use helpers::{dump, test_db, test_embedding};
use loci::config::{LociConfig, MaintenanceConfig};
use loci::embedding::EmbeddingProvider;
use loci::memory::consolidate::{ConsolidateRequest, consolidate};
use loci::memory::store::{NewMemory, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use loci::tools::LociTools;
use loci::tools::consolidate_memories::ConsolidateMemoriesParams;
use rmcp::handler::server::wrapper::Parameters;
use rusqlite::Connection;
use std::sync::{Arc, Mutex};

fn put(conn: &mut Connection, content: &str, scope: Scope, group: &str, seed: u8) -> String {
    let new = NewMemory::new(content, MemoryType::Episodic, scope, Some(group), 1.0, None);
    store_new_memory(conn, &new, &test_embedding(seed), None)
        .unwrap()
        .id
}

fn req<'a>(ids: &'a [String], group: &'a str, supersede: bool) -> ConsolidateRequest<'a> {
    ConsolidateRequest {
        source_ids: ids,
        content: "synthetic lesson: the deploy needs a warm cache",
        memory_type: MemoryType::Procedural,
        group,
        confidence: 1.0,
        metadata: None,
        supersede_sources: supersede,
    }
}

fn ops(conn: &Connection) -> Vec<String> {
    conn.prepare("SELECT kind FROM op_log ORDER BY seq")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap()
}

fn state(conn: &Connection, id: &str) -> (Option<String>, String, Option<String>) {
    conn.query_row(
        "SELECT superseded_by, scope, json_extract(metadata, '$.derived_from') FROM memories WHERE id = ?1",
        [id],
        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
    )
    .unwrap()
}

#[test]
fn commits_one_put_with_derived_from_and_optional_supersedes() {
    let mut conn = test_db();
    let a = put(
        &mut conn,
        "synthetic deploy failed cold",
        Scope::Global,
        "g",
        1,
    );
    let b = put(
        &mut conn,
        "synthetic deploy failed again",
        Scope::Global,
        "g",
        2,
    );
    let before = ops(&conn).len();
    let ids = vec![a.clone(), b.clone()];
    // The summary embeds exactly like a source: dedup is off, so it is still new.
    let r = consolidate(&mut conn, &req(&ids, "g", false), &test_embedding(1)).unwrap();
    assert!(r.superseded.is_empty());
    assert_eq!(&ops(&conn)[before..], &["memory.put".to_string()]);
    let (sb, scope, derived) = state(&conn, &r.id);
    assert_eq!(sb, None);
    assert_eq!(scope, "global");
    assert_eq!(derived.unwrap(), serde_json::to_string(&ids).unwrap());
    assert_eq!(state(&conn, &a).0, None, "sources stay active");

    let c = put(&mut conn, "synthetic note c", Scope::Global, "g", 3);
    let d = put(&mut conn, "synthetic note d", Scope::Global, "g", 4);
    let before = ops(&conn).len();
    let ids = vec![c.clone(), d.clone()];
    let r = consolidate(&mut conn, &req(&ids, "g", true), &test_embedding(5)).unwrap();
    assert_eq!(r.superseded, ids);
    assert_eq!(
        &ops(&conn)[before..],
        &["memory.put", "memory.supersede", "memory.supersede"].map(String::from)
    );
    for id in [&c, &d] {
        assert_eq!(state(&conn, id).0.as_deref(), Some(r.id.as_str()));
    }
}

#[test]
fn a_group_scoped_source_makes_the_result_group_scoped() {
    let mut conn = test_db();
    let g = put(&mut conn, "synthetic group note", Scope::Group, "g", 1);
    let gl = put(
        &mut conn,
        "synthetic global note",
        Scope::Global,
        "other",
        2,
    );
    let ids = vec![gl, g];
    let r = consolidate(&mut conn, &req(&ids, "g", false), &test_embedding(3)).unwrap();
    assert_eq!(r.scope, "group");
    let group: String = conn
        .query_row(
            "SELECT source_group FROM memories WHERE id = ?1",
            [&r.id],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(group, "g");
}

#[test]
fn sources_from_another_group_or_stale_ones_are_rejected_with_nothing_written() {
    let mut conn = test_db();
    let mine = put(&mut conn, "synthetic mine", Scope::Group, "g", 1);
    let theirs = put(&mut conn, "synthetic theirs", Scope::Group, "other", 2);
    let stale = put(&mut conn, "synthetic stale", Scope::Global, "g", 3);
    let replacement = put(&mut conn, "synthetic replacement", Scope::Global, "g", 4);
    // Superseded after the agent selected it, before the commit.
    conn.execute(
        "UPDATE memories SET superseded_by = ?1 WHERE id = ?2",
        [&replacement, &stale],
    )
    .unwrap();
    let before = dump(&conn);
    for (ids, needle) in [
        (vec![mine.clone(), theirs.clone()], "not found"),
        (vec![mine.clone(), stale.clone()], "already superseded"),
        (vec![mine.clone(), "missing-id".to_string()], "not found"),
        (vec![], "must not be empty"),
        (vec![mine.clone(), mine.clone()], "duplicate"),
        ((0..51).map(|i| format!("id-{i}")).collect(), "at most 50"),
    ] {
        for supersede in [false, true] {
            let err = consolidate(&mut conn, &req(&ids, "g", supersede), &test_embedding(9))
                .unwrap_err()
                .to_string();
            assert!(err.contains(needle), "{err}");
            assert_eq!(dump(&conn), before, "rolled back: {needle}");
        }
    }
    // The hidden source's existence is not revealed.
    let err = consolidate(
        &mut conn,
        &req(std::slice::from_ref(&theirs), "g", false),
        &test_embedding(9),
    )
    .unwrap_err()
    .to_string();
    assert!(!err.contains("other") && err.contains(&theirs));
}

#[test]
fn compact_candidates_lists_bundles_without_changing_anything() {
    let mut conn = test_db();
    for i in 0..3 {
        let text = format!("synthetic old episode {i}");
        let mut new = NewMemory::new(
            &text,
            MemoryType::Episodic,
            Scope::Group,
            Some("g"),
            1.0,
            None,
        );
        let ts = format!("2025-06-03T10:00:0{i}+00:00");
        new.created_at = Some(&ts);
        store_new_memory(&mut conn, &new, &test_embedding(10 + i), None).unwrap();
    }
    let before = dump(&conn);
    let config = MaintenanceConfig {
        compaction_min_group_size: 3,
        compaction_age_days: 1,
        ..Default::default()
    };
    let bundles = loci::memory::maintenance::candidate_bundles(&conn, &config).unwrap();
    assert_eq!(dump(&conn), before);
    assert_eq!(bundles.len(), 1);
    let json = serde_json::to_value(&bundles[0]).unwrap();
    assert_eq!(json["kind"], "compaction");
    assert_eq!(json["sources"].as_array().unwrap().len(), 3);
    assert_eq!(json["sources"][0]["content"], "synthetic old episode 0");
    // Feeding a bundle back through consolidate works.
    let ids: Vec<String> = bundles[0].sources.iter().map(|s| s.id.clone()).collect();
    consolidate(&mut conn, &req(&ids, "g", true), &test_embedding(50)).unwrap();
}

static EMBED_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

struct Embed;
impl EmbeddingProvider for Embed {
    fn embed(&self, _: &str) -> anyhow::Result<Vec<f32>> {
        EMBED_CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(test_embedding(77))
    }
}

#[tokio::test]
async fn the_tool_validates_before_embedding_and_commits() {
    let mut conn = test_db();
    let a = put(&mut conn, "synthetic a", Scope::Global, "default", 1);
    let tools = LociTools::new(
        Arc::new(Mutex::new(conn)),
        Arc::new(Embed),
        Arc::new(LociConfig::default()),
    );
    let params = |ids: Vec<String>, meta: Option<serde_json::Value>| ConsolidateMemoriesParams {
        source_ids: ids,
        content: "synthetic lesson".into(),
        r#type: "procedural".into(),
        metadata: meta,
        ..Default::default()
    };
    let err = tools
        .consolidate_memories(Parameters(params(
            vec![a.clone()],
            Some(serde_json::json!({"derived_from": ["x"]})),
        )))
        .await
        .unwrap_err();
    assert!(err.contains("derived_from"), "{err}");
    // Rejected before embedding: duplicates, empty lists, a forged derived_from.
    let calls = EMBED_CALLS.load(std::sync::atomic::Ordering::SeqCst);
    for bad in [vec![a.clone(), a.clone()], vec![]] {
        assert!(
            tools
                .consolidate_memories(Parameters(params(bad, None)))
                .await
                .is_err()
        );
    }
    assert_eq!(EMBED_CALLS.load(std::sync::atomic::Ordering::SeqCst), calls);
    // store_memory can't forge derived_from either.
    let forged = tools
        .store_memory(Parameters(loci::tools::store_memory::StoreMemoryParams {
            content: "synthetic forged".into(),
            r#type: "semantic".into(),
            group: None,
            scope: None,
            confidence: None,
            metadata: Some(serde_json::json!({"derived_from": [a.clone()]})),
            supersedes: None,
        }))
        .await
        .unwrap_err();
    assert!(forged.contains("derived_from"), "{forged}");
    let ok: serde_json::Value = serde_json::from_str(
        &tools
            .consolidate_memories(Parameters(params(
                vec![a.clone()],
                Some(serde_json::json!({"source": "PROJ-9"})),
            )))
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(ok["derived_from"][0], a.as_str());
    assert_eq!(ok["type"], "procedural");
}

#[test]
fn a_failure_after_the_insert_rolls_everything_back() {
    let mut conn = test_db();
    let a = put(&mut conn, "synthetic a", Scope::Global, "g", 1);
    let b = put(&mut conn, "synthetic b", Scope::Global, "g", 2);
    // Fails on the first supersede update, after the new memory and its put op exist.
    conn.execute_batch(
        "CREATE TEMP TRIGGER block BEFORE UPDATE OF superseded_by ON memories \
         BEGIN SELECT RAISE(ABORT, 'blocked'); END;",
    )
    .unwrap();
    let before = dump(&conn);
    let ids = vec![a, b];
    let err = consolidate(&mut conn, &req(&ids, "g", true), &test_embedding(9))
        .unwrap_err()
        .to_string();
    assert!(err.contains("blocked"), "{err}");
    assert_eq!(dump(&conn), before, "no orphan memory or put op");
}

#[test]
fn promotion_bundles_carry_scope_and_group_for_splitting() {
    let mut conn = test_db();
    let v = |seed: f32| {
        let mut e = vec![0.0f32; 384];
        e[5] = 1.0;
        e[6] = seed;
        let n = e.iter().map(|x| x * x).sum::<f32>().sqrt();
        e.iter().map(|x| x / n).collect::<Vec<f32>>()
    };
    let mut ids = Vec::new();
    for (i, (scope, group)) in [
        (Scope::Group, "g"),
        (Scope::Group, "h"),
        (Scope::Global, "g"),
    ]
    .into_iter()
    .enumerate()
    {
        let new = NewMemory::new(
            "synthetic recurring fact",
            MemoryType::Episodic,
            scope,
            Some(group),
            1.0,
            None,
        );
        ids.push(
            store_new_memory(&mut conn, &new, &v(0.01 * i as f32), None)
                .unwrap()
                .id,
        );
    }
    let config = MaintenanceConfig {
        promotion_threshold: 3,
        ..Default::default()
    };
    let bundles = loci::memory::maintenance::candidate_bundles(&conn, &config).unwrap();
    let p = bundles
        .iter()
        .find(|b| b.kind == "promotion")
        .expect("promotion bundle");
    let groups: Vec<(&str, Option<&str>)> = p
        .sources
        .iter()
        .map(|s| (s.scope.as_str(), s.source_group.as_deref()))
        .collect();
    assert!(groups.contains(&("group", Some("h"))));
    // As a whole it can't be consolidated from one group; split by group it can.
    let all: Vec<String> = p.sources.iter().map(|s| s.id.clone()).collect();
    assert!(consolidate(&mut conn, &req(&all, "g", false), &test_embedding(40)).is_err());
    let for_g: Vec<String> = p
        .sources
        .iter()
        .filter(|s| s.scope == "global" || s.source_group.as_deref() == Some("g"))
        .map(|s| s.id.clone())
        .collect();
    assert_eq!(for_g.len(), 2);
    consolidate(&mut conn, &req(&for_g, "g", false), &test_embedding(41)).unwrap();
}
