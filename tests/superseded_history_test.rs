//! Plan step 3b: superseded history in recall. `include_superseded` (query mode only)
//! returns superseded memories with their stored `superseded_by` pointer and a derived
//! `successor_status`; forgotten memories never come back from a query; ID hydration
//! returns any existing ID. All content is synthetic.

mod helpers;

use helpers::{test_db, test_embedding};
use loci::config::LociConfig;
use loci::embedding::EmbeddingProvider;
use loci::memory::forget::forget_memory;
use loci::memory::store::store_memory;
use loci::memory::types::{MemoryType, Scope};
use loci::tools::LociTools;
use loci::tools::recall_memory::RecallMemoryParams;
use rmcp::handler::server::wrapper::Parameters;
use rusqlite::Connection;
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

/// Every query embeds to the same vector; stored memories use distinct seeds, so the
/// vector channel returns all of them and dedup never fires between them.
struct QueryEmbed;
impl EmbeddingProvider for QueryEmbed {
    fn embed(&self, _: &str) -> anyhow::Result<Vec<f32>> {
        Ok(test_embedding(0))
    }
}

fn put(conn: &mut Connection, content: &str, seed: u8, sup: Option<&str>) -> String {
    store_memory(
        conn,
        content,
        MemoryType::Semantic,
        Scope::Global,
        Some("default"),
        0.9,
        None,
        sup,
        &test_embedding(seed),
        0.92,
    )
    .unwrap()
    .id
}

struct Fixture {
    tools: LociTools,
    db: Arc<Mutex<Connection>>,
    /// a1 -> a2 -> a3 (a3 active).
    a: [String; 3],
    /// b1 -> b2, then b2 soft-forgotten.
    b: [String; 2],
    /// c1 -> c2, then c2 hard-deleted.
    c: [String; 2],
    /// Never superseded.
    plain: String,
}

fn fixture() -> Fixture {
    let mut conn = test_db();
    let a1 = put(&mut conn, "synthetic chain v1", 1, None);
    let a2 = put(&mut conn, "synthetic chain v2", 2, Some(&a1));
    let a3 = put(&mut conn, "synthetic chain v3", 3, Some(&a2));
    let b1 = put(&mut conn, "synthetic forgotten-successor v1", 4, None);
    let b2 = put(&mut conn, "synthetic forgotten-successor v2", 5, Some(&b1));
    forget_memory(&mut conn, &b2, None, false).unwrap();
    let c1 = put(&mut conn, "synthetic deleted-successor v1", 6, None);
    let c2 = put(&mut conn, "synthetic deleted-successor v2", 7, Some(&c1));
    forget_memory(&mut conn, &c2, None, true).unwrap();
    let plain = put(&mut conn, "synthetic plain fact", 8, None);
    let (tools, db) = tools_for(conn);
    Fixture {
        tools,
        db,
        a: [a1, a2, a3],
        b: [b1, b2],
        c: [c1, c2],
        plain,
    }
}

fn tools_for(conn: Connection) -> (LociTools, Arc<Mutex<Connection>>) {
    let db = Arc::new(Mutex::new(conn));
    let tools = LociTools::new(
        Arc::clone(&db),
        Arc::new(QueryEmbed),
        Arc::new(LociConfig::default()),
    );
    (tools, db)
}

fn params(ids: Option<Vec<String>>, summary: bool, flag: Option<bool>) -> RecallMemoryParams {
    RecallMemoryParams {
        about: None,
        query: if ids.is_none() {
            Some("synthetic".into())
        } else {
            None
        },
        ids,
        r#type: None,
        scope: None,
        group: None,
        max_results: Some(20),
        summary_only: Some(summary),
        token_budget: Some(100_000),
        min_confidence: None,
        include_superseded: flag,
        expand_relations: None,
        track_access: None,
        explain: None,
        mode: None,
        min_similarity: None,
        filters: Default::default(),
    }
}

/// Results keyed by ID: (superseded_by, successor_status), `None` when the key is absent.
type Seen = BTreeMap<String, (Option<String>, Option<String>)>;

async fn recall(tools: &LociTools, p: RecallMemoryParams) -> Seen {
    let json: Value =
        serde_json::from_str(&tools.recall_memory(Parameters(p)).await.unwrap()).unwrap();
    json["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let s = |k: &str| r.get(k).map(|v| v.as_str().unwrap().to_string());
            (
                s("id").unwrap(),
                (s("superseded_by"), s("successor_status")),
            )
        })
        .collect()
}

fn entry(by: &str, status: &str) -> (Option<String>, Option<String>) {
    (Some(by.to_string()), Some(status.to_string()))
}

#[tokio::test]
async fn query_mode_without_the_flag_returns_only_active_memories_without_new_fields() {
    let f = fixture();
    for summary in [false, true] {
        for flag in [None, Some(false)] {
            let seen = recall(&f.tools, params(None, summary, flag)).await;
            let ids: Vec<&String> = seen.keys().collect();
            let mut want = vec![&f.a[2], &f.plain];
            want.sort();
            assert_eq!(ids, want, "summary={summary} flag={flag:?}");
            assert!(
                seen.values().all(|v| *v == (None, None)),
                "active rows carry no history fields: {seen:?}"
            );
        }
    }
}

#[tokio::test]
async fn query_mode_with_the_flag_returns_history_with_pointers_and_successor_status() {
    let f = fixture();
    for summary in [false, true] {
        let seen = recall(&f.tools, params(None, summary, Some(true))).await;
        let mut want = Seen::new();
        // Chain: a1's successor a2 is itself superseded; a2's successor a3 is active.
        want.insert(f.a[0].clone(), entry(&f.a[1], "superseded"));
        want.insert(f.a[1].clone(), entry(&f.a[2], "active"));
        want.insert(f.a[2].clone(), (None, None));
        // Forgotten successor: b1 is returned, b2 (forgotten) never is.
        want.insert(f.b[0].clone(), entry(&f.b[1], "forgotten"));
        // Hard-deleted successor: the dangling pointer is kept, reported as missing.
        want.insert(f.c[0].clone(), entry(&f.c[1], "missing"));
        want.insert(f.plain.clone(), (None, None));
        assert_eq!(seen, want, "summary={summary}");
    }
}

#[tokio::test]
async fn id_hydration_returns_any_existing_id_whatever_the_flag() {
    let f = fixture();
    let ids = vec![
        f.a[0].clone(),
        f.a[2].clone(),
        f.b[1].clone(),
        f.c[0].clone(),
        f.c[1].clone(), // hard-deleted: not returned
    ];
    for summary in [false, true] {
        for flag in [None, Some(false), Some(true)] {
            let seen = recall(&f.tools, params(Some(ids.clone()), summary, flag)).await;
            let mut want = Seen::new();
            want.insert(f.a[0].clone(), entry(&f.a[1], "superseded"));
            want.insert(f.a[2].clone(), (None, None));
            // A forgotten memory shows the stored marker and no successor status.
            want.insert(f.b[1].clone(), (Some("forgotten".into()), None));
            want.insert(f.c[0].clone(), entry(&f.c[1], "missing"));
            assert_eq!(seen, want, "summary={summary} flag={flag:?}");
        }
    }
}

#[tokio::test]
async fn a_fork_reports_the_winning_successor_and_keeps_the_loser_active() {
    fn embed(text: &str) -> anyhow::Result<Vec<f32>> {
        let seed = text.bytes().fold(0u8, |a, b| a.wrapping_add(b));
        Ok(test_embedding(seed.max(1)))
    }
    let dir = tempfile::tempdir().unwrap();
    let (mut a, mut b) = (test_db(), test_db());
    let x = put(&mut a, "synthetic forked base", 10, None);
    let cycle = |a: &mut Connection, b: &mut Connection| {
        for _ in 0..2 {
            loci::sync::run_sync(a, dir.path(), &mut embed).unwrap();
            loci::sync::run_sync(b, dir.path(), &mut embed).unwrap();
        }
    };
    cycle(&mut a, &mut b);
    let y = put(&mut a, "synthetic successor on a", 11, Some(&x));
    let z = put(&mut b, "synthetic successor on b", 12, Some(&x));
    cycle(&mut a, &mut b);
    let winner: String = b
        .query_row(
            "SELECT superseded_by FROM memories WHERE id = ?1",
            [&x],
            |r| r.get(0),
        )
        .unwrap();
    assert!(winner == y || winner == z);

    let (tools, _db) = tools_for(b);
    for summary in [false, true] {
        let seen = recall(&tools, params(None, summary, Some(true))).await;
        let mut want = Seen::new();
        want.insert(x.clone(), entry(&winner, "active"));
        want.insert(y.clone(), (None, None));
        want.insert(z.clone(), (None, None));
        assert_eq!(seen, want, "summary={summary}");
    }
}

#[test]
fn old_payloads_without_the_parameter_still_parse() {
    for raw in [
        r#"{"query":"synthetic"}"#,
        r#"{"ids":["x"],"summary_only":true}"#,
        r#"{"query":"synthetic","max_results":3,"min_confidence":0.2}"#,
    ] {
        let p: RecallMemoryParams = serde_json::from_str(raw).unwrap();
        assert_eq!(p.include_superseded, None, "{raw}");
    }
    let p: RecallMemoryParams =
        serde_json::from_str(r#"{"query":"synthetic","include_superseded":true}"#).unwrap();
    assert_eq!(p.include_superseded, Some(true));
}

#[tokio::test]
async fn successor_status_is_read_without_touching_the_successor() {
    let f = fixture();
    let stats = |id: &str| -> (i64, Option<String>) {
        f.db.lock()
            .unwrap()
            .query_row(
                "SELECT access_count, last_accessed FROM memories WHERE id = ?1",
                [id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap()
    };
    let before = stats(&f.a[1]);
    // a1's successor is a2: hydrating a1 must not touch a2.
    recall(&f.tools, params(Some(vec![f.a[0].clone()]), false, None)).await;
    assert_eq!(stats(&f.a[1]), before);
    assert_eq!(stats(&f.a[0]).0, 1, "the hydrated row itself is touched");
}

fn put_scoped(
    conn: &mut Connection,
    content: &str,
    seed: u8,
    scope: Scope,
    group: &str,
    confidence: f64,
    sup: Option<&str>,
) -> String {
    store_memory(
        conn,
        content,
        MemoryType::Semantic,
        scope,
        Some(group),
        confidence,
        None,
        sup,
        &test_embedding(seed),
        0.92,
    )
    .unwrap()
    .id
}

#[tokio::test]
async fn history_rows_keep_visibility_and_confidence_filters_and_hide_invisible_successors() {
    let mut conn = test_db();
    // Superseded, but group-scoped in another group: never visible here.
    let other_old = put_scoped(
        &mut conn,
        "synthetic other v1",
        20,
        Scope::Group,
        "other",
        0.9,
        None,
    );
    let other_new = put_scoped(
        &mut conn,
        "synthetic other v2",
        21,
        Scope::Group,
        "other",
        0.9,
        Some(&other_old),
    );
    // Superseded with a base below the default min_confidence (0.1).
    let faint_old = put_scoped(
        &mut conn,
        "synthetic faint v1",
        22,
        Scope::Global,
        "default",
        0.05,
        None,
    );
    let faint_new = put_scoped(
        &mut conn,
        "synthetic faint v2",
        23,
        Scope::Global,
        "default",
        0.9,
        Some(&faint_old),
    );
    // Visible history row whose successor is group-scoped elsewhere: reported missing,
    // never as active.
    let pub_old = put_scoped(
        &mut conn,
        "synthetic public v1",
        24,
        Scope::Global,
        "default",
        0.9,
        None,
    );
    let hidden_new = put_scoped(
        &mut conn,
        "synthetic hidden v2",
        25,
        Scope::Group,
        "other",
        0.9,
        Some(&pub_old),
    );

    let (tools, _db) = tools_for(conn);
    for summary in [false, true] {
        let seen = recall(&tools, params(None, summary, Some(true))).await;
        let mut want = Seen::new();
        want.insert(faint_new.clone(), (None, None));
        want.insert(pub_old.clone(), entry(&hidden_new, "missing"));
        assert_eq!(seen, want, "summary={summary} other_new={other_new}");
        // Hydration by ID applies the same visibility to the successor's status.
        let seen = recall(&tools, params(Some(vec![pub_old.clone()]), summary, None)).await;
        assert_eq!(seen[&pub_old], entry(&hidden_new, "missing"));
    }
}
