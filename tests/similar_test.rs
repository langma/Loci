//! Plan step 3a: `store_memory` reports similar-but-distinct active memories (cosine
//! in [similar_threshold, dedup_threshold)) so the agent can supersede instead of
//! adding a silent sibling. All content is synthetic.

mod helpers;

use helpers::test_db;
use loci::memory::store::{NewMemory, StoreMemoryResult, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use rusqlite::Connection;

/// Unit vector with cosine `c` to axis 0, using `axis` for the remainder so the
/// neighbours are distinct from each other.
fn at_cos(c: f32, axis: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; 384];
    v[0] = c;
    v[axis] = (1.0 - c * c).sqrt();
    v
}

fn query_vec() -> Vec<f32> {
    let mut v = vec![0.0f32; 384];
    v[0] = 1.0;
    v
}

fn seed(
    conn: &mut Connection,
    content: &str,
    t: MemoryType,
    scope: Scope,
    group: &str,
    emb: &[f32],
) -> String {
    let new = NewMemory::new(content, t, scope, Some(group), 1.0, None);
    store_new_memory(conn, &new, emb, None).unwrap().id
}

fn store_checked(conn: &mut Connection, supersedes: Option<&str>) -> StoreMemoryResult {
    let mut new = NewMemory::new(
        "synthetic new fact",
        MemoryType::Semantic,
        Scope::Group,
        Some("alpha"),
        1.0,
        None,
    );
    new.similar_threshold = Some(0.80);
    new.supersedes = supersedes;
    store_new_memory(conn, &new, &query_vec(), Some(0.92)).unwrap()
}

fn sem(conn: &mut Connection, content: &str, cos: f32, axis: usize) -> String {
    seed(
        conn,
        content,
        MemoryType::Semantic,
        Scope::Global,
        "alpha",
        &at_cos(cos, axis),
    )
}

#[test]
fn reports_only_the_band_below_dedup() {
    let mut conn = test_db();
    let in_band = sem(&mut conn, "synthetic in band", 0.85, 1);
    sem(&mut conn, "synthetic too far", 0.75, 2);
    let r = store_checked(&mut conn, None);
    assert!(!r.deduplicated);
    let ids: Vec<&str> = r.similar.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(ids, vec![in_band.as_str()]);
    assert!((r.similar[0].similarity - 0.85).abs() < 1e-4);
    assert_eq!(r.similar[0].preview, "synthetic in band");
}

// Boundary points sit 0.0005 from each threshold rather than on it: vectors are f32
// and cosine is recovered from the L2 distance, so a point exactly on a threshold can
// round to either side.
#[test]
fn boundaries() {
    let mut conn = test_db();
    let low_in = sem(&mut conn, "synthetic just above 0.80", 0.8005, 1);
    sem(&mut conn, "synthetic just below 0.80", 0.7995, 2);
    let high_in = sem(&mut conn, "synthetic just below dedup", 0.9195, 3);
    let r = store_checked(&mut conn, None);
    let ids: Vec<&str> = r.similar.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(ids, vec![high_in.as_str(), low_in.as_str()]);

    // At or above the dedup threshold it dedups instead (inclusive), and no warnings.
    let mut conn = test_db();
    let dup = sem(&mut conn, "synthetic duplicate", 0.9205, 1);
    sem(&mut conn, "synthetic in band", 0.85, 2);
    let r = store_checked(&mut conn, None);
    assert!(r.deduplicated);
    assert_eq!(r.id, dup);
    assert!(r.similar.is_empty());
}

#[test]
fn at_most_three_most_similar_first() {
    let mut conn = test_db();
    let ids: Vec<String> = [0.81f32, 0.83, 0.85, 0.87, 0.89]
        .iter()
        .enumerate()
        .map(|(i, c)| sem(&mut conn, &format!("synthetic {c}"), *c, i + 1))
        .collect();
    let r = store_checked(&mut conn, None);
    let got: Vec<&str> = r.similar.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(got, vec![ids[4].as_str(), ids[3].as_str(), ids[2].as_str()]);
}

#[test]
fn visibility_lifecycle_type_and_the_supersedes_target() {
    let mut conn = test_db();
    let other_group = seed(
        &mut conn,
        "synthetic beta only",
        MemoryType::Semantic,
        Scope::Group,
        "beta",
        &at_cos(0.85, 1),
    );
    let global_other = seed(
        &mut conn,
        "synthetic global from beta",
        MemoryType::Semantic,
        Scope::Global,
        "beta",
        &at_cos(0.86, 2),
    );
    let forgotten = sem(&mut conn, "synthetic forgotten", 0.87, 3);
    conn.execute(
        "UPDATE memories SET superseded_by = 'forgotten' WHERE id = ?1",
        [&forgotten],
    )
    .unwrap();
    let wrong_type = seed(
        &mut conn,
        "synthetic episode",
        MemoryType::Episodic,
        Scope::Global,
        "alpha",
        &at_cos(0.88, 4),
    );
    let target = sem(&mut conn, "synthetic target", 0.84, 5);

    let r = store_checked(&mut conn, Some(&target));
    let got: Vec<&str> = r.similar.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(
        got,
        vec![global_other.as_str()],
        "other_group={other_group} wrong_type={wrong_type}"
    );
    assert_eq!(r.superseded.as_deref(), Some(target.as_str()));
}

#[test]
fn many_closer_ineligible_rows_give_an_empty_best_effort_result() {
    let mut conn = test_db();
    for i in 0..21 {
        seed(
            &mut conn,
            &format!("synthetic episode {i}"),
            MemoryType::Episodic,
            Scope::Global,
            "alpha",
            &at_cos(0.95, i + 1),
        );
    }
    sem(
        &mut conn,
        "synthetic in band but outside the window",
        0.85,
        100,
    );
    let r = store_checked(&mut conn, None);
    assert!(!r.deduplicated, "wrong-type neighbours never dedup");
    assert!(r.similar.is_empty());
}

#[test]
fn similar_is_omitted_from_json_when_empty_and_import_paths_skip_it() {
    let mut conn = test_db();
    let r = store_checked(&mut conn, None);
    let json = serde_json::to_string(&r).unwrap();
    assert!(!json.contains("similar"), "{json}");
    // Without a similar threshold (import, sync, maintenance) nothing is reported.
    sem(&mut conn, "synthetic in band", 0.85, 1);
    let new = NewMemory::new(
        "x",
        MemoryType::Semantic,
        Scope::Global,
        Some("alpha"),
        1.0,
        None,
    );
    let r = store_new_memory(&mut conn, &new, &query_vec(), Some(0.92)).unwrap();
    assert!(r.similar.is_empty());
}

#[test]
fn a_superseded_neighbour_is_not_reported() {
    let mut conn = test_db();
    let old = sem(&mut conn, "synthetic replaced fact", 0.85, 1);
    // Replace it with a distant memory: `old` is now superseded, not active.
    let mut new = NewMemory::new(
        "synthetic unrelated replacement",
        MemoryType::Semantic,
        Scope::Global,
        Some("alpha"),
        1.0,
        None,
    );
    new.supersedes = Some(&old);
    store_new_memory(&mut conn, &new, &at_cos(0.0, 2), None).unwrap();
    let r = store_checked(&mut conn, None);
    assert!(r.similar.is_empty(), "{:?}", r.similar);
}

#[test]
fn warnings_emit_no_ops_beyond_the_put() {
    let mut conn = test_db();
    sem(&mut conn, "synthetic in band", 0.85, 1);
    let ops = |c: &Connection| -> Vec<String> {
        c.prepare("SELECT kind FROM op_log ORDER BY rowid")
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    };
    let before = ops(&conn);
    let r = store_checked(&mut conn, None);
    assert_eq!(r.similar.len(), 1);
    let after = ops(&conn);
    assert_eq!(&after[..before.len()], &before[..]);
    assert_eq!(&after[before.len()..], &["memory.put".to_string()]);
}

#[test]
fn config_rejects_out_of_range_similar_threshold() {
    for bad in ["0.0", "-0.1", "1.5", "nan"] {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("config.toml");
        std::fs::write(&p, format!("[retrieval]\nsimilar_threshold = {bad}\n")).unwrap();
        let err = loci::config::LociConfig::load_from(&p)
            .unwrap_err()
            .to_string();
        assert!(err.contains("retrieval.similar_threshold"), "{bad}: {err}");
    }
}

/// The MCP tool turns the check on with the configured threshold.
#[tokio::test]
async fn the_store_tool_reports_similar_memories() {
    use loci::tools::LociTools;
    use loci::tools::store_memory::StoreMemoryParams;
    use rmcp::handler::server::wrapper::Parameters;
    use std::sync::{Arc, Mutex};

    struct Embed;
    impl loci::embedding::EmbeddingProvider for Embed {
        fn embed(&self, text: &str) -> anyhow::Result<Vec<f32>> {
            Ok(if text.contains("first") {
                query_vec()
            } else {
                at_cos(0.85, 1)
            })
        }
    }
    let tools = LociTools::new(
        Arc::new(Mutex::new(test_db())),
        Arc::new(Embed),
        Arc::new(loci::config::LociConfig::default()),
    );
    let store = |content: &str| StoreMemoryParams {
        keep_history: None,
        content: content.into(),
        r#type: "semantic".into(),
        group: None,
        scope: None,
        confidence: None,
        metadata: None,
        supersedes: None,
        about: None,
    };
    let first: serde_json::Value = serde_json::from_str(
        &tools
            .store_memory(Parameters(store("synthetic first")))
            .await
            .unwrap(),
    )
    .unwrap();
    let second: serde_json::Value = serde_json::from_str(
        &tools
            .store_memory(Parameters(store("synthetic second")))
            .await
            .unwrap(),
    )
    .unwrap();
    let similar = second["similar"].as_array().expect("similar reported");
    assert_eq!(similar.len(), 1);
    assert_eq!(similar[0]["id"], first["id"]);
    assert!((similar[0]["similarity"].as_f64().unwrap() - 0.85).abs() < 1e-3);
}
