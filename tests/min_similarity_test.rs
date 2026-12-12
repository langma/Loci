//! Query relevance floor (`min_similarity`): a candidate no keyword channel matched
//! must reach the floor in vector cosine, so a query about something never stored
//! returns nothing. Keyword and alias matches always qualify, lexical mode is
//! unaffected, and relation expansion still reaches neighbours of relevant seeds. All
//! content is synthetic.

mod helpers;

use helpers::{test_db, test_embedding};
use loci::memory::relations::store_relation;
use loci::memory::search::{RetrievalMode, SearchConfig, SearchFilter, recall_by_query};
use loci::memory::store::{NewMemory, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use rusqlite::Connection;

fn put(
    conn: &mut Connection,
    content: &str,
    t: MemoryType,
    seed: u8,
    meta: Option<serde_json::Value>,
) -> String {
    let new = NewMemory::new(content, t, Scope::Global, Some("g"), 1.0, meta.as_ref());
    store_new_memory(conn, &new, &test_embedding(seed), None)
        .unwrap()
        .id
}

/// A unit query vector with cosine `cos` to `test_embedding(seed)` (and 0 to every
/// other seed below 300).
fn query_near(seed: u8, cos: f32) -> Vec<f32> {
    let mut v = test_embedding(seed);
    v[seed as usize] = cos;
    v[383] = (1.0 - cos * cos).sqrt();
    v
}

fn filter() -> SearchFilter {
    SearchFilter {
        memory_type: None,
        scope: None,
        group: "g".into(),
        min_confidence: 0.0,
        include_superseded: false,
        expand_relations: false,
        meta: Default::default(),
        visibility: None,
        about: None,
    }
}

fn config(min_similarity: f64) -> SearchConfig {
    SearchConfig {
        max_results: 10,
        track_access: false,
        explain: true,
        min_similarity,
        ..SearchConfig::default()
    }
}

fn ids(conn: &Connection, emb: &[f32], q: &str, f: &SearchFilter, c: &SearchConfig) -> Vec<String> {
    recall_by_query(conn, emb, q, f, c)
        .unwrap()
        .results
        .into_iter()
        .map(|r| r.id)
        .collect()
}

#[test]
fn an_unrelated_query_returns_nothing_and_explain_says_why() {
    let mut conn = test_db();
    let a = put(&mut conn, "alpha fact", MemoryType::Semantic, 1, None);
    let b = put(&mut conn, "beta fact", MemoryType::Semantic, 2, None);
    // Cosine 0.1 to a, 0 to b; no keyword overlap.
    let q = query_near(1, 0.1);
    let r = recall_by_query(&conn, &q, "unrelated words", &filter(), &config(0.3)).unwrap();
    assert!(r.results.is_empty(), "abstains");
    let excluded = r.explain.unwrap().excluded;
    for id in [&a, &b] {
        assert!(
            excluded
                .iter()
                .any(|e| &e.id == id && e.reason == "below_min_similarity"),
            "{excluded:?}"
        );
    }
    // The old behaviour: with no floor, the nearest neighbours come back.
    assert_eq!(
        ids(&conn, &q, "unrelated words", &filter(), &config(0.0)).len(),
        2
    );
}

#[test]
fn the_floor_keeps_only_vector_hits_that_reach_it() {
    let mut conn = test_db();
    let a = put(&mut conn, "alpha fact", MemoryType::Semantic, 1, None);
    put(&mut conn, "beta fact", MemoryType::Semantic, 2, None);
    let q = query_near(1, 0.5);
    assert_eq!(
        ids(&conn, &q, "unrelated words", &filter(), &config(0.49)),
        vec![a.clone()]
    );
    assert!(ids(&conn, &q, "unrelated words", &filter(), &config(0.51)).is_empty());
}

#[test]
fn keyword_and_alias_matches_always_qualify() {
    let mut conn = test_db();
    let kw = put(
        &mut conn,
        "zephyr deployment notes",
        MemoryType::Semantic,
        1,
        None,
    );
    let alias = put(
        &mut conn,
        "the build server",
        MemoryType::Entity,
        2,
        Some(serde_json::json!({"aliases": ["quixote"]})),
    );
    put(&mut conn, "unrelated", MemoryType::Semantic, 3, None);
    // Orthogonal to every memory: only keyword evidence can qualify a result.
    let q = query_near(200, 1.0);
    assert_eq!(
        ids(&conn, &q, "zephyr deployment", &filter(), &config(1.0)),
        vec![kw]
    );
    assert_eq!(
        ids(&conn, &q, "where is quixote", &filter(), &config(1.0)),
        vec![alias]
    );
}

#[test]
fn lexical_mode_is_unaffected() {
    let mut conn = test_db();
    let kw = put(
        &mut conn,
        "zephyr deployment notes",
        MemoryType::Semantic,
        1,
        None,
    );
    let lexical = SearchConfig {
        mode: RetrievalMode::Lexical,
        ..config(1.0)
    };
    assert_eq!(ids(&conn, &[], "zephyr", &filter(), &lexical), vec![kw]);
}

#[test]
fn expansion_still_reaches_neighbours_of_a_relevant_seed() {
    let mut conn = test_db();
    let seed = put(&mut conn, "alpha entity", MemoryType::Entity, 1, None);
    let nb = put(&mut conn, "beta entity", MemoryType::Entity, 2, None);
    store_relation(&conn, &seed, "knows", &nb).unwrap();
    let f = SearchFilter {
        expand_relations: true,
        ..filter()
    };
    let r = recall_by_query(&conn, &query_near(1, 0.9), "nothing", &f, &config(0.3)).unwrap();
    let got: Vec<(&str, bool)> = r
        .results
        .iter()
        .map(|x| (x.id.as_str(), x.via.is_some()))
        .collect();
    assert_eq!(got, vec![(seed.as_str(), false), (nb.as_str(), true)]);
    // nb was cut as a direct candidate but comes back through its seed: it is returned,
    // so explain must not also list it as excluded.
    let excluded = r.explain.unwrap().excluded;
    assert!(excluded.iter().all(|e| e.id != nb), "{excluded:?}");
}

#[test]
fn out_of_range_values_are_rejected() {
    let mut config = loci::config::LociConfig::default();
    config.retrieval.min_similarity = 1.5;
    assert!(config.validate().is_err());
    config.retrieval.min_similarity = f64::NAN;
    assert!(config.validate().is_err());
    config.retrieval.min_similarity = 0.0;
    assert!(config.validate().is_ok());
}

#[tokio::test]
async fn the_tool_takes_a_floor_and_validates_it() {
    use loci::config::LociConfig;
    use loci::tools::LociTools;
    use loci::tools::recall_memory::RecallMemoryParams;
    use rmcp::handler::server::wrapper::Parameters;
    use std::sync::{Arc, Mutex};
    struct Fixed;
    impl loci::embedding::EmbeddingProvider for Fixed {
        fn embed(&self, _: &str) -> anyhow::Result<Vec<f32>> {
            Ok(query_near(1, 0.2))
        }
    }
    let mut conn = test_db();
    let new = NewMemory::new(
        "alpha fact",
        MemoryType::Semantic,
        Scope::Global,
        Some("default"),
        1.0,
        None,
    );
    let id = store_new_memory(&mut conn, &new, &test_embedding(1), None)
        .unwrap()
        .id;
    let tools = LociTools::new(
        Arc::new(Mutex::new(conn)),
        Arc::new(Fixed),
        Arc::new(LociConfig::default()),
    );
    let call = |m: serde_json::Value| {
        let p: RecallMemoryParams = serde_json::from_value(
            serde_json::json!({"query": "unrelated words", "track_access": false, "min_similarity": m}),
        )
        .unwrap();
        tools.recall_memory(Parameters(p))
    };
    let count = |s: String| -> usize {
        serde_json::from_str::<serde_json::Value>(&s).unwrap()["results"]
            .as_array()
            .unwrap()
            .len()
    };
    // Cosine 0.2: below the 0.3 default, above an explicit 0.1.
    assert_eq!(count(call(serde_json::Value::Null).await.unwrap()), 0);
    let low = call(serde_json::json!(0.1)).await.unwrap();
    assert!(low.contains(&id));
    let err = call(serde_json::json!(2.0)).await.unwrap_err();
    assert!(err.contains("min_similarity"), "{err}");
}

#[test]
fn eval_records_and_honours_the_floor() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/eval/coding_agent.json"
    );
    let mut f = loci::eval::load_fixture(std::path::Path::new(path)).unwrap();
    let default = loci::eval::run_fixture(&f, &loci::eval::HashEmbedder, "fake").unwrap();
    assert_eq!(
        default.min_similarity,
        loci::memory::search::DEFAULT_MIN_SIMILARITY
    );
    f.min_similarity = Some(0.0);
    let off = loci::eval::run_fixture(&f, &loci::eval::HashEmbedder, "fake").unwrap();
    assert_eq!(off.min_similarity, 0.0);
    assert_eq!(
        off.metrics.false_positive_rate, 1.0,
        "without a floor, never abstains"
    );
    f.min_similarity = Some(1.5);
    assert!(loci::eval::run_fixture(&f, &loci::eval::HashEmbedder, "fake").is_err());
}

#[test]
fn summary_mode_abstains_too() {
    let mut conn = test_db();
    put(&mut conn, "alpha fact", MemoryType::Semantic, 1, None);
    let r = loci::memory::search::recall_summary_by_query(
        &conn,
        &query_near(1, 0.1),
        "unrelated words",
        &filter(),
        &config(0.3),
    )
    .unwrap();
    assert!(r.results.is_empty());
    assert_eq!(r.total_matched, 0);
    let excluded = r.explain.unwrap().excluded;
    assert_eq!(excluded.len(), 1);
    assert_eq!(excluded[0].reason, "below_min_similarity");
}

#[test]
fn history_rows_are_gated_like_current_ones() {
    let mut conn = test_db();
    let old = put(&mut conn, "alpha v1", MemoryType::Semantic, 1, None);
    let far = put(&mut conn, "far v1", MemoryType::Semantic, 2, None);
    for (prev, seed) in [(&old, 3u8), (&far, 4u8)] {
        let mut new = NewMemory::new(
            "replacement",
            MemoryType::Semantic,
            Scope::Global,
            Some("g"),
            1.0,
            None,
        );
        new.supersedes = Some(prev.as_str());
        store_new_memory(&mut conn, &new, &test_embedding(seed), None).unwrap();
    }
    let f = SearchFilter {
        include_superseded: true,
        ..filter()
    };
    // Close to the old version only: it comes back as history; nothing else qualifies.
    assert_eq!(
        ids(
            &conn,
            &query_near(1, 0.8),
            "unrelated words",
            &f,
            &config(0.3)
        ),
        vec![old]
    );
}

#[test]
fn the_cli_flag_is_accepted_and_validated() {
    let home = tempfile::tempdir().unwrap();
    let db = home.path().join("memory.db");
    {
        let mut conn = loci::db::open_database(&db).unwrap();
        let new = NewMemory::new(
            "zephyr notes",
            MemoryType::Semantic,
            Scope::Global,
            Some("default"),
            1.0,
            None,
        );
        store_new_memory(&mut conn, &new, &test_embedding(1), None).unwrap();
    }
    let run = |args: &[&str]| {
        std::process::Command::new(env!("CARGO_BIN_EXE_loci"))
            .env("HOME", home.path())
            .env("LOCI_DB", &db)
            .env("LOCI_LOG_LEVEL", "warn")
            .args(args)
            .output()
            .unwrap()
    };
    // Lexical needs no model; a keyword match qualifies at any floor. (Propagation into
    // hybrid recall needs the model; the tool test covers the same override.)
    let ok = run(&[
        "search",
        "--mode",
        "lexical",
        "--min-similarity",
        "1",
        "zephyr",
    ]);
    assert!(
        ok.status.success(),
        "{}",
        String::from_utf8_lossy(&ok.stderr)
    );
    assert!(String::from_utf8_lossy(&ok.stdout).contains("zephyr notes"));
    let bad = run(&[
        "search",
        "--mode",
        "lexical",
        "--min-similarity",
        "1.5",
        "zephyr",
    ]);
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("min_similarity"));
}

#[test]
fn a_zero_floor_turns_the_gate_off_even_for_negative_cosine() {
    let mut conn = test_db();
    let a = put(&mut conn, "alpha fact", MemoryType::Semantic, 1, None);
    // The exact opposite direction: L2 distance 2, cosine -1.
    let q: Vec<f32> = test_embedding(1).iter().map(|x| -x).collect();
    let r = recall_by_query(&conn, &q, "unrelated words", &filter(), &config(0.0)).unwrap();
    assert_eq!(
        r.results.iter().map(|x| &x.id).collect::<Vec<_>>(),
        vec![&a]
    );
    assert!(r.explain.unwrap().excluded.is_empty());
    let s = loci::memory::search::recall_summary_by_query(
        &conn,
        &q,
        "unrelated words",
        &filter(),
        &config(0.0),
    )
    .unwrap();
    assert_eq!(s.results.len(), 1);
    // Any positive floor cuts it.
    assert!(ids(&conn, &q, "unrelated words", &filter(), &config(0.01)).is_empty());
}

#[test]
fn a_zero_floor_reproduces_the_old_eval_numbers() {
    // Before the floor, every unanswerable query returned something.
    for name in ["coding_agent", "temporal"] {
        let path = format!(
            "{}/tests/fixtures/eval/{name}.json",
            env!("CARGO_MANIFEST_DIR")
        );
        let mut f = loci::eval::load_fixture(std::path::Path::new(&path)).unwrap();
        f.min_similarity = Some(0.0);
        let r = loci::eval::run_fixture(&f, &loci::eval::HashEmbedder, "fake").unwrap();
        assert_eq!(r.metrics.false_positive_rate, 1.0, "{name}");
        if name == "temporal" {
            // Nothing gated: this query gets the full k nearest memories.
            let q = r
                .queries
                .iter()
                .find(|q| q.label == "never mentioned")
                .unwrap();
            assert_eq!(q.returned, r.k, "{q:?}");
        }
    }
}
