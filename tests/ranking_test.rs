//! Plan step 2: ranking weights RRF relevance by effective confidence, has a
//! deterministic order, and fetches enough candidates that ineligible hits can't crowd
//! out eligible ones. All content is synthetic.

mod helpers;

use helpers::{test_db, test_embedding};
use loci::memory::search::{SearchConfig, SearchFilter, recall_by_query};
use loci::memory::store::{NewMemory, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use rusqlite::Connection;

/// Unit vector between seed `a` and seed `b`: cosine to `a` falls as `t` grows.
fn mix(a: u8, b: u8, t: f32) -> Vec<f32> {
    let mut v = vec![0.0f32; 384];
    v[a as usize] = 1.0 - t;
    v[b as usize] += t;
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter().map(|x| x / n).collect()
}

fn put(conn: &mut Connection, content: &str, confidence: f64, emb: &[f32]) -> String {
    let new = NewMemory::new(
        content,
        MemoryType::Semantic,
        Scope::Global,
        Some("g"),
        confidence,
        None,
    );
    store_new_memory(conn, &new, emb, None).unwrap().id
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

fn config(max_results: usize, w: f64) -> SearchConfig {
    SearchConfig {
        max_results,
        token_budget: 100_000,
        confidence_weight: w,
        ..SearchConfig::default()
    }
}

/// "nomatch" hits nothing in FTS, so only the vector channel ranks.
fn query(conn: &Connection, cfg: &SearchConfig) -> Vec<(String, f64)> {
    recall_by_query(conn, &test_embedding(0), "nomatch", &filter(), cfg)
        .unwrap()
        .results
        .into_iter()
        .map(|r| (r.id, r.score))
        .collect()
}

#[test]
fn confidence_reorders_close_relevance() {
    let mut conn = test_db();
    // A is the nearest neighbour but low confidence; B is a close second at full.
    let a = put(&mut conn, "synthetic a", 0.2, &mix(0, 1, 0.0));
    let b = put(&mut conn, "synthetic b", 1.0, &mix(0, 1, 0.1));

    let pure = query(&conn, &config(10, 0.0));
    assert_eq!(pure[0].0, a);
    // w = 0: the score is exactly RRF (ranks 0 and 1, k = 60).
    assert_eq!(pure[0].1, 1.0 / 60.0);
    assert_eq!(pure[1].1, 1.0 / 61.0);

    let weighted = query(&conn, &config(10, 0.5));
    assert_eq!(weighted[0].0, b);
    assert!((weighted[0].1 - (1.0 / 61.0)).abs() < 1e-12);
    assert!((weighted[1].1 - (1.0 / 60.0) * 0.6).abs() < 1e-12);
}

#[test]
fn reranking_happens_before_the_result_cap() {
    let mut conn = test_db();
    put(&mut conn, "synthetic a", 0.2, &mix(0, 1, 0.0));
    let b = put(&mut conn, "synthetic b", 1.0, &mix(0, 1, 0.1));
    let top = query(&conn, &config(1, 0.5));
    assert_eq!(top.len(), 1);
    assert_eq!(top[0].0, b);
}

#[test]
fn an_eligible_hit_behind_many_ineligible_ones_is_still_found() {
    let mut conn = test_db();
    for i in 0..20 {
        let id = put(
            &mut conn,
            &format!("synthetic gone {i}"),
            1.0,
            &mix(0, 1, 0.01 * i as f32),
        );
        conn.execute(
            "UPDATE memories SET superseded_by = 'forgotten' WHERE id = ?1",
            [&id],
        )
        .unwrap();
    }
    let live = put(&mut conn, "synthetic live", 1.0, &mix(0, 1, 0.5));

    let found = query(&conn, &config(5, 0.5));
    assert_eq!(found.first().map(|r| r.0.as_str()), Some(live.as_str()));

    // With the old per-channel limit (max_results * 3 = 15) it was crowded out.
    let old = SearchConfig {
        candidate_limit: 0,
        ..config(5, 0.5)
    };
    assert!(query(&conn, &old).is_empty());
}

#[test]
fn config_rejects_out_of_range_confidence_weight() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("config.toml");
    for bad in ["1.5", "-0.1", "nan"] {
        std::fs::write(&p, format!("[retrieval]\nconfidence_weight = {bad}\n")).unwrap();
        let err = loci::config::LociConfig::load_from(&p)
            .unwrap_err()
            .to_string();
        assert!(err.contains("retrieval.confidence_weight"), "{bad}: {err}");
    }
    std::fs::write(
        &p,
        "[retrieval]\nconfidence_weight = 0.0\ncandidate_limit = 80\n",
    )
    .unwrap();
    let c = loci::config::LociConfig::load_from(&p).unwrap();
    assert_eq!(c.search_config(5, 100).candidate_limit, 80);
}

#[test]
fn config_rejects_out_of_range_candidate_limit_and_search_clamps_it() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("config.toml");
    for bad in ["0", "4097"] {
        std::fs::write(&p, format!("[retrieval]\ncandidate_limit = {bad}\n")).unwrap();
        let err = loci::config::LociConfig::load_from(&p)
            .unwrap_err()
            .to_string();
        assert!(err.contains("retrieval.candidate_limit"), "{bad}: {err}");
    }
    // A library caller passing an oversized limit is clamped, not an error.
    let mut conn = test_db();
    let a = put(&mut conn, "synthetic a", 1.0, &mix(0, 1, 0.0));
    let big = SearchConfig {
        candidate_limit: 100_000,
        ..config(5, 0.5)
    };
    assert_eq!(query(&conn, &big)[0].0, a);
}

#[test]
fn reranking_happens_before_the_token_budget() {
    let mut conn = test_db();
    // Same length, so the budget fits exactly one of them.
    put(&mut conn, "synthetic aaaa", 0.2, &mix(0, 1, 0.0));
    let b = put(&mut conn, "synthetic bbbb", 1.0, &mix(0, 1, 0.1));
    let cfg = SearchConfig {
        token_budget: "synthetic bbbb".len() / 4,
        ..config(10, 0.5)
    };
    let top = query(&conn, &cfg);
    assert_eq!(top.iter().map(|r| &r.0).collect::<Vec<_>>(), vec![&b]);
}

/// Equal RRF: A is first by vector and second by keyword, B the reverse.
#[test]
fn equal_relevance_orders_by_confidence_then_newer_then_id() {
    let mut conn = test_db();
    let a = put(&mut conn, "synthetic tie zeta", 0.4, &mix(0, 1, 0.0));
    let b = put(
        &mut conn,
        "synthetic tie zeta zeta zeta",
        0.9,
        &mix(0, 1, 0.1),
    );
    let run = |w: f64| -> Vec<(String, f64)> {
        recall_by_query(&conn, &test_embedding(0), "zeta", &filter(), &config(10, w))
            .unwrap()
            .results
            .into_iter()
            .map(|r| (r.id, r.score))
            .collect()
    };
    let pure = run(0.0);
    assert_eq!(pure.len(), 2);
    assert_eq!(pure[0].1, pure[1].1, "fixture must tie on RRF: {pure:?}");
    // w = 0: tie broken by newer created_at (b was stored after a).
    assert_eq!(pure[0].0, b);
    // w = 0.5: higher effective confidence wins.
    let weighted = run(0.5);
    assert_eq!(weighted[0].0, b);
    // Make b older; at w = 0 the newer one (a) now wins.
    conn.execute(
        "UPDATE memories SET created_at = '2000-01-01T00:00:00+00:00' WHERE id = ?1",
        [&b],
    )
    .unwrap();
    assert_eq!(run(0.0)[0].0, a);
}
