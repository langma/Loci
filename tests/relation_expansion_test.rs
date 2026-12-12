//! Plan step 4: one-hop relation expansion (`expand_relations`) and the single packing
//! rule (the budget counts each result as serialized; an oversized first result is cut
//! and marked `truncated`). All content is synthetic.

mod helpers;

use helpers::test_db;
use loci::memory::forget::forget_memory;
use loci::memory::relations::{store_relation, store_relation_with_id};
use loci::memory::search::{
    EXPANSION_FACTOR, EXPANSION_NEIGHBOURS, SearchConfig, SearchFilter, Via, expansion_neighbours,
    recall_by_query, recall_by_query_at, recall_summary_by_query,
};
use loci::memory::store::{NewMemory, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use rusqlite::Connection;

/// Unit vector mixing axis 0 (the query) with `axis`: cosine to the query falls as `t`
/// grows.
fn mix(axis: usize, t: f32) -> Vec<f32> {
    let mut v = vec![0.0f32; 384];
    v[0] = 1.0 - t;
    v[axis] += t;
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter().map(|x| x / n).collect()
}

fn query_vec() -> Vec<f32> {
    mix(1, 0.0)
}

/// Far from the query: never a direct vector hit once the crowd fills the window.
fn far(axis: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; 384];
    v[axis] = 1.0;
    v
}

fn put(
    conn: &mut Connection,
    content: &str,
    t: MemoryType,
    scope: Scope,
    group: &str,
    confidence: f64,
    emb: &[f32],
) -> String {
    let new = NewMemory::new(content, t, scope, Some(group), confidence, None);
    store_new_memory(conn, &new, emb, None).unwrap().id
}

fn entity(conn: &mut Connection, content: &str, emb: &[f32]) -> String {
    put(
        conn,
        content,
        MemoryType::Entity,
        Scope::Global,
        "g",
        1.0,
        emb,
    )
}

/// 60 forgotten memories between the seeds and everything else, so the vector window
/// (50 candidates at max_results 10) holds only seeds and ineligible rows.
fn crowd(conn: &mut Connection) {
    for i in 0..60 {
        let id = entity(
            conn,
            &format!("synthetic crowd {i}"),
            &mix(2 + i, 0.3 + 0.001 * i as f32),
        );
        forget_memory(conn, &id, None, false).unwrap();
    }
}

fn filter(expand: bool) -> SearchFilter {
    SearchFilter {
        memory_type: None,
        scope: None,
        group: "g".into(),
        min_confidence: 0.0,
        include_superseded: false,
        expand_relations: expand,
        meta: Default::default(),
        visibility: None,
        about: None,
    }
}

fn config() -> SearchConfig {
    SearchConfig {
        max_results: 10,
        token_budget: 100_000,
        ..SearchConfig::default()
    }
}

type Hit = (String, f64, Option<Via>);

/// "nomatch" hits nothing in FTS, so only the vector channel finds seeds.
fn run(conn: &Connection, f: &SearchFilter, c: &SearchConfig) -> Vec<Hit> {
    recall_by_query(conn, &query_vec(), "nomatch", f, c)
        .unwrap()
        .results
        .into_iter()
        .map(|r| (r.id, r.score, r.via))
        .collect()
}

fn via(id: &str, predicate: &str, direction: &'static str) -> Option<Via> {
    Some(Via {
        id: id.to_string(),
        predicate: predicate.to_string(),
        direction,
    })
}

#[test]
fn expands_both_directions_at_half_the_seed_score_in_full_and_summary() {
    let mut conn = test_db();
    let seed = entity(&mut conn, "synthetic seed", &query_vec());
    let out = entity(&mut conn, "synthetic object", &far(300));
    let inc = entity(&mut conn, "synthetic subject", &far(301));
    crowd(&mut conn);
    store_relation(&conn, &seed, "works_at", &out).unwrap();
    store_relation(&conn, &inc, "knows", &seed).unwrap();

    let hits = run(&conn, &filter(true), &config());
    assert_eq!(hits.len(), 3, "{hits:?}");
    assert_eq!(hits[0].0, seed);
    assert_eq!(hits[0].2, None);
    let s = hits[0].1 * EXPANSION_FACTOR;
    let get = |id: &str| hits.iter().find(|h| h.0 == id).unwrap().clone();
    assert_eq!(get(&out).2, via(&seed, "works_at", "outgoing"));
    assert_eq!(get(&inc).2, via(&seed, "knows", "incoming"));
    assert_eq!(get(&out).1, s);
    assert_eq!(get(&inc).1, s);

    let summary =
        recall_summary_by_query(&conn, &query_vec(), "nomatch", &filter(true), &config()).unwrap();
    let json = serde_json::to_value(&summary).unwrap();
    let rows = json["results"].as_array().unwrap();
    assert_eq!(rows.len(), 3);
    let row = rows.iter().find(|r| r["id"] == out.as_str()).unwrap();
    assert_eq!(row["via"]["id"], seed.as_str());
    assert_eq!(row["via"]["predicate"], "works_at");
    assert_eq!(row["via"]["direction"], "outgoing");
    assert!(rows[0].get("via").is_none(), "direct hits carry no via");

    // Without the flag, only the seed.
    let plain = run(&conn, &filter(false), &config());
    assert_eq!(plain.iter().map(|h| &h.0).collect::<Vec<_>>(), vec![&seed]);
}

#[test]
fn a_hub_with_a_thousand_edges_fetches_at_most_ten_rows_newest_first() {
    let mut conn = test_db();
    let hub = entity(&mut conn, "synthetic hub", &query_vec());
    crowd(&mut conn);
    let mut spokes = Vec::new();
    for i in 0..1000 {
        let id = entity(
            &mut conn,
            &format!("synthetic spoke {i}"),
            &far(100 + i % 200),
        );
        // Alternate directions; later i = newer relation.
        let (s, o) = if i % 2 == 0 { (&hub, &id) } else { (&id, &hub) };
        let ts = format!("2026-01-01T00:{:02}:{:02}+00:00", i / 60, i % 60);
        store_relation_with_id(&conn, &format!("rel-{i:04}"), s, "links", o, &ts).unwrap();
        spokes.push(id);
    }
    let rows = expansion_neighbours(&conn, &hub, &filter(true)).unwrap();
    assert_eq!(rows.len(), EXPANSION_NEIGHBOURS);
    let want: Vec<&String> = spokes.iter().rev().take(EXPANSION_NEIGHBOURS).collect();
    assert_eq!(rows.iter().map(|r| &r.0).collect::<Vec<_>>(), want);
    assert_eq!(rows[0].2, "incoming"); // i = 999 is odd: spoke -> hub

    let cfg = SearchConfig {
        max_results: 20,
        ..config()
    };
    let hits = run(&conn, &filter(true), &cfg);
    assert_eq!(hits.len(), 1 + EXPANSION_NEIGHBOURS);
}

#[test]
fn multiple_paths_self_edges_and_cycles() {
    let mut conn = test_db();
    let s1 = entity(&mut conn, "synthetic seed one", &query_vec());
    let s2 = entity(&mut conn, "synthetic seed two", &mix(1, 0.05));
    let n = entity(&mut conn, "synthetic shared neighbour", &far(300));
    let c = entity(&mut conn, "synthetic cycle partner", &far(301));
    crowd(&mut conn);
    // n is reachable from both seeds, and twice from s1 (two predicates).
    store_relation_with_id(&conn, "r1", &s2, "via_two", &n, "2026-01-03T00:00:00+00:00").unwrap();
    store_relation_with_id(&conn, "r2", &s1, "older", &n, "2026-01-01T00:00:00+00:00").unwrap();
    store_relation_with_id(&conn, "r3", &n, "newer", &s1, "2026-01-02T00:00:00+00:00").unwrap();
    // A self-edge, and a two-node cycle between s1 and c.
    store_relation(&conn, &s1, "self", &s1).unwrap();
    store_relation(&conn, &s1, "to_c", &c).unwrap();
    store_relation(&conn, &c, "to_s1", &s1).unwrap();
    // A relation between the two seeds: both stay direct results.
    store_relation(&conn, &s1, "peer", &s2).unwrap();

    let hits = run(&conn, &filter(true), &config());
    let ids: Vec<&String> = hits.iter().map(|h| &h.0).collect();
    assert_eq!(ids.len(), 4, "each memory once: {hits:?}");
    assert_eq!(&hits[0].0, &s1);
    assert_eq!(hits[0].2, None, "a seed stays a seed");
    let get = |id: &str| hits.iter().find(|h| h.0 == id).unwrap().clone();
    assert_eq!(get(&s2).2, None, "a seed reached by an edge stays a seed");
    // Best path: s1 outranks s2, and s1's newest edge to n is r3 (n -> s1).
    assert_eq!(get(&n).2, via(&s1, "newer", "incoming"));
    assert_eq!(get(&n).1, hits[0].1 * EXPANSION_FACTOR);
    // The cycle partner appears once.
    assert_eq!(get(&c).1, hits[0].1 * EXPANSION_FACTOR);
    assert!(matches!(get(&c).2, Some(Via { ref id, .. }) if *id == s1));
}

#[test]
fn hidden_and_filtered_neighbours_are_never_returned() {
    let mut conn = test_db();
    let seed = entity(&mut conn, "synthetic seed", &query_vec());
    let other_group = put(
        &mut conn,
        "synthetic other group",
        MemoryType::Entity,
        Scope::Group,
        "other",
        1.0,
        &far(300),
    );
    let forgotten = entity(&mut conn, "synthetic forgotten", &far(301));
    let superseded = entity(&mut conn, "synthetic superseded", &far(302));
    let faint = put(
        &mut conn,
        "synthetic faint",
        MemoryType::Entity,
        Scope::Global,
        "g",
        0.05,
        &far(303),
    );
    let visible = entity(&mut conn, "synthetic visible", &far(304));
    crowd(&mut conn);
    for n in [&other_group, &forgotten, &superseded, &faint, &visible] {
        store_relation(&conn, &seed, "rel", n).unwrap();
    }
    forget_memory(&mut conn, &forgotten, None, false).unwrap();
    conn.execute(
        "UPDATE memories SET superseded_by = ?1 WHERE id = ?2",
        [&visible, &superseded],
    )
    .unwrap();

    let f = SearchFilter {
        min_confidence: 0.1,
        ..filter(true)
    };
    let hits = run(&conn, &f, &config());
    let ids: Vec<&String> = hits.iter().map(|h| &h.0).collect();
    assert_eq!(ids, vec![&seed, &visible]);
    // Hidden neighbours don't take one of the ten slots either: the limit is applied
    // after visibility in SQL.
    let rows = expansion_neighbours(&conn, &seed, &f).unwrap();
    assert_eq!(
        rows.iter().map(|r| &r.0).collect::<Vec<_>>(),
        vec![&visible, &faint]
    );
    // The type filter applies to neighbours too.
    let typed = SearchFilter {
        memory_type: Some(MemoryType::Entity),
        ..f
    };
    assert_eq!(run(&conn, &typed, &config()).len(), 2);
    let semantic_only = SearchFilter {
        memory_type: Some(MemoryType::Semantic),
        ..filter(true)
    };
    assert!(run(&conn, &semantic_only, &config()).is_empty());
}

#[test]
fn neighbours_count_toward_max_results_and_the_budget() {
    let mut conn = test_db();
    let seed = entity(&mut conn, "synthetic seed", &query_vec());
    crowd(&mut conn);
    for i in 0..5 {
        let n = entity(&mut conn, &format!("synthetic n{i}"), &far(300 + i));
        store_relation(&conn, &seed, "rel", &n).unwrap();
    }
    let cfg = SearchConfig {
        max_results: 3,
        ..config()
    };
    let before: Vec<(String, i64)> = access(&conn);
    let hits = run(&conn, &filter(true), &cfg);
    assert_eq!(hits.len(), 3);
    // Only the returned rows are touched; neighbours cut by max_results are not.
    for (id, n) in access(&conn) {
        let was = before.iter().find(|(b, _)| *b == id).unwrap().1;
        let returned = hits.iter().any(|h| h.0 == id);
        assert_eq!(n, was + i64::from(returned), "{id}");
    }

    // A budget that fits exactly two serialized results. A fixed instant keeps the
    // serialized sizes identical between the runs.
    let all = recall_by_query_at(
        &conn,
        &query_vec(),
        "nomatch",
        &filter(true),
        &config(),
        at(),
    )
    .unwrap();
    let size = |i: usize| {
        serde_json::to_string(&all.results[i])
            .unwrap()
            .len()
            .div_ceil(4)
    };
    let tight = SearchConfig {
        token_budget: size(0) + size(1),
        ..config()
    };
    let r =
        recall_by_query_at(&conn, &query_vec(), "nomatch", &filter(true), &tight, at()).unwrap();
    assert_eq!(r.results.len(), 2);
    assert!(r.token_estimate <= tight.token_budget);
    assert_eq!(r.total_matched, 6);
}

#[test]
fn an_oversized_first_result_is_cut_to_the_budget_and_marked_truncated() {
    let mut conn = test_db();
    let long = format!("synthetic {}", "word ".repeat(400));
    put(
        &mut conn,
        &long,
        MemoryType::Semantic,
        Scope::Global,
        "g",
        1.0,
        &query_vec(),
    );
    put(
        &mut conn,
        "synthetic short",
        MemoryType::Semantic,
        Scope::Global,
        "g",
        1.0,
        &mix(1, 0.1),
    );
    for budget in [100usize, 60] {
        let cfg = SearchConfig {
            token_budget: budget,
            ..config()
        };
        let r = recall_by_query(&conn, &query_vec(), "nomatch", &filter(false), &cfg).unwrap();
        assert_eq!(r.results.len(), 1, "budget {budget}");
        assert!(r.results[0].truncated);
        assert!(long.starts_with(&r.results[0].content));
        assert!(r.results[0].content.len() < long.len());
        assert!(
            r.token_estimate <= budget,
            "{} > {budget}",
            r.token_estimate
        );
        let json = serde_json::to_string(&r).unwrap();
        assert!(json.contains("\"truncated\":true"));
    }
    // Zero budget: the first result is still returned, with its text emptied.
    let zero = SearchConfig {
        token_budget: 0,
        ..config()
    };
    let r = recall_by_query(&conn, &query_vec(), "nomatch", &filter(false), &zero).unwrap();
    assert_eq!(r.results.len(), 1);
    assert!(r.results[0].truncated && r.results[0].content.is_empty());
    let s = recall_summary_by_query(&conn, &query_vec(), "nomatch", &filter(false), &zero).unwrap();
    assert_eq!(s.results.len(), 1);
    assert!(s.results[0].truncated && s.results[0].preview.is_empty());
    // A result that fits is never marked.
    let r = recall_by_query(&conn, &query_vec(), "nomatch", &filter(false), &config()).unwrap();
    assert!(r.results.iter().all(|x| !x.truncated));
    assert!(!serde_json::to_string(&r).unwrap().contains("truncated"));
}

#[test]
fn expansion_with_no_relations_gives_the_same_output_as_disabled() {
    let mut conn = test_db();
    for i in 0..4 {
        entity(
            &mut conn,
            &format!("synthetic e{i}"),
            &mix(1, 0.01 * i as f32),
        );
    }
    // Evaluate at a fixed instant before every timestamp: age clamps to zero, so the
    // first run's access touches can't change the second run's output.
    let at = at();
    let snapshot = |expand: bool| -> String {
        let r = recall_by_query_at(
            &conn,
            &query_vec(),
            "synthetic",
            &filter(expand),
            &config(),
            at,
        )
        .unwrap();
        serde_json::to_string(&r).unwrap()
    };
    assert_eq!(snapshot(false), snapshot(true));
}

/// A fixed instant before every timestamp: age clamps to zero, so access touches made
/// by one run can't change the next run's effective confidence or scores.
fn at() -> chrono::DateTime<chrono::Utc> {
    chrono::DateTime::parse_from_rfc3339("2000-01-01T00:00:00+00:00")
        .unwrap()
        .with_timezone(&chrono::Utc)
}

fn access(conn: &Connection) -> Vec<(String, i64)> {
    conn.prepare("SELECT id, access_count FROM memories ORDER BY id")
        .unwrap()
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap()
}

fn op_count(conn: &Connection) -> i64 {
    conn.query_row("SELECT COUNT(*) FROM op_log", [], |r| r.get(0))
        .unwrap()
}

#[test]
fn hidden_neighbours_on_newer_edges_take_no_slots_in_either_direction_or_mode() {
    let mut conn = test_db();
    let seed = entity(&mut conn, "synthetic seed", &query_vec());
    let visible_out = entity(&mut conn, "synthetic visible out", &far(300));
    let visible_in = entity(&mut conn, "synthetic visible in", &far(301));
    crowd(&mut conn);
    store_relation_with_id(
        &conn,
        "r-out",
        &seed,
        "old",
        &visible_out,
        "2025-01-01T00:00:00+00:00",
    )
    .unwrap();
    store_relation_with_id(
        &conn,
        "r-in",
        &visible_in,
        "old",
        &seed,
        "2025-01-01T00:00:00+00:00",
    )
    .unwrap();
    // Twelve newer edges each way to memories hidden from group "g".
    let mut hidden = Vec::new();
    for i in 0..12 {
        let h = put(
            &mut conn,
            &format!("synthetic secret {i}"),
            MemoryType::Entity,
            Scope::Group,
            "other",
            1.0,
            &far(310 + i),
        );
        let ts = format!("2026-01-01T00:00:{i:02}+00:00");
        let (s, o) = if i % 2 == 0 { (&seed, &h) } else { (&h, &seed) };
        store_relation_with_id(&conn, &format!("r-h{i:02}"), s, "new", o, &ts).unwrap();
        hidden.push(h);
    }

    let hits = run(&conn, &filter(true), &config());
    let mut ids: Vec<&String> = hits.iter().map(|h| &h.0).collect();
    ids.sort();
    let mut want = vec![&seed, &visible_out, &visible_in];
    want.sort();
    assert_eq!(ids, want);

    // Nothing about the hidden memories appears anywhere in either response form.
    let full = serde_json::to_string(
        &recall_by_query(&conn, &query_vec(), "nomatch", &filter(true), &config()).unwrap(),
    )
    .unwrap();
    let summary = serde_json::to_string(
        &recall_summary_by_query(&conn, &query_vec(), "nomatch", &filter(true), &config()).unwrap(),
    )
    .unwrap();
    for json in [&full, &summary] {
        assert!(!json.contains("secret"), "{json}");
        for h in &hidden {
            assert!(!json.contains(h.as_str()), "{json}");
        }
        assert!(json.contains(visible_out.as_str()) && json.contains(visible_in.as_str()));
    }
}

#[test]
fn history_seeds_expand_but_neighbours_must_be_current() {
    let mut conn = test_db();
    let old = entity(&mut conn, "synthetic old seed", &query_vec());
    let current = entity(&mut conn, "synthetic current", &far(300));
    let stale = entity(&mut conn, "synthetic stale neighbour", &far(301));
    let fresh = entity(&mut conn, "synthetic fresh neighbour", &far(302));
    crowd(&mut conn);
    store_relation(&conn, &old, "rel", &stale).unwrap();
    store_relation(&conn, &old, "rel", &fresh).unwrap();
    for (a, b) in [(&old, &current), (&stale, &fresh)] {
        conn.execute(
            "UPDATE memories SET superseded_by = ?1 WHERE id = ?2",
            [b, a],
        )
        .unwrap();
    }
    let f = SearchFilter {
        include_superseded: true,
        ..filter(true)
    };
    let hits = run(&conn, &f, &config());
    let get = |id: &str| hits.iter().find(|h| h.0 == id).cloned();
    assert_eq!(hits[0].0, old, "{hits:?}");
    assert_eq!(get(&fresh).unwrap().2, via(&old, "rel", "outgoing"));
    assert!(
        get(&stale).is_none(),
        "superseded neighbours are not expanded to"
    );
}

#[test]
fn summary_mode_is_budgeted_on_summaries_not_full_content() {
    let mut conn = test_db();
    for i in 0..3 {
        put(
            &mut conn,
            &format!("synthetic long {i} {}", "body ".repeat(400)),
            MemoryType::Semantic,
            Scope::Global,
            "g",
            1.0,
            &mix(1, 0.01 * i as f32),
        );
    }
    let s = recall_summary_by_query_at_fixed(&conn, 100_000);
    let budget: usize = s
        .results
        .iter()
        .map(|r| serde_json::to_string(r).unwrap().len().div_ceil(4))
        .sum();
    assert_eq!(s.results.len(), 3);
    // That budget fits all three summaries, but not even one full result.
    let s = recall_summary_by_query_at_fixed(&conn, budget);
    assert_eq!(s.results.len(), 3);
    assert!(s.results.iter().all(|r| !r.truncated));
    let cfg = SearchConfig {
        token_budget: budget,
        ..config()
    };
    let f = recall_by_query_at(&conn, &query_vec(), "nomatch", &filter(false), &cfg, at()).unwrap();
    assert_eq!(f.results.len(), 1);
    assert!(f.results[0].truncated);
}

fn recall_summary_by_query_at_fixed(
    conn: &Connection,
    budget: usize,
) -> loci::memory::search::RecallSummaryResponse {
    // Scores here use weight 0, so they don't depend on access touches between runs.
    let cfg = SearchConfig {
        token_budget: budget,
        confidence_weight: 0.0,
        ..config()
    };
    recall_summary_by_query(conn, &query_vec(), "nomatch", &filter(false), &cfg).unwrap()
}

#[test]
fn truncation_keeps_the_longest_fitting_prefix_of_escaped_and_multibyte_text() {
    for body in [
        "\"\\".repeat(500),
        "\u{1}\u{2}x".repeat(300),
        "äö€😀 ".repeat(200),
    ] {
        let mut conn = test_db();
        put(
            &mut conn,
            &body,
            MemoryType::Semantic,
            Scope::Global,
            "g",
            1.0,
            &query_vec(),
        );
        for budget in [80usize, 200, 333] {
            let cfg = SearchConfig {
                token_budget: budget,
                ..config()
            };
            let r = recall_by_query_at(&conn, &query_vec(), "nomatch", &filter(false), &cfg, at())
                .unwrap();
            let item = &r.results[0];
            assert!(item.truncated);
            assert!(!item.content.is_empty(), "budget {budget}: cut to empty");
            assert!(body.starts_with(&item.content));
            assert!(r.token_estimate <= budget);
            // Maximal: one more character would not fit.
            let next = body[item.content.len()..].chars().next().unwrap();
            let mut longer = item.clone();
            longer.content.push(next);
            assert!(serde_json::to_string(&longer).unwrap().len().div_ceil(4) > budget);
        }
    }
}

#[test]
fn query_summary_hydration_and_expansion_emit_no_ops() {
    let mut conn = test_db();
    let seed = entity(&mut conn, "synthetic seed", &query_vec());
    let n = entity(&mut conn, "synthetic neighbour", &far(300));
    crowd(&mut conn);
    store_relation(&conn, &seed, "rel", &n).unwrap();
    let before = op_count(&conn);
    assert_eq!(run(&conn, &filter(true), &config()).len(), 2);
    recall_summary_by_query(&conn, &query_vec(), "nomatch", &filter(true), &config()).unwrap();
    loci::memory::search::recall_by_ids(&conn, &[seed.clone(), n.clone()], "g", &config()).unwrap();
    assert_eq!(op_count(&conn), before);
}
