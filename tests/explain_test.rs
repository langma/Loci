//! Plan step 6 (part 1): `track_access` and `explain`. A read with tracking off, or with
//! explain, changes no row; explain names only visible candidates, never content, and
//! is stable for a fixed fixture. All content is synthetic.

mod helpers;

use helpers::{dump, test_db};
use loci::config::LociConfig;
use loci::embedding::EmbeddingProvider;
use loci::memory::forget::forget_memory;
use loci::memory::search::{
    ExcludedCandidate, SearchConfig, SearchFilter, recall_by_ids, recall_by_query,
    recall_by_query_at, recall_summary_by_query,
};
use loci::memory::store::{NewMemory, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use loci::tools::LociTools;
use loci::tools::recall_memory::RecallMemoryParams;
use rmcp::handler::server::wrapper::Parameters;
use rusqlite::Connection;
use std::sync::{Arc, Mutex};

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

struct Fixture {
    top: String,
    second: String,
    third: String,
    forgotten: String,
    superseded: String,
    wrong_type: String,
    faint: String,
    hidden: String,
}

/// One memory per cut reason, plus three eligible ones, all matching "zebra".
fn fixture(conn: &mut Connection) -> Fixture {
    let sem = |c: &mut Connection, text: &str, conf: f64, t: f32| {
        put(
            c,
            text,
            MemoryType::Semantic,
            Scope::Global,
            "g",
            conf,
            &mix(2, t),
        )
    };
    let top = sem(conn, "synthetic zebra top", 1.0, 0.0);
    let second = sem(conn, "synthetic zebra second", 1.0, 0.05);
    let third = sem(conn, "synthetic zebra third", 1.0, 0.1);
    let forgotten = sem(conn, "synthetic zebra forgotten", 1.0, 0.15);
    forget_memory(conn, &forgotten, None, false).unwrap();
    let superseded = sem(conn, "synthetic zebra superseded", 1.0, 0.2);
    conn.execute(
        "UPDATE memories SET superseded_by = ?1 WHERE id = ?2",
        [&top, &superseded],
    )
    .unwrap();
    let wrong_type = put(
        conn,
        "synthetic zebra episode",
        MemoryType::Episodic,
        Scope::Global,
        "g",
        1.0,
        &mix(2, 0.25),
    );
    let faint = sem(conn, "synthetic zebra faint", 0.01, 0.3);
    let hidden = put(
        conn,
        "synthetic zebra classified detail",
        MemoryType::Semantic,
        Scope::Group,
        "other",
        1.0,
        &mix(2, 0.02),
    );
    Fixture {
        top,
        second,
        third,
        forgotten,
        superseded,
        wrong_type,
        faint,
        hidden,
    }
}

fn filter() -> SearchFilter {
    SearchFilter {
        memory_type: Some(MemoryType::Semantic),
        scope: None,
        group: "g".into(),
        min_confidence: 0.1,
        include_superseded: false,
        expand_relations: false,
        meta: Default::default(),
        visibility: None,
        about: None,
    }
}

fn config(max_results: usize, track: bool, explain: bool) -> SearchConfig {
    SearchConfig {
        max_results,
        token_budget: 100_000,
        track_access: track,
        explain,
        ..SearchConfig::default()
    }
}

fn at() -> chrono::DateTime<chrono::Utc> {
    chrono::DateTime::parse_from_rfc3339("2000-01-01T00:00:00+00:00")
        .unwrap()
        .with_timezone(&chrono::Utc)
}

#[test]
fn reads_with_tracking_off_or_explain_leave_every_row_byte_identical() {
    let mut conn = test_db();
    let f = fixture(&mut conn);
    let before = dump(&conn);
    let ids = vec![f.top.clone(), f.forgotten.clone(), f.hidden.clone()];
    for (track, explain) in [(false, false), (true, true), (false, true)] {
        let c = config(10, track, explain);
        assert!(
            !recall_by_query(&conn, &query_vec(), "zebra", &filter(), &c)
                .unwrap()
                .results
                .is_empty()
        );
        recall_summary_by_query(&conn, &query_vec(), "zebra", &filter(), &c).unwrap();
        assert_eq!(
            recall_by_ids(&conn, &ids, "g", &c).unwrap().results.len(),
            3
        );
        assert_eq!(dump(&conn), before, "track={track} explain={explain}");
    }
    // The default still tracks.
    recall_by_query(
        &conn,
        &query_vec(),
        "zebra",
        &filter(),
        &config(10, true, false),
    )
    .unwrap();
    assert_ne!(dump(&conn), before);
}

#[test]
fn explain_reports_ranks_scores_and_a_reason_for_every_visible_cut() {
    let mut conn = test_db();
    let f = fixture(&mut conn);
    let r = recall_by_query_at(
        &conn,
        &query_vec(),
        "zebra",
        &filter(),
        &config(2, true, true),
        at(),
    )
    .unwrap();
    let got: Vec<&String> = r.results.iter().map(|x| &x.id).collect();
    assert_eq!(got, vec![&f.top, &f.second]);
    for res in &r.results {
        let e = res.explain.as_ref().expect("per-result explain");
        assert!(e.vector_rank.is_some() && e.vector_distance.is_some());
        assert!(e.fts_rank.is_some(), "all contain 'zebra'");
        assert!(e.rrf.unwrap() > 0.0);
        assert_eq!(e.score, res.score);
        assert_eq!(e.effective_confidence, res.effective_confidence);
    }
    let x = r.explain.expect("response explain");
    let reason = |id: &str| {
        x.excluded
            .iter()
            .find(|c| c.id == id)
            .map(|c| c.reason)
            .unwrap_or("none")
    };
    assert_eq!(reason(&f.forgotten), "forgotten");
    assert_eq!(reason(&f.superseded), "superseded");
    assert_eq!(reason(&f.wrong_type), "type_filter");
    assert_eq!(reason(&f.faint), "min_confidence");
    assert_eq!(reason(&f.third), "max_results");
    assert_eq!(x.excluded.len(), 5);
    // The hidden memory is counted, never named, and no content appears anywhere in
    // the explain output.
    assert_eq!(x.hidden_candidates, 1);
    let json = serde_json::to_string(&x).unwrap();
    assert!(!json.contains(f.hidden.as_str()) && !json.contains("classified"));
    assert!(!json.contains("synthetic"), "{json}");
}

#[test]
fn a_budget_cut_is_reported_as_token_budget() {
    let mut conn = test_db();
    let f = fixture(&mut conn);
    let c = SearchConfig {
        token_budget: 1,
        ..config(10, true, true)
    };
    let r = recall_by_query_at(&conn, &query_vec(), "zebra", &filter(), &c, at()).unwrap();
    assert_eq!(r.results.len(), 1);
    let x = r.explain.unwrap();
    for id in [&f.second, &f.third] {
        assert!(x.excluded.contains(&ExcludedCandidate {
            id: id.clone(),
            reason: "token_budget"
        }));
    }
}

#[test]
fn explain_output_is_stable_for_a_fixed_fixture() {
    let mut conn = test_db();
    fixture(&mut conn);
    let run = || {
        let full = recall_by_query_at(
            &conn,
            &query_vec(),
            "zebra",
            &filter(),
            &config(2, true, true),
            at(),
        )
        .unwrap();
        serde_json::to_string(&full).unwrap()
    };
    let first = run();
    assert_eq!(first, run());
    assert_eq!(first, run());
    // Without explain, no explain fields are serialized at all.
    let plain = recall_by_query_at(
        &conn,
        &query_vec(),
        "zebra",
        &filter(),
        &config(2, false, false),
        at(),
    )
    .unwrap();
    assert!(!serde_json::to_string(&plain).unwrap().contains("explain"));
}

struct QueryEmbed;
impl EmbeddingProvider for QueryEmbed {
    fn embed(&self, _: &str) -> anyhow::Result<Vec<f32>> {
        Ok(query_vec())
    }
}

#[tokio::test]
async fn the_tool_accepts_track_access_and_explain_in_both_modes() {
    let mut conn = test_db();
    let f = fixture(&mut conn);
    let db = Arc::new(Mutex::new(conn));
    let tools = LociTools::new(
        Arc::clone(&db),
        Arc::new(QueryEmbed),
        Arc::new(LociConfig::default()),
    );
    let before = dump(&db.lock().unwrap());
    let params =
        |ids: Option<Vec<String>>, track: Option<bool>, explain: Option<bool>| RecallMemoryParams {
            about: None,
            query: ids.is_none().then(|| "zebra".to_string()),
            ids,
            r#type: Some("semantic".into()),
            scope: None,
            group: Some("g".into()),
            max_results: Some(2),
            summary_only: None,
            token_budget: None,
            min_confidence: None,
            include_superseded: None,
            expand_relations: None,
            track_access: track,
            explain,
            mode: None,
            min_similarity: None,
            filters: Default::default(),
        };
    for summary in [false, true] {
        let mut p = params(None, None, Some(true));
        p.summary_only = Some(summary);
        let json: serde_json::Value =
            serde_json::from_str(&tools.recall_memory(Parameters(p)).await.unwrap()).unwrap();
        assert_eq!(json["explain"]["hidden_candidates"], 1, "{json}");
        assert!(json["results"][0]["explain"]["rrf"].is_number(), "{json}");
    }
    tools
        .recall_memory(Parameters(params(
            Some(vec![f.top.clone()]),
            None,
            Some(true),
        )))
        .await
        .unwrap();
    tools
        .recall_memory(Parameters(params(None, Some(false), None)))
        .await
        .unwrap();
    tools
        .recall_memory(Parameters(params(
            Some(vec![f.top.clone()]),
            Some(false),
            None,
        )))
        .await
        .unwrap();
    assert_eq!(dump(&db.lock().unwrap()), before);
}

/// Unit vector between axes 0 and `b`.
fn between(b: usize, t: f32) -> Vec<f32> {
    let mut v = vec![0.0f32; 384];
    v[0] = 1.0 - t;
    v[b] = t;
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter().map(|x| x / n).collect()
}

#[test]
fn excluded_order_is_stable_when_rrf_scores_tie() {
    // X is first by vector and second by keyword; Y the reverse: equal RRF. Both are
    // excluded by the type filter, so only the merge order decides their order.
    let mut conn = test_db();
    let x = put(
        &mut conn,
        "synthetic quokka",
        MemoryType::Episodic,
        Scope::Global,
        "g",
        1.0,
        &between(3, 0.0),
    );
    let y = put(
        &mut conn,
        "synthetic quokka quokka quokka",
        MemoryType::Episodic,
        Scope::Global,
        "g",
        1.0,
        &between(3, 0.2),
    );
    let mut seen = std::collections::HashSet::new();
    for _ in 0..30 {
        let r = recall_by_query_at(
            &conn,
            &between(3, 0.0),
            "quokka",
            &filter(),
            &config(5, true, true),
            at(),
        )
        .unwrap();
        let ids: Vec<String> = r
            .explain
            .unwrap()
            .excluded
            .into_iter()
            .map(|c| c.id)
            .collect();
        seen.insert(ids);
    }
    assert_eq!(seen.len(), 1, "{seen:?}");
    let mut want = vec![x, y];
    want.sort();
    assert_eq!(seen.into_iter().next().unwrap(), want, "ties break by ID");
}

#[test]
fn scope_filter_and_expanded_neighbours_are_explained_and_explain_changes_no_output() {
    let mut conn = test_db();
    fixture(&mut conn);
    // A group-scoped memory in the caller's group, cut by a `scope: global` filter.
    let scoped = put(
        &mut conn,
        "synthetic zebra scoped",
        MemoryType::Semantic,
        Scope::Group,
        "g",
        1.0,
        &mix(2, 0.01),
    );
    let scoped_filter = SearchFilter {
        scope: Some(Scope::Global),
        ..filter()
    };
    let r = recall_by_query_at(
        &conn,
        &query_vec(),
        "zebra",
        &scoped_filter,
        &config(10, true, true),
        at(),
    )
    .unwrap();
    assert!(r.explain.unwrap().excluded.contains(&ExcludedCandidate {
        id: scoped,
        reason: "scope_filter"
    }));

    // Expansion: neighbours carry an explain entry without channel ranks; one cut by
    // the cap is named with max_results.
    let e1 = put(
        &mut conn,
        "synthetic zebra entity",
        MemoryType::Entity,
        Scope::Global,
        "g",
        1.0,
        &mix(2, 0.0),
    );
    let n1 = put(
        &mut conn,
        "synthetic neighbour one",
        MemoryType::Entity,
        Scope::Global,
        "g",
        1.0,
        &mix(200, 1.0),
    );
    let n2 = put(
        &mut conn,
        "synthetic neighbour two",
        MemoryType::Entity,
        Scope::Global,
        "g",
        1.0,
        &mix(201, 1.0),
    );
    loci::memory::relations::store_relation(&conn, &e1, "rel", &n1).unwrap();
    loci::memory::relations::store_relation(&conn, &e1, "rel", &n2).unwrap();
    let ef = SearchFilter {
        memory_type: Some(MemoryType::Entity),
        expand_relations: true,
        meta: Default::default(),
        visibility: None,
        about: None,
        min_confidence: 0.0,
        ..filter()
    };
    // A small candidate window (6), so the far neighbours are not direct hits.
    let small = SearchConfig {
        candidate_limit: 1,
        ..config(2, true, true)
    };
    let r = recall_by_query_at(&conn, &query_vec(), "nomatch", &ef, &small, at()).unwrap();
    let ids: Vec<&String> = r.results.iter().map(|x| &x.id).collect();
    assert_eq!(ids[0], &e1);
    let nb = &r.results[1];
    assert!(nb.via.is_some());
    let e = nb.explain.as_ref().unwrap();
    assert!(e.rrf.is_none() && e.vector_rank.is_none() && e.fts_rank.is_none());
    let cut = if nb.id == n1 { &n2 } else { &n1 };
    assert!(r.explain.unwrap().excluded.contains(&ExcludedCandidate {
        id: cut.clone(),
        reason: "max_results"
    }));

    // Explain on and off return the same results and token estimate.
    let strip = |explain: bool| {
        let r = recall_by_query_at(
            &conn,
            &query_vec(),
            "zebra",
            &filter(),
            &config(3, false, explain),
            at(),
        )
        .unwrap();
        let ids: Vec<String> = r.results.iter().map(|x| x.id.clone()).collect();
        (ids, r.token_estimate, r.total_matched)
    };
    assert_eq!(strip(false), strip(true));
}

#[test]
fn the_cli_renders_explain_output() {
    let mut conn = test_db();
    let f = fixture(&mut conn);
    let r = recall_by_query_at(
        &conn,
        &query_vec(),
        "zebra",
        &filter(),
        &config(2, true, true),
        at(),
    )
    .unwrap();
    let text = loci::cli::search::format_results(&r);
    assert!(text.contains("explain: vector rank 1"), "{text}");
    assert!(
        text.contains(&format!("{}  forgotten", f.forgotten)),
        "{text}"
    );
    assert!(
        text.contains("1 candidate(s) outside your group (not shown)"),
        "{text}"
    );
    assert!(!text.contains("classified"));
}
