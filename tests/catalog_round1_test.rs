//! Regressions for the first catalog code review (CODE-REVIEW-MAP-1). All content is
//! synthetic.

mod helpers;

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use helpers::{test_db, test_embedding};
use loci::memory::about::{effective_links, link_tx, rejected, suggest};
use loci::memory::entities::{Resolution, key_heads, lineage, resolve};
use loci::memory::forget::forget_memory;
use loci::memory::map::{AnchorConfig, anchors, build, render};
use loci::memory::push::{PushConfig, session_push};
use loci::memory::relations::{DeleteTarget, delete_relations, store_relation};
use loci::memory::review::{ReviewConfig, queue_items, summary};
use loci::memory::seed::{Report, Snapshot, seed};
use loci::memory::store::{NewMemory, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use loci::memory::visibility::{Mode, Visibility};
use rusqlite::{Connection, params};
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

fn run(conn: &mut Connection, snaps: &[Snapshot], today: &str) -> Report {
    seed(conn, snaps, &embed, &["diary".to_string()], today, false).unwrap()
}

fn one(source: &str, entities: Value) -> Snapshot {
    snap(json!({"source": source, "complete": true, "entities": entities}))
}

fn head(conn: &Connection, key: &str) -> String {
    key_heads(conn, key).unwrap()[0].clone()
}

fn meta_of(conn: &Connection, id: &str) -> Value {
    let m: String = conn
        .query_row("SELECT metadata FROM memories WHERE id = ?1", [id], |r| {
            r.get(0)
        })
        .unwrap();
    serde_json::from_str(&m).unwrap()
}

fn raw(
    conn: &mut Connection,
    ty: MemoryType,
    scope: Scope,
    group: Option<&str>,
    meta: Value,
    seed_: u8,
) -> String {
    let content = format!("row {seed_}");
    let new = NewMemory::new(&content, ty, scope, group, 1.0, Some(&meta));
    store_new_memory(conn, &new, &test_embedding(seed_), None)
        .unwrap()
        .id
}

/// Grow the identity of `key` to `n` members by System replacements.
fn grow(conn: &mut Connection, key: &str, n: usize) -> String {
    let mut last = head(conn, key);
    let meta = meta_of(conn, &last);
    for i in 1..n {
        let content = format!("v{i}");
        let mut new = NewMemory::new(
            &content,
            MemoryType::Entity,
            Scope::Global,
            None,
            1.0,
            Some(&meta),
        );
        new.supersedes = Some(&last);
        last = store_new_memory(conn, &new, &test_embedding((i % 200) as u8), None)
            .unwrap()
            .id;
    }
    last
}

#[test]
fn i1_name_lookup_never_returns_a_hidden_head() {
    let mut conn = test_db();
    let key = json!({"name": "Shared", "kind": "org", "aliases": ["old alias"], "catalog": {"key": "a:x"}});
    raw(
        &mut conn,
        MemoryType::Entity,
        Scope::Global,
        None,
        key.clone(),
        1,
    );
    // A newer head received in an isolated group, as raw import may leave it.
    let mut hidden = key.clone();
    hidden["aliases"] = json!([]);
    raw(
        &mut conn,
        MemoryType::Entity,
        Scope::Group,
        Some("diary"),
        hidden,
        2,
    );
    let v = Visibility::new("work", Mode::Rank, &["diary".to_string()]);
    assert!(
        !matches!(
            resolve(&conn, "old alias", &v).unwrap(),
            Resolution::Resolved { .. }
        ),
        "the selected head is hidden"
    );
}

#[test]
fn i2_a_full_forgotten_identity_takes_no_new_member() {
    let mut conn = test_db();
    let s = one(
        "s",
        json!([{"key": "a", "name": "A", "kind": "org", "content": "a"}]),
    );
    run(&mut conn, std::slice::from_ref(&s), "d1");
    let last = grow(&mut conn, "s:a", 256);
    forget_memory(&mut conn, &last, None, false).unwrap();
    let r = run(&mut conn, &[s], "d2");
    assert_eq!(r.versions_full, vec!["s:a"]);
    assert!(r.created.is_empty());
}

#[test]
fn i3_a_full_adoption_candidate_is_a_skip_not_an_abort() {
    let mut conn = test_db();
    let u = raw(
        &mut conn,
        MemoryType::Entity,
        Scope::Global,
        None,
        json!({"name": "A", "kind": "org"}),
        1,
    );
    // 256 older rows that all resolve to U: a wide pre-catalog ancestry.
    for i in 0..256u32 {
        let old = raw(
            &mut conn,
            MemoryType::Entity,
            Scope::Global,
            None,
            json!({"note": i}),
            (i % 200) as u8 + 2,
        );
        conn.execute(
            "UPDATE memories SET superseded_by = ?1 WHERE id = ?2",
            params![u, old],
        )
        .unwrap();
    }
    let s = one(
        "s",
        json!([
            {"key": "a", "name": "A", "kind": "org", "content": "a"},
            {"key": "b", "name": "B", "kind": "org", "content": "b"}
        ]),
    );
    let r = run(&mut conn, &[s], "d1");
    assert_eq!(r.versions_full, vec!["s:a"]);
    assert_eq!(r.created.len(), 1, "the unrelated item is still written");
}

#[test]
fn i4_a_skipped_rename_keeps_its_name_out_of_reach() {
    let mut conn = test_db();
    run(
        &mut conn,
        &[one(
            "s",
            json!([
                {"key": "a", "name": "Alpha", "kind": "org", "content": "a"},
                {"key": "b", "name": "Beta", "kind": "org", "content": "b"}
            ]),
        )],
        "d1",
    );
    raw(
        &mut conn,
        MemoryType::Entity,
        Scope::Global,
        None,
        json!({"name": "Gamma", "kind": "org"}),
        9,
    );
    let r = run(
        &mut conn,
        &[one(
            "s",
            json!([
                {"key": "a", "name": "Beta", "kind": "org", "content": "a"},
                {"key": "b", "name": "Gamma", "kind": "org", "content": "b"}
            ]),
        )],
        "d2",
    );
    assert_eq!(r.conflict.len(), 2, "{r:?}");
    let betas: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM memories WHERE type = 'entity' AND superseded_by IS NULL \
             AND json_extract(metadata, '$.name') = 'Beta'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(betas, 1);
}

#[test]
fn i5_sources_are_validated_and_matched_literally() {
    let mut conn = test_db();
    run(
        &mut conn,
        &[one(
            "s",
            json!([{"key": "a", "name": "A", "kind": "org", "content": "a"}]),
        )],
        "d1",
    );
    for bad in ["S", "s:x", ""] {
        let s = snap(json!({"source": bad, "complete": true, "entities": []}));
        assert!(
            seed(&mut conn, &[s], &embed, &[], "d2", false).is_err(),
            "{bad:?}"
        );
    }
    let other = snap(json!({"source": "s-other", "complete": true, "entities": []}));
    let r = run(&mut conn, &[other], "d2");
    assert!(r.missing.is_empty(), "another source's rows are untouched");
}

#[test]
fn i6_a_missing_fork_is_merged() {
    let mut conn = test_db();
    run(
        &mut conn,
        &[one(
            "s",
            json!([{"key": "a", "name": "A", "kind": "org", "content": "a"}]),
        )],
        "d1",
    );
    let m = meta_of(&conn, &head(&conn, "s:a"));
    raw(&mut conn, MemoryType::Entity, Scope::Global, None, m, 5);
    assert_eq!(key_heads(&conn, "s:a").unwrap().len(), 2);
    run(&mut conn, &[one("s", json!([]))], "d2");
    assert_eq!(key_heads(&conn, "s:a").unwrap().len(), 1);
    run(&mut conn, &[one("s", json!([]))], "d3");
    assert_eq!(key_heads(&conn, "s:a").unwrap().len(), 1);
}

#[test]
fn i7_late_edges_on_pre_catalog_ancestors_are_repaired() {
    let mut conn = test_db();
    let u = raw(
        &mut conn,
        MemoryType::Entity,
        Scope::Global,
        None,
        json!({"name": "A", "kind": "org"}),
        1,
    );
    let team = raw(
        &mut conn,
        MemoryType::Entity,
        Scope::Global,
        None,
        json!({"name": "Team", "kind": "org"}),
        2,
    );
    let s = one(
        "s",
        json!([{"key": "a", "name": "A", "kind": "org", "content": "a"}]),
    );
    run(&mut conn, std::slice::from_ref(&s), "d1");
    // An edge that arrives late, on the pre-adoption row.
    store_relation(&conn, &team, "owns", &u).unwrap();
    run(&mut conn, &[s], "d2");
    let h = head(&conn, "s:a");
    let on: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM entity_relations WHERE object_id = ?1 AND predicate = 'owns'",
            params![h],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(on, 1);
}

#[test]
fn i8_forked_heads_and_cross_source_duplicates_dedupe_before_ties() {
    if std::process::Command::new("git")
        .arg("--version")
        .output()
        .is_err()
    {
        return;
    }
    let mut conn = test_db();
    let s = one(
        "w",
        json!([
            {"key": "r", "name": "repo", "kind": "repo", "content": "r"},
            {"key": "svc", "name": "svc", "kind": "service", "content": "s", "paths": ["repo/svc"]}
        ]),
    );
    run(&mut conn, &[s], "d1");
    let m = meta_of(&conn, &head(&conn, "w:svc"));
    raw(&mut conn, MemoryType::Entity, Scope::Global, None, m, 7);
    let tmp = tempfile::tempdir().unwrap();
    let r = tmp.path().join("repo");
    std::fs::create_dir_all(r.join("svc")).unwrap();
    let ok = std::process::Command::new("git")
        .args(["init", "-q"])
        .current_dir(&r)
        .status()
        .unwrap();
    assert!(ok.success());
    let map = BTreeMap::new();
    let cfg = AnchorConfig {
        anchors: &map,
        from_git: true,
    };
    let got = anchors(&conn, &cfg, &r.join("svc"), &vis()).unwrap();
    assert_eq!(got, vec![head(&conn, "w:svc"), head(&conn, "w:r")]);
}

#[test]
fn i9_a_pin_that_fits_as_text_is_emitted() {
    let mut conn = test_db();
    let id = raw(
        &mut conn,
        MemoryType::Semantic,
        Scope::Global,
        Some("g"),
        json!({}),
        3,
    );
    loci::memory::context::pin(&conn, &id).unwrap();
    let cfg = PushConfig {
        session_budget: 25,
        ..PushConfig::default()
    };
    let p = session_push(&conn, "g", "s", Default::default(), &cfg, None).unwrap();
    assert_eq!(p.ids, vec![id], "{}", p.context);
    assert!(loci::memory::map::text_tokens(&p.context) <= 25);
}

#[test]
fn i10_an_oversized_identity_is_a_structure_error() {
    let mut conn = test_db();
    let meta = json!({"name": "Big", "kind": "org", "catalog": {"key": "s:big"}});
    let mut last = raw(
        &mut conn,
        MemoryType::Entity,
        Scope::Global,
        None,
        meta.clone(),
        1,
    );
    // Received over the bound: replay writes raw rows and supersessions.
    for i in 0..258u32 {
        let content = format!("b{i}");
        let mut new = NewMemory::new(
            &content,
            MemoryType::Entity,
            Scope::Global,
            None,
            1.0,
            Some(&meta),
        );
        new.supersedes = Some(&last);
        new.emit = false;
        last = store_new_memory(&mut conn, &new, &test_embedding((i % 200) as u8), None)
            .unwrap()
            .id;
    }
    assert!(lineage(&conn, &last).is_err());
    let s = summary(&conn, &vis(), &ReviewConfig::default()).unwrap();
    let v = serde_json::to_value(&s).unwrap();
    assert_eq!(v["structure_clean"], false, "{v}");
    let items = queue_items(&conn, "structure", &vis(), &ReviewConfig::default()).unwrap();
    assert!(items.iter().any(|i| i.kind == "identity_too_large"));
}

#[test]
fn i11_eval_anchor_paths_stay_in_scratch() {
    let dir = tempfile::tempdir().unwrap();
    let outside = dir.path().join("outside");
    let fixture = json!({"name": "x", "steps": [
        {"op": "anchors", "at": "2025-01-01T00:00:00Z", "dir": outside.display().to_string(), "anchors": {}, "expect": []}
    ]});
    let path = dir.path().join("f.json");
    std::fs::write(&path, fixture.to_string()).unwrap();
    let f = loci::eval::load_fixture(&path).unwrap();
    assert!(loci::eval::run_fixture(&f, &loci::eval::HashEmbedder, "fake").is_err());
    assert!(!outside.exists());
}

#[test]
fn m1_self_edges_carry_and_self_ownership_is_a_cycle() {
    let mut conn = test_db();
    run(
        &mut conn,
        &[one(
            "s",
            json!([{"key": "a", "name": "A", "kind": "org", "content": "a"}]),
        )],
        "d1",
    );
    let a = head(&conn, "s:a");
    store_relation(&conn, &a, "owns", &a).unwrap();
    run(
        &mut conn,
        &[one(
            "s",
            json!([{"key": "a", "name": "A", "kind": "org", "content": "changed"}]),
        )],
        "d2",
    );
    let b = head(&conn, "s:a");
    let selfs: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM entity_relations WHERE subject_id = ?1 AND object_id = ?1",
            params![b],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(selfs, 1);
    let text = render(&build(&conn, &[b], &vis()).unwrap());
    assert!(text.contains("(cycle)"), "{text}");
}

#[tokio::test]
async fn m2_a_local_only_edit_needs_no_content() {
    let mut conn = test_db();
    run(
        &mut conn,
        &[one(
            "s",
            json!([{"key": "a", "name": "A", "kind": "org", "content": "a"}]),
        )],
        "d1",
    );
    let id = head(&conn, "s:a");
    struct E;
    impl loci::embedding::EmbeddingProvider for E {
        fn embed(&self, t: &str) -> anyhow::Result<Vec<f32>> {
            embed(t)
        }
    }
    let tools = loci::tools::LociTools::new(
        Arc::new(Mutex::new(conn)),
        Arc::new(E),
        Arc::new(loci::config::LociConfig::default()),
    );
    let p: loci::tools::store_memory::StoreMemoryParams = serde_json::from_value(json!({
        "supersedes": id, "metadata": {"local": {"aliases": ["nick"]}}
    }))
    .unwrap();
    let out = tools
        .store_memory(rmcp::handler::server::wrapper::Parameters(p))
        .await
        .unwrap();
    assert!(out.contains("\"superseded\""), "{out}");
}

#[test]
fn m3_consolidated_entities_are_validated() {
    let mut conn = test_db();
    let a = raw(
        &mut conn,
        MemoryType::Entity,
        Scope::Global,
        Some("g"),
        json!({"name": "a1", "kind": "org"}),
        1,
    );
    let b = raw(
        &mut conn,
        MemoryType::Entity,
        Scope::Global,
        Some("g"),
        json!({"name": "b1", "kind": "org"}),
        2,
    );
    let ids = [a, b];
    let bad = json!({"name": "m", "kind": "org", "local": {"paths": ["../x"]}});
    let req = loci::memory::consolidate::ConsolidateRequest {
        source_ids: &ids,
        content: "merged",
        memory_type: MemoryType::Entity,
        group: "g",
        visibility: None,
        confidence: 1.0,
        metadata: Some(&bad),
        supersede_sources: true,
    };
    assert!(loci::memory::consolidate::consolidate(&mut conn, &req, &test_embedding(3)).is_err());
}

#[test]
fn m4_a_missing_subject_reports_its_claims_withdrawn() {
    let mut conn = test_db();
    let with = snap(json!({"source": "s", "complete": true,
        "entities": [{"key": "a", "name": "A", "kind": "org", "content": "a"}, {"key": "b", "name": "B", "kind": "org", "content": "b"}],
        "relations": [{"subject": "s:a", "predicate": "part_of", "object": "s:b"}]}));
    run(&mut conn, &[with], "d1");
    let r = run(
        &mut conn,
        &[one(
            "s",
            json!([{"key": "b", "name": "B", "kind": "org", "content": "b"}]),
        )],
        "d2",
    );
    assert_eq!(r.withdrawn, vec!["s:a part_of s:b"]);
    assert!(
        meta_of(&conn, &head(&conn, "s:a"))["catalog"]
            .get("claims")
            .is_none()
    );
}

#[test]
fn m5_alias_order_and_spelling_make_no_version() {
    let mut conn = test_db();
    run(
        &mut conn,
        &[one(
            "s",
            json!([{"key": "a", "name": "A", "kind": "org", "content": "a", "aliases": ["FOO", "foo"]}]),
        )],
        "d1",
    );
    let r = run(
        &mut conn,
        &[one(
            "s",
            json!([{"key": "a", "name": "A", "kind": "org", "content": "a", "aliases": ["foo", "FOO"]}]),
        )],
        "d2",
    );
    assert_eq!(r.unchanged, 1, "{r:?}");
}

#[test]
fn m6_moved_edges_are_counted() {
    let mut conn = test_db();
    run(
        &mut conn,
        &[one(
            "s",
            json!([{"key": "a", "name": "A", "kind": "org", "content": "a"}]),
        )],
        "d1",
    );
    let team = raw(
        &mut conn,
        MemoryType::Entity,
        Scope::Global,
        None,
        json!({"name": "Team", "kind": "org"}),
        2,
    );
    store_relation(&conn, &team, "owns", &head(&conn, "s:a")).unwrap();
    let r = run(
        &mut conn,
        &[one(
            "s",
            json!([{"key": "a", "name": "A", "kind": "org", "content": "changed"}]),
        )],
        "d2",
    );
    assert_eq!(r.edges_repointed, 1);
}

#[test]
fn m11_a_pre_catalog_subject_shares_its_identitys_rejections() {
    let mut conn = test_db();
    let t = raw(
        &mut conn,
        MemoryType::Entity,
        Scope::Global,
        None,
        json!({"name": "Target", "kind": "tool"}),
        1,
    );
    let u = raw(
        &mut conn,
        MemoryType::Entity,
        Scope::Global,
        None,
        json!({"name": "A", "kind": "org"}),
        2,
    );
    {
        let tx = conn.transaction().unwrap();
        link_tx(&tx, &u, &t, &vis()).unwrap();
        tx.commit().unwrap();
    }
    run(
        &mut conn,
        &[one(
            "s",
            json!([{"key": "a", "name": "A", "kind": "org", "content": "a"}]),
        )],
        "d1",
    );
    let k = head(&conn, "s:a");
    delete_relations(
        &mut conn,
        &[DeleteTarget::Pair {
            subject_id: k.clone(),
            object_id: t.clone(),
        }],
        &vis(),
    )
    .unwrap();
    assert!(rejected(&conn, &u, &lineage(&conn, &t).unwrap()).unwrap());
    assert!(effective_links(&conn, &u, &vis()).unwrap().is_empty());
}

#[test]
fn m12_a_denied_alias_never_suggests_by_path() {
    let mut conn = test_db();
    raw(
        &mut conn,
        MemoryType::Entity,
        Scope::Global,
        Some("g"),
        json!({"name": "ts-asset-scanning", "kind": "repo", "aliases": ["tas"]}),
        1,
    );
    let s = suggest(
        &conn,
        None,
        "see tas/services/x",
        Some(&json!({})),
        &vis(),
        &[],
        &["tas".into()],
    )
    .unwrap();
    assert!(s.is_empty(), "{s:?}");
}

#[test]
fn m13_a_malformed_catalog_never_becomes_a_head() {
    let mut conn = test_db();
    let good = json!({"name": "A", "kind": "org", "catalog": {"key": "s:a"}});
    let g = raw(&mut conn, MemoryType::Entity, Scope::Global, None, good, 1);
    let bad = json!({"name": "A2", "kind": "org", "catalog": {"key": "s:a", "unexpected": 1}});
    raw(&mut conn, MemoryType::Entity, Scope::Global, None, bad, 2);
    assert_eq!(key_heads(&conn, "s:a").unwrap(), vec![g]);
}

// ── Round 2 (CODE-REVIEW-MAP-2) ─────────────────────────────────────────────

#[test]
fn n1_a_numeric_key_breaks_nothing_else() {
    let mut conn = test_db();
    let t = raw(
        &mut conn,
        MemoryType::Entity,
        Scope::Global,
        None,
        json!({"name": "T", "kind": "tool"}),
        1,
    );
    raw(
        &mut conn,
        MemoryType::Entity,
        Scope::Global,
        None,
        json!({"name": "Odd", "kind": "org", "catalog": {"key": 7}}),
        2,
    );
    raw(
        &mut conn,
        MemoryType::Entity,
        Scope::Global,
        None,
        json!({"name": "Odder", "kind": "org", "catalog": {"key": true}}),
        3,
    );
    let f = raw(
        &mut conn,
        MemoryType::Semantic,
        Scope::Global,
        None,
        json!({}),
        4,
    );
    {
        let tx = conn.transaction().unwrap();
        link_tx(&tx, &f, &t, &vis()).unwrap();
        tx.commit().unwrap();
    }
    assert_eq!(
        loci::memory::about::linked_subjects(&conn, std::slice::from_ref(&t)).unwrap(),
        vec![f]
    );
    run(
        &mut conn,
        &[snap(
            json!({"source": "good", "complete": true, "entities": []}),
        )],
        "d1",
    );
}

/// A received identity of `n` members (no admission check on replay).
fn received(conn: &mut Connection, n: u32) -> (String, String) {
    let meta = json!({"name": "Big", "kind": "org", "catalog": {"key": "s:big"}});
    let first = raw(
        conn,
        MemoryType::Entity,
        Scope::Global,
        None,
        meta.clone(),
        1,
    );
    let mut last = first.clone();
    for i in 1..n {
        let content = format!("b{i}");
        let mut new = NewMemory::new(
            &content,
            MemoryType::Entity,
            Scope::Global,
            None,
            1.0,
            Some(&meta),
        );
        new.supersedes = Some(&last);
        new.emit = false;
        last = store_new_memory(conn, &new, &test_embedding((i % 200) as u8), None)
            .unwrap()
            .id;
    }
    (first, last)
}

#[test]
fn n2_bulk_readers_refuse_an_overflowed_subject_family() {
    let mut conn = test_db();
    let t = raw(
        &mut conn,
        MemoryType::Entity,
        Scope::Global,
        None,
        json!({"name": "T", "kind": "tool"}),
        1,
    );
    let (first, last) = received(&mut conn, 258);
    conn.execute(
        "INSERT INTO entity_relations (id, subject_id, predicate, object_id, created_at) VALUES (?1, ?2, 'about', ?3, '2026-01-01T00:00:00+00:00')",
        params![loci::memory::about::about_id(&last, &t), last, t],
    )
    .unwrap();
    delete_relations(
        &mut conn,
        &[DeleteTarget::Pair {
            subject_id: first,
            object_id: t.clone(),
        }],
        &vis(),
    )
    .unwrap();
    assert!(loci::memory::about::linked_subjects(&conn, std::slice::from_ref(&t)).is_err());
    assert!(loci::memory::about::link_count(&conn, &t, &vis()).is_err());
}

#[test]
fn r1_257_received_members_are_a_structure_error() {
    for (n, bad) in [(256u32, false), (257, true)] {
        let mut conn = test_db();
        received(&mut conn, n);
        let items = queue_items(&conn, "structure", &vis(), &ReviewConfig::default()).unwrap();
        assert_eq!(
            items.iter().any(|i| i.kind == "identity_too_large"),
            bad,
            "{n} members"
        );
    }
}

#[test]
fn r2_snapshot_reads_are_capped_by_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let big = dir.path().join("big.json");
    let pad = "x".repeat(17 << 20);
    std::fs::write(
        &big,
        format!("{{\"source\":\"s\",\"entities\":[],\"pad\":\"{pad}\"}}"),
    )
    .unwrap();
    let err = loci::cli::map::read_snapshots(&[big])
        .unwrap_err()
        .to_string();
    assert!(err.contains("limited to 16 MiB"), "{err}");
}

#[test]
fn n3_a_forgotten_identity_keeps_its_rejections() {
    let mut conn = test_db();
    let t = raw(
        &mut conn,
        MemoryType::Entity,
        Scope::Global,
        None,
        json!({"name": "T", "kind": "tool"}),
        1,
    );
    run(
        &mut conn,
        &[one(
            "s",
            json!([{"key": "o", "name": "O", "kind": "org", "content": "o"}]),
        )],
        "d1",
    );
    let o = head(&conn, "s:o");
    delete_relations(
        &mut conn,
        &[DeleteTarget::Pair {
            subject_id: o.clone(),
            object_id: t.clone(),
        }],
        &vis(),
    )
    .unwrap();
    run(
        &mut conn,
        &[one(
            "s",
            json!([{"key": "o", "name": "O", "kind": "org", "content": "changed"}]),
        )],
        "d2",
    );
    let n = head(&conn, "s:o");
    forget_memory(&mut conn, &n, None, false).unwrap();
    assert!(rejected(&conn, &n, &lineage(&conn, &t).unwrap()).unwrap());
}
