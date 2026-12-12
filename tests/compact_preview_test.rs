//! Plan step 5: `loci compact --dry-run`. Selection is read-only and shared with
//! execution; the preview is stable, changes nothing and emits no ops. All content is
//! synthetic.

mod helpers;

use helpers::{dump, test_db};
use loci::cli::maintenance::format_preview;
use loci::config::MaintenanceConfig;
use loci::embedding::EmbeddingProvider;
use loci::memory::maintenance::{compact_episodic, preview_compact, promote_episodic_to_semantic};
use loci::memory::store::{NewMemory, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use rusqlite::Connection;

fn axis(a: usize, wobble: f32) -> Vec<f32> {
    let mut v = vec![0.0f32; 384];
    v[a] = 1.0;
    v[a + 1] = wobble;
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter().map(|x| x / n).collect()
}

/// Promotion content embeds onto its cluster's axis; everything else onto a distinct
/// axis derived from its length, far from both clusters.
struct Embed;
impl EmbeddingProvider for Embed {
    fn embed(&self, text: &str) -> anyhow::Result<Vec<f32>> {
        Ok(if text.contains("promo-a") {
            axis(10, 0.0)
        } else if text.contains("promo-b") {
            axis(20, 0.0)
        } else {
            axis(100 + text.len() % 200, 0.0)
        })
    }
}

fn config() -> MaintenanceConfig {
    MaintenanceConfig {
        compaction_min_group_size: 3,
        compaction_age_days: 1,
        promotion_threshold: 3,
        ..Default::default()
    }
}

fn put(
    conn: &mut Connection,
    content: &str,
    t: MemoryType,
    scope: Scope,
    group: Option<&str>,
    created_at: Option<&str>,
    emb: &[f32],
) -> String {
    let mut new = NewMemory::new(content, t, scope, group, 1.0, None);
    new.created_at = created_at;
    store_new_memory(conn, &new, emb, None).unwrap().id
}

/// Old episodics in three groups (none, "a", "b") with mixed scopes, one compaction
/// group each; two recent promotion clusters, one of which matches an existing
/// semantic memory.
struct Fixture {
    groups: Vec<(Option<&'static str>, Vec<String>)>,
    existing_semantic: String,
}

fn fixture(conn: &mut Connection) -> Fixture {
    let mut groups = Vec::new();
    let mut ax = 30;
    for (group, scope) in [
        (Some("b"), Scope::Group),
        (None, Scope::Global),
        (Some("a"), Scope::Global),
    ] {
        let mut ids = Vec::new();
        for i in 0..3 {
            let ts = format!("2025-06-03T10:00:0{i}+00:00"); // all in one week
            ids.push(put(
                conn,
                &format!("synthetic old {group:?} {i}"),
                MemoryType::Episodic,
                scope,
                group,
                Some(&ts),
                &axis(ax, 0.0),
            ));
            ax += 3;
        }
        groups.push((group, ids));
    }
    // Ordered as the preview orders them: ungrouped first, then by name.
    groups.sort_by(|x, y| x.0.cmp(&y.0));
    for (name, a) in [("promo-a", 10), ("promo-b", 20)] {
        for i in 0..3 {
            put(
                conn,
                &format!("synthetic {name} episode {i}"),
                MemoryType::Episodic,
                Scope::Global,
                Some("p"),
                None,
                &axis(a, 0.01 * i as f32),
            );
        }
    }
    let existing_semantic = put(
        conn,
        "synthetic promo-a fact",
        MemoryType::Semantic,
        Scope::Global,
        Some("p"),
        None,
        &axis(10, 0.0),
    );
    Fixture {
        groups,
        existing_semantic,
    }
}

#[test]
fn a_dry_run_changes_nothing_and_emits_no_ops() {
    let mut conn = test_db();
    fixture(&mut conn);
    let before = dump(&conn);
    assert!(
        before
            .iter()
            .any(|l| l.starts_with("op_log: ") && !l.ends_with(" 0 rows"))
    );
    let p = preview_compact(&conn, &Embed, &config()).unwrap();
    assert!(!p.compaction.is_empty() && !p.promotion.is_empty());
    assert_eq!(dump(&conn), before);
}

#[test]
fn repeated_previews_are_identical() {
    let mut conn = test_db();
    fixture(&mut conn);
    let a = preview_compact(&conn, &Embed, &config()).unwrap();
    let b = preview_compact(&conn, &Embed, &config()).unwrap();
    assert_eq!(format_preview(&a), format_preview(&b));
    assert_eq!(
        serde_json::to_string(&a).unwrap(),
        serde_json::to_string(&b).unwrap()
    );
}

#[test]
fn no_candidates() {
    let conn = test_db();
    let p = preview_compact(&conn, &Embed, &config()).unwrap();
    assert!(p.compaction.is_empty() && p.promotion.is_empty());
    let text = format_preview(&p);
    assert!(text.contains("Compaction: 0 group(s)"), "{text}");
    assert!(text.contains("Promotion: 0 cluster(s)"), "{text}");
}

#[test]
fn mixed_groups_and_scopes_preview_in_a_stable_order_and_match_the_real_run() {
    let mut conn = test_db();
    let f = fixture(&mut conn);
    let p = preview_compact(&conn, &Embed, &config()).unwrap();
    let got: Vec<(Option<&str>, Vec<String>)> = p
        .compaction
        .iter()
        .map(|g| (g.source_group.as_deref(), g.member_ids.clone()))
        .collect();
    let want: Vec<(Option<&str>, Vec<String>)> = f.groups.clone();
    assert_eq!(got, want);
    assert!(p.compaction.iter().all(|g| g.week == "2025-W22"));
    assert!(p.compaction[0].summary.contains("synthetic old None 0"));

    // Execution re-selects and supersedes exactly the previewed members.
    let r = compact_episodic(&mut conn, &Embed, &config()).unwrap();
    assert_eq!(r.groups_compacted, 3);
    for g in &p.compaction {
        let successors: Vec<String> = g
            .member_ids
            .iter()
            .map(|id| {
                conn.query_row(
                    "SELECT superseded_by FROM memories WHERE id = ?1",
                    [id],
                    |r| r.get(0),
                )
                .unwrap()
            })
            .collect();
        assert!(successors.iter().all(|s| s == &successors[0]));
        let (content, group): (String, Option<String>) = conn
            .query_row(
                "SELECT content, source_group FROM memories WHERE id = ?1",
                [&successors[0]],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!(content, g.summary);
        assert_eq!(group, g.source_group);
    }
    // After the run, nothing is left to compact.
    assert!(
        preview_compact(&conn, &Embed, &config())
            .unwrap()
            .compaction
            .is_empty()
    );
}

#[test]
fn a_promotion_that_would_hit_an_existing_memory_through_dedup() {
    let mut conn = test_db();
    let f = fixture(&mut conn);
    let p = preview_compact(&conn, &Embed, &config()).unwrap();
    assert_eq!(p.promotion.len(), 2);
    let hit = p
        .promotion
        .iter()
        .find(|c| c.cluster.content.contains("promo-a"))
        .unwrap();
    assert_eq!(hit.dedup_hit.as_deref(), Some(f.existing_semantic.as_str()));
    let new = p
        .promotion
        .iter()
        .find(|c| c.cluster.content.contains("promo-b"))
        .unwrap();
    assert_eq!(new.dedup_hit, None);
    let text = format_preview(&p);
    assert!(text.contains(&format!(
        "would update existing semantic memory {} (dedup)",
        f.existing_semantic
    )));
    assert!(text.contains("would create a new semantic memory"));

    // The real run agrees: one new semantic memory, and the existing one is boosted.
    let before: i64 = conn
        .query_row(
            "SELECT access_count FROM memories WHERE id = ?1",
            [&f.existing_semantic],
            |r| r.get(0),
        )
        .unwrap();
    let r = promote_episodic_to_semantic(&mut conn, &Embed, &config()).unwrap();
    assert_eq!((r.clusters_found, r.semantics_created), (2, 1));
    let after: i64 = conn
        .query_row(
            "SELECT access_count FROM memories WHERE id = ?1",
            [&f.existing_semantic],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(after, before + 1);
}

#[test]
fn the_preview_is_labelled_a_snapshot() {
    let conn = test_db();
    let text = format_preview(&preview_compact(&conn, &Embed, &config()).unwrap());
    assert!(text.contains("snapshot"), "{text}");
    assert!(text.contains("Nothing is changed"), "{text}");
}

/// Members of two clusters embed far apart, but the copied contents embed close to
/// each other, so the second cluster's promotion dedups into the first's new memory.
struct NearContents;
impl EmbeddingProvider for NearContents {
    fn embed(&self, text: &str) -> anyhow::Result<Vec<f32>> {
        Ok(if text.contains("first") {
            axis(10, 0.0)
        } else {
            axis(10, 0.3) // cosine ~0.96 to the first: above promotion_similarity
        })
    }
}

#[test]
fn a_later_cluster_that_dedups_into_an_earlier_clusters_new_memory() {
    let mut conn = test_db();
    for (name, a, group) in [("first", 40, Some("x")), ("second", 60, Some("x"))] {
        for i in 0..3 {
            put(
                &mut conn,
                &format!("synthetic {name} {i}"),
                MemoryType::Episodic,
                Scope::Group,
                group,
                None,
                &axis(a, 0.01 * i as f32),
            );
        }
    }
    let p = preview_compact(&conn, &NearContents, &config()).unwrap();
    assert_eq!(p.promotion.len(), 2);
    assert_eq!(
        (
            p.promotion[0].dedup_hit.as_deref(),
            p.promotion[0].dedup_hit_cluster
        ),
        (None, None)
    );
    assert_eq!(
        (
            p.promotion[1].dedup_hit.as_deref(),
            p.promotion[1].dedup_hit_cluster
        ),
        (None, Some(1))
    );
    let text = format_preview(&p);
    assert!(text.contains("would update the semantic memory created by cluster 1 (dedup)"));
    // Group-scoped members are clustered like any others, and the real run agrees.
    let r = promote_episodic_to_semantic(&mut conn, &NearContents, &config()).unwrap();
    assert_eq!((r.clusters_found, r.semantics_created), (2, 1));
}

#[test]
fn overlapping_neighbourhoods_put_each_memory_in_one_cluster_and_the_run_agrees() {
    let mut conn = test_db();
    // Five close memories: the first seed's neighbourhood takes them all.
    for i in 0..5 {
        put(
            &mut conn,
            &format!("synthetic promo-a overlap {i}"),
            MemoryType::Episodic,
            Scope::Global,
            Some("p"),
            None,
            &axis(10, 0.02 * i as f32),
        );
    }
    let p = preview_compact(&conn, &Embed, &config()).unwrap();
    assert_eq!(p.promotion.len(), 1);
    let mut members = p.promotion[0].cluster.member_ids.clone();
    members.sort();
    members.dedup();
    assert_eq!(members.len(), 5);
    let r = promote_episodic_to_semantic(&mut conn, &Embed, &config()).unwrap();
    assert_eq!((r.clusters_found, r.semantics_created), (1, 1));
}

#[test]
fn promotion_never_dedups_across_groups() {
    let mut conn = test_db();
    for (name, a, group) in [("first", 40, Some("x")), ("second", 60, Some("y"))] {
        for i in 0..3 {
            put(
                &mut conn,
                &format!("synthetic {name} {i}"),
                MemoryType::Episodic,
                Scope::Group,
                group,
                None,
                &axis(a, 0.01 * i as f32),
            );
        }
    }
    // A closer global semantic in no group must not absorb either promotion.
    put(
        &mut conn,
        "synthetic first fact",
        MemoryType::Semantic,
        Scope::Global,
        None,
        None,
        &axis(40, 0.0),
    );
    let p = preview_compact(&conn, &NearContents, &config()).unwrap();
    assert_eq!(p.promotion.len(), 2);
    for c in &p.promotion {
        assert_eq!((c.dedup_hit.as_deref(), c.dedup_hit_cluster), (None, None));
    }
    let r = promote_episodic_to_semantic(&mut conn, &NearContents, &config()).unwrap();
    assert_eq!((r.clusters_found, r.semantics_created), (2, 2));
    let promoted: Vec<(Option<String>, String)> = conn
        .prepare("SELECT source_group, scope FROM memories WHERE metadata LIKE '%promoted_from%' ORDER BY source_group")
        .unwrap()
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(
        promoted,
        vec![
            (Some("x".into()), "group".into()),
            (Some("y".into()), "group".into())
        ]
    );
}
