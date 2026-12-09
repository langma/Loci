//! Plan step 0.4: compaction always creates a real, new summary and supersedes the
//! originals with it in one transaction. A summary that embeds identically to one of
//! its own members must not dedup into that member (which used to make the member
//! supersede itself). All content is synthetic.

mod helpers;

use helpers::{test_db, test_embedding};
use loci::config::MaintenanceConfig;
use loci::embedding::EmbeddingProvider;
use loci::memory::maintenance::compact_episodic;
use loci::memory::store::store_memory;
use loci::memory::types::{MemoryType, Scope};
use rusqlite::Connection;

/// Returns the first member's embedding for every text, as a long first member that
/// fills the 256-token window would.
struct SameAsFirstMember;
impl EmbeddingProvider for SameAsFirstMember {
    fn embed(&self, _text: &str) -> anyhow::Result<Vec<f32>> {
        Ok(test_embedding(10))
    }
}

/// A summary embedding unlike any member, so dedup can't hide a partial commit.
struct Distinct;
impl EmbeddingProvider for Distinct {
    fn embed(&self, _text: &str) -> anyhow::Result<Vec<f32>> {
        Ok(test_embedding(200))
    }
}

fn old_episodes(conn: &mut Connection, n: u8) -> Vec<String> {
    (0..n)
        .map(|i| {
            let id = store_memory(
                conn,
                &format!("synthetic episode {i}"),
                MemoryType::Episodic,
                Scope::Group,
                Some("g"),
                1.0,
                None,
                None,
                &test_embedding(10 + i),
                0.92,
            )
            .unwrap()
            .id;
            conn.execute(
                "UPDATE memories SET created_at = '2025-01-06T00:00:00+00:00' WHERE id = ?1",
                [&id],
            )
            .unwrap();
            id
        })
        .collect()
}

fn cfg() -> MaintenanceConfig {
    MaintenanceConfig {
        compaction_min_group_size: 3,
        compaction_age_days: 1,
        ..Default::default()
    }
}

fn count(conn: &Connection, sql: &str) -> i64 {
    conn.query_row(sql, [], |r| r.get(0)).unwrap()
}

#[test]
fn summary_embedding_identical_to_a_member_still_creates_a_new_summary() {
    let mut conn = test_db();
    let ids = old_episodes(&mut conn, 3);
    let mems_before = count(&conn, "SELECT COUNT(*) FROM memories");
    let seq_before = count(&conn, "SELECT COALESCE(MAX(seq), 0) FROM op_log");

    let res = compact_episodic(&mut conn, &SameAsFirstMember, &cfg()).unwrap();
    assert_eq!(res.summaries_created, 1);
    assert_eq!(res.memories_compacted, 3);
    assert_eq!(
        count(&conn, "SELECT COUNT(*) FROM memories"),
        mems_before + 1
    );

    // Every original has a real successor that is not itself and not an original.
    let mut successors = std::collections::HashSet::new();
    for id in &ids {
        let s: String = conn
            .query_row(
                "SELECT superseded_by FROM memories WHERE id = ?1",
                [id],
                |r| r.get(0),
            )
            .unwrap();
        assert_ne!(&s, id, "memory superseded itself");
        assert!(!ids.contains(&s), "successor is one of the originals");
        successors.insert(s);
    }
    assert_eq!(successors.len(), 1);
    let summary = successors.into_iter().next().unwrap();
    let active: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM memories WHERE id = ?1 AND superseded_by IS NULL",
            [&summary],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(active, 1, "summary exists and is active");
    // Exactly one put (the summary) first, then one supersede per original to it.
    let new_ops: Vec<(String, Option<String>, Option<String>)> = conn
        .prepare(
            "SELECT kind, COALESCE(json_extract(body, '$.memory.id'), json_extract(body, '$.new_id')), \
             json_extract(body, '$.old_id') FROM op_log WHERE seq > ?1 ORDER BY seq",
        )
        .unwrap()
        .query_map([seq_before], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(new_ops.len(), 4, "{new_ops:?}");
    assert_eq!(new_ops[0].0, "memory.put");
    assert_eq!(new_ops[0].1.as_deref(), Some(summary.as_str()));
    let mut olds: Vec<String> = new_ops[1..]
        .iter()
        .map(|(kind, new_id, old_id)| {
            assert_eq!(kind, "memory.supersede");
            assert_eq!(new_id.as_deref(), Some(summary.as_str()));
            old_id.clone().unwrap()
        })
        .collect();
    olds.sort();
    let mut expected = ids.clone();
    expected.sort();
    assert_eq!(olds, expected);
}

#[test]
fn failure_while_superseding_leaves_no_partial_state() {
    let mut conn = test_db();
    let ids = old_episodes(&mut conn, 3);
    // Make superseding the last original fail mid-group.
    conn.execute_batch(&format!(
        "CREATE TRIGGER fail_supersede BEFORE UPDATE OF superseded_by ON memories \
         WHEN NEW.id = '{}' BEGIN SELECT RAISE(ABORT, 'injected failure'); END;",
        ids[2]
    ))
    .unwrap();
    let mems_before = count(&conn, "SELECT COUNT(*) FROM memories");
    let ops_before = count(&conn, "SELECT COUNT(*) FROM op_log");

    assert!(compact_episodic(&mut conn, &Distinct, &cfg()).is_err());

    assert_eq!(count(&conn, "SELECT COUNT(*) FROM memories"), mems_before);
    assert_eq!(count(&conn, "SELECT COUNT(*) FROM op_log"), ops_before);
    assert_eq!(
        count(
            &conn,
            "SELECT COUNT(*) FROM memories WHERE superseded_by IS NOT NULL"
        ),
        0
    );
}

#[test]
fn groups_below_the_threshold_are_untouched() {
    let mut conn = test_db();
    old_episodes(&mut conn, 2);
    let res = compact_episodic(&mut conn, &SameAsFirstMember, &cfg()).unwrap();
    assert_eq!(res.summaries_created, 0);
    assert_eq!(
        count(
            &conn,
            "SELECT COUNT(*) FROM memories WHERE superseded_by IS NOT NULL"
        ),
        0
    );
}

/// Forgets `victim` through a second connection the first time it is asked to embed,
/// i.e. after compaction selected its rows but before it writes the group.
struct ForgetsDuringEmbed {
    other: std::sync::Mutex<Connection>,
    victim: String,
}
impl EmbeddingProvider for ForgetsDuringEmbed {
    fn embed(&self, _text: &str) -> anyhow::Result<Vec<f32>> {
        self.other
            .lock()
            .unwrap()
            .execute(
                "UPDATE memories SET superseded_by = 'forgotten' WHERE id = ?1 AND superseded_by IS NULL",
                [&self.victim],
            )
            .unwrap();
        Ok(test_embedding(200))
    }
}

#[test]
fn an_original_forgotten_mid_run_skips_its_group_without_failing_the_run() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("memory.db");
    loci::db::load_sqlite_vec();
    let mut conn = Connection::open(&path).unwrap();
    loci::db::schema::init_schema(&conn).unwrap();
    loci::db::migrations::run_migrations(&conn).unwrap();
    let ids = old_episodes(&mut conn, 3);
    let embedder = ForgetsDuringEmbed {
        other: std::sync::Mutex::new(Connection::open(&path).unwrap()),
        victim: ids[0].clone(),
    };
    let mems_before = count(&conn, "SELECT COUNT(*) FROM memories");

    let res = compact_episodic(&mut conn, &embedder, &cfg()).unwrap();
    assert_eq!(res.groups_skipped, 1);
    assert_eq!(res.summaries_created, 0);
    assert_eq!(count(&conn, "SELECT COUNT(*) FROM memories"), mems_before);
    // The other originals are untouched.
    for id in &ids[1..] {
        let s: Option<String> = conn
            .query_row(
                "SELECT superseded_by FROM memories WHERE id = ?1",
                [id],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(s, None);
    }
}
