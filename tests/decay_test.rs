//! Plan step 1: wall-clock decay. Stored confidence is a base value; effective
//! confidence is computed at read time from the last local touch, a per-type half-life
//! and a local decay epoch. All content is synthetic.

mod helpers;

use chrono::{DateTime, Duration, Utc};
use helpers::{test_db, test_embedding};
use loci::config::{LociConfig, MaintenanceConfig};
use loci::embedding::EmbeddingProvider;
use loci::memory::decay::{DecayClock, HalfLives, decay_epoch};
use loci::memory::maintenance::{cleanup_stale_at, compact_episodic};
use loci::memory::search::{SearchConfig, SearchFilter, recall_by_query_at};
use loci::memory::store::{NewMemory, store_memory, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use rusqlite::{Connection, params};

const OLD: &str = "2024-01-01T00:00:00+00:00";

fn now() -> DateTime<Utc> {
    DateTime::parse_from_rfc3339("2026-01-01T00:00:00+00:00")
        .unwrap()
        .with_timezone(&Utc)
}

/// Insert a memory created (and never touched) at `created_at`.
fn put_at(
    conn: &mut Connection,
    content: &str,
    t: MemoryType,
    base: f64,
    seed: u8,
    created_at: &str,
) -> String {
    let mut new = NewMemory::new(content, t, Scope::Global, Some("g"), base, None);
    new.created_at = Some(created_at);
    store_new_memory(conn, &new, &test_embedding(seed), None)
        .unwrap()
        .id
}

fn row(conn: &Connection, id: &str) -> (f64, Option<String>, String, String) {
    conn.query_row(
        "SELECT confidence, last_accessed, created_at, updated_at FROM memories WHERE id = ?1",
        [id],
        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
    )
    .unwrap()
}

fn eff(conn: &Connection, id: &str, t: &str, at: DateTime<Utc>) -> f64 {
    let (base, la, created, _) = row(conn, id);
    DecayClock::load(conn, HalfLives::default(), at)
        .effective(t, base, la.as_deref(), &created)
        .value
}

fn cfg() -> MaintenanceConfig {
    MaintenanceConfig {
        compaction_min_group_size: 3,
        compaction_age_days: 1,
        ..Default::default()
    }
}

struct FakeEmbed;
impl EmbeddingProvider for FakeEmbed {
    fn embed(&self, text: &str) -> anyhow::Result<Vec<f32>> {
        Ok(test_embedding((text.len() % 200) as u8 + 50))
    }
}

#[test]
fn compact_cadence_no_longer_changes_confidence_or_updated_at() {
    let (mut a, mut b) = (test_db(), test_db());
    let ida = put_at(&mut a, "synthetic fact", MemoryType::Semantic, 0.9, 1, OLD);
    let idb = put_at(&mut b, "synthetic fact", MemoryType::Semantic, 0.9, 1, OLD);
    let before = row(&a, &ida);
    for _ in 0..10 {
        compact_episodic(&mut a, &FakeEmbed, &cfg()).unwrap();
    }
    compact_episodic(&mut b, &FakeEmbed, &cfg()).unwrap();
    assert_eq!(row(&a, &ida), before, "compact touched an unrelated row");
    let (ea, eb) = (
        eff(&a, &ida, "semantic", now()),
        eff(&b, &idb, "semantic", now()),
    );
    assert_eq!(ea, eb, "effective confidence depends on cadence");
    // ~731 days at a 480-day half-life.
    assert!((ea - 0.9 * 0.5f64.powf(731.0 / 480.0)).abs() < 1e-3, "{ea}");
}

fn as_v4_with_memories(conn: &Connection) {
    conn.execute_batch(
        "DELETE FROM schema_meta WHERE key = 'decay_epoch'; \
         UPDATE schema_meta SET value = '4' WHERE key = 'schema_version';",
    )
    .unwrap();
}

#[test]
fn upgrading_a_v4_database_with_memories_sets_an_epoch_and_does_not_drop_confidence() {
    let mut conn = test_db();
    let id = put_at(
        &mut conn,
        "synthetic old fact",
        MemoryType::Episodic,
        0.4,
        2,
        OLD,
    );
    as_v4_with_memories(&conn);
    loci::db::migrations::run_migrations(&conn).unwrap();
    let epoch = decay_epoch(&conn).expect("epoch set for a non-empty database");
    // Right after the upgrade, nothing has decayed.
    assert!((eff(&conn, &id, "episodic", epoch) - 0.4).abs() < 1e-9);
    // 95 days later, one episodic half-life has passed.
    let later = epoch + Duration::days(95);
    assert!((eff(&conn, &id, "episodic", later) - 0.2).abs() < 1e-6);
}

#[test]
fn empty_and_fresh_databases_have_no_epoch() {
    let fresh = test_db();
    assert_eq!(decay_epoch(&fresh), None);
    let raw: String = fresh
        .query_row(
            "SELECT value FROM schema_meta WHERE key = 'decay_epoch'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(raw, "0");
    as_v4_with_memories(&fresh); // still empty
    loci::db::migrations::run_migrations(&fresh).unwrap();
    assert_eq!(decay_epoch(&fresh), None);
}

#[test]
fn import_of_old_memories_into_a_fresh_database_starts_their_clock_on_arrival() {
    let mut a = test_db();
    let id = put_at(
        &mut a,
        "synthetic decayed fact",
        MemoryType::Episodic,
        0.06,
        3,
        OLD,
    );
    let data = loci::cli::export::collect_export(&a).unwrap();

    let mut b = test_db();
    let arrival = Utc::now();
    loci::cli::import::import_data(&mut b, &data, &mut |_| Ok(test_embedding(3))).unwrap();
    let (base, la, _, _) = row(&b, &id);
    assert_eq!(base, 0.06, "base confidence is preserved");
    assert!(la.is_some(), "arrival sets the local touch");
    assert!((eff(&b, &id, "episodic", arrival) - 0.06).abs() < 1e-6);
    // Not a cleanup candidate on arrival, even though its base is near the floor.
    let res = cleanup_stale_at(&mut b, &MaintenanceConfig::default(), true, arrival).unwrap();
    assert!(res.candidates.is_empty());
    // Re-import is a no-op and does not reset the clock again.
    b.execute(
        "UPDATE memories SET last_accessed = ?1 WHERE id = ?2",
        params![OLD, id],
    )
    .unwrap();
    loci::cli::import::import_data(&mut b, &data, &mut |_| Ok(test_embedding(3))).unwrap();
    assert_eq!(row(&b, &id).1.as_deref(), Some(OLD));
}

#[test]
fn a_remote_put_of_an_old_memory_starts_its_clock_on_arrival() {
    let dir = tempfile::tempdir().unwrap();
    let (mut a, mut b) = (test_db(), test_db());
    let id = put_at(
        &mut a,
        "synthetic remote fact",
        MemoryType::Episodic,
        0.9,
        4,
        OLD,
    );
    let mut embed = |_: &str| -> anyhow::Result<Vec<f32>> { Ok(test_embedding(4)) };
    loci::sync::run_sync(&mut a, dir.path(), &mut embed).unwrap();
    loci::sync::run_sync(&mut b, dir.path(), &mut embed).unwrap();
    let arrival = Utc::now();
    assert!((eff(&b, &id, "episodic", arrival) - 0.9).abs() < 1e-6);
    let res = cleanup_stale_at(&mut b, &MaintenanceConfig::default(), true, arrival).unwrap();
    assert!(
        res.candidates.is_empty(),
        "not a cleanup candidate on arrival"
    );
    // A replayed put (lost cursor) leaves the local clock alone.
    b.execute(
        "UPDATE memories SET last_accessed = ?1 WHERE id = ?2",
        params![OLD, id],
    )
    .unwrap();
    b.execute("DELETE FROM sync_state", []).unwrap();
    loci::sync::run_sync(&mut b, dir.path(), &mut embed).unwrap();
    assert_eq!(row(&b, &id).1.as_deref(), Some(OLD));
    // The op stream is unchanged: no op carries last_accessed.
    let bodies: Vec<String> = a
        .prepare("SELECT body FROM op_log")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert!(bodies.iter().all(|b| !b.contains("last_accessed")));
    let n: i64 = b
        .query_row("SELECT COUNT(*) FROM op_log", [], |r| r.get(0))
        .unwrap();
    assert_eq!(n, 0, "applying must not emit ops");
}

#[test]
fn cleanup_uses_effective_confidence_and_never_deletes_rows_with_bad_timestamps() {
    let mut conn = test_db();
    let config = MaintenanceConfig {
        cleanup_confidence_floor: 0.05,
        cleanup_no_access_days: 90,
        ..Default::default()
    };
    // Base well above the floor, but effectively far below it after ~2 years.
    let decayed = put_at(
        &mut conn,
        "synthetic decayed",
        MemoryType::Episodic,
        0.9,
        5,
        OLD,
    );
    // Base below the floor, but with an unparseable created_at.
    let bad = put_at(
        &mut conn,
        "synthetic bad timestamp",
        MemoryType::Episodic,
        0.01,
        6,
        OLD,
    );
    conn.execute("UPDATE memories SET created_at = '' WHERE id = ?1", [&bad])
        .unwrap();
    // Recently touched: not old enough for cleanup whatever its confidence.
    let fresh = put_at(
        &mut conn,
        "synthetic fresh",
        MemoryType::Episodic,
        0.01,
        7,
        OLD,
    );
    conn.execute(
        "UPDATE memories SET last_accessed = ?1 WHERE id = ?2",
        params![(now() - Duration::days(1)).to_rfc3339(), fresh],
    )
    .unwrap();

    let dry = cleanup_stale_at(&mut conn, &config, true, now()).unwrap();
    let ids: Vec<&str> = dry.candidates.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(ids, vec![decayed.as_str()]);
    assert!(dry.candidates[0].effective_confidence < 0.05);
    assert_eq!(dry.skipped_invalid_timestamps, vec![bad.clone()]);

    let real = cleanup_stale_at(&mut conn, &config, false, now()).unwrap();
    assert_eq!(real.deleted, 1);
    for id in [&bad, &fresh] {
        let n: i64 = conn
            .query_row("SELECT COUNT(*) FROM memories WHERE id = ?1", [id], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(n, 1, "{id} must survive");
    }
}

#[test]
fn cleanup_floor_and_age_boundaries() {
    let mut conn = test_db();
    let config = MaintenanceConfig {
        cleanup_confidence_floor: 0.5,
        cleanup_no_access_days: 90,
        ..Default::default()
    };
    // Exactly one episodic half-life (95 d) old with base 1.0 -> effective 0.5: not
    // below the floor. Base 0.99 -> 0.495: below.
    let created = (now() - Duration::days(95)).to_rfc3339();
    let at_floor = put_at(
        &mut conn,
        "synthetic at floor",
        MemoryType::Episodic,
        1.0,
        8,
        &created,
    );
    let below = put_at(
        &mut conn,
        "synthetic below",
        MemoryType::Episodic,
        0.99,
        9,
        &created,
    );
    // 89 days old: inside the no-access window, never a candidate.
    let young = (now() - Duration::days(89)).to_rfc3339();
    put_at(
        &mut conn,
        "synthetic young",
        MemoryType::Episodic,
        0.01,
        10,
        &young,
    );
    let res = cleanup_stale_at(&mut conn, &config, true, now()).unwrap();
    let ids: Vec<&str> = res.candidates.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(ids, vec![below.as_str()], "at_floor={at_floor}");
}

fn search(conn: &Connection, min: f64, at: DateTime<Utc>) -> Vec<(String, f64)> {
    let filter = SearchFilter {
        memory_type: Some(MemoryType::Episodic),
        scope: None,
        group: "g".into(),
        min_confidence: min,
        include_superseded: false,
        expand_relations: false,
        meta: Default::default(),
        visibility: None,
        about: None,
    };
    let config = SearchConfig {
        max_results: 10,
        token_budget: 100_000,
        ..SearchConfig::default()
    };
    recall_by_query_at(conn, &test_embedding(11), "synthetic", &filter, &config, at)
        .unwrap()
        .results
        .into_iter()
        .map(|r| (r.id, r.effective_confidence))
        .collect()
}

#[test]
fn min_confidence_filters_on_effective_confidence_and_recall_resets_only_returned_rows() {
    let mut conn = test_db();
    let old = put_at(
        &mut conn,
        "synthetic old episode",
        MemoryType::Episodic,
        1.0,
        11,
        OLD,
    );
    let other = put_at(
        &mut conn,
        "synthetic other episode",
        MemoryType::Episodic,
        1.0,
        12,
        OLD,
    );
    // Inserted before any search and outside its type filter: never returned, so it
    // must stay untouched.
    let untouched = put_at(
        &mut conn,
        "unrelated semantic zzz",
        MemoryType::Semantic,
        1.0,
        200,
        OLD,
    );
    // ~731 days, 95-day half-life: effective ~0.005.
    assert!(search(&conn, 0.1, now()).is_empty());

    // Recall it with no floor: it is returned with its pre-touch effective value...
    let hits = search(&conn, 0.0, now());
    let (_, e) = hits.iter().find(|(id, _)| *id == old).unwrap();
    assert!(*e < 0.01, "ranked on the pre-touch snapshot: {e}");
    // ...and the touch resets its clock; a later search at the same instant sees it.
    let after = search(&conn, 0.1, Utc::now());
    assert!(after.iter().any(|(id, _)| *id == old));
    assert!(
        after.iter().any(|(id, _)| *id == other),
        "both were returned above"
    );

    // The memory that was not returned keeps decaying: its clock was never reset.
    let (_, la, _, _) = row(&conn, &untouched);
    assert!(la.is_none());
    assert!(eff(&conn, &untouched, "semantic", now()) < 0.4);
}

#[test]
fn store_dedup_and_recall_do_not_change_base_confidence_via_decay() {
    let mut conn = test_db();
    let id = store_memory(
        &mut conn,
        "synthetic base check",
        MemoryType::Semantic,
        Scope::Global,
        Some("g"),
        0.7,
        None,
        None,
        &test_embedding(13),
        0.92,
    )
    .unwrap()
    .id;
    search(&conn, 0.0, now());
    assert_eq!(row(&conn, &id).0, 0.7);
}

fn load(toml: &str) -> anyhow::Result<LociConfig> {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("config.toml");
    std::fs::write(&p, toml).unwrap();
    LociConfig::load_from(&p)
}

#[test]
fn config_rejects_invalid_half_lives_and_flags_deprecated_keys() {
    for bad in ["0", "-1", "nan", "inf"] {
        let err = load(&format!("[maintenance]\nepisodic_half_life_days = {bad}\n"))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("maintenance.episodic_half_life_days"),
            "{bad}: {err}"
        );
    }
    let c = load("[maintenance]\nsemantic_half_life_days = 30.5\n").unwrap();
    assert_eq!(c.maintenance.semantic_half_life_days, 30.5);
    let c = load("[maintenance]\nepisodic_decay_factor = 0.95\nsemantic_decay_factor = 0.99\n")
        .unwrap();
    assert_eq!(
        c.deprecated_keys(),
        vec![
            "maintenance.episodic_decay_factor",
            "maintenance.semantic_decay_factor"
        ]
    );
    assert_eq!(c.maintenance.episodic_half_life_days, 95.0);
}

#[test]
fn a_dedup_hit_restarts_the_clock_so_a_reinforced_memory_is_not_cleaned_up() {
    let mut conn = test_db();
    let id = put_at(
        &mut conn,
        "synthetic faded fact",
        MemoryType::Episodic,
        0.9,
        30,
        OLD,
    );
    let config = MaintenanceConfig::default();
    let before = cleanup_stale_at(&mut conn, &config, true, Utc::now()).unwrap();
    assert_eq!(before.candidates.len(), 1, "faded before the re-store");

    // Re-store the same content: a dedup hit on the same ID.
    let r = store_memory(
        &mut conn,
        "synthetic faded fact",
        MemoryType::Episodic,
        Scope::Global,
        Some("g"),
        1.0,
        None,
        None,
        &test_embedding(30),
        0.92,
    )
    .unwrap();
    assert!(r.deduplicated);
    assert_eq!(r.id, id);
    let after = cleanup_stale_at(&mut conn, &config, true, Utc::now()).unwrap();
    assert!(
        after.candidates.is_empty(),
        "a just-reinforced memory must survive"
    );
    assert!(eff(&conn, &id, "episodic", Utc::now()) > 0.99);
}

#[test]
fn cleanup_age_check_uses_parsed_instants_not_offset_text() {
    let mut conn = test_db();
    let config = MaintenanceConfig {
        cleanup_confidence_floor: 0.05,
        cleanup_no_access_days: 90,
        ..Default::default()
    };
    // 89.9 days old in UTC, written with a -12:00 offset: the local date is a day
    // earlier, so its text sorts before the +00:00 cutoff, but it is younger than the
    // cutoff.
    let created = (now() - Duration::hours(89 * 24 + 22))
        .with_timezone(&chrono::FixedOffset::west_opt(12 * 3600).unwrap())
        .to_rfc3339();
    let id = put_at(
        &mut conn,
        "synthetic offset row",
        MemoryType::Episodic,
        0.01,
        31,
        &created,
    );
    assert!(
        created.as_str() < (now() - Duration::days(90)).to_rfc3339().as_str(),
        "fixture must pass the text prefilter"
    );
    let res = cleanup_stale_at(&mut conn, &config, true, now()).unwrap();
    assert!(
        res.candidates.iter().all(|c| c.id != id),
        "row younger than the cutoff was a candidate: {created}"
    );
}

#[test]
fn cleanup_dry_run_right_after_an_upgrade() {
    let mut conn = test_db();
    let config = MaintenanceConfig::default();
    // Stored above the floor but old: effectively far below it without the epoch.
    let kept = put_at(
        &mut conn,
        "synthetic old but kept",
        MemoryType::Episodic,
        0.5,
        32,
        OLD,
    );
    // Already below the floor before the upgrade: a candidate, as it was before.
    let gone = put_at(
        &mut conn,
        "synthetic already faded",
        MemoryType::Episodic,
        0.01,
        33,
        OLD,
    );
    as_v4_with_memories(&conn);
    loci::db::migrations::run_migrations(&conn).unwrap();
    let epoch = decay_epoch(&conn).unwrap();
    let res = cleanup_stale_at(&mut conn, &config, true, epoch).unwrap();
    let ids: Vec<&str> = res.candidates.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(ids, vec![gone.as_str()], "kept={kept}");
}
