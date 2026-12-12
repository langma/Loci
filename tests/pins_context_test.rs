//! Plan step 8 (pins and context): a local pins table, pins resolved through
//! supersessions, a bounded no-touch context block, and cleanup exemptions for pinned
//! memories and what they resolve to. All content is synthetic.

mod helpers;

use chrono::{DateTime, Utc};
use helpers::{dump, test_db, test_embedding};
use loci::config::MaintenanceConfig;
use loci::memory::context::{Resolution, cleanup_exempt, context_at, pin, pins, unpin};
use loci::memory::decay::HalfLives;
use loci::memory::forget::forget_memory;
use loci::memory::maintenance::cleanup_stale_at;
use loci::memory::store::{NewMemory, store_memory, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use rusqlite::Connection;

const OLD: &str = "2020-01-01T00:00:00+00:00";

fn now() -> DateTime<Utc> {
    DateTime::parse_from_rfc3339("2026-01-01T00:00:00Z")
        .unwrap()
        .with_timezone(&Utc)
}

fn put(
    conn: &mut Connection,
    content: &str,
    t: MemoryType,
    scope: Scope,
    group: &str,
    conf: f64,
    seed: u8,
) -> String {
    let new = NewMemory::new(content, t, scope, Some(group), conf, None);
    store_new_memory(conn, &new, &test_embedding(seed), None)
        .unwrap()
        .id
}

fn supersede(conn: &mut Connection, old: &str, content: &str, seed: u8) -> String {
    store_memory(
        conn,
        content,
        MemoryType::Semantic,
        Scope::Global,
        Some("g"),
        1.0,
        None,
        Some(old),
        &test_embedding(seed),
        0.92,
    )
    .unwrap()
    .id
}

#[test]
fn a_pin_resolves_through_two_supersessions_and_context_shows_the_current_version() {
    let mut conn = test_db();
    let a = put(
        &mut conn,
        "synthetic fact v1",
        MemoryType::Semantic,
        Scope::Global,
        "g",
        1.0,
        1,
    );
    pin(&conn, &a).unwrap();
    let b = supersede(&mut conn, &a, "synthetic fact v2", 2);
    let c = supersede(&mut conn, &b, "synthetic fact v3", 3);
    assert_eq!(
        pins(&conn).unwrap()[0].resolution,
        Resolution::Ok { id: c.clone() }
    );
    let block = context_at(&conn, "g", 10_000, None, HalfLives::default(), now()).unwrap();
    assert_eq!(block.pinned.len(), 1);
    assert_eq!(block.pinned[0].id, c);
    assert_eq!(block.pinned[0].pinned_as.as_deref(), Some(a.as_str()));
    assert_eq!(block.pinned[0].content, "synthetic fact v3");
    assert!(
        block.top.iter().all(|e| e.id != c),
        "a pinned memory isn't repeated"
    );
}

#[test]
fn broken_pins_are_reported_never_shown() {
    let mut conn = test_db();
    let f = put(
        &mut conn,
        "synthetic forgotten",
        MemoryType::Semantic,
        Scope::Global,
        "g",
        1.0,
        1,
    );
    let m = put(
        &mut conn,
        "synthetic deleted",
        MemoryType::Semantic,
        Scope::Global,
        "g",
        1.0,
        2,
    );
    let (x, y) = (
        put(
            &mut conn,
            "synthetic x",
            MemoryType::Semantic,
            Scope::Global,
            "g",
            1.0,
            3,
        ),
        put(
            &mut conn,
            "synthetic y",
            MemoryType::Semantic,
            Scope::Global,
            "g",
            1.0,
            4,
        ),
    );
    for id in [&f, &m, &x] {
        pin(&conn, id).unwrap();
    }
    forget_memory(&mut conn, &f, None, false).unwrap();
    forget_memory(&mut conn, &m, None, true).unwrap();
    // A cycle can only come from corrupted or adversarial state.
    conn.execute(
        "UPDATE memories SET superseded_by = ?1 WHERE id = ?2",
        [&y, &x],
    )
    .unwrap();
    conn.execute(
        "UPDATE memories SET superseded_by = ?1 WHERE id = ?2",
        [&x, &y],
    )
    .unwrap();
    let res: Vec<Resolution> = pins(&conn)
        .unwrap()
        .into_iter()
        .map(|p| p.resolution)
        .collect();
    assert!(res.contains(&Resolution::Forgotten { at: f.clone() }));
    assert!(res.contains(&Resolution::Missing { at: m.clone() }));
    assert!(res.contains(&Resolution::Cycle));
    let block = context_at(&conn, "g", 10_000, None, HalfLives::default(), now()).unwrap();
    assert!(block.pinned.is_empty());
    assert_eq!(block.broken_pins.len(), 3);
    let json = serde_json::to_string(&block).unwrap();
    assert!(!json.contains("synthetic forgotten"));
}

#[test]
fn context_is_bounded_ordered_group_isolated_and_no_touch() {
    let mut conn = test_db();
    for i in 0..30 {
        let t = if i % 2 == 0 {
            MemoryType::Semantic
        } else {
            MemoryType::Procedural
        };
        put(
            &mut conn,
            &format!("synthetic fact number {i} with some words"),
            t,
            Scope::Global,
            "g",
            0.5 + 0.01 * i as f64,
            i as u8,
        );
    }
    let secret = put(
        &mut conn,
        "synthetic other group secret",
        MemoryType::Semantic,
        Scope::Group,
        "other",
        1.0,
        100,
    );
    put(
        &mut conn,
        "synthetic episode",
        MemoryType::Episodic,
        Scope::Global,
        "g",
        1.0,
        101,
    );
    pin(&conn, &secret).unwrap();
    let before = dump(&conn);
    for budget in [0usize, 50, 300, 1_000] {
        let block = context_at(&conn, "g", budget, None, HalfLives::default(), now()).unwrap();
        assert!(
            block.token_estimate <= budget,
            "{} > {budget}",
            block.token_estimate
        );
        let json = serde_json::to_string(&block).unwrap();
        assert!(
            !json.contains("secret"),
            "a pin never shows another group's memory"
        );
        assert!(!json.contains("episode"), "only semantic and procedural");
        let conf: Vec<f64> = block.top.iter().map(|e| e.effective_confidence).collect();
        assert!(
            conf.windows(2).all(|w| w[0] >= w[1]),
            "by effective confidence"
        );
        if budget == 1_000 {
            assert!(block.top.len() > 3 && block.omitted > 0);
        }
    }
    assert_eq!(dump(&conn), before, "context is a no-touch read");
}

#[test]
fn pins_survive_cleanup_including_what_they_resolve_to() {
    let mut conn = test_db();
    let config = MaintenanceConfig::default();
    let old = |conn: &mut Connection, content: &str, seed: u8| {
        let mut new = NewMemory::new(
            content,
            MemoryType::Episodic,
            Scope::Global,
            Some("g"),
            0.01,
            None,
        );
        new.created_at = Some(OLD);
        store_new_memory(conn, &new, &test_embedding(seed), None)
            .unwrap()
            .id
    };
    let pinned = old(&mut conn, "synthetic pinned", 1);
    let unpinned = old(&mut conn, "synthetic unpinned", 2);
    // A pin to A that resolves to C exempts C too.
    let a = old(&mut conn, "synthetic a", 3);
    let c = old(&mut conn, "synthetic c", 4);
    conn.execute(
        "UPDATE memories SET superseded_by = ?1 WHERE id = ?2",
        [&c, &a],
    )
    .unwrap();
    pin(&conn, &pinned).unwrap();
    pin(&conn, &a).unwrap();
    let exempt = cleanup_exempt(&conn).unwrap();
    assert!(exempt.contains(&pinned) && exempt.contains(&a) && exempt.contains(&c));
    let r = cleanup_stale_at(&mut conn, &config, false, now()).unwrap();
    let deleted: Vec<String> = r.candidates.iter().map(|x| x.id.clone()).collect();
    assert_eq!(deleted, vec![unpinned.clone()]);
    let alive = |id: &str| -> bool {
        conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM memories WHERE id = ?1)",
            [id],
            |r| r.get(0),
        )
        .unwrap()
    };
    assert!(alive(&pinned) && alive(&c));
    // Unpinning lifts the exemption.
    unpin(&conn, &pinned).unwrap();
    let r = cleanup_stale_at(&mut conn, &config, true, now()).unwrap();
    assert!(r.candidates.iter().any(|x| x.id == pinned));
    assert!(unpin(&conn, &pinned).is_err());
}

#[test]
fn pins_are_local_and_never_replicated() {
    let dir = tempfile::tempdir().unwrap();
    let (mut a, mut b) = (test_db(), test_db());
    let id = put(
        &mut a,
        "synthetic shared",
        MemoryType::Semantic,
        Scope::Global,
        "g",
        1.0,
        1,
    );
    let ops_before: i64 = a
        .query_row("SELECT COUNT(*) FROM op_log", [], |r| r.get(0))
        .unwrap();
    pin(&a, &id).unwrap();
    pin(&a, &id).unwrap(); // idempotent
    let ops_after: i64 = a
        .query_row("SELECT COUNT(*) FROM op_log", [], |r| r.get(0))
        .unwrap();
    assert_eq!(ops_before, ops_after);
    let mut embed = |_: &str| -> anyhow::Result<Vec<f32>> { Ok(test_embedding(1)) };
    loci::sync::run_sync(&mut a, dir.path(), &mut embed).unwrap();
    loci::sync::run_sync(&mut b, dir.path(), &mut embed).unwrap();
    assert!(pins(&b).unwrap().is_empty());
    assert!(pin(&a, "missing").is_err());
}

#[test]
fn the_cli_prints_context_and_manages_pins() {
    let home = tempfile::tempdir().unwrap();
    let db = home.path().join("memory.db");
    let id = {
        let mut conn = loci::db::open_database(&db).unwrap();
        put(
            &mut conn,
            "synthetic cli fact",
            MemoryType::Semantic,
            Scope::Global,
            "default",
            1.0,
            1,
        )
    };
    let loci = |args: &[&str]| {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_loci"))
            .env("HOME", home.path())
            .env("LOCI_DB", &db)
            .env("LOCI_LOG_LEVEL", "warn")
            .env_remove("LOCI_GROUP")
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).to_string()
    };
    loci(&["pin", "add", &id]);
    assert!(loci(&["pin", "ls"]).contains(&id));
    let text = loci(&["context"]);
    assert!(
        text.contains("## Pinned") && text.contains("synthetic cli fact"),
        "{text}"
    );
    loci(&["pin", "rm", &id]);
    assert!(loci(&["context", "--json"]).contains("\"pinned\": []"));
}

#[test]
fn duplicate_pins_oversized_entries_and_hidden_broken_pins() {
    let mut conn = test_db();
    let a = put(
        &mut conn,
        "synthetic a v1",
        MemoryType::Semantic,
        Scope::Global,
        "g",
        1.0,
        1,
    );
    let b = supersede(&mut conn, &a, "synthetic a v2", 2);
    pin(&conn, &a).unwrap();
    pin(&conn, &b).unwrap(); // both resolve to b
    let big = put(
        &mut conn,
        &"long ".repeat(2000),
        MemoryType::Semantic,
        Scope::Global,
        "g",
        1.0,
        3,
    );
    pin(&conn, &big).unwrap();
    // A broken pin on another group's memory is counted, not named.
    let theirs = put(
        &mut conn,
        "synthetic theirs",
        MemoryType::Semantic,
        Scope::Group,
        "other",
        1.0,
        4,
    );
    pin(&conn, &theirs).unwrap();
    forget_memory(&mut conn, &theirs, None, false).unwrap();
    let block = context_at(&conn, "g", 300, None, HalfLives::default(), now()).unwrap();
    assert_eq!(block.pinned.len(), 1, "two pins, one memory");
    assert_eq!(block.pinned[0].id, b);
    assert!(
        block.pinned.iter().all(|e| e.id != big),
        "an oversized pin is skipped"
    );
    assert!(block.omitted >= 1);
    assert!(block.token_estimate <= 300);
    assert!(block.broken_pins.is_empty());
    assert_eq!(block.hidden_broken_pins, 1);
    assert!(!serde_json::to_string(&block).unwrap().contains(&theirs));
}

#[test]
fn a_pin_through_two_real_supersessions_exempts_the_resolved_target() {
    let mut conn = test_db();
    let old = |conn: &mut Connection, content: &str, seed: u8, sup: Option<&str>| {
        let mut new = NewMemory::new(
            content,
            MemoryType::Semantic,
            Scope::Global,
            Some("g"),
            0.01,
            None,
        );
        new.created_at = Some(OLD);
        new.supersedes = sup;
        store_new_memory(conn, &new, &test_embedding(seed), None)
            .unwrap()
            .id
    };
    let a = old(&mut conn, "synthetic chain a", 1, None);
    let b = old(&mut conn, "synthetic chain b", 2, Some(&a));
    let c = old(&mut conn, "synthetic chain c", 3, Some(&b));
    let other = old(&mut conn, "synthetic unpinned old", 4, None);
    pin(&conn, &a).unwrap();
    let r = cleanup_stale_at(&mut conn, &MaintenanceConfig::default(), true, now()).unwrap();
    let ids: Vec<&str> = r.candidates.iter().map(|x| x.id.as_str()).collect();
    assert!(!ids.contains(&c.as_str()), "the resolved target is exempt");
    assert!(ids.contains(&other.as_str()));
}

#[tokio::test]
async fn the_context_tool_needs_no_model() {
    use loci::config::LociConfig;
    use loci::tools::LociTools;
    use loci::tools::memory_context::MemoryContextParams;
    use rmcp::handler::server::wrapper::Parameters;
    use std::sync::{Arc, Mutex};
    struct NoModel;
    impl loci::embedding::EmbeddingProvider for NoModel {
        fn embed(&self, _: &str) -> anyhow::Result<Vec<f32>> {
            anyhow::bail!("model unavailable")
        }
    }
    let mut conn = test_db();
    let id = put(
        &mut conn,
        "synthetic tool fact",
        MemoryType::Procedural,
        Scope::Global,
        "default",
        1.0,
        1,
    );
    pin(&conn, &id).unwrap();
    let tools = LociTools::new(
        Arc::new(Mutex::new(conn)),
        Arc::new(NoModel),
        Arc::new(LociConfig::default()),
    );
    let json: serde_json::Value = serde_json::from_str(
        &tools
            .memory_context(Parameters(MemoryContextParams {
                group: None,
                budget: Some(500),
                cwd: None,
            }))
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(json["pinned"][0]["id"], id.as_str());
    assert!(json["token_estimate"].as_u64().unwrap() <= 500);
}

#[test]
fn reset_clears_pins() {
    let home = tempfile::tempdir().unwrap();
    let db = home.path().join("memory.db");
    {
        let mut conn = loci::db::open_database(&db).unwrap();
        let id = put(
            &mut conn,
            "synthetic pinned",
            MemoryType::Semantic,
            Scope::Global,
            "default",
            1.0,
            1,
        );
        pin(&conn, &id).unwrap();
    }
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_loci"))
        .env("HOME", home.path())
        .env("LOCI_DB", &db)
        .env("LOCI_LOG_LEVEL", "warn")
        .arg("reset")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::null())
        .spawn()
        .unwrap();
    use std::io::Write;
    writeln!(child.stdin.take().unwrap(), "YES").unwrap();
    assert!(child.wait().unwrap().success());
    let conn = loci::db::open_database(&db).unwrap();
    assert!(pins(&conn).unwrap().is_empty());
}

#[test]
fn the_groups_own_memories_rank_first_and_previews_are_budgeted_at_their_size() {
    let mut conn = test_db();
    let long = "synthetic padding words ".repeat(40);
    let foreign = put(
        &mut conn,
        &format!("synthetic foreign global {long}"),
        MemoryType::Semantic,
        Scope::Global,
        "elsewhere",
        1.0,
        1,
    );
    let mut own = Vec::new();
    for i in 0..6u8 {
        own.push(put(
            &mut conn,
            &format!("synthetic own fact {i} {long}"),
            MemoryType::Procedural,
            Scope::Global,
            "g",
            0.5,
            10 + i,
        ));
    }
    let a = put(
        &mut conn,
        &format!("synthetic copy {long}"),
        MemoryType::Semantic,
        Scope::Group,
        "g",
        0.4,
        30,
    );
    let b = put(
        &mut conn,
        &format!("synthetic copy {long} tail"),
        MemoryType::Semantic,
        Scope::Group,
        "g",
        0.4,
        31,
    );

    let full = context_at(&conn, "g", 10_000, None, HalfLives::default(), now()).unwrap();
    let ids: Vec<&str> = full.top.iter().map(|e| e.id.as_str()).collect();
    let pos = |id: &str| ids.iter().position(|x| *x == id).unwrap();
    assert!(
        own.iter().all(|o| pos(o) < pos(&foreign)),
        "own group first, despite lower confidence"
    );
    assert!(
        ids.contains(&a.as_str()) && ids.contains(&b.as_str()),
        "no dedup without previews"
    );

    let budget = 600;
    let whole = context_at(&conn, "g", budget, None, HalfLives::default(), now()).unwrap();
    let cut = context_at(&conn, "g", budget, Some(60), HalfLives::default(), now()).unwrap();
    assert!(cut.token_estimate <= budget);
    assert!(cut.top.len() > whole.top.len(), "previews fit more entries");
    assert!(cut.top.iter().all(|e| e.content.len() <= 63));
    let copies = cut.top.iter().filter(|e| e.id == a || e.id == b).count();
    assert_eq!(copies, 1, "identical previews are shown once");
}
