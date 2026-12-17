//! Anchors, the map and the session-start budget against real git layouts. Skipped
//! (with a note) when `git` isn't installed. All content is synthetic.
#![cfg(unix)]

mod helpers;

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

use helpers::{test_db, test_embedding};
use loci::memory::catalog::Author;
use loci::memory::map::{
    AnchorConfig, anchors, build, context_with_map, render, session_map, text_tokens,
};
use loci::memory::push::{PushConfig, session_push};
use loci::memory::relations::store_relation;
use loci::memory::seed::{Snapshot, seed};
use loci::memory::store::{NewMemory, store_new_memory, store_with_links};
use loci::memory::types::{MemoryType, Scope};
use loci::memory::visibility::Visibility;
use rusqlite::Connection;
use serde_json::{Value, json};

fn git(dir: &Path, args: &[&str]) {
    let out = Command::new("git")
        .current_dir(dir)
        .args([
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "-c",
            "init.defaultBranch=main",
        ])
        .args(args)
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_COMMON_DIR")
        .env_remove("GIT_INDEX_FILE")
        .env_remove("GIT_CEILING_DIRECTORIES")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "git {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn repo(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    git(dir, &["init", "-q"]);
    git(dir, &["commit", "-q", "--allow-empty", "-m", "x"]);
}

fn vis() -> Visibility {
    Visibility::wall("g")
}

fn embed(s: &str) -> anyhow::Result<Vec<f32>> {
    let seed = s
        .bytes()
        .fold(7u8, |a, b| a.wrapping_mul(31).wrapping_add(b));
    Ok(test_embedding(seed))
}

fn entity(conn: &mut Connection, meta: Value) -> String {
    let name = meta["name"].as_str().unwrap().to_string();
    let mut new = NewMemory::new(
        &name,
        MemoryType::Entity,
        Scope::Global,
        Some("g"),
        1.0,
        Some(&meta),
    );
    new.author = Author::Agent;
    store_new_memory(conn, &new, &embed(&name).unwrap(), None)
        .unwrap()
        .id
}

/// The goal table's catalog: Enterprise (alias Roblox), RM3, the repo and a service.
fn catalog(conn: &mut Connection) -> (String, String, String, String) {
    let snaps: Vec<Snapshot> = vec![
        serde_json::from_value(json!({"source": "ros", "entities": [
            {"key": "org:3373", "name": "Enterprise", "kind": "org", "aliases": ["Roblox"], "content": "Root org."},
            {"key": "org:3513", "name": "Game Safety", "kind": "org", "content": "A pod."}
        ], "relations": [
            {"subject": "ros:org:3513", "predicate": "part_of", "object": "ros:org:3373"},
            {"subject": "ros:org:3513", "predicate": "owns", "object": "workspace:rm3"}
        ]}))
        .unwrap(),
        serde_json::from_value(json!({"source": "workspace", "complete": true, "entities": [
            {"key": "rm3", "name": "RM3", "kind": "product", "content": "The product."},
            {"key": "ts-asset-scanning", "name": "ts-asset-scanning", "kind": "repo", "aliases": ["tas"], "content": "A repo."}
        ], "relations": [
            {"subject": "workspace:ts-asset-scanning", "predicate": "part_of", "object": "ros:org:3373"}
        ]}))
        .unwrap(),
    ];
    seed(conn, &snaps, &embed, &[], "2026-12-11", false).unwrap();
    let head =
        |c: &Connection, k: &str| loci::memory::entities::key_heads(c, k).unwrap()[0].clone();
    let svc = entity(
        conn,
        json!({"name": "rm3-scene-automod-service", "kind": "service",
               "paths": ["ts-asset-scanning/services/rm3-scene-automod-service"]}),
    );
    (
        head(conn, "ros:org:3373"),
        head(conn, "workspace:rm3"),
        head(conn, "workspace:ts-asset-scanning"),
        svc,
    )
}

#[test]
fn the_goal_table_resolves() {
    if Command::new("git").arg("--version").output().is_err() {
        eprintln!("skipping: git not installed");
        return;
    }
    let mut conn = test_db();
    let (ent, rm3, tas, svc) = catalog(&mut conn);
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("git/roblox");
    let ctl = root.join("rm3");
    repo(&ctl);
    let checkout = root.join("rm3-repos/ts-asset-scanning");
    repo(&checkout);
    let src = checkout.join("services/rm3-scene-automod-service/src");
    std::fs::create_dir_all(&src).unwrap();
    let mut map = BTreeMap::new();
    map.insert(root.display().to_string(), vec!["Roblox".to_string()]);
    map.insert(ctl.display().to_string(), vec!["RM3".to_string()]);
    let cfg = AnchorConfig {
        anchors: &map,
        from_git: true,
    };
    let at = |d: &Path| anchors(&conn, &cfg, d, &vis()).unwrap();
    assert_eq!(at(&root), vec![ent.clone()]);
    assert_eq!(at(&ctl), vec![rm3.clone(), ent.clone()]);
    assert_eq!(at(&checkout), vec![tas.clone(), ent.clone()]);
    assert_eq!(at(&src), vec![svc.clone(), tas.clone(), ent.clone()]);

    git(
        &checkout,
        &["worktree", "add", "-q", "../../rm3-worktrees/fix"],
    );
    let wt = root.join("rm3-worktrees/fix/services/rm3-scene-automod-service");
    std::fs::create_dir_all(&wt).unwrap();
    assert_eq!(
        at(&wt),
        vec![svc.clone(), tas.clone(), ent.clone()],
        "linked worktree"
    );

    let renamed = root.join("elsewhere/tas");
    repo(&renamed);
    let rsvc = renamed.join("services/rm3-scene-automod-service");
    std::fs::create_dir_all(&rsvc).unwrap();
    assert_eq!(
        at(&rsvc),
        vec![svc, tas, ent],
        "checkout named after an alias"
    );

    let mut none = map.clone();
    none.insert(ctl.display().to_string(), vec![]);
    let cfg = AnchorConfig {
        anchors: &none,
        from_git: true,
    };
    assert!(
        anchors(&conn, &cfg, &ctl, &vis()).unwrap().is_empty(),
        "[] suppresses"
    );
}

#[test]
fn the_map_shows_owner_chain_contents_and_uses() {
    let mut conn = test_db();
    let (_ent, rm3, tas, svc) = catalog(&mut conn);
    let raas = entity(&mut conn, json!({"name": "RaaS", "kind": "system"}));
    store_relation(&conn, &svc, "part_of", &tas).unwrap();
    store_relation(&conn, &svc, "depends_on", &raas).unwrap();
    let m = build(&conn, &[tas.clone(), rm3.clone()], &vis()).unwrap();
    let text = render(&m);
    assert!(
        text.contains("contains, by owner: unowned: rm3-scene-automod-service"),
        "{text}"
    );
    assert!(
        text.contains("uses (also via rm3-scene-automod-service ("),
        "{text}"
    );
    assert!(text.contains("in: Game Safety"), "{text}");
    assert!(text.contains("→ Enterprise"), "{text}");
}

#[test]
fn every_surface_stays_within_its_budget() {
    let mut conn = test_db();
    let (_ent, rm3, tas, svc) = catalog(&mut conn);
    store_relation(&conn, &svc, "part_of", &tas).unwrap();
    for i in 0..40u8 {
        let content = format!("fact {i} about the \"service\" \\ with escapes \u{e9}");
        let new = NewMemory::new(
            &content,
            MemoryType::Semantic,
            Scope::Global,
            Some("g"),
            1.0,
            None,
        );
        let about = if i % 2 == 0 {
            vec![tas.clone()]
        } else {
            vec![]
        };
        store_with_links(&mut conn, &new, &test_embedding(i), None, &about, &vis()).unwrap();
    }
    let ids = vec![svc, tas, rm3];
    let full = build(&conn, &ids, &vis()).unwrap();
    for share in [0.0, 0.4, 1.0] {
        let m = loci::memory::push::SessionMap {
            entries: full.clone(),
            share,
            linked: Default::default(),
        };
        for budget in [0usize, 30, 200, 1500] {
            let cfg = PushConfig {
                session_budget: budget,
                ..PushConfig::default()
            };
            let p = session_push(&conn, "g", "s", Default::default(), &cfg, Some(&m)).unwrap();
            assert!(
                text_tokens(&p.context) <= budget,
                "hook share={share} budget={budget}: {}",
                text_tokens(&p.context)
            );
            if budget == 1500 && share > 0.0 {
                assert!(p.context.starts_with("## Loci map"), "{}", p.context);
                assert!(
                    p.context.contains("## Loci memory: top facts"),
                    "{}",
                    p.context
                );
            }
            let b = context_with_map(
                &conn,
                &vis(),
                budget,
                Default::default(),
                chrono::Utc::now(),
                Some(&m),
            )
            .unwrap();
            assert!(
                b.token_estimate <= budget,
                "json share={share} budget={budget}"
            );
            if budget == 1500 && share > 0.0 {
                assert!(!b.map.is_empty() && !b.top.is_empty());
            }
            if budget == 0 {
                assert!(b.map.is_empty() && b.pinned.is_empty() && b.top.is_empty());
                assert_eq!(b.token_estimate, 0);
            }
        }
    }
}

#[test]
fn no_anchors_means_no_map() {
    let mut conn = test_db();
    catalog(&mut conn);
    let tmp = tempfile::tempdir().unwrap();
    let map = BTreeMap::new();
    let cfg = AnchorConfig {
        anchors: &map,
        from_git: true,
    };
    assert!(
        session_map(&conn, &cfg, 0.4, tmp.path(), &vis())
            .unwrap()
            .is_none()
    );
}

#[test]
fn a_place_resolved_elsewhere_anchors_like_the_directory_itself() {
    use loci::memory::map::{Place, anchors_at};
    if Command::new("git").arg("--version").output().is_err() {
        eprintln!("skipping: git not installed");
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let work = tmp.path().join("quokka-repo");
    repo(&work);
    std::fs::create_dir_all(work.join("src/deep")).unwrap();
    let mut conn = test_db();
    entity(&mut conn, json!({"name": "quokka-repo", "kind": "repo"}));
    let mut anchors_cfg = BTreeMap::new();
    anchors_cfg.insert(
        work.to_string_lossy().into_owned(),
        vec!["quokka-repo".into()],
    );
    let cfg = AnchorConfig {
        anchors: &anchors_cfg,
        from_git: true,
    };
    let dir = work.join("src/deep");
    let direct = anchors(&conn, &cfg, &dir, &vis()).unwrap();
    assert!(!direct.is_empty());
    // The same place, serialized as a client would send it and read by a server that
    // has no such directory.
    let wire = serde_json::to_string(&Place::from_cwd(&dir, &cfg)).unwrap();
    let place: Place = serde_json::from_str(&wire).unwrap();
    assert_eq!(anchors_at(&conn, &place, &vis()).unwrap(), direct);
    // Outside any checkout or prefix: no place, no anchors.
    let elsewhere = Place::from_cwd(tmp.path(), &cfg);
    assert_eq!(elsewhere, Place::default());
    assert!(anchors_at(&conn, &elsewhere, &vis()).unwrap().is_empty());
}
