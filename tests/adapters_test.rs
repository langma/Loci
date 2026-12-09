//! The shipped client adapters (examples/opencode/loci.js, examples/pi/loci.ts) work
//! against the real `loci` binary: Node harnesses in tests/adapters/ drive them with
//! fake client objects. Skipped (with a note) when `node` isn't installed, or for the
//! pi harness, when it can't run TypeScript (Node 22.18 or newer strips types).

mod helpers;

use helpers::test_embedding;
use loci::memory::store::{NewMemory, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use std::process::Command;

fn node_available() -> bool {
    Command::new("node")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

fn node_runs_typescript() -> bool {
    Command::new("node")
        .args([
            "-e",
            "process.exit(process.features && process.features.typescript ? 0 : 1)",
        ])
        .output()
        .is_ok_and(|o| o.status.success())
}

fn run(script: &str) {
    run_with(script, None, &[]);
}

fn run_with(script: &str, bin: Option<&std::path::Path>, env: &[(&str, &str)]) {
    if !node_available() {
        eprintln!("skipping {script}: node not installed");
        return;
    }
    if script.ends_with(".ts") && !node_runs_typescript() {
        eprintln!("skipping {script}: this node can't run TypeScript");
        return;
    }
    let home = tempfile::tempdir().unwrap();
    let db = home.path().join("memory.db");
    let id = {
        let mut conn = loci::db::open_database(&db).unwrap();
        let new = NewMemory::new(
            "zephyr deploys need the staging flag",
            MemoryType::Procedural,
            Scope::Global,
            Some("default"),
            1.0,
            None,
        );
        store_new_memory(&mut conn, &new, &test_embedding(1), None)
            .unwrap()
            .id
    };
    let mut cmd = Command::new("node");
    cmd.arg(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/adapters/").to_string() + script)
        .arg(&id)
        .env(
            "LOCI_BIN",
            bin.map_or(env!("CARGO_BIN_EXE_loci").into(), |b| {
                b.as_os_str().to_owned()
            }),
        )
        .env("HOME", home.path())
        .env("LOCI_DB", &db)
        .env("LOCI_LOG_LEVEL", "error")
        .env_remove("LOCI_GROUP")
        .envs(env.iter().copied());
    let out = cmd.output().unwrap();
    assert!(
        out.status.success(),
        "{script}:\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn the_opencode_plugin_injects_a_synthetic_part() {
    run("opencode_check.mjs");
}

#[test]
fn the_pi_extension_adds_the_guide_pushes_and_nudges() {
    run("pi_check.ts");
}

#[test]
fn the_opencode_plugin_gives_up_on_a_hung_loci_at_its_deadline() {
    // A `loci` that ignores SIGTERM and never answers.
    let dir = tempfile::tempdir().unwrap();
    let stub = dir.path().join("loci");
    std::fs::write(&stub, "#!/bin/sh\ntrap '' TERM\nexec sleep 30\n").unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();
    run_with(
        "opencode_timeout_check.mjs",
        Some(&stub),
        &[("LOCI_HOOK_TIMEOUT_MS", "500")],
    );
}

/// The adapters pass the client's project directory as the hook's `cwd`, so the
/// project's group-scoped memories reach a client started elsewhere.
fn run_in_project(script: &str) {
    if !node_available() || (script.ends_with(".ts") && !node_runs_typescript()) {
        eprintln!("skipping {script}: node can't run it");
        return;
    }
    let home = tempfile::tempdir().unwrap();
    let project = home.path().join("proj");
    std::fs::create_dir_all(home.path().join(".loci")).unwrap();
    std::fs::create_dir_all(&project).unwrap();
    std::fs::write(
        home.path().join(".loci/config.toml"),
        format!(
            "[storage.group_paths]\n{:?} = \"proj\"\n",
            project.display().to_string()
        ),
    )
    .unwrap();
    let db = home.path().join("memory.db");
    let id = {
        let mut conn = loci::db::open_database(&db).unwrap();
        let new = NewMemory::new(
            "synthetic proj-only procedure",
            MemoryType::Procedural,
            Scope::Group,
            Some("proj"),
            1.0,
            None,
        );
        store_new_memory(&mut conn, &new, &test_embedding(2), None)
            .unwrap()
            .id
    };
    let out = Command::new("node")
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/adapters/").to_string() + script)
        .arg(&id)
        .current_dir(home.path())
        .env("LOCI_BIN", env!("CARGO_BIN_EXE_loci"))
        .env("HOME", home.path())
        .env("LOCI_DB", &db)
        .env("LOCI_LOG_LEVEL", "error")
        .env("PROJECT_DIR", &project)
        .env_remove("LOCI_GROUP")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{script}:\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn the_opencode_plugin_pushes_from_its_project_directory() {
    run_in_project("opencode_cwd_check.mjs");
}

#[test]
fn the_pi_extension_pushes_from_its_session_cwd() {
    run_in_project("pi_cwd_check.ts");
}
