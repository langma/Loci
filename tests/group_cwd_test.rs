//! Group from the working directory against real git layouts: checkouts, linked
//! worktrees, bare repositories, submodules, symlinks and broken gitfiles. Skipped
//! (with a note) when `git` isn't installed.
#![cfg(unix)]

use loci::config::LociConfig;
use std::path::Path;
use std::process::Command;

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
        .args(["-c", "protocol.file.allow=always"])
        .args(args)
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        // A git-configured shell must not reroute the fixtures.
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_COMMON_DIR")
        .env_remove("GIT_INDEX_FILE")
        .env_remove("GIT_OBJECT_DIRECTORY")
        .env_remove("GIT_ALTERNATE_OBJECT_DIRECTORIES")
        .env_remove("GIT_CEILING_DIRECTORIES")
        .env_remove("GIT_DISCOVERY_ACROSS_FILESYSTEM")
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

fn config(paths: &[(&Path, &str)]) -> LociConfig {
    let mut c = LociConfig::default();
    c.storage.group_from_git = true;
    c.storage.group_paths = paths
        .iter()
        .map(|(p, g)| (p.display().to_string(), g.to_string()))
        .collect();
    c
}

#[test]
fn git_layouts_name_the_shared_repository() {
    if Command::new("git").arg("--version").output().is_err() {
        eprintln!("skipping: git not installed");
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let r = tmp.path();
    let c = config(&[]);
    let group = |p: &Path| c.group_for_dir(p);

    repo(&r.join("alpha"));
    std::fs::create_dir_all(r.join("alpha/src/deep")).unwrap();
    assert_eq!(group(&r.join("alpha/src/deep")).as_deref(), Some("alpha"));
    git(
        &r.join("alpha"),
        &["worktree", "add", "-q", "../trees/alpha-fix"],
    );
    assert_eq!(
        group(&r.join("trees/alpha-fix")).as_deref(),
        Some("alpha"),
        "worktree"
    );
    assert_eq!(
        group(&r.join("alpha/.git/objects")).as_deref(),
        Some("alpha"),
        "in .git"
    );

    for (bare, name) in [("beta.git", "beta"), ("gamma", "gamma")] {
        git(r, &["clone", "-q", "--bare", "alpha", bare]);
        let wt = format!("../trees/{name}-x");
        git(&r.join(bare), &["worktree", "add", "-q", &wt]);
        assert_eq!(
            group(&r.join(format!("trees/{name}-x"))).as_deref(),
            Some(name)
        );
        assert_eq!(
            group(&r.join(bare)).as_deref(),
            Some(name),
            "inside the bare root"
        );
    }

    repo(&r.join("libchild"));
    git(
        &r.join("alpha"),
        &["submodule", "add", "-q", "../libchild", "child"],
    );
    assert_eq!(
        group(&r.join("alpha/child")).as_deref(),
        Some("child"),
        "submodule"
    );
    git(
        &r.join("alpha/child"),
        &["worktree", "add", "-q", "../../trees/child-fix"],
    );
    assert_eq!(
        group(&r.join("trees/child-fix")).as_deref(),
        Some("child"),
        "its worktree"
    );

    std::os::unix::fs::symlink(r.join("alpha"), r.join("alias")).unwrap();
    assert_eq!(
        group(&r.join("alias/src")).as_deref(),
        Some("alpha"),
        "symlink resolved"
    );
    let by_alias = config(&[(&r.join("alias"), "mapped")]);
    assert_eq!(
        by_alias.group_for_dir(&r.join("alpha")).as_deref(),
        Some("mapped")
    );

    for (dir, body) in [
        ("junk", "junk"),
        ("nowhere", "gitdir: nowhere"),
        ("empty", "gitdir:"),
    ] {
        std::fs::create_dir_all(r.join(dir)).unwrap();
        std::fs::write(r.join(dir).join(".git"), body).unwrap();
        assert_eq!(group(&r.join(dir)), None, "invalid gitfile {body:?}");
    }
    // A gitfile pointing at a fake worktrees entry fabricates nothing.
    std::fs::create_dir_all(r.join("fake/.git/worktrees/x")).unwrap();
    std::fs::create_dir_all(r.join("fakewt")).unwrap();
    let fake = r.join("fake/.git/worktrees/x");
    std::fs::write(r.join("fakewt/.git"), format!("gitdir: {}", fake.display())).unwrap();
    assert_eq!(group(&r.join("fakewt")), None);
    assert_eq!(group(r), None, "outside any repository");
}
