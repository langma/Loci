//! `loci hook`: push memory context from client hooks. Runs the real binary against a
//! temp database with no embedding model (so recall falls back to lexical). All
//! content is synthetic.

mod helpers;

use helpers::{dump, test_embedding};
use loci::memory::search::{SearchConfig, recall_by_ids};
use loci::memory::store::{NewMemory, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

struct Env {
    home: tempfile::TempDir,
    db: PathBuf,
}

impl Env {
    fn new() -> Self {
        let home = tempfile::tempdir().unwrap();
        let db = home.path().join("memory.db");
        Self { home, db }
    }

    fn put(&self, content: &str, t: MemoryType, seed: u8) -> String {
        let mut conn = loci::db::open_database(&self.db).unwrap();
        let new = NewMemory::new(content, t, Scope::Global, Some("default"), 1.0, None);
        store_new_memory(&mut conn, &new, &test_embedding(seed), None)
            .unwrap()
            .id
    }

    fn hook(&self, args: &[&str], input: &Value) -> Output {
        let mut child = Command::new(env!("CARGO_BIN_EXE_loci"))
            .env("HOME", self.home.path())
            .env("LOCI_DB", &self.db)
            .env("LOCI_LOG_LEVEL", "error")
            .env_remove("LOCI_GROUP")
            .arg("hook")
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        use std::io::Write;
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input.to_string().as_bytes())
            .unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success(), "a hook never fails the client");
        out
    }

    fn json(&self, args: &[&str], input: &Value) -> Value {
        let out = self.hook(args, input);
        serde_json::from_slice(&out.stdout).unwrap()
    }

    fn conn(&self) -> rusqlite::Connection {
        loci::db::open_database(Path::new(&self.db)).unwrap()
    }
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).to_string()
}

#[test]
fn a_prompt_pushes_relevant_pointers_in_claude_format_once_per_session() {
    let env = Env::new();
    let id = env.put(
        "zephyr deploys need the staging flag",
        MemoryType::Procedural,
        1,
    );
    env.put("unrelated note about lunch", MemoryType::Semantic, 2);
    let input = json!({"session_id": "s1", "prompt": "how do zephyr deploys work"});
    let out = env.hook(&["prompt"], &input);
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["hookSpecificOutput"]["hookEventName"], "UserPromptSubmit");
    let ctx = v["hookSpecificOutput"]["additionalContext"]
        .as_str()
        .unwrap();
    assert!(ctx.contains(&id) && ctx.contains("[procedural, "), "{ctx}");
    assert!(!ctx.contains("lunch"), "only relevant memories");
    // Novelty: the same session gets nothing new; another session gets it again.
    assert_eq!(stdout(&env.hook(&["prompt"], &input)), "");
    let other = env.hook(
        &["prompt"],
        &json!({"session_id": "s2", "prompt": "how do zephyr deploys work"}),
    );
    assert!(stdout(&other).contains(&id));
    // A subagent has its own novelty: it never saw what its parent got. Claude Code's
    // SubagentStart carries no task text, so it gets the session block.
    let sub = env.hook(
        &["subagent-start"],
        &json!({"session_id": "s1", "agent_id": "a1", "agent_type": "Explore"}),
    );
    let v: Value = serde_json::from_slice(&sub.stdout).unwrap();
    assert_eq!(v["hookSpecificOutput"]["hookEventName"], "SubagentStart");
    assert!(
        v["hookSpecificOutput"]["additionalContext"]
            .as_str()
            .unwrap()
            .contains(&id)
    );
}

#[test]
fn stop_asks_once_per_new_failure() {
    let env = Env::new();
    let input = |n: u64| json!({"session_id": "s", "failures": n});
    let v = env.json(&["stop", "--format", "json"], &input(1));
    assert_eq!(v["block"], true);
    assert!(v["reason"].as_str().unwrap().contains("procedural"));
    assert_eq!(
        env.json(&["stop", "--format", "json"], &input(1))["block"],
        false
    );
    assert_eq!(
        env.json(&["stop", "--format", "json"], &input(2))["block"],
        true
    );
    // Claude format, from a real-shaped transcript: tool_use blocks matched to their
    // tool_result by id. An error after the last successful Loci store blocks; a
    // successful store after it, or Claude's own stop_hook_active, doesn't. A failed
    // store counts as a failure, and merely naming the tool clears nothing.
    let dir = tempfile::tempdir().unwrap();
    let t = dir.path().join("t.jsonl");
    let use_ = |id: &str, name: &str| {
        json!({"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": id, "name": name, "input": {}}]}})
        .to_string()
    };
    let result = |id: &str, err: bool| {
        json!({"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": id, "is_error": err, "content": "x"}]}})
        .to_string()
    };
    let write = |lines: &[String]| std::fs::write(&t, lines.join("\n")).unwrap();
    let claude = |v: Value| stdout(&env.hook(&["stop"], &v));
    let session = |s: &str| json!({"session_id": s, "transcript_path": t});
    write(&[use_("1", "Bash"), result("1", true)]);
    assert!(claude(session("c1")).contains("\"decision\":\"block\""));
    let mut active = session("c2");
    active["stop_hook_active"] = json!(true);
    assert_eq!(claude(active), "");
    write(&[
        use_("1", "Bash"),
        result("1", true),
        use_("2", "mcp__loci__store_memory"),
        result("2", false),
    ]);
    assert_eq!(claude(session("c3")), "");
    write(&[
        use_("1", "Bash"),
        result("1", true),
        use_("2", "mcp__loci__store_memory"),
        result("2", true),
    ]);
    assert!(
        claude(session("c4")).contains("block"),
        "a failed store is a failure"
    );
    write(&[
        use_("1", "Bash"),
        result("1", true),
        json!({"type": "user", "message": {"content": "mentions mcp__loci__store_memory"}})
            .to_string(),
    ]);
    assert!(
        claude(session("c5")).contains("block"),
        "naming the tool clears nothing"
    );
    let throttled = |id: &str, content: Value| {
        json!({"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": id, "is_error": true, "content": content}]}})
        .to_string()
    };
    write(&[
        use_("1", "mcp__slack__read"),
        throttled("1", json!("rejected by transport: Too Many Requests")),
        use_("2", "WebFetch"),
        throttled("2", json!([{"type": "text", "text": "HTTP 429"}])),
    ]);
    assert_eq!(claude(session("c6")), "", "rate limits are not lessons");
    write(&[
        use_("1", "mcp__slack__read"),
        throttled("1", json!("Too Many Requests")),
        use_("2", "Bash"),
        result("2", true),
    ]);
    assert!(
        claude(session("c7")).contains("block"),
        "a real failure still blocks"
    );
}

#[test]
fn hydrating_a_pushed_memory_counts_as_a_follow_up_and_pushing_touches_nothing() {
    let env = Env::new();
    let id = env.put(
        "zephyr deploys need the staging flag",
        MemoryType::Procedural,
        1,
    );
    let conn = env.conn();
    let memories_before: Vec<String> = dump(&conn)
        .into_iter()
        .filter(|l| l.starts_with("memories:"))
        .collect();
    let ops_before: i64 = conn
        .query_row("SELECT COUNT(*) FROM op_log", [], |r| r.get(0))
        .unwrap();
    env.hook(
        &["prompt"],
        &json!({"session_id": "s", "prompt": "how do zephyr deploys work"}),
    );
    let memories_after: Vec<String> = dump(&conn)
        .into_iter()
        .filter(|l| l.starts_with("memories:"))
        .collect();
    assert_eq!(memories_before, memories_after, "a push is not use");
    let ops_after: i64 = conn
        .query_row("SELECT COUNT(*) FROM op_log", [], |r| r.get(0))
        .unwrap();
    assert_eq!(ops_before, ops_after, "push state never replicates");
    // A no-touch hydration isn't a follow-up; a normal one is.
    let quiet = SearchConfig {
        track_access: false,
        ..SearchConfig::default()
    };
    recall_by_ids(&conn, std::slice::from_ref(&id), "default", &quiet).unwrap();
    assert_eq!(loci::memory::push::stats(&conn).unwrap().followed_up, 0);
    recall_by_ids(
        &conn,
        std::slice::from_ref(&id),
        "default",
        &SearchConfig::default(),
    )
    .unwrap();
    let s = loci::memory::push::stats(&conn).unwrap();
    assert_eq!((s.pushed, s.followed_up, s.sessions), (1, 1, 1));
    assert_eq!(s.follow_up_rate, 1.0);
}

#[test]
fn bad_input_prints_nothing_and_exits_zero() {
    let env = Env::new();
    let mut child = Command::new(env!("CARGO_BIN_EXE_loci"))
        .env("HOME", env.home.path())
        .env("LOCI_DB", &env.db)
        .args(["hook", "prompt"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    use std::io::Write;
    child.stdin.take().unwrap().write_all(b"not json").unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    assert!(out.stdout.is_empty());
    assert!(String::from_utf8_lossy(&out.stderr).contains("loci hook prompt"));
    // --input works where stdin can't be used (pi's exec).
    let id = env.put(
        "zephyr deploys need the staging flag",
        MemoryType::Procedural,
        1,
    );
    let out = Command::new(env!("CARGO_BIN_EXE_loci"))
        .env("HOME", env.home.path())
        .env("LOCI_DB", &env.db)
        .env("LOCI_LOG_LEVEL", "error")
        .args(["hook", "prompt", "--format", "json", "--input"])
        .arg(json!({"session_id": "s", "prompt": "how do zephyr deploys work"}).to_string())
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&out.stdout).contains(&id));
}

#[test]
fn a_resumed_session_start_shows_only_memories_not_yet_pushed() {
    let env = Env::new();
    let a = env.put("alpha procedure for zephyr", MemoryType::Procedural, 1);
    env.hook(&["session-start"], &json!({"session_id": "s"}));
    let b = env.put("beta procedure for quokka", MemoryType::Procedural, 2);
    let v = env.json(
        &["session-start", "--format", "json"],
        &json!({"session_id": "s"}),
    );
    let ctx = v["context"].as_str().unwrap();
    assert_eq!(v["ids"], json!([b]));
    assert!(ctx.contains(&b) && !ctx.contains(&a), "{ctx}");
    // Top facts are pointers, not full content.
    assert!(ctx.contains("previews; hydrate"), "{ctx}");
}

#[test]
fn an_adapter_gets_the_session_block_and_the_prompt_push_in_one_call() {
    let env = Env::new();
    let id = env.put(
        "zephyr deploys need the staging flag",
        MemoryType::Procedural,
        1,
    );
    let v = env.json(
        &["prompt", "--format", "json", "--guide"],
        &json!({"session_id": "s", "prompt": "ok", "session_start": true}),
    );
    assert!(
        v["context"].as_str().unwrap().contains(&id),
        "session block despite assent"
    );
    assert_eq!(v["guide"], loci::tools::instructions(false));
    // --guide alone pushes and records nothing.
    let g = env.json(
        &["prompt", "--format", "json", "--guide"],
        &json!({"session_id": "t"}),
    );
    assert_eq!(g["ids"], json!([]));
    assert!(g["guide"].is_string());
}

#[test]
fn follow_ups_credit_one_push_per_open_and_only_returned_memories() {
    let env = Env::new();
    let id = env.put(
        "zephyr deploys need the staging flag",
        MemoryType::Procedural,
        1,
    );
    for s in ["s1", "s2", "s3"] {
        env.hook(
            &["prompt"],
            &json!({"session_id": s, "prompt": "how do zephyr deploys work"}),
        );
    }
    let mut conn = env.conn();
    recall_by_ids(
        &conn,
        std::slice::from_ref(&id),
        "default",
        &SearchConfig::default(),
    )
    .unwrap();
    let s = loci::memory::push::stats(&conn).unwrap();
    assert_eq!(
        (s.pushed, s.followed_up),
        (3, 1),
        "one open credits one push"
    );
    // A hydration that returns nothing credits nothing.
    loci::memory::forget::forget_memory(&mut conn, &id, None, true).unwrap();
    recall_by_ids(
        &conn,
        std::slice::from_ref(&id),
        "default",
        &SearchConfig::default(),
    )
    .unwrap();
    assert_eq!(loci::memory::push::stats(&conn).unwrap().followed_up, 1);
}

#[test]
fn lexical_push_needs_two_distinct_keywords_or_one_identifier() {
    let env = Env::new();
    env.put("deployment guidelines for api", MemoryType::Procedural, 1);
    let limit = env.put(
        "raise rate_limit before load tests",
        MemoryType::Procedural,
        2,
    );
    let push = |prompt: &str| {
        env.json(
            &["prompt", "--format", "json", "--lexical"],
            &json!({"session_id": prompt, "prompt": prompt}),
        )
    };
    // "deploy" is not "deployment"; "api" alone is a word, not an identifier.
    assert_eq!(push("please deploy api")["ids"], json!([]));
    assert_eq!(push("please api now")["ids"], json!([]));
    assert_eq!(push("rate_limit again please")["ids"], json!([limit]));
    assert_eq!(
        push("api deployment guidelines")["ids"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn a_broken_config_still_never_fails_the_client() {
    let env = Env::new();
    std::fs::create_dir_all(env.home.path().join(".loci")).unwrap();
    std::fs::write(
        env.home.path().join(".loci/config.toml"),
        "[push]\nmax_results = 0\n",
    )
    .unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_loci"))
        .env("HOME", env.home.path())
        .env("LOCI_DB", &env.db)
        .args(["hook", "prompt", "--input", "{}"])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert!(out.stdout.is_empty());
    assert!(String::from_utf8_lossy(&out.stderr).contains("push.max_results"));
}

#[test]
fn short_assent_and_unrelated_prompts_push_nothing() {
    let env = Env::new();
    env.put(
        "zephyr deploys need the staging flag",
        MemoryType::Procedural,
        1,
    );
    for prompt in [
        "ok",
        "yes, do it",
        "sounds good, thanks!",
        "bake bread tonight please",
    ] {
        let out = env.hook(&["prompt"], &json!({"session_id": "s", "prompt": prompt}));
        assert_eq!(stdout(&out), "", "{prompt}");
    }
    let v = env.json(
        &["prompt", "--format", "json"],
        &json!({"session_id": "s", "prompt": "ok sounds good"}),
    );
    assert_eq!(v, json!({"context": "", "ids": []}));
}

#[test]
fn session_start_pushes_the_context_block_and_the_guide_on_request() {
    let env = Env::new();
    let id = env.put(
        "zephyr deploys need the staging flag",
        MemoryType::Procedural,
        1,
    );
    let v = env.json(
        &["session-start", "--format", "json", "--guide"],
        &json!({"session_id": "s"}),
    );
    assert!(v["context"].as_str().unwrap().contains(&id));
    assert_eq!(v["guide"], loci::tools::instructions(false));
    // Claude format merges the guide into the one context string.
    let out = env.hook(&["session-start", "--guide"], &json!({"session_id": "t"}));
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    let ctx = v["hookSpecificOutput"]["additionalContext"]
        .as_str()
        .unwrap();
    assert!(ctx.starts_with("## Loci memory: how to use it") && ctx.contains(&id));
    // A resumed session doesn't get the same block twice.
    assert_eq!(
        stdout(&env.hook(&["session-start"], &json!({"session_id": "t"}))),
        ""
    );
    // Without a guide and with an empty store, nothing.
    let empty = Env::new();
    assert_eq!(
        stdout(&empty.hook(&["session-start"], &json!({"session_id": "s"}))),
        ""
    );
}

#[test]
fn the_hook_input_cwd_picks_the_group_and_its_group_scoped_memories() {
    let env = Env::new();
    let proj = env.home.path().join("code/proj");
    std::fs::create_dir_all(proj.join(".git")).unwrap();
    std::fs::create_dir_all(proj.join("src")).unwrap();
    std::fs::create_dir_all(env.home.path().join(".loci")).unwrap();
    std::fs::write(
        env.home.path().join(".loci/config.toml"),
        "[storage]\ngroup_from_git = true\n",
    )
    .unwrap();
    let mut conn = env.conn();
    let new = NewMemory::new(
        "synthetic proj procedure for wombats",
        MemoryType::Procedural,
        Scope::Group,
        Some("proj"),
        1.0,
        None,
    );
    let mine = store_new_memory(&mut conn, &new, &test_embedding(7), None)
        .unwrap()
        .id;
    drop(conn);
    let cwd = proj.join("src").display().to_string();
    let v = env.json(
        &["session-start", "--format", "json"],
        &json!({"session_id": "in-proj", "cwd": cwd}),
    );
    assert_eq!(
        v["ids"],
        json!([mine]),
        "group from the git repository name"
    );
    let v = env.json(
        &["session-start", "--format", "json"],
        &json!({"session_id": "elsewhere", "cwd": env.home.path().display().to_string()}),
    );
    assert!(
        !v.to_string().contains(&mine),
        "outside the repository: default group"
    );
    let v = env.json(
        &["session-start", "--format", "json", "--group", "default"],
        &json!({"session_id": "flag", "cwd": cwd}),
    );
    assert!(!v.to_string().contains(&mine), "--group beats the cwd");

    // A symlinked spelling selects the same group for the hook (input cwd) and for a
    // command started there (process cwd, which the OS reports resolved).
    #[cfg(unix)]
    {
        let alias = env.home.path().join("alias");
        std::os::unix::fs::symlink(&proj, &alias).unwrap();
        let v = env.json(
            &["session-start", "--format", "json"],
            &json!({"session_id": "alias", "cwd": alias.display().to_string()}),
        );
        assert_eq!(v["ids"], json!([mine]), "hook through the alias");
        let out = Command::new(env!("CARGO_BIN_EXE_loci"))
            .current_dir(&alias)
            .env("HOME", env.home.path())
            .env("LOCI_DB", &env.db)
            .env("LOCI_LOG_LEVEL", "error")
            .env_remove("LOCI_GROUP")
            .args(["context", "--json"])
            .output()
            .unwrap();
        assert!(
            stdout(&out).contains(&mine),
            "process cwd through the alias"
        );
    }
}
