//! `loci hook --remote`: a client with no database of its own gets its push from a Loci
//! HTTP server. Runs the real binary for the client and the server library on a temp
//! database. All content is synthetic.
#![cfg(unix)]

mod helpers;

use helpers::test_embedding;
use loci::config::LociConfig;
use loci::memory::store::{NewMemory, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use serde_json::{Value, json};
use std::process::{Command, Output, Stdio};
use tempfile::TempDir;
use tokio::net::TcpListener;
use tokio::sync::oneshot;

struct Remote {
    url: String,
    db: std::path::PathBuf,
    stop: Option<oneshot::Sender<()>>,
    done: tokio::task::JoinHandle<anyhow::Result<()>>,
    _tmp: TempDir,
}

impl Remote {
    async fn start(tweak: impl FnOnce(&mut LociConfig)) -> Self {
        let tmp = TempDir::new().unwrap();
        let db = tmp.path().join("server.db");
        let mut config = LociConfig::default();
        config.storage.db_path = db.to_string_lossy().into_owned();
        config.storage.default_group = "default".into();
        // No model files on a CI box: the server pushes by keyword, like `--lexical`.
        config.embedding.cache_dir = tmp.path().join("models").to_string_lossy().into_owned();
        tweak(&mut config);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (stop, rx) = oneshot::channel::<()>();
        let done = tokio::spawn(loci::server::serve_http_on(listener, config, async {
            let _ = rx.await;
        }));
        // The listener is bound, but the server serves only after its database is set up,
        // so any HTTP answer means it is ready. (The file existing is not: it appears
        // before the schema is complete.)
        let probe = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .unwrap();
        probe
            .post(format!("{url}/hook/stats"))
            .body("{}")
            .send()
            .await
            .expect("server answers once started");
        Self {
            url,
            db,
            stop: Some(stop),
            done,
            _tmp: tmp,
        }
    }

    fn put(&self, content: &str, t: MemoryType, seed: u8) -> String {
        let mut conn = loci::db::open_database(&self.db).unwrap();
        let new = NewMemory::new(content, t, Scope::Global, Some("default"), 1.0, None);
        store_new_memory(&mut conn, &new, &test_embedding(seed), None)
            .unwrap()
            .id
    }

    async fn shutdown(mut self) {
        let _ = self.stop.take().unwrap().send(());
        let _ = self.done.await;
    }
}

/// A client machine: its own HOME with no database.
struct Client {
    home: TempDir,
}

impl Client {
    fn new() -> Self {
        Self {
            home: tempfile::tempdir().unwrap(),
        }
    }

    fn hook(&self, remote: &str, token: Option<&str>, args: &[&str], input: &Value) -> Output {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_loci"));
        cmd.env("HOME", self.home.path())
            .env("LOCI_DB", self.home.path().join("never-created.db"))
            .env("LOCI_LOG_LEVEL", "error")
            .env("LOCI_REMOTE", remote)
            .env_remove("LOCI_GROUP")
            .env_remove("LOCI_TOKEN");
        if let Some(t) = token {
            cmd.env("LOCI_TOKEN", t);
        }
        let mut child = cmd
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

    fn never_opened_a_database(&self) {
        assert!(
            !self.home.path().join("never-created.db").exists(),
            "a remote hook must not create a local database"
        );
    }
}

async fn blocking<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    tokio::task::spawn_blocking(f).await.unwrap()
}

fn text(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).to_string()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_prompt_is_pushed_from_the_server_and_novelty_lives_there() {
    let server = Remote::start(|c| c.server.token = Some("tok".into())).await;
    let id = server.put(
        "zephyr deploys need the staging flag",
        MemoryType::Procedural,
        1,
    );
    server.put("unrelated note about lunch", MemoryType::Semantic, 2);
    let url = server.url.clone();
    let client = Client::new();
    let input = json!({"session_id": "s1", "prompt": "how do zephyr deploys work"});

    let (client, out, again, other) = blocking({
        let input = input.clone();
        move || {
            let out = client.hook(&url, Some("tok"), &["prompt"], &input);
            // The server remembers what it pushed to this session...
            let again = client.hook(&url, Some("tok"), &["prompt"], &input);
            // ...and a client on another machine with the same session id shares that.
            let other = Client::new().hook(&url, Some("tok"), &["prompt"], &input);
            (client, out, again, other)
        }
    })
    .await;

    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["hookSpecificOutput"]["hookEventName"], "UserPromptSubmit");
    let ctx = v["hookSpecificOutput"]["additionalContext"]
        .as_str()
        .unwrap();
    assert!(ctx.contains(&id) && ctx.contains("[procedural, "), "{ctx}");
    assert!(!ctx.contains("lunch"));
    assert_eq!(text(&again), "", "same session: nothing new");
    assert_eq!(text(&other), "", "novelty is the server's, per session id");
    client.never_opened_a_database();
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_remote_answer_matches_the_local_one() {
    let server = Remote::start(|_| {}).await;
    server.put(
        "zephyr deploys need the staging flag",
        MemoryType::Procedural,
        1,
    );
    let url = server.url.clone();
    let db = server.db.clone();
    let input = json!({"session_id": "p", "prompt": "how do zephyr deploys work"});
    let (remote, local) = blocking(move || {
        let remote = Client::new().hook(&url, None, &["prompt", "--format", "json"], &input);
        // The same question against the same database, run locally in a fresh session.
        let home = tempfile::tempdir().unwrap();
        let input = json!({"session_id": "q", "prompt": "how do zephyr deploys work"});
        let mut child = Command::new(env!("CARGO_BIN_EXE_loci"))
            .env("HOME", home.path())
            .env("LOCI_DB", &db)
            .env("LOCI_LOG_LEVEL", "error")
            .env_remove("LOCI_GROUP")
            .env_remove("LOCI_REMOTE")
            .args(["hook", "prompt", "--format", "json"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        use std::io::Write;
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input.to_string().as_bytes())
            .unwrap();
        (remote, child.wait_with_output().unwrap())
    })
    .await;
    let r: Value = serde_json::from_slice(&remote.stdout).unwrap();
    let l: Value = serde_json::from_slice(&local.stdout).unwrap();
    assert_eq!(r, l);
    assert!(!r["ids"].as_array().unwrap().is_empty());
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_wrong_token_or_a_dead_server_prints_nothing_and_exits_zero() {
    let server = Remote::start(|c| c.server.token = Some("tok".into())).await;
    server.put(
        "zephyr deploys need the staging flag",
        MemoryType::Procedural,
        1,
    );
    let url = server.url.clone();
    let input = json!({"session_id": "s", "prompt": "how do zephyr deploys work"});
    let (wrong, none, dead) = blocking(move || {
        let c = Client::new();
        (
            c.hook(&url, Some("nope"), &["prompt"], &input),
            c.hook(&url, None, &["prompt"], &input),
            // Nothing listens on port 1.
            c.hook("http://127.0.0.1:1", Some("tok"), &["prompt"], &input),
        )
    })
    .await;
    for (name, out) in [
        ("wrong token", &wrong),
        ("no token", &none),
        ("dead", &dead),
    ] {
        assert_eq!(text(out), "", "{name}");
        assert!(!out.stderr.is_empty(), "{name}: the reason goes to stderr");
    }
    assert!(String::from_utf8_lossy(&wrong.stderr).contains("401"));
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_hook_route_is_behind_the_same_admission() {
    let server = Remote::start(|c| {
        c.server.token = Some("tok".into());
        c.server.allowed_ips = vec!["10.0.0.0/8".into()];
    })
    .await;
    let r = reqwest::Client::new()
        .post(format!("{}/hook/prompt", server.url))
        .header("authorization", "Bearer tok")
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 403, "peer outside allowed_ips");
    server.shutdown().await;

    let server = Remote::start(|c| c.server.token = Some("tok".into())).await;
    let client = reqwest::Client::new();
    let post = |path: &str, body: &str, auth: bool| {
        let mut b = client
            .post(format!("{}{path}", server.url))
            .body(body.to_string());
        if auth {
            b = b.header("authorization", "Bearer tok");
        }
        b.send()
    };
    assert_eq!(
        post("/hook/prompt", "{}", false).await.unwrap().status(),
        401
    );
    assert_eq!(post("/hook/nope", "{}", true).await.unwrap().status(), 404);
    assert_eq!(
        post("/hook/prompt", "not json", true)
            .await
            .unwrap()
            .status(),
        400
    );
    assert_eq!(
        post("/hook/prompt", "{}", true).await.unwrap().status(),
        200
    );
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_group_comes_from_the_client_or_the_servers_default() {
    let server = Remote::start(|_| {}).await;
    {
        let mut conn = loci::db::open_database(&server.db).unwrap();
        let new = NewMemory::new(
            "quokka rollout needs the canary flag",
            MemoryType::Procedural,
            Scope::Group,
            Some("alpha"),
            1.0,
            None,
        );
        store_new_memory(&mut conn, &new, &test_embedding(5), None).unwrap();
    }
    let url = server.url.clone();
    let input = |s: &str| json!({"session_id": s, "prompt": "how does the quokka rollout work"});
    let (default, explicit) = blocking(move || {
        let c = Client::new();
        (
            // No group on the client: the server's default group is "default".
            c.hook(&url, None, &["prompt"], &input("a")),
            c.hook(&url, None, &["prompt", "--group", "alpha"], &input("b")),
        )
    })
    .await;
    assert_eq!(
        text(&default),
        "",
        "a group-scoped memory stays in its group"
    );
    assert!(text(&explicit).contains("quokka"), "{}", text(&explicit));
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn stop_and_stats_work_remotely() {
    let server = Remote::start(|_| {}).await;
    let url = server.url.clone();
    let (blocked, stats) = blocking(move || {
        let c = Client::new();
        let blocked = c.hook(
            &url,
            None,
            &["stop", "--format", "json"],
            &json!({"session_id": "s", "failures": 1}),
        );
        let stats = c.hook(&url, None, &["stats", "--json"], &json!({}));
        (blocked, stats)
    })
    .await;
    let v: Value = serde_json::from_slice(&blocked.stdout).unwrap();
    assert_eq!(v["block"], true);
    let s: Value = serde_json::from_slice(&stats.stdout).unwrap();
    assert_eq!(s["pushed"], 0);
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_map_is_anchored_from_the_clients_checkout() {
    use loci::memory::catalog::Author;

    let server = Remote::start(|_| {}).await;
    // The server knows the repository as an entity; it has no checkout of it.
    {
        let mut conn = loci::db::open_database(&server.db).unwrap();
        let meta = json!({"name": "quokka-repo", "kind": "repo"});
        let mut new = NewMemory::new(
            "quokka-repo",
            MemoryType::Entity,
            Scope::Global,
            Some("default"),
            1.0,
            Some(&meta),
        );
        new.author = Author::Agent;
        store_new_memory(&mut conn, &new, &test_embedding(9), None).unwrap();
    }
    // The client has the checkout, and `map.anchor_from_git` in its own config.
    let client = Client::new();
    let checkout = client.home.path().join("work").join("quokka-repo");
    std::fs::create_dir_all(checkout.join("src")).unwrap();
    for args in [
        vec!["init", "-q"],
        vec![
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "x",
        ],
    ] {
        let out = Command::new("git")
            .current_dir(&checkout)
            .args(&args)
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    std::fs::create_dir_all(client.home.path().join(".loci")).unwrap();
    std::fs::write(
        client.home.path().join(".loci/config.toml"),
        "[map]\nanchor_from_git = true\n",
    )
    .unwrap();

    let url = server.url.clone();
    let cwd = checkout.join("src").to_string_lossy().into_owned();
    let out = blocking(move || {
        client.hook(
            &url,
            None,
            &["session-start", "--format", "json"],
            &json!({"session_id": "m", "cwd": cwd}),
        )
    })
    .await;
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    let ctx = v["context"].as_str().unwrap();
    assert!(
        ctx.contains("## Loci map") && ctx.contains("quokka-repo"),
        "{ctx}"
    );
    server.shutdown().await;
}

// ---- The shipped client adapters, against a remote server ----

fn node_ok(ts: bool) -> bool {
    let ran = |args: &[&str]| {
        Command::new("node")
            .args(args)
            .output()
            .is_ok_and(|o| o.status.success())
    };
    ran(&["--version"])
        && (!ts
            || ran(&[
                "-e",
                "process.exit(process.features && process.features.typescript ? 0 : 1)",
            ]))
}

/// Run an adapter harness from tests/adapters/ on a client machine whose only link to
/// memory is `LOCI_REMOTE`: its database path is never created. `cwd_project` also gives
/// it a `group_paths` rule for `<home>/proj`, as the cwd harnesses expect.
fn run_adapter(script: &str, id: &str, url: &str, token: &str, cwd_project: bool) {
    if !node_ok(script.ends_with(".ts")) {
        eprintln!("skipping {script}: node can't run it");
        return;
    }
    let client = Client::new();
    let project = client.home.path().join("proj");
    std::fs::create_dir_all(&project).unwrap();
    if cwd_project {
        std::fs::create_dir_all(client.home.path().join(".loci")).unwrap();
        std::fs::write(
            client.home.path().join(".loci/config.toml"),
            format!(
                "[storage.group_paths]\n{:?} = \"proj\"\n",
                project.display().to_string()
            ),
        )
        .unwrap();
    }
    let out = Command::new("node")
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/adapters/").to_string() + script)
        .arg(id)
        .current_dir(client.home.path())
        .env("LOCI_BIN", env!("CARGO_BIN_EXE_loci"))
        .env("HOME", client.home.path())
        .env("LOCI_DB", client.home.path().join("never-created.db"))
        .env("LOCI_LOG_LEVEL", "error")
        .env("LOCI_REMOTE", url)
        .env("LOCI_TOKEN", token)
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
    client.never_opened_a_database();
}

#[tokio::test(flavor = "multi_thread")]
async fn the_opencode_and_pi_adapters_push_from_a_remote_server() {
    let server = Remote::start(|c| c.server.token = Some("tok".into())).await;
    let id = server.put(
        "zephyr deploys need the staging flag",
        MemoryType::Procedural,
        1,
    );
    let url = server.url.clone();
    blocking(move || {
        run_adapter("opencode_check.mjs", &id, &url, "tok", false);
        run_adapter("pi_check.ts", &id, &url, "tok", false);
    })
    .await;
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_adapters_group_from_the_project_directory_reaches_the_server() {
    let server = Remote::start(|c| c.server.token = Some("tok".into())).await;
    let id = {
        let mut conn = loci::db::open_database(&server.db).unwrap();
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
    let url = server.url.clone();
    blocking(move || {
        run_adapter("opencode_cwd_check.mjs", &id, &url, "tok", true);
        run_adapter("pi_cwd_check.ts", &id, &url, "tok", true);
    })
    .await;
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_shipped_claude_code_hooks_run_against_a_remote_server() {
    let server = Remote::start(|c| c.server.token = Some("tok".into())).await;
    let id = server.put(
        "zephyr deploys need the staging flag",
        MemoryType::Procedural,
        1,
    );
    let url = server.url.clone();

    // The commands exactly as examples/claude-code/settings.json has them, run by a
    // shell with `loci` on PATH.
    let settings: Value = serde_json::from_str(
        &std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/examples/claude-code/settings.json"
        ))
        .unwrap(),
    )
    .unwrap();
    let command = |event: &str| -> String {
        settings["hooks"][event][0]["hooks"][0]["command"]
            .as_str()
            .unwrap()
            .to_string()
    };
    let bin_dir = tempfile::tempdir().unwrap();
    std::os::unix::fs::symlink(env!("CARGO_BIN_EXE_loci"), bin_dir.path().join("loci")).unwrap();

    let transcript = {
        let dir = tempfile::tempdir().unwrap();
        let t = dir.path().join("t.jsonl");
        let lines = [
            json!({"type": "assistant", "message": {"role": "assistant", "content": [
                {"type": "tool_use", "id": "1", "name": "Bash", "input": {}}]}}),
            json!({"type": "user", "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "1", "is_error": true, "content": "x"}]}}),
        ];
        let body: Vec<String> = lines.iter().map(Value::to_string).collect();
        std::fs::write(&t, body.join("\n")).unwrap();
        (dir, t)
    };

    let outputs = blocking({
        let (cmds, transcript) = (
            (
                command("SessionStart"),
                command("UserPromptSubmit"),
                command("SubagentStart"),
                command("Stop"),
            ),
            transcript.1.clone(),
        );
        move || {
            let client = Client::new();
            let run = |cmd: &str, input: Value| -> Output {
                let mut child = Command::new("sh")
                    .args(["-c", cmd])
                    .env(
                        "PATH",
                        format!(
                            "{}:{}",
                            bin_dir.path().display(),
                            std::env::var("PATH").unwrap_or_default()
                        ),
                    )
                    .env("HOME", client.home.path())
                    .env("LOCI_DB", client.home.path().join("never-created.db"))
                    .env("LOCI_LOG_LEVEL", "error")
                    .env("LOCI_REMOTE", &url)
                    .env("LOCI_TOKEN", "tok")
                    .env_remove("LOCI_GROUP")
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
                assert!(out.status.success());
                out
            };
            let r = (
                run(&cmds.0, json!({"session_id": "c1"})),
                run(
                    &cmds.1,
                    // Its own session: the session-start block of "c1" already pushed
                    // this memory, and novelty is per session.
                    json!({"session_id": "c2", "prompt": "how do zephyr deploys work"}),
                ),
                run(&cmds.2, json!({"session_id": "c1", "agent_id": "a1"})),
                run(
                    &cmds.3,
                    json!({"session_id": "c1", "transcript_path": transcript}),
                ),
            );
            client.never_opened_a_database();
            r
        }
    })
    .await;

    let ctx = |o: &Output, event: &str| -> String {
        let v: Value = serde_json::from_slice(&o.stdout)
            .unwrap_or_else(|_| panic!("{event}: {:?}", String::from_utf8_lossy(&o.stderr)));
        assert_eq!(v["hookSpecificOutput"]["hookEventName"], event);
        v["hookSpecificOutput"]["additionalContext"]
            .as_str()
            .unwrap()
            .to_string()
    };
    assert!(ctx(&outputs.0, "SessionStart").contains("top facts and procedures"));
    assert!(ctx(&outputs.1, "UserPromptSubmit").contains(&id));
    assert!(ctx(&outputs.2, "SubagentStart").contains("top facts and procedures"));
    // Stop reads the transcript on the client; the server only sees the failure count.
    let stop: Value = serde_json::from_slice(&outputs.3.stdout).unwrap();
    assert_eq!(stop["decision"], "block", "{stop}");
    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_session_block_tells_the_agent_the_group_the_client_resolved() {
    let server = Remote::start(|_| {}).await;
    server.put(
        "zephyr deploys need the staging flag",
        MemoryType::Procedural,
        1,
    );
    let url = server.url.clone();
    let (explicit, none, guide) = blocking(move || {
        let c = Client::new();
        let start = |extra: &[&str], session: &str| {
            let mut args = vec!["session-start", "--format", "json"];
            args.extend_from_slice(extra);
            let out = c.hook(&url, None, &args, &json!({"session_id": session}));
            serde_json::from_slice::<Value>(&out.stdout).unwrap()
        };
        (
            start(&["--group", "quokka-repo"], "g1"),
            start(&[], "g2"),
            start(&["--guide"], "g3"),
        )
    })
    .await;
    let ctx = explicit["context"].as_str().unwrap();
    assert!(
        ctx.starts_with("## Loci group: this project is \"quokka-repo\""),
        "{ctx}"
    );
    // No group resolved on the client: the server's default is no news, so no line.
    assert!(!none["context"].as_str().unwrap().contains("## Loci group"));
    // The guide a remote hook returns is the shared-server one; a local hook's is not.
    assert!(guide["guide"].as_str().unwrap().contains("the repo name"));
    server.shutdown().await;
}
