//! The Streamable HTTP transport: client admission (IP ranges, bearer token), the
//! protocol round trip, and shutdown on SIGTERM. Every test uses a temp database.

use loci::config::LociConfig;
use loci::server::serve_http_on;
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::net::TcpListener;
use tokio::sync::oneshot;

struct Server {
    url: String,
    stop: Option<oneshot::Sender<()>>,
    done: tokio::task::JoinHandle<anyhow::Result<()>>,
    _tmp: TempDir,
}

impl Server {
    async fn start(tweak: impl FnOnce(&mut LociConfig)) -> Self {
        let tmp = TempDir::new().unwrap();
        let mut config = LociConfig::default();
        config.storage.db_path = tmp.path().join("memory.db").to_string_lossy().into_owned();
        tweak(&mut config);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/mcp", listener.local_addr().unwrap());
        let (stop, rx) = oneshot::channel::<()>();
        let done = tokio::spawn(serve_http_on(listener, config, async {
            let _ = rx.await;
        }));
        Self {
            url,
            stop: Some(stop),
            done,
            _tmp: tmp,
        }
    }

    async fn shutdown(mut self) {
        let _ = self.stop.take().unwrap().send(());
        tokio::time::timeout(std::time::Duration::from_secs(10), self.done)
            .await
            .expect("server stops on shutdown")
            .unwrap()
            .unwrap();
    }

    fn post(&self, body: Value) -> reqwest::RequestBuilder {
        reqwest::Client::new()
            .post(&self.url)
            .header("content-type", "application/json")
            .header("accept", "application/json, text/event-stream")
            .body(body.to_string())
    }
}

fn initialize() -> Value {
    json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{
        "protocolVersion":"2025-06-18","capabilities":{},
        "clientInfo":{"name":"test","version":"0"}}})
}

#[tokio::test]
async fn initializes_and_lists_tools_over_http() {
    let server = Server::start(|_| {}).await;

    let resp = server.post(initialize()).send().await.unwrap();
    assert_eq!(resp.status(), 200);
    let session = resp.headers()["mcp-session-id"]
        .to_str()
        .unwrap()
        .to_string();
    let body = resp.text().await.unwrap();
    assert!(body.contains("\"name\":\"loci\""), "{body}");

    let client = reqwest::Client::new();
    let common = |b: reqwest::RequestBuilder| {
        b.header("content-type", "application/json")
            .header("mcp-session-id", &session)
            .header("mcp-protocol-version", "2025-06-18")
            .header("accept", "application/json, text/event-stream")
    };
    let note = json!({"jsonrpc":"2.0","method":"notifications/initialized"});
    let r = common(client.post(&server.url))
        .body(note.to_string())
        .send()
        .await
        .unwrap();
    assert!(r.status().is_success(), "{}", r.status());

    let list = json!({"jsonrpc":"2.0","id":2,"method":"tools/list"});
    let r = common(client.post(&server.url))
        .body(list.to_string())
        .send()
        .await
        .unwrap();
    let text = r.text().await.unwrap();
    assert!(text.contains("recall_memory"), "{text}");

    server.shutdown().await;
}

#[tokio::test]
async fn peer_outside_allowed_ips_is_forbidden() {
    let server = Server::start(|c| c.server.allowed_ips = vec!["10.0.0.0/8".into()]).await;
    let resp = server.post(initialize()).send().await.unwrap();
    assert_eq!(resp.status(), 403);
    server.shutdown().await;
}

#[tokio::test]
async fn peer_inside_allowed_ips_is_served() {
    // A single address and an IPv6 range are valid entries too.
    let server =
        Server::start(|c| c.server.allowed_ips = vec!["fd00::/8".into(), "127.0.0.1".into()]).await;
    assert_eq!(
        server.post(initialize()).send().await.unwrap().status(),
        200
    );
    server.shutdown().await;
}

#[tokio::test]
async fn token_is_required_when_set() {
    let server = Server::start(|c| c.server.token = Some("s3cret-token".into())).await;

    let none = server.post(initialize()).send().await.unwrap();
    assert_eq!(none.status(), 401);
    assert_eq!(none.headers()["www-authenticate"], "Bearer");

    for bad in [
        "Bearer wrong",
        "Bearer s3cret-token-and-more",
        "s3cret-token",
        "Basic s3cret-token",
    ] {
        let r = server
            .post(initialize())
            .header("authorization", bad)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 401, "{bad}");
    }

    let ok = server
        .post(initialize())
        .header("authorization", "Bearer s3cret-token")
        .send()
        .await
        .unwrap();
    assert_eq!(ok.status(), 200);

    // The scheme is case-insensitive.
    let ok = server
        .post(initialize())
        .header("authorization", "bearer s3cret-token")
        .send()
        .await
        .unwrap();
    assert_eq!(ok.status(), 200);
    server.shutdown().await;
}

#[tokio::test]
async fn ip_check_runs_before_the_token_check() {
    let server = Server::start(|c| {
        c.server.allowed_ips = vec!["10.0.0.0/8".into()];
        c.server.token = Some("t".into());
    })
    .await;
    let r = server
        .post(initialize())
        .header("authorization", "Bearer t")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 403);
    server.shutdown().await;
}

#[tokio::test]
async fn loopback_server_without_token_rejects_foreign_host_header() {
    let server = Server::start(|_| {}).await;
    let r = server
        .post(initialize())
        .header("host", "evil.example")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 403);
    server.shutdown().await;
}

#[test]
fn bad_allowed_ips_fail_validation() {
    let mut c = LociConfig::default();
    assert!(c.validate().is_ok());
    c.server.allowed_ips = vec!["not-an-ip".into()];
    assert!(c.validate().is_err());
    c.server.allowed_ips = vec!["10.0.0.0/33".into()];
    assert!(c.validate().is_err());
    c.server.allowed_ips = vec!["10.1.2.3".into(), "2001:db8::/32".into()];
    assert!(c.validate().is_ok());
    c.server.token = Some("  ".into());
    assert!(c.validate().is_err());
}

#[cfg(unix)]
#[test]
fn serve_exits_cleanly_on_sigterm() {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    let tmp = TempDir::new().unwrap();
    let port = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let mut child = Command::new(env!("CARGO_BIN_EXE_loci"))
        .args(["serve", "--transport", "http", "--port", &port.to_string()])
        .env("HOME", tmp.path())
        .env("LOCI_DB", tmp.path().join("memory.db"))
        .env_remove("LOCI_TOKEN")
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    // Wait until it listens.
    let mut lines = BufReader::new(child.stderr.take().unwrap()).lines();
    let started = Instant::now();
    loop {
        let line = lines.next().expect("server logged").unwrap();
        if line.contains("listening at") {
            break;
        }
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "no listen line"
        );
    }

    let kill = Command::new("kill")
        .args(["-TERM", &child.id().to_string()])
        .status()
        .unwrap();
    assert!(kill.success());

    let deadline = Instant::now() + Duration::from_secs(10);
    let status = loop {
        if let Some(s) = child.try_wait().unwrap() {
            break s;
        }
        assert!(Instant::now() < deadline, "server ignored SIGTERM");
        std::thread::sleep(Duration::from_millis(50));
    };
    assert!(status.success(), "{status:?}");
    let rest: String = lines.map_while(Result::ok).collect::<Vec<_>>().join("\n");
    assert!(rest.contains("received SIGTERM"), "{rest}");
}

#[tokio::test]
async fn with_a_token_any_host_header_is_accepted() {
    let server = Server::start(|c| c.server.token = Some("t".into())).await;
    let r = server
        .post(initialize())
        .header("host", "loci.internal:8080")
        .header("authorization", "Bearer t")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 200);
    server.shutdown().await;
}

#[test]
fn the_shipped_http_examples_load_and_validate() {
    for (file, check) in [
        ("examples/http/server.toml", "server"),
        ("examples/http/client.toml", "client"),
    ] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(file);
        let c = LociConfig::load_from(&path).unwrap_or_else(|e| panic!("{file}: {e:#}"));
        match check {
            "server" => {
                assert_eq!(c.server.transport, "http");
                assert_eq!(c.server.parsed_allowed_ips().unwrap().len(), 2);
            }
            _ => assert_eq!(
                c.server.remote.as_deref(),
                Some("http://loci.internal:8080")
            ),
        }
    }
}

#[test]
fn remote_must_be_an_http_url() {
    let mut c = LociConfig::default();
    c.server.remote = Some("loci.internal:8080".into());
    assert!(c.validate().is_err());
    c.server.remote = Some("https://loci.internal".into());
    assert!(c.validate().is_ok());
}

#[tokio::test]
async fn a_shared_server_tells_the_agent_to_pass_the_group() {
    let server = Server::start(|_| {}).await;
    let resp = server.post(initialize()).send().await.unwrap();
    let body = resp.text().await.unwrap();
    assert!(body.contains("pass group (the repo name)"), "{body}");
    assert!(!body.contains("default: the configured one"), "{body}");
    server.shutdown().await;
}
