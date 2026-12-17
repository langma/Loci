//! Plan step 7 (part a): evidence fields on results, caller-metadata validation, and
//! lexical mode that works without the embedding model (library, CLI and a real MCP
//! session over stdio). All content is synthetic.

mod helpers;

use helpers::{test_db, test_embedding};
use loci::config::LociConfig;
use loci::embedding::EmbeddingProvider;
use loci::memory::forget::forget_memory;
use loci::memory::search::{
    RetrievalMode, SearchConfig, SearchFilter, recall_by_ids, recall_by_query,
    recall_summary_by_query, to_summary,
};
use loci::memory::store::{NewMemory, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use loci::tools::LociTools;
use loci::tools::store_memory::StoreMemoryParams;
use rmcp::handler::server::wrapper::Parameters;
use rusqlite::Connection;
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

fn put(conn: &mut Connection, content: &str, seed: u8, meta: Option<Value>) -> String {
    let new = NewMemory::new(
        content,
        MemoryType::Semantic,
        Scope::Global,
        Some("default"),
        1.0,
        meta.as_ref(),
    );
    store_new_memory(conn, &new, &test_embedding(seed), None)
        .unwrap()
        .id
}

fn filter() -> SearchFilter {
    SearchFilter {
        memory_type: None,
        scope: None,
        group: "default".into(),
        min_confidence: 0.0,
        include_superseded: true,
        expand_relations: false,
        meta: Default::default(),
        visibility: None,
        about: None,
    }
}

fn lexical() -> SearchConfig {
    SearchConfig {
        mode: RetrievalMode::Lexical,
        max_results: 10,
        token_budget: 100_000,
        ..SearchConfig::default()
    }
}

#[test]
fn results_carry_state_created_at_and_source_in_every_form() {
    let mut conn = test_db();
    let with_source = put(
        &mut conn,
        "synthetic zebra fact",
        1,
        Some(json!({"source": "src/zebra.rs:10"})),
    );
    let old = put(&mut conn, "synthetic zebra old", 2, None);
    conn.execute(
        "UPDATE memories SET superseded_by = ?1 WHERE id = ?2",
        [&with_source, &old],
    )
    .unwrap();
    let gone = put(&mut conn, "synthetic zebra gone", 3, None);
    forget_memory(&mut conn, &gone, None, false).unwrap();

    let full = recall_by_query(&conn, &[], "zebra", &filter(), &lexical()).unwrap();
    let summary = recall_summary_by_query(&conn, &[], "zebra", &filter(), &lexical()).unwrap();
    for json in [
        serde_json::to_value(&full).unwrap(),
        serde_json::to_value(&summary).unwrap(),
    ] {
        let rows = json["results"].as_array().unwrap();
        assert_eq!(rows.len(), 2, "forgotten never comes back from a query");
        let row = |id: &str| rows.iter().find(|r| r["id"] == id).unwrap().clone();
        assert_eq!(row(&with_source)["state"], "active");
        assert_eq!(row(&with_source)["source"], "src/zebra.rs:10");
        assert_eq!(row(&old)["state"], "superseded");
        assert!(row(&old).get("source").is_none());
        assert!(row(&old)["created_at"].is_string());
    }
    // Hydration by ID is the only place `forgotten` appears.
    let ids = recall_by_ids(
        &conn,
        std::slice::from_ref(&gone),
        "default",
        &SearchConfig::default(),
    )
    .unwrap();
    assert_eq!(ids.results[0].state, "forgotten");
    assert_eq!(to_summary(&ids).results[0].state, "forgotten");
}

#[test]
fn lexical_needs_no_embedding_and_hybrid_never_silently_becomes_lexical() {
    let mut conn = test_db();
    let id = put(&mut conn, "error code E4096 in path src/vec.rs", 1, None);
    put(&mut conn, "synthetic unrelated", 2, None);
    let cfg = SearchConfig {
        explain: true,
        ..lexical()
    };
    let r = recall_by_query(&conn, &[], "E4096", &filter(), &cfg).unwrap();
    assert_eq!(r.results.len(), 1);
    assert_eq!(r.results[0].id, id);
    let e = r.results[0].explain.as_ref().unwrap();
    assert!(e.vector_rank.is_none() && e.fts_rank == Some(1));
    // Hybrid without an embedding is an error, not a lexical search.
    let err = recall_by_query(&conn, &[], "E4096", &filter(), &SearchConfig::default())
        .unwrap_err()
        .to_string();
    assert!(err.contains("embedding"), "{err}");
}

struct Embed;
impl EmbeddingProvider for Embed {
    fn embed(&self, _: &str) -> anyhow::Result<Vec<f32>> {
        Ok(test_embedding(9))
    }
}

fn store_params(metadata: Value) -> StoreMemoryParams {
    StoreMemoryParams {
        keep_history: None,
        content: "synthetic fact with metadata".into(),
        r#type: "semantic".into(),
        group: None,
        scope: None,
        confidence: None,
        metadata: Some(metadata),
        supersedes: None,
        about: None,
    }
}

#[tokio::test]
async fn the_store_tool_validates_locally_authored_metadata() {
    let tools = LociTools::new(
        Arc::new(Mutex::new(test_db())),
        Arc::new(Embed),
        Arc::new(LociConfig::default()),
    );
    // Assembled at runtime so secret scanners don't flag this file.
    let leaked = format!("https://deploy:{}@example.com/repo", "hunter2");
    for (bad, needle) in [
        (json!({"source": leaked}), "credential"),
        (json!({"source": "x".repeat(513)}), "512"),
        (json!({"event_at": "yesterday"}), "ISO 8601"),
        (json!({"tags": "a,b"}), "array of strings"),
    ] {
        let err = tools
            .store_memory(Parameters(store_params(bad)))
            .await
            .unwrap_err();
        assert!(err.contains(needle), "{err}");
    }
    let ok = tools
        .store_memory(Parameters(store_params(json!({
            "source": "PROJ-123",
            "event_at": "2026-03-01",
            "tags": ["deploy"],
            "aliases": ["the deploy"]
        }))))
        .await;
    assert!(ok.is_ok(), "{ok:?}");
}

#[test]
fn legacy_remote_puts_with_odd_metadata_shapes_still_apply() {
    let dir = tempfile::tempdir().unwrap();
    let (mut a, mut b) = (test_db(), test_db());
    // Written through the library, which (like old versions) does not validate.
    let id = put(
        &mut a,
        "synthetic zebra legacy",
        1,
        Some(json!({"source": 5, "tags": "not-an-array", "event_at": "someday"})),
    );
    let mut embed = |_: &str| -> anyhow::Result<Vec<f32>> { Ok(test_embedding(1)) };
    loci::sync::run_sync(&mut a, dir.path(), &mut embed).unwrap();
    loci::sync::run_sync(&mut b, dir.path(), &mut embed).unwrap();
    let r = recall_by_query(&b, &[], "zebra", &filter(), &lexical()).unwrap();
    assert_eq!(r.results.len(), 1);
    assert_eq!(r.results[0].id, id);
    assert_eq!(
        r.results[0].source, None,
        "a non-string source is simply not used"
    );
}

/// A home directory with a database holding one memory and no model files.
fn home_without_model() -> (tempfile::TempDir, std::path::PathBuf) {
    let home = tempfile::tempdir().unwrap();
    let db = home.path().join("memory.db");
    let mut conn = loci::db::open_database(&db).unwrap();
    put(&mut conn, "synthetic zebra lexical target", 1, None);
    (home, db)
}

fn loci(home: &std::path::Path, db: &std::path::Path) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_loci"));
    c.env("HOME", home)
        .env("LOCI_DB", db)
        .env("LOCI_LOG_LEVEL", "warn")
        .env_remove("LOCI_GROUP");
    c
}

#[test]
fn cli_lexical_search_works_without_the_model() {
    let (home, db) = home_without_model();
    let out = loci(home.path(), &db)
        .args(["search", "--mode", "lexical", "zebra"])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        stdout.contains("synthetic zebra lexical target"),
        "{stdout}"
    );
    // Hybrid fails explicitly.
    let out = loci(home.path(), &db)
        .args(["search", "zebra"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("model unavailable"));
}

#[test]
fn a_real_mcp_session_serves_lexical_recall_without_the_model() {
    let (home, db) = home_without_model();
    let mut child = loci(home.path(), &db)
        .args(["serve", "--transport", "stdio"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel::<Value>();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if let Ok(v) = serde_json::from_str::<Value>(&line) {
                let _ = tx.send(v);
            }
        }
    });
    let mut send = |v: Value| writeln!(stdin, "{v}").unwrap();
    let wait = |id: i64| -> Value {
        loop {
            let v = rx
                .recv_timeout(std::time::Duration::from_secs(20))
                .expect("server response");
            if v["id"] == id {
                return v;
            }
        }
    };
    send(
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-03-26", "capabilities": {},
        "clientInfo": {"name": "loci-test", "version": "0"}}}),
    );
    let init = wait(1);
    assert!(init["result"].is_object());
    // The server names itself, not the MCP SDK it is built on.
    assert_eq!(init["result"]["serverInfo"]["name"], "loci");
    assert_eq!(
        init["result"]["instructions"],
        loci::tools::instructions(false),
        "the workflow guide is sent at connect time"
    );
    assert_eq!(
        init["result"]["serverInfo"]["version"],
        env!("CARGO_PKG_VERSION")
    );
    send(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
    send(
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
        "name": "recall_memory", "arguments": {"query": "zebra", "mode": "lexical"}}}),
    );
    let recall = wait(2).to_string();
    assert!(
        recall.contains("synthetic zebra lexical target"),
        "{recall}"
    );
    send(
        json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
        "name": "store_memory", "arguments": {"content": "synthetic new", "type": "semantic"}}}),
    );
    let store = wait(3).to_string();
    assert!(store.contains("model unavailable"), "{store}");
    send(
        json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
        "name": "recall_memory", "arguments": {"query": "zebra"}}}),
    );
    let hybrid = wait(4).to_string();
    assert!(hybrid.contains("model unavailable"), "{hybrid}");
    let _ = child.kill();
    let _ = child.wait();
}

#[test]
fn import_accepts_odd_legacy_metadata_shapes() {
    let mut a = test_db();
    let id = put(
        &mut a,
        "synthetic zebra imported",
        1,
        Some(json!({"source": 5, "tags": "x", "aliases": [1, 2], "event_at": "someday"})),
    );
    let data = loci::cli::export::collect_export(&a).unwrap();
    let mut b = test_db();
    loci::cli::import::import_data(&mut b, &data, &mut |_| Ok(test_embedding(1))).unwrap();
    let r = recall_by_query(&b, &[], "zebra", &filter(), &lexical()).unwrap();
    assert_eq!(r.results.len(), 1);
    assert_eq!(r.results[0].id, id);
    assert_eq!(r.results[0].source, None);
}

#[tokio::test]
async fn an_invalid_mode_is_rejected_in_either_mode() {
    let tools = LociTools::new(
        Arc::new(Mutex::new(test_db())),
        Arc::new(Embed),
        Arc::new(LociConfig::default()),
    );
    for ids in [None, Some(vec!["x".to_string()])] {
        let p = loci::tools::recall_memory::RecallMemoryParams {
            about: None,
            query: ids.is_none().then(|| "zebra".to_string()),
            ids,
            r#type: None,
            scope: None,
            group: None,
            max_results: None,
            summary_only: None,
            token_budget: None,
            min_confidence: None,
            include_superseded: None,
            expand_relations: None,
            track_access: None,
            explain: None,
            mode: Some("bogus".into()),
            min_similarity: None,
            filters: Default::default(),
        };
        let err = tools.recall_memory(Parameters(p)).await.unwrap_err();
        assert!(err.contains("invalid mode"), "{err}");
    }
}

#[test]
fn the_server_instructions_only_name_real_tools_and_stay_short() {
    for shared in [false, true] {
        instructions_are_sound(&loci::tools::instructions(shared));
    }
    // Only a shared server tells the agent to pass the group; stdio never sees it.
    let own = loci::tools::instructions(false);
    let shared = loci::tools::instructions(true);
    assert!(!own.contains("repo name") && own.contains("default: the configured one"));
    assert!(shared.contains("pass group (the repo name)") && !shared.contains("{{"));
    assert!(!own.contains("{{"));
}

fn instructions_are_sound(text: &str) {
    let tools = loci::tools::LociTools::tool_names();
    // Every snake_case word ending in a known tool suffix must be a real tool.
    for word in text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
        let toolish = word.contains('_')
            && [
                "memory", "memories", "relation", "context", "stats", "inspect",
            ]
            .iter()
            .any(|s| word.ends_with(s));
        if toolish {
            assert!(tools.contains(&word.to_string()), "unknown tool {word:?}");
        }
    }
    for t in [
        "recall_memory",
        "store_memory",
        "memory_context",
        "store_relation",
    ] {
        assert!(text.contains(t), "instructions mention {t}");
    }
    assert!(text.len() <= 2000, "{} chars", text.len());
}
