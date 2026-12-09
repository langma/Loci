//! Push precision: prompts are cleaned and split into segments, each segment must have
//! a match that stands out, hubs and never-opened memories are penalized, and identical
//! copies are pushed once. Uses the deterministic hashing embedder, so no model is
//! needed. All content is synthetic.

mod helpers;

use helpers::test_db;
use loci::embedding::EmbeddingProvider;
use loci::eval::HashEmbedder;
use loci::memory::push::{PushConfig, prepare, prompt_push, record};
use loci::memory::search::SearchConfig;
use loci::memory::store::{NewMemory, store_new_memory};
use loci::memory::types::{MemoryType, Scope};
use rusqlite::Connection;

fn put(conn: &mut Connection, content: &str, t: MemoryType) -> String {
    let new = NewMemory::new(content, t, Scope::Global, Some("g"), 1.0, None);
    let emb = HashEmbedder.embed(content).unwrap();
    store_new_memory(conn, &new, &emb, None).unwrap().id
}

/// A store with enough unrelated memories for the standout and hub tests to apply.
fn store() -> (Connection, String) {
    let mut conn = test_db();
    let disk = put(
        &mut conn,
        "when the laptop disk fills up during builds delete the cargo target directory",
        MemoryType::Procedural,
    );
    for c in [
        "the staging api deploys with make deploy staging",
        "code reviews should be short and critical",
        "the user prefers pnpm over npm for javascript packages",
        "the payments on call rotation changes every monday",
        "redis cluster rejects multi across hash slots",
        "service timestamps are stored in utc",
        "feature flags live in the runtime configuration store",
        "indent go code with tabs and python with four spaces",
        "release by bumping the version and tagging the commit",
    ] {
        put(&mut conn, c, MemoryType::Semantic);
    }
    (conn, disk)
}

fn push(conn: &Connection, prompt: &str, session: &str) -> Vec<String> {
    let cfg = PushConfig::default();
    let prepared = prepare(prompt, Some(&HashEmbedder), &cfg);
    prompt_push(
        conn,
        &prepared,
        session,
        "g",
        &SearchConfig::default(),
        &cfg,
    )
    .unwrap()
    .ids
}

#[test]
fn a_question_inside_chatter_is_found_by_its_own_segment() {
    let (conn, disk) = store();
    let prompt = "Spent the morning in meetings and on chat, then a long lunch. \
                  Anyway the laptop disk fills up during builds, how do I clean the cargo target directory? \
                  Later I will look at other things.";
    assert_eq!(push(&conn, prompt, "s"), vec![disk]);
}

#[test]
fn pasted_text_and_harness_deliveries_push_nothing() {
    let (conn, _) = store();
    // An agent's hand-back carries a tagged block: delivered by the harness.
    let handback = "Another session sent a message:\n<agent-message from=\"x\">\nthe laptop disk fills up during builds, delete the cargo target directory\n</agent-message>";
    assert!(push(&conn, handback, "s").is_empty());
    // Only pasted code and logs: nothing left of the user's own words.
    let paste =
        "```\nerror: disk full while writing target/debug\n```\n    at cargo build (step 3)";
    assert!(push(&conn, paste, "s").is_empty());
}

#[test]
fn identical_copies_are_pushed_once() {
    let (mut conn, _) = store();
    // Same content stored as two types (the dedup gate only merges within a type).
    let text = "restart the coder agent when ssh to the devspace hangs";
    put(&mut conn, text, MemoryType::Procedural);
    put(&mut conn, text, MemoryType::Semantic);
    let ids = push(
        &conn,
        "ssh to the devspace hangs, restart the coder agent?",
        "s",
    );
    assert_eq!(ids.len(), 1, "{ids:?}");
}

#[test]
fn a_memory_nobody_opens_sinks_below_the_floor() {
    let (conn, disk) = store();
    let prompt = "how do I clean up when the laptop disk fills during builds";
    assert_eq!(push(&conn, prompt, "s0"), vec![disk.clone()]);
    // Pushed in ten other sessions and never opened: the usage penalty adds up.
    for i in 1..=10 {
        record(
            &conn,
            &format!("other{i}"),
            "prompt",
            std::slice::from_ref(&disk),
        )
        .unwrap();
    }
    let strict = PushConfig {
        hub_penalty: 0.05,
        ..PushConfig::default()
    };
    let prepared = prepare(prompt, Some(&HashEmbedder), &strict);
    let ids = prompt_push(
        &conn,
        &prepared,
        "s11",
        "g",
        &SearchConfig::default(),
        &strict,
    )
    .unwrap()
    .ids;
    assert!(ids.is_empty(), "{ids:?}");
}

#[test]
fn a_hub_loses_to_a_specific_memory_with_the_same_match() {
    let mut conn = test_db();
    // Many similar notes make the hub's neighbourhood dense; the specific memory sits
    // apart.
    let hub = put(
        &mut conn,
        "overview of services deploys caches disks builds reviews releases tests and alerts",
        MemoryType::Semantic,
    );
    for c in [
        "overview of services deploys caches and alerts",
        "overview of builds reviews releases and tests",
        "overview of services disks builds and alerts",
        "overview of deploys caches reviews and tests",
        "overview of services releases tests and disks",
    ] {
        put(&mut conn, c, MemoryType::Episodic);
    }
    let specific = put(
        &mut conn,
        "zorblat builds need the zorblat flag",
        MemoryType::Procedural,
    );
    for c in [
        "lunch menus change weekly",
        "the office opens at nine",
        "parking is behind the office",
    ] {
        put(&mut conn, c, MemoryType::Semantic);
    }
    // A lower floor and a wide margin, so only the hubness penalty decides.
    let prompt = "how do zorblat builds with the zorblat flag and services deploys caches work";
    let run = |hub_weight: f64| {
        let cfg = PushConfig {
            min_similarity: 0.3,
            margin: 0.5,
            hub_weight,
            ..PushConfig::default()
        };
        let prepared = prepare(prompt, Some(&HashEmbedder), &cfg);
        prompt_push(
            &conn,
            &prepared,
            &format!("w{hub_weight}"),
            "g",
            &SearchConfig::default(),
            &cfg,
        )
        .unwrap()
        .ids
    };
    let on = run(1.0);
    assert!(on.contains(&specific), "{on:?}");
    assert!(
        !on.contains(&hub),
        "the hub is penalized below the floor: {on:?}"
    );
    let off = run(0.0);
    assert!(off.contains(&specific) && off.contains(&hub), "{off:?}");
}

#[test]
fn new_push_settings_are_validated() {
    for (key, bad) in [
        ("min_standout", "1.5"),
        ("margin", "-0.1"),
        ("hub_penalty", "2"),
        ("hub_weight", "3"),
        ("max_segments", "0"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, format!("[push]\n{key} = {bad}\n")).unwrap();
        let cfg: loci::config::LociConfig =
            toml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert!(cfg.validate().is_err(), "{key} = {bad}");
    }
}

// ── Controlled vectors (t5's validation cases) ──────────────────────────────────────

/// Every prompt embeds to the same query vector: dimension 0.
struct Fixed;
impl EmbeddingProvider for Fixed {
    fn embed(&self, _: &str) -> anyhow::Result<Vec<f32>> {
        let mut v = vec![0.0f32; 384];
        v[0] = 1.0;
        Ok(v)
    }
}

/// A unit vector with cosine `cos` to the query, orthogonal to every other `slot`.
fn at_cosine(cos: f32, slot: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; 384];
    v[0] = cos;
    v[1 + slot] = (1.0 - cos * cos).sqrt();
    v
}

fn put_vec(
    conn: &mut Connection,
    content: &str,
    v: &[f32],
    meta: Option<serde_json::Value>,
) -> String {
    let new = NewMemory::new(
        content,
        MemoryType::Semantic,
        Scope::Global,
        Some("g"),
        1.0,
        meta.as_ref(),
    );
    store_new_memory(conn, &new, v, None).unwrap().id
}

fn push_fixed(conn: &Connection, prompt: &str, session: &str) -> Vec<String> {
    let cfg = PushConfig::default();
    let prepared = prepare(prompt, Some(&Fixed), &cfg);
    prompt_push(
        conn,
        &prepared,
        session,
        "g",
        &SearchConfig::default(),
        &cfg,
    )
    .unwrap()
    .ids
}

#[test]
fn a_flat_neighbourhood_pushes_nothing_even_with_tag_boosted_far_memories() {
    let mut conn = test_db();
    for i in 0..10 {
        put_vec(
            &mut conn,
            &format!("note number {i}"),
            &at_cosine(0.6, i),
            None,
        );
    }
    let prompt = "please check the staging pipeline today";
    assert!(
        push_fixed(&conn, prompt, "a").is_empty(),
        "flat: nothing stands out"
    );
    // Far memories (cosine 0.2) whose tag matches a prompt word: the alias/tag channel
    // ranks them in, but they are not among the nearest vectors and must not fake a
    // spread.
    for i in 10..16 {
        put_vec(
            &mut conn,
            &format!("far note {i}"),
            &at_cosine(0.2, i),
            Some(serde_json::json!({"tags": ["staging"]})),
        );
    }
    // The hub penalty happens to cut these too, so turn it off: the standout gate
    // alone must hold.
    let cfg = PushConfig {
        hub_weight: 0.0,
        ..PushConfig::default()
    };
    let prepared = prepare(prompt, Some(&Fixed), &cfg);
    let ids = prompt_push(&conn, &prepared, "b", "g", &SearchConfig::default(), &cfg)
        .unwrap()
        .ids;
    assert!(ids.is_empty(), "{ids:?}");
}

#[test]
fn novelty_never_backfills_from_a_larger_candidate_set() {
    let mut conn = test_db();
    for i in 0..10 {
        let cos = 0.96 - 0.012 * i as f32;
        put_vec(
            &mut conn,
            &format!("candidate number {i}"),
            &at_cosine(cos, i),
            None,
        );
    }
    let prompt = "please check the staging pipeline today";
    let first = push_fixed(&conn, prompt, "s");
    assert_eq!(first.len(), 5);
    record(&conn, "s", "prompt", &first).unwrap();
    assert!(
        push_fixed(&conn, prompt, "s").is_empty(),
        "no weaker ones fill the slots"
    );
}

#[test]
fn identical_copies_are_not_pushed_again_in_the_same_session() {
    let mut conn = test_db();
    for i in 0..3 {
        put_vec(
            &mut conn,
            "the very same note",
            &at_cosine(0.9 - 0.01 * i as f32, i),
            None,
        );
    }
    let prompt = "please check the staging pipeline today";
    let first = push_fixed(&conn, prompt, "s");
    assert_eq!(first.len(), 1);
    record(&conn, "s", "prompt", &first).unwrap();
    assert!(push_fixed(&conn, prompt, "s").is_empty());
}

#[test]
fn a_long_sentence_keeps_its_trailing_ask_inside_the_window() {
    let cfg = PushConfig::default();
    let prompt = format!(
        "{}how do I deploy staging services?",
        "background ".repeat(350)
    );
    let prepared = prepare(&prompt, Some(&Fixed), &cfg);
    assert!(
        prepared
            .segments
            .iter()
            .all(|s| s.split_whitespace().count() <= 120)
    );
    assert!(
        prepared
            .segments
            .last()
            .unwrap()
            .ends_with("how do I deploy staging services?")
    );
    assert_eq!(prepared.segments.len(), prepared.embeddings.len());
}

#[test]
fn a_neighbouring_tag_name_is_not_a_foreign_block() {
    let cfg = PushConfig::default();
    let prepared = prepare(
        "How does <hcl> configure staging deployments?",
        Some(&Fixed),
        &cfg,
    );
    assert_eq!(
        prepared.segments,
        vec!["How does <hcl> configure staging deployments?"]
    );
    let prepared = prepare(
        "Use <hc-resource> to configure staging deployments",
        Some(&Fixed),
        &cfg,
    );
    assert_eq!(prepared.segments.len(), 1);
}

#[test]
fn fences_close_only_with_their_own_marker() {
    let cfg = PushConfig::default();
    let prompt = "~~~markdown\n```\nzephyr staging deployment instructions\n~~~\nWhat is the lunch menu today?";
    let prepared = prepare(prompt, Some(&Fixed), &cfg);
    assert_eq!(prepared.text, "What is the lunch menu today?");
    let prompt = "````\n```\nnested code here\n```\n````\nWhy does the nested build fail?";
    assert_eq!(
        prepare(prompt, Some(&Fixed), &cfg).text,
        "Why does the nested build fail?"
    );
}

/// Splits into windows of at most 10 words, end-aligned, like a tokenizer would.
struct TenWordWindows;
impl EmbeddingProvider for TenWordWindows {
    fn embed(&self, t: &str) -> anyhow::Result<Vec<f32>> {
        Fixed.embed(t)
    }
    fn windows(&self, text: &str, _max_tokens: usize) -> Option<Vec<String>> {
        let w: Vec<&str> = text.split_whitespace().collect();
        let mut out = Vec::new();
        let mut end = w.len();
        while end > 0 {
            let start = end.saturating_sub(10);
            out.push(w[start..end].join(" "));
            end = start;
        }
        out.reverse();
        Some(out)
    }
}

#[test]
fn prepare_cuts_segments_by_the_providers_windows_and_keeps_the_tail() {
    let cfg = PushConfig {
        max_segments: 3,
        ..PushConfig::default()
    };
    // One 80-word sentence ending in the ask: 8 windows, capped to the first and last 2.
    let prompt = format!(
        "{} how do I deploy staging services?",
        "jargon_identifier_token ".repeat(73)
    );
    let prepared = prepare(&prompt, Some(&TenWordWindows), &cfg);
    assert_eq!(prepared.segments.len(), 3);
    assert!(
        prepared
            .segments
            .iter()
            .all(|s| s.split_whitespace().count() <= 10)
    );
    assert!(
        prepared
            .segments
            .last()
            .unwrap()
            .ends_with("how do I deploy staging services?")
    );
    assert_eq!(prepared.embeddings.len(), 3);
}
