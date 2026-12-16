//! Plan step 6 (part 2): `loci eval` on the bundled fixtures reproduces the checked-in
//! baseline (deterministic fields only; latency is never compared). Regenerate with
//! `UPDATE_EVAL_BASELINE=1 cargo test --test eval_test`.

use loci::eval::{HashEmbedder, Report, load_fixture, run_fixture};
use std::path::Path;

const FIXTURES: [&str; 7] = [
    "coding_agent",
    "temporal",
    "push_noise",
    "push_fused",
    "context_map",
    "catalog",
    "duplicates",
];

fn dir() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/eval"))
}

fn run(name: &str) -> Report {
    let f = load_fixture(&dir().join(format!("{name}.json"))).unwrap();
    run_fixture(&f, &HashEmbedder, "fake").unwrap()
}

/// Compare JSON values, numbers within a small tolerance.
fn close(a: &serde_json::Value, b: &serde_json::Value) -> bool {
    use serde_json::Value::*;
    match (a, b) {
        (Number(x), Number(y)) => (x.as_f64().unwrap() - y.as_f64().unwrap()).abs() < 1e-9,
        (Array(x), Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(a, b)| close(a, b)),
        (Object(x), Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| close(v, w)))
        }
        _ => a == b,
    }
}

#[test]
fn bundled_fixtures_match_the_baseline() {
    let path = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/eval_baseline.json"
    ));
    let got: serde_json::Value = FIXTURES
        .iter()
        .map(|n| run(n).deterministic())
        .collect::<Vec<_>>()
        .into();
    if std::env::var_os("UPDATE_EVAL_BASELINE").is_some() {
        std::fs::write(path, serde_json::to_string_pretty(&got).unwrap() + "\n").unwrap();
    }
    let want: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert!(
        close(&got, &want),
        "eval drifted from {}; if intended, rerun with UPDATE_EVAL_BASELINE=1\n{}",
        path.display(),
        serde_json::to_string_pretty(&got).unwrap()
    );
}

#[test]
fn runs_are_reproducible() {
    for n in FIXTURES {
        assert_eq!(run(n).deterministic(), run(n).deterministic(), "{n}");
    }
}

#[test]
fn a_malformed_fixture_is_rejected_with_context() {
    let tmp = std::env::temp_dir().join(format!("loci-eval-bad-{}.json", std::process::id()));
    std::fs::write(
        &tmp,
        r#"{"name":"x","steps":[{"op":"query","at":"2026-01-01T00:00:00Z","query":"q","expect":[{"key":"nope"}]}]}"#,
    )
    .unwrap();
    let f = load_fixture(&tmp).unwrap();
    let err = run_fixture(&f, &HashEmbedder, "fake")
        .unwrap_err()
        .to_string();
    assert!(err.contains("nope"), "{err}");
    std::fs::write(&tmp, r#"{"name":"x","steps":[{"op":"teleport"}]}"#).unwrap();
    assert!(load_fixture(&tmp).is_err());
    let _ = std::fs::remove_file(&tmp);
}
