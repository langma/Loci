//! `loci eval` removes its scratch directory, also when a fixture fails part-way.
//! A separate test binary with a single test, so no other eval run shares the pid.

use loci::eval::{Fixture, HashEmbedder, run_fixture};

fn scratch_dirs() -> Vec<String> {
    let prefix = format!("loci-eval-{}-", std::process::id());
    std::fs::read_dir(std::env::temp_dir())
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| n.starts_with(&prefix))
        .collect()
}

#[test]
fn scratch_dirs_are_removed_after_success_and_failure() {
    let ok: Fixture = serde_json::from_str(
        r#"{"name":"ok","steps":[
            {"op":"store","at":"2026-01-01T00:00:00Z","key":"a","type":"semantic","content":"synthetic fact"},
            {"op":"query","at":"2026-01-01T00:00:00Z","query":"synthetic","expect":[{"key":"a"}]}]}"#,
    )
    .unwrap();
    run_fixture(&ok, &HashEmbedder, "fake").unwrap();
    // Fails after the first store, once the scratch databases exist.
    let bad: Fixture = serde_json::from_str(
        r#"{"name":"bad","steps":[
            {"op":"store","at":"2026-01-01T00:00:00Z","key":"a","type":"semantic","content":"synthetic fact"},
            {"op":"forget","at":"2026-01-02T00:00:00Z","key":"missing"}]}"#,
    )
    .unwrap();
    assert!(run_fixture(&bad, &HashEmbedder, "fake").is_err());
    // Steps out of time order are rejected.
    let backwards: Fixture = serde_json::from_str(
        r#"{"name":"back","steps":[
            {"op":"store","at":"2026-01-02T00:00:00Z","key":"a","type":"semantic","content":"x"},
            {"op":"store","at":"2026-01-01T00:00:00Z","key":"b","type":"semantic","content":"y"}]}"#,
    )
    .unwrap();
    let err = run_fixture(&backwards, &HashEmbedder, "fake")
        .unwrap_err()
        .to_string();
    assert!(err.contains("time order"), "{err}");
    assert_eq!(scratch_dirs(), Vec::<String>::new());
}
