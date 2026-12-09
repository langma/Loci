//! ONNX Runtime allows one environment per process. A model load that fails after the
//! environment exists (a corrupt `model.onnx`) must leave later attempts free to retry
//! the load, not fail on building a second environment. Needs no real model: the
//! files are synthetic junk.

use loci::config::EmbeddingConfig;
use loci::embedding::EmbeddingProvider;
use loci::embedding::LazyProvider;
use loci::embedding::local::LocalEmbeddingProvider;

fn junk_model_dir() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("model.onnx"), b"not an onnx model").unwrap();
    std::fs::write(dir.path().join("tokenizer.json"), b"{}").unwrap();
    dir
}

fn config(dir: &tempfile::TempDir) -> EmbeddingConfig {
    EmbeddingConfig {
        provider: "local".into(),
        model: "all-MiniLM-L6-v2".into(),
        cache_dir: dir.path().to_string_lossy().into_owned(),
    }
}

#[test]
fn a_failed_load_can_be_retried_in_the_same_process() {
    let dir = junk_model_dir();
    for attempt in 0..3 {
        let err = match LocalEmbeddingProvider::new(&config(&dir)) {
            Ok(_) => panic!("junk model loaded"),
            Err(e) => format!("{e:#}"),
        };
        assert!(
            err.contains("failed to load ONNX model"),
            "attempt {attempt}: {err}"
        );
        assert!(!err.contains("environment"), "attempt {attempt}: {err}");
    }
    // The lazy provider (what the server uses) retries the same way.
    let lazy = LazyProvider::new(config(&dir));
    for attempt in 0..2 {
        let err = format!("{:#}", lazy.embed("x").unwrap_err());
        assert!(
            err.contains("failed to load ONNX model"),
            "attempt {attempt}: {err}"
        );
    }
}
