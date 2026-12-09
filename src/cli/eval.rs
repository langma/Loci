//! CLI `eval` command: run evaluation fixtures and print their reports.

use anyhow::Result;
use std::path::PathBuf;

use crate::config::LociConfig;
use crate::eval::{HashEmbedder, format_report, load_fixture, run_fixture};

/// Run each fixture and print its report (text, or one JSON array with `json`).
/// `real_model` uses the configured ONNX model instead of the hashing embedder;
/// `min_similarity` overrides every fixture's relevance floor.
pub fn eval(
    config: &LociConfig,
    fixtures: &[PathBuf],
    real_model: bool,
    json: bool,
    min_similarity: Option<f64>,
) -> Result<()> {
    let real;
    let (embedder, name): (&dyn crate::embedding::EmbeddingProvider, &str) = if real_model {
        real = crate::embedding::create_provider(&config.embedding)?;
        (real.as_ref(), "real")
    } else {
        (&HashEmbedder, "fake")
    };
    let mut reports = Vec::new();
    for path in fixtures {
        let mut fixture = load_fixture(path)?;
        if min_similarity.is_some() {
            fixture.min_similarity = min_similarity;
        }
        reports.push(run_fixture(&fixture, embedder, name)?);
    }
    if json {
        println!("{}", serde_json::to_string_pretty(&reports)?);
    } else {
        for r in &reports {
            println!("{}", format_report(r));
        }
    }
    Ok(())
}
