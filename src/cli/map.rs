//! `loci map seed`: catalog rows from source snapshot files.

use anyhow::{Context, Result};

use crate::config::LociConfig;

/// Seed from `files` in one transaction and print the JSON report.
/// Parse snapshot files, at most 16 MiB each and 64 MiB together, counting the bytes
/// actually read.
pub fn read_snapshots(files: &[std::path::PathBuf]) -> Result<Vec<crate::memory::seed::Snapshot>> {
    const MAX_FILE: u64 = 16 << 20;
    const MAX_TOTAL: u64 = 64 << 20;
    let mut snaps = Vec::new();
    let mut left = MAX_TOTAL;
    for f in files {
        // Count the bytes actually read: a pipe or a growing file has no useful size.
        use std::io::Read;
        let cap = MAX_FILE.min(left);
        let mut text = String::new();
        std::fs::File::open(f)
            .with_context(|| format!("reading {}", f.display()))?
            .take(cap + 1)
            .read_to_string(&mut text)
            .with_context(|| format!("reading {}", f.display()))?;
        if text.len() as u64 > cap {
            anyhow::bail!(
                "{}: snapshots are limited to 16 MiB each and 64 MiB together",
                f.display()
            );
        }
        left -= text.len() as u64;
        snaps.push(
            serde_json::from_str::<crate::memory::seed::Snapshot>(&text)
                .with_context(|| format!("parsing {}", f.display()))?,
        );
    }
    Ok(snaps)
}

pub fn seed(config: &LociConfig, files: &[std::path::PathBuf], dry_run: bool) -> Result<()> {
    let snaps = read_snapshots(files)?;
    let provider = crate::embedding::create_provider(&config.embedding)
        .context("failed to create embedding provider")?;
    let embed = |s: &str| provider.embed(s);
    let mut conn = crate::db::open_database(config.resolved_db_path())?;
    let today = crate::clock::now().format("%Y-%m-%d").to_string();
    let report = crate::memory::seed::seed(
        &mut conn,
        &snaps,
        &embed,
        &config.storage.isolated_groups,
        &today,
        dry_run,
    )?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
