//! CLI `search` command — interactive hybrid search from the terminal.

use anyhow::Result;
use std::sync::Arc;

use crate::config::LociConfig;
use crate::memory::search::{RecallResponse, RetrievalMode, SearchFilter};

/// Run an interactive search from the terminal. `explain` prints ranking diagnostics
/// and cut reasons and never touches access stats; `track_access = false` alone makes
/// the read change no row.
pub async fn search(
    config: &LociConfig,
    query: &str,
    explain: bool,
    track_access: bool,
    mode: RetrievalMode,
) -> Result<()> {
    let db_path = config.resolved_db_path();
    let conn = crate::db::open_database(&db_path)?;

    // Only hybrid search needs the embedding model; lexical works without it.
    let query_embedding = match mode {
        RetrievalMode::Lexical => Vec::new(),
        RetrievalMode::Hybrid => {
            let provider: Arc<dyn crate::embedding::EmbeddingProvider> = Arc::new(
                crate::embedding::LazyProvider::new(config.embedding.clone()),
            );
            let query_text = query.to_string();
            tokio::task::spawn_blocking(move || provider.embed(&query_text)).await??
        }
    };

    let filter = SearchFilter {
        memory_type: None,
        scope: None,
        group: config.storage.default_group.clone(),
        min_confidence: 0.1,
        include_superseded: false,
        expand_relations: false,
        meta: Default::default(),
        visibility: Some(config.visibility(&config.storage.default_group)),
        about: None,
    };

    let mut search_config = config.search_config(
        config.retrieval.default_max_results,
        config.retrieval.recall_token_budget,
    );
    search_config.track_access = track_access;
    search_config.explain = explain;
    search_config.mode = mode;

    let response = crate::memory::search::recall_by_query(
        &conn,
        &query_embedding,
        query,
        &filter,
        &search_config,
    )?;
    print!("{}", format_results(&response));
    Ok(())
}

/// Render search results (and explain output, when present) as plain text.
pub fn format_results(response: &RecallResponse) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    if response.results.is_empty() {
        let _ = writeln!(out, "No results found.");
    } else {
        let _ = writeln!(
            out,
            "Found {} result(s) (token estimate: ~{})\n",
            response.total_matched, response.token_estimate
        );
    }
    for (i, result) in response.results.iter().enumerate() {
        let preview = crate::memory::search::truncate_preview(&result.content, 120);
        let _ = writeln!(
            out,
            "  {}. [{}] {} (confidence: {:.2}, score: {:.4})",
            i + 1,
            result.memory_type,
            result.id,
            result.confidence,
            result.score,
        );
        let _ = writeln!(out, "     {preview}");
        if let Some(e) = &result.explain {
            let rank = |r: Option<usize>| r.map_or("-".to_string(), |r| r.to_string());
            let _ = writeln!(
                out,
                "     explain: vector rank {} (distance {}), keyword rank {}, rrf {}, effective {:.4}, score {:.6}",
                rank(e.vector_rank),
                e.vector_distance
                    .map_or("-".to_string(), |d| format!("{d:.4}")),
                rank(e.fts_rank),
                e.rrf.map_or("-".to_string(), |r| format!("{r:.6}")),
                e.effective_confidence,
                e.score,
            );
        }
        let _ = writeln!(out);
    }
    if let Some(x) = &response.explain {
        let _ = writeln!(out, "Not returned: {} candidate(s)", x.excluded.len());
        for c in &x.excluded {
            let _ = writeln!(out, "  {}  {}", c.id, c.reason);
        }
        if x.hidden_candidates > 0 {
            let _ = writeln!(
                out,
                "  {} candidate(s) outside your group (not shown)",
                x.hidden_candidates
            );
        }
    }
    out
}
