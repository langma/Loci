//! The local alias/tag index (`memory_terms`, schema v6).
//!
//! A content-storing FTS5 table keyed by the memory's rowid, holding the entity name
//! (`metadata.name` on entity memories), `metadata.aliases` and `metadata.tags` (string
//! members of arrays only; other shapes are ignored, never rejected). Triggers on
//! `memories` maintain it on every insert and delete, whatever the path; it is a third
//! retrieval channel merged into RRF. Derived and local: never replicated.

use anyhow::Result;
use rusqlite::{Connection, params};

/// SQL expression for the space-joined terms of the memory row aliased `t`
/// (NULL when it has none).
fn terms_expr(t: &str) -> String {
    let arr = |key: &str| {
        format!(
            "SELECT value AS v FROM json_each(CASE WHEN json_valid({t}.metadata) \
             AND json_type({t}.metadata, '$.{key}') = 'array' \
             THEN json_extract({t}.metadata, '$.{key}') ELSE '[]' END) WHERE type = 'text'"
        )
    };
    format!(
        "(SELECT group_concat(v, ' ') FROM ( \
           SELECT json_extract({t}.metadata, '$.name') AS v \
             WHERE {t}.type = 'entity' AND json_valid({t}.metadata) \
               AND json_type({t}.metadata, '$.name') = 'text' \
           UNION ALL {} UNION ALL {}))",
        arr("aliases"),
        arr("tags")
    )
}

/// DDL for the index's maintenance triggers.
pub(crate) fn trigger_sql() -> String {
    format!(
        "CREATE TRIGGER IF NOT EXISTS memory_terms_ai AFTER INSERT ON memories BEGIN \
           INSERT INTO memory_terms (rowid, text) \
           SELECT new.rowid, x FROM (SELECT {e} AS x) WHERE x IS NOT NULL AND x <> ''; \
         END; \
         CREATE TRIGGER IF NOT EXISTS memory_terms_ad AFTER DELETE ON memories BEGIN \
           DELETE FROM memory_terms WHERE rowid = old.rowid; \
         END; \
         CREATE TRIGGER IF NOT EXISTS memory_terms_au AFTER UPDATE OF metadata, type ON memories BEGIN \
           DELETE FROM memory_terms WHERE rowid = old.rowid; \
           INSERT INTO memory_terms (rowid, text) \
           SELECT new.rowid, x FROM (SELECT {e} AS x) WHERE x IS NOT NULL AND x <> ''; \
         END;",
        e = terms_expr("new")
    )
}

/// Rebuild the whole index from `memories` (migration backfill and repair).
pub(crate) fn rebuild_sql() -> String {
    format!(
        "DELETE FROM memory_terms; \
         INSERT INTO memory_terms (rowid, text) \
         SELECT rowid, x FROM (SELECT m.rowid AS rowid, {} AS x FROM memories m) \
         WHERE x IS NOT NULL AND x <> '';",
        terms_expr("m")
    )
}

/// Rebuild the index (`loci doctor --rebuild-index`). Returns the rows indexed.
pub fn rebuild(conn: &mut Connection) -> Result<usize> {
    let tx = conn.transaction()?;
    tx.execute_batch(&rebuild_sql())?;
    let n: i64 = tx.query_row("SELECT COUNT(*) FROM memory_terms", [], |r| r.get(0))?;
    tx.commit()?;
    Ok(usize::try_from(n).unwrap_or(0))
}

/// Keyword search over the index: memory IDs, best match first.
pub(crate) fn search(
    conn: &Connection,
    fts_query: &str,
    limit: usize,
    within: Option<&str>,
) -> Result<Vec<(String, f64)>> {
    if fts_query.is_empty() {
        return Ok(Vec::new());
    }
    let mut stmt = conn.prepare_cached(
        "SELECT m.id, t.rank FROM memory_terms t JOIN memories m ON m.rowid = t.rowid \
         WHERE memory_terms MATCH ?1 \
           AND (?3 IS NULL OR m.id IN (SELECT value FROM json_each(?3))) \
         ORDER BY t.rank, m.id LIMIT ?2",
    )?;
    let rows = stmt
        .query_map(
            params![fts_query, i64::try_from(limit).unwrap_or(i64::MAX), within],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}
