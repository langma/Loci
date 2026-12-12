//! CLI `list` command — browse memories newest first, with filters and pagination.

use anyhow::Result;

use crate::config::LociConfig;
use crate::memory::list::{ListFilter, ListPage, list_memories};

/// Arguments for `loci list`.
#[derive(Debug, clap::Args)]
pub struct ListArgs {
    /// Your group (default: `[storage] default_group`)
    #[arg(long)]
    pub group: Option<String>,
    /// Only memories linked to this entity (ID, name or alias); repeatable
    #[arg(long)]
    pub about: Vec<String>,
    /// episodic, semantic, procedural or entity
    #[arg(long = "type")]
    pub memory_type: Option<String>,
    /// global or group
    #[arg(long)]
    pub scope: Option<String>,
    /// active (default), superseded, forgotten or any
    #[arg(long)]
    pub state: Option<String>,
    /// Created at or after (ISO 8601)
    #[arg(long)]
    pub created_after: Option<String>,
    /// Created before (ISO 8601)
    #[arg(long)]
    pub created_before: Option<String>,
    /// metadata.event_at at or after (ISO 8601)
    #[arg(long)]
    pub event_after: Option<String>,
    /// metadata.event_at before (ISO 8601)
    #[arg(long)]
    pub event_before: Option<String>,
    /// Exact metadata.source
    #[arg(long)]
    pub source: Option<String>,
    /// metadata.tags contains (repeatable: any of)
    #[arg(long = "tag")]
    pub tags: Vec<String>,
    /// metadata.aliases contains (repeatable: any of)
    #[arg(long = "alias")]
    pub aliases: Vec<String>,
    /// Page size (1-100)
    #[arg(long, default_value_t = crate::memory::list::DEFAULT_LIST_LIMIT)]
    pub limit: usize,
    /// Cursor printed by the previous page
    #[arg(long)]
    pub cursor: Option<String>,
    /// Print the page as JSON
    #[arg(long)]
    pub json: bool,
}

/// Print one page of memories.
pub fn list(config: &LociConfig, args: &ListArgs) -> Result<()> {
    let conn = crate::db::open_database(config.resolved_db_path())?;
    let meta =
        crate::memory::filters::MetaFilter::parse(&crate::memory::filters::MetaFilterInput {
            created_after: args.created_after.as_deref(),
            created_before: args.created_before.as_deref(),
            event_after: args.event_after.as_deref(),
            event_before: args.event_before.as_deref(),
            source: args.source.as_deref(),
            tags: non_empty(&args.tags),
            aliases: non_empty(&args.aliases),
        })
        .map_err(anyhow::Error::msg)?;
    let filter = ListFilter {
        group: args
            .group
            .clone()
            .unwrap_or_else(|| config.storage.default_group.clone()),
        memory_type: args
            .memory_type
            .as_deref()
            .map(str::parse)
            .transpose()
            .map_err(anyhow::Error::msg)?,
        scope: args
            .scope
            .as_deref()
            .map(str::parse)
            .transpose()
            .map_err(anyhow::Error::msg)?,
        state: args
            .state
            .as_deref()
            .map(str::parse)
            .transpose()
            .map_err(anyhow::Error::msg)?
            .unwrap_or_default(),
        meta,
        visibility: Some(
            config.visibility(
                args.group
                    .as_deref()
                    .unwrap_or(&config.storage.default_group),
            ),
        ),
        about: (!args.about.is_empty()).then(|| args.about.clone()),
    };
    let page = list_memories(&conn, &filter, args.limit, args.cursor.as_deref())?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&page)?);
    } else {
        print!("{}", format_page(&page));
    }
    Ok(())
}

fn non_empty(v: &[String]) -> Option<&[String]> {
    (!v.is_empty()).then_some(v)
}

/// Render a page as plain text.
pub fn format_page(page: &ListPage) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    if page.items.is_empty() {
        let _ = writeln!(out, "No memories match.");
    }
    for m in &page.items {
        let _ = writeln!(
            out,
            "{}  {}  [{}] {}  {}",
            m.created_at, m.id, m.memory_type, m.state, m.preview
        );
        if let Some(s) = &m.source {
            let _ = writeln!(out, "    source: {s}");
        }
    }
    if let Some(c) = &page.next_cursor {
        let _ = writeln!(out, "\nMore: --cursor {c}");
    }
    out
}
