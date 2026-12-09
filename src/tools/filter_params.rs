//! Date and metadata filter parameters shared by `recall_memory` and `list_memories`.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Optional filters, flattened into the tool's parameters. On `recall_memory` they
/// apply after the candidate cap, like the other filters, so a very selective filter
/// can return fewer results than exist; `list_memories` applies them in SQL.
#[derive(Debug, Default, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FilterParams {
    /// Only memories created at or after this ISO 8601 date or date-time.
    #[schemars(
        description = "Only memories created at or after this ISO 8601 date or date-time (e.g. 2026-03-01). Resolve phrases like 'last week' to a date first. On recall_memory these filters apply to the search candidates, so a very selective filter can return fewer results than exist; use list_memories to enumerate everything that matches."
    )]
    pub created_after: Option<String>,
    /// Only memories created before this ISO 8601 date or date-time.
    #[schemars(
        description = "Only memories created before this ISO 8601 date or date-time (exclusive)."
    )]
    pub created_before: Option<String>,
    /// Only memories whose `metadata.event_at` is at or after this date.
    #[schemars(
        description = "Only memories whose metadata.event_at (when it happened) is at or after this ISO 8601 date or date-time. Memories without event_at don't match."
    )]
    pub event_after: Option<String>,
    /// Only memories whose `metadata.event_at` is before this date.
    #[schemars(
        description = "Only memories whose metadata.event_at is before this ISO 8601 date or date-time (exclusive)."
    )]
    pub event_before: Option<String>,
    /// Exact `metadata.source`.
    #[schemars(description = "Only memories whose metadata.source equals this exactly.")]
    pub source: Option<String>,
    /// Any of these in `metadata.tags`.
    #[schemars(description = "Only memories whose metadata.tags contains any of these.")]
    pub tags: Option<Vec<String>>,
    /// Any of these in `metadata.aliases`.
    #[schemars(description = "Only memories whose metadata.aliases contains any of these.")]
    pub aliases: Option<Vec<String>>,
}

impl FilterParams {
    /// Validate and normalize into a [`crate::memory::filters::MetaFilter`].
    pub fn to_filter(&self) -> Result<crate::memory::filters::MetaFilter, String> {
        crate::memory::filters::MetaFilter::parse(&crate::memory::filters::MetaFilterInput {
            created_after: self.created_after.as_deref(),
            created_before: self.created_before.as_deref(),
            event_after: self.event_after.as_deref(),
            event_before: self.event_before.as_deref(),
            source: self.source.as_deref(),
            tags: self.tags.as_deref(),
            aliases: self.aliases.as_deref(),
        })
    }
}
