//! MCP `list_memories` tool parameter definition.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Parameters for the `list_memories` MCP tool.
#[derive(Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct ListMemoriesParams {
    /// The caller's group.
    #[schemars(
        description = "Your group: group-scoped memories of other groups are never listed, even if nothing else matches."
    )]
    pub group: Option<String>,
    /// Only memories linked to these entities.
    #[schemars(
        description = "Only memories linked with `about` to these entities (IDs, names or aliases; a union). The set is re-resolved on every page."
    )]
    pub about: Option<Vec<String>>,
    /// Memory type filter.
    #[schemars(description = "Filter by type: 'episodic', 'semantic', 'procedural', 'entity'")]
    pub r#type: Option<String>,
    /// Scope filter.
    #[schemars(description = "Filter by scope: 'global' or 'group'")]
    pub scope: Option<String>,
    /// Lifecycle state.
    #[schemars(
        description = "'active' (default), 'superseded', 'forgotten' or 'any'. Active means not replaced or forgotten in Loci, not verified true."
    )]
    pub state: Option<String>,
    /// Page size.
    #[schemars(description = "Page size, 1-100. Defaults to 20.")]
    pub limit: Option<usize>,
    /// Cursor from the previous page.
    #[schemars(
        description = "next_cursor from the previous page. Only valid with the same filters; a cursor reused with different filters is rejected."
    )]
    pub cursor: Option<String>,
    /// Date and metadata filters.
    #[serde(flatten)]
    pub filters: super::filter_params::FilterParams,
}
