//! MCP `memory_context` tool parameter definition.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Parameters for the `memory_context` MCP tool.
#[derive(Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct MemoryContextParams {
    /// The caller's group.
    #[schemars(description = "Your group. Defaults to the configured group.")]
    pub group: Option<String>,
    /// Token budget.
    #[schemars(
        description = "Token budget for the block (serialized bytes / 4). Defaults to 2000."
    )]
    pub budget: Option<usize>,
    /// The caller's working directory, for the map.
    #[schemars(
        description = "Your working directory. With it, the block starts with the map: the entities this directory is about (anchors) and what surrounds them."
    )]
    pub cwd: Option<String>,
}
