//! MCP `split_memory` tool parameter definition.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// One atom of a split.
#[derive(Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct AtomParams {
    #[schemars(
        description = "One claim, readable on its own: name the subject instead of 'it', about 300-800 characters."
    )]
    pub content: String,
    #[schemars(description = "Type: 'episodic', 'semantic' or 'procedural' (not 'entity').")]
    pub r#type: String,
    #[schemars(
        description = "Entities this atom is about (IDs, names or aliases). Link them instead of describing them in the text."
    )]
    pub about: Option<Vec<String>>,
    #[schemars(
        description = "Optional metadata (store_memory conventions). source and event_at default to the source memory's."
    )]
    pub metadata: Option<serde_json::Value>,
}

/// Parameters for the `split_memory` MCP tool.
#[derive(Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct SplitMemoryParams {
    #[schemars(description = "ID of the active memory to split.")]
    pub source_id: String,
    #[schemars(
        description = "The atoms you wrote from it, 2-12, the first one its main successor."
    )]
    pub atoms: Vec<AtomParams>,
    #[schemars(description = "Your group. Defaults to the configured group.")]
    pub group: Option<String>,
}
