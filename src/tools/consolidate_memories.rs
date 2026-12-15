//! MCP `consolidate_memories` tool parameter definition.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Parameters for the `consolidate_memories` MCP tool.
#[derive(Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct ConsolidateMemoriesParams {
    /// The memories this one is derived from.
    #[schemars(
        description = "IDs of the active memories this summary or lesson is derived from (1-50, no duplicates). All must be visible to your group."
    )]
    pub source_ids: Vec<String>,
    /// The text you wrote.
    #[schemars(description = "The summary or lesson you wrote from the sources.")]
    pub content: String,
    /// Memory type of the result.
    #[schemars(
        description = "Type of the new memory: 'episodic', 'semantic', 'procedural' or 'entity'."
    )]
    pub r#type: String,
    /// The caller's group.
    #[schemars(description = "Your group. Defaults to the configured group.")]
    pub group: Option<String>,
    /// Initial confidence.
    #[schemars(description = "Initial confidence, 0.0-1.0. Defaults to 1.0.")]
    pub confidence: Option<f64>,
    /// Extra metadata.
    #[schemars(
        description = "Optional metadata (same conventions as store_memory). derived_from is set for you and must not be supplied."
    )]
    pub metadata: Option<serde_json::Value>,
    /// Supersede the sources.
    #[schemars(
        description = "If true, every source is superseded by the new memory (it replaces them), and their relations and about links move to it. Defaults to false (the sources stay active)."
    )]
    pub supersede_sources: Option<bool>,
}

impl ConsolidateMemoriesParams {
    /// The library request these parameters describe.
    pub fn request<'a>(
        &'a self,
        memory_type: crate::memory::types::MemoryType,
        group: &'a str,
        visibility: Option<&'a crate::memory::visibility::Visibility>,
    ) -> crate::memory::consolidate::ConsolidateRequest<'a> {
        crate::memory::consolidate::ConsolidateRequest {
            source_ids: &self.source_ids,
            content: &self.content,
            memory_type,
            group,
            visibility,
            confidence: self.confidence.unwrap_or(1.0),
            metadata: self.metadata.as_ref(),
            supersede_sources: self.supersede_sources.unwrap_or(false),
        }
    }
}
