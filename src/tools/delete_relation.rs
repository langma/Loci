//! MCP `delete_relation` tool parameter definition.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Parameters for the `delete_relation` MCP tool.
#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct DeleteRelationParams {
    /// Relation ID.
    #[schemars(
        description = "ID of the relation to delete (as returned by store_relation, or shown in memory_inspect and entity results of recall_memory)."
    )]
    pub id: String,
}
