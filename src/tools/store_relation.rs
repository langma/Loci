//! MCP `store_relation` tool parameter definition.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// One relation in a batch.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RelationItem {
    pub subject_id: String,
    pub predicate: String,
    pub object_id: String,
}

/// Parameters for the `store_relation` MCP tool: the single fields or `relations`.
#[derive(Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct StoreRelationParams {
    /// ID of the subject memory.
    #[schemars(description = "ID of the subject: an entity, or any memory for predicate 'about'")]
    #[serde(default)]
    pub subject_id: Option<String>,

    /// Relationship label.
    #[schemars(
        description = "Relationship predicate (e.g. 'owns', 'part_of', 'uses'). 'about' is reserved: it links any memory to the entity it concerns."
    )]
    #[serde(default)]
    pub predicate: Option<String>,

    /// ID of the object entity.
    #[schemars(description = "ID of the object entity. For 'about', an entity ID, name or alias.")]
    #[serde(default)]
    pub object_id: Option<String>,

    /// Batch form, exclusive with the single fields.
    #[schemars(
        description = "Batch form instead of the single fields: at most 100 relations, written in one transaction, all or nothing; an error names the failing index."
    )]
    #[serde(default)]
    pub relations: Option<Vec<RelationItem>>,

    /// Group whose visibility applies.
    #[schemars(description = "Group whose visibility applies (default: the configured one)")]
    #[serde(default)]
    pub group: Option<String>,
}
