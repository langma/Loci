//! MCP `delete_relation` tool parameter definition.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// One deletion in a batch: `id`, or `subject_id` + `object_id` for an `about` pair.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct DeleteItem {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub subject_id: Option<String>,
    #[serde(default)]
    pub object_id: Option<String>,
}

/// Parameters for the `delete_relation` MCP tool.
#[derive(Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct DeleteRelationParams {
    /// Relation ID.
    #[schemars(
        description = "ID of the relation to delete (shown in memory_inspect and entity results of recall_memory). Deleting an 'about' link by ID rejects its whole pair."
    )]
    #[serde(default)]
    pub id: Option<String>,

    /// Subject of an `about` pair.
    #[schemars(
        description = "With object_id instead of id: delete and reject the 'about' link from this memory, whether or not it exists."
    )]
    #[serde(default)]
    pub subject_id: Option<String>,

    /// Object of an `about` pair.
    #[schemars(description = "Entity ID, name or alias of the 'about' pair")]
    #[serde(default)]
    pub object_id: Option<String>,

    /// Batch form, exclusive with the single fields.
    #[schemars(
        description = "Batch form: at most 100 items, each {id} or {subject_id, object_id}; one transaction, all or nothing."
    )]
    #[serde(default)]
    pub relations: Option<Vec<DeleteItem>>,

    /// Group whose visibility applies.
    #[schemars(description = "Group whose visibility applies (default: the configured one)")]
    #[serde(default)]
    pub group: Option<String>,
}

impl DeleteItem {
    /// The target this item names.
    pub fn target(&self) -> Result<crate::memory::relations::DeleteTarget, String> {
        use crate::memory::relations::DeleteTarget;
        match (&self.id, &self.subject_id, &self.object_id) {
            (Some(id), None, None) if !id.is_empty() => Ok(DeleteTarget::Id(id.clone())),
            (None, Some(s), Some(o)) => Ok(DeleteTarget::Pair {
                subject_id: s.clone(),
                object_id: o.clone(),
            }),
            _ => Err("give either id, or subject_id and object_id".into()),
        }
    }
}
