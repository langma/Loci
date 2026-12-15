//! MCP `store_memory` tool parameter definition.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Parameters for the `store_memory` MCP tool.
#[derive(Debug, Serialize, Deserialize, JsonSchema)]
pub struct StoreMemoryParams {
    /// The natural language content of the memory.
    #[schemars(
        description = "The natural language content of the memory. Required, except when superseding a catalog entity, whose content is kept."
    )]
    #[serde(default)]
    pub content: String,

    /// Memory type: `"episodic"`, `"semantic"`, `"procedural"`, or `"entity"`.
    #[schemars(
        description = "Memory type: 'episodic' (events/experiences), 'semantic' (facts/knowledge), 'procedural' (how-to/processes), 'entity' (people/places/things)"
    )]
    #[serde(default)]
    pub r#type: String,

    /// Optional group/project this memory belongs to.
    #[schemars(description = "Optional group/project this memory belongs to")]
    pub group: Option<String>,

    /// Visibility scope: `"global"` or `"group"`. Defaults based on type.
    #[schemars(
        description = "Visibility scope: 'global' (all groups) or 'group' (only this group). Defaults based on type."
    )]
    pub scope: Option<String>,

    /// Initial confidence score in `[0.0, 1.0]`. Defaults to `1.0`.
    #[schemars(description = "Initial confidence score 0.0-1.0. Defaults to 1.0.")]
    pub confidence: Option<f64>,

    /// Optional JSON metadata blob for type-specific data.
    #[schemars(description = "Optional JSON metadata blob for type-specific data")]
    pub metadata: Option<serde_json::Value>,

    /// ID of memory this replaces; the old memory will be marked superseded.
    #[schemars(
        description = "ID of an active memory this replaces. The old memory's superseded_by will be set to the new ID. Similarity dedup is skipped for replacements. The old memory's structural relations and about links are carried to the new one (reported as `carried`); a link rejected earlier stays rejected. Fails if the target is already superseded (the error names its successor; supersede that one instead) or forgotten."
    )]
    pub supersedes: Option<String>,

    /// Entities this memory is about.
    #[schemars(
        description = "Entities this memory is about: entity IDs, names or aliases. Each is linked with the reserved `about` predicate in the same transaction, in addition to the links a supersession carries; a bad handle or a link deleted earlier fails the whole store. A name with no entity yet fails too: store the entity first if it is real and will be referred to again, otherwise use an existing one."
    )]
    pub about: Option<Vec<String>>,

    /// Re-file with history kept.
    #[schemars(
        description = "Only with `supersedes` and the target's exact content and type: re-file it (change group, scope or metadata) without losing its history. The new version keeps the old one's created_at, confidence, access count and last access, so its age, ranking and decay are unchanged. Defaults to false."
    )]
    pub keep_history: Option<bool>,
}
