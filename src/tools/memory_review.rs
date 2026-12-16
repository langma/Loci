//! MCP `memory_review` tool parameter definition.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Parameters for the `memory_review` MCP tool.
#[derive(Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct MemoryReviewParams {
    /// Queue to page through.
    #[schemars(
        description = "Queue: 'structure' (entity names, kinds, duplicate names, owners, stale edges), 'unlinked' (facts and procedures with no about link, with suggestions), 'mentions' (one item per entity that linked memories name without a pair, most memories first, with the memories listed), 'orphaned' (links left on a superseded memory whose successor lacks them; supersessions carry links, so these come from older data), 'duplicates' (active same-type pairs close by vector or sharing rare words and phrases; consolidate the ones that say the same thing), 'misfiled' (group-scoped memories whose linked entities live in another group; re-file with keep_history), 'recurring' (procedures learned again and again; consider enforcing them outside memory), 'long' (facts, procedures and episodes over 900 characters, most pushed and recalled first; split them with split_memory, or reduce a session log to one or two sentences). Omit for counts per queue and the visibility policy."
    )]
    #[serde(default)]
    pub queue: Option<String>,
    /// Cursor from the previous page.
    #[schemars(description = "next_cursor from the previous page of the same queue")]
    #[serde(default)]
    pub cursor: Option<String>,
    /// The caller's group.
    #[schemars(description = "Your group (default: the configured one)")]
    #[serde(default)]
    pub group: Option<String>,
}
