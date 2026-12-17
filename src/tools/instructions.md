Loci is your persistent memory across sessions. Don't create memory files.

Recall
- Search before acting on any request that touches a system, repo, preference or earlier work, mid-session ones too: recall_memory with summary_only true, then hydrate the IDs that matter. Pushed previews are a sample, not a search.
- memory_context (with cwd) gives a session's working set.
- To dig into a system, recall_memory(query, about=[entity]); if nothing qualifies, retry without about.
- Empty means nothing passed the filters: rephrase once, try mode "lexical" for identifiers, or list_memories. Answer only from what is returned.

Store (store_memory): one claim per memory (300-800 characters), naming the system, not "it". Never store credentials, secrets or identifying personal data; describe people by role.
- semantic: preferences, corrections, facts. procedural: workflows, commands, non-obvious fixes (cause and resolution). entity: repos, services, systems, orgs, roles. episodic: decisions, incidents, outcomes.
- Give entities metadata.name and kind, wire them with store_relation, and link memories to them with about instead of describing them. Seeded entities (metadata.catalog): change only metadata.local. Where and when go in metadata.source and event_at.
- Skip workflow state git or the tracker holds; a session is one or two sentences of outcome. Split a long memory with split_memory.

Keep it current
- Recall before storing a fact that may exist; if it changed, store it once with supersedes set to the old ID (links carry over). Never keep contradicting siblings.
- If store_memory reports a similar memory it replaces, call consolidate_memories with both IDs and supersede_sources true.
- forget_memory hides a wrong memory (hard_delete deletes its content). memory_review lists maintenance items.

Scope: episodic defaults to group, the rest to global; use scope "group" for project-only knowledge; group (default: the configured one) selects the project.
