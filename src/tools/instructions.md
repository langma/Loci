Loci is your persistent memory across sessions. Use it proactively; don't create memory files.

Recall
- At the start of a task, call memory_context (with cwd), or recall_memory with the task's topic.
- Before assuming a preference or how a system behaves, or when the user refers to earlier work: recall_memory with summary_only true, then hydrate the IDs that matter with recall_memory(ids).
- To dig into a system, pull with recall_memory(query, about=[entity]); if nothing qualifies, retry without about.
- An empty result means nothing passed the filters. Rephrase at most once; try mode "lexical" for identifiers and paths, or list_memories. Answer only from what is returned.

Store (store_memory): one self-contained fact per memory, naming the system, not "it". Never store credentials, secrets or identifying personal data; describe people by role.
- semantic: preferences, corrections, facts. procedural: workflows, commands, every non-obvious fix (root cause and resolution). entity: repos, services, systems, orgs, roles. episodic: decisions, incidents, outcomes.
- Give entities metadata.name and metadata.kind, wire them with store_relation, and link memories to the entities they concern with about (e.g. map anchors).
- Entities with metadata.catalog are seeded; change only their metadata.local.
- Optional metadata: source, event_at (ISO 8601), tags, aliases.

Keep it current
- Recall before storing a fact that may exist; if it changed, store the new version once with supersedes set to the old ID (its links carry over). Never keep contradicting siblings.
- If store_memory reports a similar memory it replaces, call consolidate_memories with both IDs and supersede_sources true.
- forget_memory hides a wrong memory; hard_delete true deletes its content.
- To maintain memory, call memory_review and fix its items.

Scope: episodic defaults to group, the rest to global; use scope "group" for project-only knowledge. group (default: the configured one) selects the project.
