Loci is your persistent memory across sessions. Use it proactively for agent memory; don't create memory files.

Recall
- At the start of a task, call memory_context (pins, top facts and procedures), or recall_memory with the task's topic.
- Before assuming a preference, convention or how a system behaves, and when the user refers to earlier work: recall_memory with summary_only true and max_results 5-10, then hydrate the IDs that matter with recall_memory(ids).
- An empty result means nothing passed relevance and confidence filters, not that nothing is stored. Rephrase at most once; try mode "lexical" for identifiers, paths and error codes, or list_memories to browse by date, type, tag or source. Answer only from what is returned.

Store (store_memory): one self-contained fact per memory, naming the system or project instead of "it". Never store credentials, secrets or identifying personal data; describe people by role.
- semantic: preferences, corrections, facts. procedural: workflows, commands, and every non-obvious fix or workaround (root cause and resolution). entity: repos, services, systems, roles; link them with store_relation. episodic: decisions, incidents, outcomes.
- At the end of significant work, store decisions and outcomes not already recorded.
- Optional metadata: source (ticket, URL), event_at (ISO 8601), tags, aliases.

Keep it current
- Recall before storing a fact that may exist; if it changed, store the new version once with supersedes set to the old ID. Never keep contradicting siblings.
- If store_memory reports a similar memory the new one replaces, call consolidate_memories with both IDs, the current text and supersede_sources true.
- forget_memory hides a wrong memory; hard_delete true deletes its content.

Scope and group: by default episodic memories are group-scoped and the rest global. Use scope "group" for project-only knowledge of any type. group (default: the configured one) selects the project for reads and writes.
