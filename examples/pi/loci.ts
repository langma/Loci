// Loci for pi: the workflow guide in the system prompt, relevant memories per prompt,
// and a nudge to record a lesson after tool failures.
//
// Install: copy to ~/.pi/agent/extensions/loci.ts (auto-loaded globally) and add the loci
// MCP server to ~/.pi/agent/mcp.json with "exposure": "direct" (see mcp.json next to this
// file), so the model sees the memory tools. pi doesn't put MCP server instructions in the
// prompt for directly exposed tools, so this extension adds the guide as a prompt section.
//
// Subagents that run as child pi processes and load global extensions (like pi's example
// subagent) get the same push; a worker can only hydrate pointers if its tool list allows
// the mcp__loci__ tools. A failing or slow `loci` never blocks a prompt: errors inject
// nothing, and pi's exec kills the command at the timeout (SIGKILL 5 s after SIGTERM).

const LOCI = process.env.LOCI_BIN || "loci";
const TIMEOUT_MS = Number(process.env.LOCI_HOOK_TIMEOUT_MS) || 15000;
const STORE_TOOL = "mcp__loci__store_memory";

export default function (pi: any) {
  let guide: string | undefined;
  const started = new Set<string>();
  // Per session: tool failures so far (a running total, as the stop gate expects) and
  // whether one happened since the last successful Loci store.
  const failures = new Map<string, number>();
  const pending = new Set<string>();

  async function hook(event: string, input: object, extra: string[] = []): Promise<any> {
    try {
      const r = await pi.exec(
        LOCI,
        ["hook", event, "--format", "json", "--input", JSON.stringify(input), ...extra],
        { timeout: TIMEOUT_MS },
      );
      return r.code === 0 && r.stdout.trim() ? JSON.parse(r.stdout) : null;
    } catch {
      return null;
    }
  }

  const sessionOf = (ctx: any): string => ctx?.sessionManager?.getSessionId?.() ?? "none";

  pi.on("before_agent_start", async (event: any, ctx: any) => {
    const session = sessionOf(ctx);
    const user = event.messageType === "user";
    const first = !started.has(session);
    let r: any = null;
    if (user) {
      // One call: the session-start block (until it succeeds once), memories relevant
      // to the prompt, and the guide.
      r = await hook("prompt", { session_id: session, prompt: event.prompt, session_start: first, cwd: ctx?.cwd }, [
        "--guide",
      ]);
      if (r) started.add(session);
    } else if (!guide) {
      // A run started by a custom message: only the guide; nothing is pushed or recorded.
      r = await hook("prompt", { session_id: session, cwd: ctx?.cwd }, ["--guide"]);
    }
    if (r?.guide) guide = r.guide;
    // A stable section on every run: pi patches only changed sections, so the prompt
    // cache holds.
    if (guide) event.systemPromptOptions.sections["loci_memory"] = guide;
    if (!user || !r?.context) return;
    return { message: { customType: "loci", content: r.context, display: false } };
  });

  pi.on("tool_execution_end", async (event: any, ctx: any) => {
    const session = sessionOf(ctx);
    if (event.isError) {
      failures.set(session, (failures.get(session) ?? 0) + 1);
      pending.add(session);
    } else if (event.toolName === STORE_TOOL) {
      pending.delete(session);
    }
  });

  pi.on("agent_before_settle", async (event: any, ctx: any) => {
    const session = sessionOf(ctx);
    if (!pending.has(session) || event.outcome === "aborted") return;
    const r = await hook("stop", { session_id: session, failures: failures.get(session) ?? 0, cwd: ctx?.cwd });
    if (!r?.block) return;
    // Returned entries replace the proposal so far, so keep earlier handlers' entries.
    return {
      entries: [
        ...(event.entries ?? []),
        { type: "custom_message", customType: "loci", content: r.reason, display: true },
      ],
      continue: true,
    };
  });
}
