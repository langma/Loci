// Drives examples/pi/loci.ts like pi would. Args: memory id expected in pushes.
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import ext from "../../examples/pi/loci.ts";

const id = process.argv[2];
const handlers: Record<string, Function> = {};
const pi = {
  on: (event: string, fn: Function) => (handlers[event] = fn),
  exec: (cmd: string, args: string[], opts: { timeout: number }) =>
    new Promise((resolve) =>
      execFile(cmd, args, { timeout: opts.timeout }, (err: any, stdout: string, stderr: string) =>
        resolve({ code: err ? (err.code ?? 1) : 0, stdout, stderr }),
      ),
    ),
};
ext(pi);
const ctx = { sessionManager: { getSessionId: () => "pi_1" } };
const start = (prompt: string) => ({
  messageType: "user",
  prompt,
  systemPromptOptions: { sections: {} as Record<string, string> },
});

const e = start("how do zephyr deploys work");
const r: any = await handlers["before_agent_start"](e, ctx);
assert.ok(e.systemPromptOptions.sections["loci_memory"].includes("store_memory"), "guide section");
assert.equal(r.message.customType, "loci");
assert.equal(r.message.display, false);
assert.ok(r.message.content.includes(id), r.message.content);

// Later turns keep the guide section and push nothing already pushed.
const e2 = start("how do zephyr deploys work");
assert.equal(await handlers["before_agent_start"](e2, ctx), undefined);
assert.ok(e2.systemPromptOptions.sections["loci_memory"]);

// A custom-message run gets the guide but no push.
const custom = { ...start("x y z"), messageType: "custom" };
assert.equal(await handlers["before_agent_start"](custom, ctx), undefined);
assert.ok(custom.systemPromptOptions.sections["loci_memory"]);
// So does the first run of a fresh process started by a custom message.
const fresh: Record<string, Function> = {};
ext({ ...pi, on: (event: string, fn: Function) => (fresh[event] = fn) });
const c2 = { ...start(""), messageType: "custom" };
assert.equal(await fresh["before_agent_start"](c2, { sessionManager: { getSessionId: () => "pi_2" } }), undefined);
assert.ok(c2.systemPromptOptions.sections["loci_memory"], "guide on a custom first run");

// A tool failure asks once for a lesson; a store clears it.
assert.equal(await handlers["agent_before_settle"]({ outcome: "completed" }, ctx), undefined);
await handlers["tool_execution_end"]({ toolName: "bash", isError: true }, ctx);
// Earlier extensions' proposed entries are kept.
const earlier = { type: "custom_message", customType: "other", content: "keep me", display: false };
const s: any = await handlers["agent_before_settle"]({ outcome: "completed", entries: [earlier] }, ctx);
assert.equal(s.continue, true);
assert.equal(s.entries.length, 2);
assert.deepEqual(s.entries[0], earlier);
assert.ok(s.entries[1].content.includes("procedural"));
assert.equal(await handlers["agent_before_settle"]({ outcome: "completed" }, ctx), undefined);
// A failed store doesn't clear the failure; it is one.
await handlers["tool_execution_end"]({ toolName: "bash", isError: true }, ctx);
await handlers["tool_execution_end"]({ toolName: "mcp__loci__store_memory", isError: true }, ctx);
assert.ok((await handlers["agent_before_settle"]({ outcome: "completed" }, ctx))?.continue);
// A successful Loci store clears it; another tool named like it doesn't.
await handlers["tool_execution_end"]({ toolName: "bash", isError: true }, ctx);
await handlers["tool_execution_end"]({ toolName: "my_store_memory", isError: false }, ctx);
assert.ok((await handlers["agent_before_settle"]({ outcome: "completed" }, ctx))?.continue);
await handlers["tool_execution_end"]({ toolName: "bash", isError: true }, ctx);
await handlers["tool_execution_end"]({ toolName: "mcp__loci__store_memory", isError: false }, ctx);
assert.equal(await handlers["agent_before_settle"]({ outcome: "completed" }, ctx), undefined);
console.log("pi adapter ok");
