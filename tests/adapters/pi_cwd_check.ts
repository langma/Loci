// pi's ctx.cwd, not the process cwd, picks the group. Args: memory id.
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
const ctx = { cwd: process.env.PROJECT_DIR, sessionManager: { getSessionId: () => "pi_cwd" } };
const e = { messageType: "user", prompt: "ok sounds good", systemPromptOptions: { sections: {} } };
const r: any = await handlers["before_agent_start"](e, ctx);
assert.ok(r?.message?.content?.includes(id), JSON.stringify(r));
console.log("pi cwd ok");
