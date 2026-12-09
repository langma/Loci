// The opencode plugin's deadline holds even when `loci` ignores SIGTERM and hangs:
// LOCI_BIN points at such a stub and LOCI_HOOK_TIMEOUT_MS is short.
import assert from "node:assert/strict";
import { LociPlugin } from "../../examples/opencode/loci.js";

const hooks = await LociPlugin({});
const out = { message: { id: "msg_1" }, parts: [{ type: "text", text: "how do zephyr deploys work" }] };
const t0 = Date.now();
await hooks["chat.message"]({ sessionID: "ses_1" }, out);
const ms = Date.now() - t0;
assert.ok(ms < 3000, `waited ${ms} ms`);
assert.equal(out.parts.length, 1, "nothing injected");
console.log(`opencode deadline ok (${ms} ms)`);
