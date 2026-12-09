// opencode's project directory, not the process cwd, picks the group. Args: memory id.
import assert from "node:assert/strict";
import { LociPlugin } from "../../examples/opencode/loci.js";

const id = process.argv[2];
const hooks = await LociPlugin({ directory: process.env.PROJECT_DIR });
const out = { message: { id: "msg_1" }, parts: [{ type: "text", text: "ok sounds good" }] };
await hooks["chat.message"]({ sessionID: "ses_cwd" }, out);
assert.equal(out.parts.length, 2, "session block pushed");
assert.ok(out.parts[1].text.includes(id), out.parts[1].text);
console.log("opencode cwd ok");
