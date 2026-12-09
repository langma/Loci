// Drives examples/opencode/loci.js like opencode would. Args: memory id expected in pushes.
import assert from "node:assert/strict";
import { LociPlugin } from "../../examples/opencode/loci.js";

const id = process.argv[2];
const hooks = await LociPlugin({});
const message = (text) => ({ message: { id: "msg_1" }, parts: [{ type: "text", text }] });

const first = message("how do zephyr deploys work");
await hooks["chat.message"]({ sessionID: "ses_1" }, first);
assert.equal(first.parts.length, 2, "one synthetic part added");
const part = first.parts[1];
assert.equal(part.synthetic, true);
assert.equal(part.type, "text");
assert.equal(part.messageID, "msg_1");
assert.equal(part.sessionID, "ses_1");
assert.match(part.id, /^prt_[0-9a-f]{12}[0-9A-Za-z]{14}$/);
assert.ok(part.text.includes(id), part.text);

// Same session, same topic: novelty pushes nothing more.
const again = message("how do zephyr deploys work");
await hooks["chat.message"]({ sessionID: "ses_1" }, again);
assert.equal(again.parts.length, 1);

// Bare assent in a new session still gets the session-start block, not a prompt push.
const assent = message("ok sounds good");
await hooks["chat.message"]({ sessionID: "ses_2" }, assent);
assert.equal(assent.parts.length, 2);
assert.ok(assent.parts[1].text.includes("top facts and procedures"), assent.parts[1].text);
console.log("opencode adapter ok");
