// Loci push for opencode: injects relevant memories into each user message.
//
// Install: copy to ~/.config/opencode/plugins/loci.js (global) and add the loci MCP server
// to ~/.config/opencode/opencode.json (see opencode.json next to this file). Pull needs
// nothing else: opencode puts the MCP server instructions in every system prompt.
//
// `chat.message` fires once per user message, for task subagents too, so each subagent
// gets its own session-start block and task-relevant memories. Context goes in as a
// synthetic text part, so it is stored with the message and shown to the model only.
// A failing or slow `loci` never blocks a message: errors inject nothing.

import { execFile } from "node:child_process";
import { randomBytes } from "node:crypto";

const LOCI = process.env.LOCI_BIN || "loci";
// The longest a message waits for Loci. A hybrid push takes about a second cold.
const TIMEOUT_MS = Number(process.env.LOCI_HOOK_TIMEOUT_MS) || 15000;

// Resolves with the hook's JSON, or null on any failure. The deadline is our own: at
// TIMEOUT_MS the child is killed (SIGKILL, which it can't ignore) and the message goes
// on without memories; late output is discarded.
function hook(event, input, extra = []) {
  return new Promise((resolve) => {
    let done = false;
    const finish = (value) => {
      if (!done) {
        done = true;
        clearTimeout(timer);
        resolve(value);
      }
    };
    let child;
    try {
      child = execFile(
        LOCI,
        ["hook", event, "--format", "json", "--input", JSON.stringify(input), ...extra],
        { killSignal: "SIGKILL" },
        (err, stdout) => {
          if (err) return finish(null);
          try {
            finish(JSON.parse(String(stdout)));
          } catch {
            finish(null);
          }
        },
      );
    } catch {
      return resolve(null);
    }
    const timer = setTimeout(() => {
      try {
        child.kill("SIGKILL");
        child.stdout?.destroy();
        child.stderr?.destroy();
      } catch {}
      finish(null);
    }, TIMEOUT_MS);
  });
}

// opencode part IDs: "prt_" + 6 bytes of (ms * 4096 + counter) in hex + 14 base62
// characters, so they sort after the parts already on the message.
let lastMs = 0;
let counter = 0;
function partId() {
  const ms = Date.now();
  counter = ms === lastMs ? counter + 1 : 1;
  lastMs = ms;
  const n = BigInt(ms) * 4096n + BigInt(counter);
  const time = Buffer.alloc(6);
  for (let i = 0; i < 6; i++) time[i] = Number((n >> BigInt(40 - 8 * i)) & 0xffn);
  const chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
  const rand = [...randomBytes(14)].map((b) => chars[b % 62]).join("");
  return "prt_" + time.toString("hex") + rand;
}

export const LociPlugin = async ({ directory } = {}) => {
  const started = new Set();
  return {
    "chat.message": async (input, output) => {
      const sessionID = input.sessionID;
      const prompt = (output.parts || [])
        .filter((p) => p.type === "text" && !p.synthetic)
        .map((p) => p.text)
        .join("\n");
      // One call: the session-start block on the session's first message (until it
      // succeeds), plus memories relevant to this one.
      const first = !started.has(sessionID);
      // The project, not opencode's own cwd: a server can serve other directories.
      const r = await hook("prompt", {
        session_id: sessionID,
        prompt,
        session_start: first,
        cwd: directory,
      });
      if (r && first) started.add(sessionID);
      if (!r?.context || !output.message?.id) return;
      output.parts.push({
        id: partId(),
        messageID: output.message.id,
        sessionID,
        type: "text",
        text: r.context,
        synthetic: true,
      });
    },
  };
};
