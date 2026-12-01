// SPDX-License-Identifier: AGPL-3.0-or-later
// The model picker and the Coder page answer the server's load questions with
// one loop (confirmLoadLoop in models-sidebar.js). These tests pin that both
// call it and that neither keeps a loop of its own, so the two cannot drift.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

import { loadApp, runScript } from "./harness.mjs";

const APP = join(dirname(fileURLToPath(import.meta.url)), "..",
  "localm", "plugins", "gui", "static", "app");
const read = (name) => readFileSync(join(APP, name), "utf-8");

function body(src, signature) {
  const start = src.indexOf(signature);
  assert.ok(start >= 0, `${signature} exists`);
  const next = src.indexOf("\nexport async function ", start + signature.length);
  const nextFn = src.indexOf("\nasync function ", start + signature.length);
  const ends = [next, nextFn].filter((n) => n > 0);
  return src.slice(start, ends.length ? Math.min(...ends) : undefined);
}

test("the shared loop is defined once, in models-sidebar.js", () => {
  assert.match(read("models-sidebar.js"), /export async function confirmLoadLoop\(/);
  assert.doesNotMatch(read("coder.js"), /function confirmLoadLoop\(/);
});

test("switchModel runs its questions through the shared loop", () => {
  const sw = body(read("models-sidebar.js"), "export async function switchModel(");
  assert.match(sw, /await confirmLoadLoop\(/);
  assert.doesNotMatch(sw, /while \(data\.status === "confirm_required"\)/);
  assert.doesNotMatch(sw, /new Set\(|ramAsks/);
});

test("the Coder page's session start and model switch run through the shared loop", () => {
  const src = read("coder.js");
  assert.match(src, /import \{[^}]*\bconfirmLoadLoop\b[^}]*\} from "\.\/models-sidebar\.js"/);
  assert.match(body(src, "async function _postConfirmingModelLoad("), /await confirmLoadLoop\(/);
  assert.match(body(src, "export async function startCoderSession("), /_postConfirmingModelLoad\(/);
  assert.match(body(src, "export async function postSessionModel("), /_postConfirmingModelLoad\(/);
  assert.doesNotMatch(src, /answered\.has\(|new Set\(\);\s*while \(_needsModelConfirm/);
});

test("the loop asks each reason once and collects the answers", async () => {
  const { window } = loadApp();
  runScript(window, `
    window.__out = (async () => {
      const posts = [];
      const replies = [{ q: { reason: "ram_short" } }, { q: { reason: "unload_ask" } }, { done: true }];
      const done = await confirmLoadLoop({
        post: async (a) => { posts.push({ ...a }); return replies[posts.length - 1]; },
        question: (r) => r.q || null,
        ask: async (q) => (q.reason === "ram_short" ? { ram_ok: true } : { force: true }),
        repeatError: () => "repeated",
      });
      const again = [{ q: { reason: "ram_short" } }, { q: { reason: "ram_short" } }];
      let n = 0;
      let failure = "";
      try {
        await confirmLoadLoop({
          post: async () => again[n++], question: (r) => r.q || null,
          ask: async () => ({ ram_ok: true }), repeatError: () => "repeated",
        });
      } catch (e) { failure = e.message; }
      return { posts, answers: done.answers, resp: done.resp, failure, n };
    })();`);
  const out = await window.__out;
  assert.deepEqual(JSON.parse(JSON.stringify(out.posts)),
    [{}, { ram_ok: true }, { ram_ok: true, force: true }]);
  assert.deepEqual(JSON.parse(JSON.stringify(out.answers)), { ram_ok: true, force: true });
  assert.equal(out.failure, "repeated");
  assert.equal(out.n, 2, "stopped after the repeat, no third post");
});

test("a declined question resolves to null and posts nothing more", async () => {
  const { window } = loadApp();
  runScript(window, `
    window.__out = (async () => {
      let posts = 0;
      const done = await confirmLoadLoop({
        post: async () => { posts += 1; return { q: { reason: "ram_short" } }; },
        question: (r) => r.q || null, ask: async () => null, repeatError: () => "x",
      });
      return { done, posts };
    })();`);
  const out = await window.__out;
  assert.equal(out.done, null);
  assert.equal(out.posts, 1);
});
