// SPDX-License-Identifier: AGPL-3.0-or-later
// Every open coder session is followed, however many there are, and only the one on
// screen is drawn while its text comes in.
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp } from "./harness.mjs";

const wait = (ms = 30) => new Promise((r) => setTimeout(r, ms));

function eventsFetch() {
  const open = new Set();
  const impl = async (url, opts = {}) => {
    const m = /\/api\/coder\/sessions\/([^/]+)\/events\?/.exec(String(url));
    if (!m) return { ok: true, status: 200, json: async () => ({ sessions: [] }) };
    open.add(m[1]);
    opts.signal?.addEventListener("abort", () => open.delete(m[1]));
    return { ok: true, status: 200, body: { getReader: () => ({ read: () => new Promise(() => {}), cancel() {} }) } };
  };
  return { impl, open };
}

function page(ids) {
  const { impl, open } = eventsFetch();
  const { window } = loadApp({ fetchImpl: impl });
  for (const id of ids) window.registerSession({ id, cwd: "Z:/" + id, busy: false }, { replay: false });
  const session = (id) => window.eval("coder").sessions.get(id);
  return { window, open, session };
}

test("every session is followed, whichever is on screen", async () => {
  const { window, open } = page(["a", "b", "c", "d", "e", "f"]);
  window.activateSession("e");
  await wait();
  window.activateSession("a");
  await wait();
  assert.deepEqual([...open].sort(), ["a", "b", "c", "d", "e", "f"]);
});

test("the session on screen is drawn once for many words, another when it is shown", async () => {
  const { window, session } = page(["a", "b"]);
  window.activateSession("a");
  let drawn = 0;
  const parse = window.marked.parse;
  window.marked.parse = (s) => { drawn += 1; return parse(s); };
  for (const id of ["a", "b"]) for (let i = 0; i < 50; i++) window.handleCoderEvent(session(id), { type: "token", text: `w${i} ` });
  await wait();
  assert.ok(drawn >= 1 && drawn < 10, `drawn ${drawn} times for 100 words`);
  assert.match(session("a").feedEl.textContent, /w49/);
  assert.doesNotMatch(session("b").feedEl.textContent, /w49/);
  window.activateSession("b");
  assert.match(session("b").feedEl.textContent, /w0 .*w49/);
});

test("a text is complete in the feed of a session nobody looks at", async () => {
  const { window, session } = page(["a", "b"]);
  window.activateSession("a");
  window.handleCoderEvent(session("b"), { type: "token", text: "All " });
  window.handleCoderEvent(session("b"), { type: "token", text: "done." });
  window.handleCoderEvent(session("b"), { type: "info", text: "next" });
  assert.match(session("b").feedEl.textContent, /All done\..*next/);
});
