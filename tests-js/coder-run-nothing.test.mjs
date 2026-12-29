// SPDX-License-Identifier: AGPL-3.0-or-later
// The switch "run nothing" at the composer and the button "Run the tests" on the last line of a task.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, runScript } from "./harness.mjs";

const ticks = async (n = 6) => { for (let i = 0; i < n; i++) await new Promise((r) => setTimeout(r, 0)); };

function open({ running = 0, ok = true } = {}) {
  const calls = [];
  const { window: win } = loadApp({ fetchImpl: async (url, opts = {}) => {
    const body = opts.body && JSON.parse(opts.body);
    if (opts.method === "POST") calls.push({ url: String(url), body });
    const own = !!body && "run_nothing" in body;
    const good = ok || !own;
    const answer = !own ? {} : good
      ? { id: "s1", run_nothing: body.run_nothing, commands_running: running } : { detail: "gone" };
    return { ok: good, status: good ? 200 : 409, statusText: "x", json: async () => answer, text: async () => "" };
  } });
  runScript(win, `
    coder.sessions.set("s1", { info: { id: "s1", cwd: "/root", model: "m", total_tokens: 0, turns: 0,
        patch_mode: false, backend_info: { backend: "local" } },
      busy: false, feedEl: document.createElement("div"), confirmCards: new Map(), pendingCards: [], eventLog: [] });
    window.__s = coder.sessions.get("s1");
    activateSession("s1");
  `);
  return { win, calls, s: win.__s, btn: win.document.getElementById("coder-run-nothing"),
           said: () => win.document.getElementById("toast").textContent };
}

for (const [running, words] of [[0, null], [1, "1 background command is still running. Stop it under \"bg\"."], [3, "3 background commands are still running. Stop them under \"bg\"."]]) {
  test(`the switch posts run_nothing and names ${running} running commands`, async () => {
    const page = open({ running });
    assert.equal(page.btn.getAttribute("aria-pressed"), "false");
    page.btn.click();
    await ticks();
    assert.deepEqual(page.calls.at(-1).body, { run_nothing: true });
    assert.equal(page.said(), "The coder runs nothing until you turn this off" + (words ? `. ${words}` : ""));
  });
}

test("the switch follows the event of another window", () => {
  const { win, s, btn } = open();
  for (const on of [true, false]) {
    win.handleCoderEvent(s, { type: "run_nothing", on });
    assert.equal(btn.getAttribute("aria-pressed"), String(on));
    assert.equal(btn.classList.contains("active"), on);
  }
  assert.equal(win.document.getElementById("coder-plan").getAttribute("aria-pressed"), "false");
});

test("a change that fails leaves the switch and says so", async () => {
  const page = open({ ok: false });
  page.btn.click();
  await ticks();
  assert.equal(page.btn.getAttribute("aria-pressed"), "false");
  assert.equal(page.said(), "Could not change \"run nothing\": gone");
});

test("the last line offers to run the tests, and the click shows as a message", async () => {
  const { win, calls, s } = open();
  win.handleCoderEvent(s, { type: "final", text: "Done.", ok: true, end: "finished", changed_files: ["calc.py"],
                            tests: { why: { group: "order", text: "your task says \"Do not run any tests.\"", names: ["Do not run any tests."] } } });
  win.handleCoderEvent(s, { type: "keep_fixing", id: "f1", tests: true });
  const btn = s.feedEl.querySelector(".feed-final button");
  assert.equal(btn.textContent, "Run the tests");
  btn.click();
  await ticks();
  assert.deepEqual(calls.at(-1), { url: "/api/coder/sessions/s1/keep-fixing", body: { id: "f1" } });
  win.handleCoderEvent(s, { type: "keep_fixing", id: null, started: true, tests: true });
  assert.ok(!s.feedEl.querySelector(".feed-final button"));
  assert.ok(s.busy && s.feedEl.textContent.includes("Run the tests"));
  assert.match(win.coderLogToMarkdown(s.eventLog, "# t"), /\*\*: Run the tests/);
});
