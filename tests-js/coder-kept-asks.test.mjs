// SPDX-License-Identifier: AGPL-3.0-or-later
// The line about tools that went missing from the project's always_confirm (app/coder.js
// showKeptAsks): under the last line of a task, at the start of a later session, with two buttons.
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp } from "./harness.mjs";

const LINE = "During a task these went missing from always_confirm: edit_file, git_push. The coder still asks each time before these tools.";

function session(window, info = {}) {
  const feedEl = window.document.createElement("div");
  return { info: { id: "s1", cwd: "Z:/proj", mode: "log", ...info }, feedEl, pendingCards: [], busy: true,
           eventLog: [], confirmCards: new Map(), inlineBrowserAttempted: true };
}
const rows = (s) => [...s.feedEl.querySelectorAll(".asks-kept")];
const end = (window, s, more = {}) => window.handleCoderEvent(s, {
  type: "final", ok: true, end: "finished", text: `Done.\n\n[${LINE}]`, turns: 1, total_tokens: 1, changed_files: [], ...more });
const kept = { type: "info", code: "asks_kept", text: LINE, names: ["edit_file", "git_push"] };

test("it stands under the last line of the task, once", () => {
  const { window } = loadApp();
  const s = session(window);
  window.handleCoderEvent(s, kept);
  assert.equal(rows(s).length, 0);
  end(window, s, { ok: false, end: "not finished" });
  assert.equal(rows(s).length, 1);
  assert.equal(s.feedEl.lastElementChild, rows(s)[0]);
  assert.equal(rows(s)[0].querySelector("span:not([aria-hidden])").textContent, LINE);
  assert.deepEqual([...rows(s)[0].querySelectorAll("button")].map((b) => b.textContent), ["Put them back", "Stop asking every time"]);
  assert.equal([...s.feedEl.querySelectorAll(".feed-info")].filter((n) => n.textContent.includes("always_confirm")).length, 0);
  end(window, s);
  assert.equal(rows(s).length, 1);
});

test("a page that was loaded again shows it as long as names are kept", () => {
  const { window } = loadApp();
  const s = session(window, { asks_kept: ["edit_file"] });
  window.handleCoderEvent(s, { type: "replay_done" });
  assert.equal(rows(s).length, 1);
  window.handleCoderEvent(s, { type: "asks_settled", names: [] });
  assert.equal(rows(s).length, 0);
  window.handleCoderEvent(s, { type: "replay_done" });
  assert.equal(rows(s).length, 0);
});

test("what a page that is loaded again replays does not bring an answered line back", () => {
  const { window } = loadApp();
  const s = session(window, { asks_kept: [] });
  s.replaying = true;
  window.handleCoderEvent(s, kept);
  end(window, s);
  window.handleCoderEvent(s, { type: "replay_done" });
  assert.equal(rows(s).length, 0);
});

test("the end of a replay brings what the server keeps now", () => {
  const { window } = loadApp();
  const s = session(window, { asks_kept: [] });
  window.handleCoderEvent(s, { type: "replay_done", asks_kept: ["git_push"] });
  assert.match(rows(s)[0].textContent, /always_confirm: git_push\./);
  window.handleCoderEvent(s, { type: "replay_done", asks_kept: [] });
  assert.equal(rows(s).length, 0);
});

test("the button that goes on with the tests stays on the last line", () => {
  const { window } = loadApp();
  const s = session(window);
  window.handleCoderEvent(s, kept);
  end(window, s, { ok: false, end: "tests fail" });
  window.handleCoderEvent(s, { type: "keep_fixing", id: "k1" });
  assert.equal(rows(s)[0].querySelectorAll("button").length, 2);
  assert.equal(s.feedEl.querySelectorAll(".feed-final:not(.asks-kept) button").length, 1);
  window.handleCoderEvent(s, { type: "keep_fixing" });
  assert.equal(rows(s)[0].querySelectorAll("button").length, 2);
});

for (const [at, putBack] of [[0, true], [1, false]]) {
  test(`button ${at} sends its answer, and a failure leaves the line`, async () => {
    const sent = [];
    let ok = false;
    const { window } = loadApp({ fetchImpl: async (url, opts) => {
      if (String(url).endsWith("/kept-asks")) sent.push([String(url), JSON.parse(opts.body)]);
      return { ok, status: ok ? 200 : 409, json: async () => (ok ? { asks_kept: [] } : { detail: "disk full" }), text: async () => "" };
    } });
    const s = session(window, { asks_kept: ["edit_file"] });
    window.handleCoderEvent(s, { type: "replay_done" });
    const press = async () => {
      rows(s)[0].querySelectorAll("button")[at].click();
      await new Promise((r) => setTimeout(r, 10));
    };
    await press();
    assert.equal(rows(s).length, 1);
    assert.equal(rows(s)[0].querySelectorAll("button:disabled").length, 0);
    ok = true;
    await press();
    assert.equal(rows(s).length, 0);
    assert.deepEqual(sent, [0, 1].map(() => ["/api/coder/sessions/s1/kept-asks", { put_back: putBack, names: ["edit_file"] }]));
  });
}
