// SPDX-License-Identifier: AGPL-3.0-or-later
// Coder page: an info text is shown once per task (the breaker line, the
// sensitive-files notice), a warn-coded status leaves a persistent line, and
// the Start button names the model while it loads.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, loadAppWithPages } from "./harness.mjs";

function session(window, id = "s1") {
  const feedEl = window.document.createElement("div");
  return { info: { id, cwd: "Z:/proj", mode: "log" }, feedEl, pendingCards: [], busy: true,
           eventLog: [], confirmCards: new Map(), inlineBrowserAttempted: true };
}

function infoLines(s) {
  return [...s.feedEl.querySelectorAll(".feed-info")].map((n) => n.textContent);
}

const NOTICE = "This session changed files a passing check cannot vouch for - " +
  "review these by hand before trusting the result:\n  Test files (x):\n    - tests/test_a.py";
const BREAKER = "[circuit breaker: run_shell failed 3 times in a row - stopping so you can take a look.]";

function final(window, s, text) {
  window.handleCoderEvent(s, { type: "final", ok: false, text, turns: 3,
    total_tokens: 10, changed_files: [] });
}

test("a breaker info line followed by the final shows the line once", () => {
  const { window } = loadApp();
  const s = session(window);
  window.handleCoderEvent(s, { type: "user", text: "go" });
  window.handleCoderEvent(s, { type: "info", text: BREAKER });
  final(window, s, BREAKER);
  assert.equal(infoLines(s).filter((l) => l === BREAKER).length, 1, JSON.stringify(infoLines(s)));
});

test("an info text that differs from the final reason shows both", () => {
  const { window } = loadApp();
  const s = session(window);
  window.handleCoderEvent(s, { type: "user", text: "go" });
  window.handleCoderEvent(s, { type: "info", text: "the model did not call any tool" });
  final(window, s, "Stopped for another reason.");
  const lines = infoLines(s);
  assert.ok(lines.includes("the model did not call any tool"), JSON.stringify(lines));
  assert.ok(lines.includes("Stopped for another reason."), JSON.stringify(lines));
});

test("a turn-limit end shows the record and the notice once", () => {
  const { window } = loadApp();
  const s = session(window);
  window.handleCoderEvent(s, { type: "user", text: "go" });
  window.handleCoderEvent(s, { type: "info", text: NOTICE });
  final(window, s, "Summary of work.\n\n[max_turns=5 reached]\n\n[session record: 1 file(s) changed: a.py]\n\n" + NOTICE);
  const lines = infoLines(s);
  assert.equal(lines.filter((l) => l.includes("cannot vouch for")).length, 1, JSON.stringify(lines));
  assert.equal(lines.filter((l) => l.includes("session record")).length, 1, JSON.stringify(lines));
});

test("the shown set resets on the next user message", () => {
  const { window } = loadApp();
  const s = session(window);
  window.handleCoderEvent(s, { type: "user", text: "one" });
  window.handleCoderEvent(s, { type: "info", text: BREAKER });
  window.handleCoderEvent(s, { type: "user", text: "two" });
  window.handleCoderEvent(s, { type: "info", text: BREAKER });
  assert.equal(infoLines(s).filter((l) => l === BREAKER).length, 2);
});

test("a warn-coded status leaves one persistent line per text; other statuses do not", () => {
  const { window } = loadApp();
  const s = session(window);
  window.handleCoderEvent(s, { type: "user", text: "go" });
  const warn = { type: "status", text: "runs partly from disk", code: "load_degraded",
                 args: { model: "m", offloaded: 1, total: 2 } };
  window.handleCoderEvent(s, warn);
  window.handleCoderEvent(s, { type: "status", text: "Loading model...", code: "loading_model" });
  window.handleCoderEvent(s, warn);
  window.handleCoderEvent(s, { type: "status", text: "window short", code: "window_short",
                               args: { have: 1, wanted: 2 } });
  const lines = infoLines(s);
  assert.equal(lines.length, 2, JSON.stringify(lines));
  assert.ok(!lines.some((l) => /Loading model/.test(l)));
});

test("Start names the model while the session POST is pending", async () => {
  let release;
  const gate = new Promise((r) => { release = r; });
  const fetchImpl = async (url, opts = {}) => {
    if (String(url) === "/api/coder/sessions" && (opts.method || "GET") === "POST") {
      await gate;
      return { ok: false, status: 500, json: async () => ({ detail: "x" }), text: async () => "x" };
    }
    return { ok: true, status: 200, json: async () => ({}), text: async () => "" };
  };
  const { window: win } = loadAppWithPages({ fetchImpl });
  win.document.getElementById("setup-cwd").value = "/tmp/project";
  const sel = win.document.getElementById("setup-model");
  const opt = win.document.createElement("option");
  opt.value = "tiny-model"; opt.textContent = "tiny-model";
  sel.appendChild(opt);
  sel.value = "tiny-model";
  const pending = win.startCoderSession();
  await new Promise((r) => setTimeout(r, 0));
  assert.match(win.document.getElementById("setup-start").textContent, /Loading tiny-model/);
  release();
  await pending.catch(() => {});
});
