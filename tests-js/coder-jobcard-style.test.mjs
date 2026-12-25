// SPDX-License-Identifier: AGPL-3.0-or-later
// The line of a background job reads on both themes (the address uses the theme's link
// colour, Stop is the themed danger button) and a turn that reasoned and then called a tool
// shows "Thoughts", not "Thinking...", once it is over.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { loadApp } from "./harness.mjs";

const css = readFileSync(new URL("../localm/plugins/gui/static/style.css", import.meta.url), "utf8");

test("the job line's address is a link in the theme's link colour and Stop is the themed danger button", () => {
  const { window } = loadApp();
  const row = window.buildCoderJobRow({ id: "job_s", label: "x", state: "running",
    disposition: "with_run", ports: [{ url: "http://localhost:8080" }] });
  const link = row.querySelector(".job-addresses a");
  assert.ok(link && row.classList.contains("coder-job"));
  assert.match(css, /:where\(a:any-link\) \{ color: var\(--link\); \}/);
  assert.doesNotMatch(css, /\.job-addresses a[^{]*\{[^}]*color:/);
  const stop = row.querySelector("button[data-action=stop]");
  assert.ok(stop.classList.contains("btn-secondary") && stop.classList.contains("btn-danger"),
            "Stop must carry the themed button classes: " + stop.className);
});

function coderSession(window) {
  const s = { info: { id: "sid1" }, confirmCards: new Map(), pendingCards: [], eventLog: [],
              busy: true, liveText: "", liveReasoning: "" };
  s.feedEl = window.document.createElement("div");
  return s;
}

test("a turn that reasoned and went straight to a tool call reads Thoughts, not Thinking", () => {
  const { window } = loadApp();
  const s = coderSession(window);
  window.handleCoderEvent(s, { type: "reasoning", text: "I should start the server." });
  window.paintLiveBlock(s);
  assert.equal(s.feedEl.querySelector(".think-block summary").textContent, "Thinking…");
  window.handleCoderEvent(s, { type: "tool_call", tool: "run_shell", call_id: "c1", args: {} });
  assert.equal(s.feedEl.querySelector(".think-block summary").textContent, "Thoughts");
  assert.equal(s.feedEl.querySelector(".think-block").open, false);
});

test("FIRES-CONTROL: a turn still reasoning keeps reading Thinking", () => {
  const { window } = loadApp();
  const s = coderSession(window);
  window.handleCoderEvent(s, { type: "reasoning", text: "still going" });
  window.handleCoderEvent(s, { type: "reasoning", text: " and going" });
  window.paintLiveBlock(s);
  assert.equal(s.feedEl.querySelector(".think-block summary").textContent, "Thinking…");
});
