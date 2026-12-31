// SPDX-License-Identifier: AGPL-3.0-or-later
// The card that asks whether a project's own checks may run, what its answer
// posts, and the line and button in the session controls after a no.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp } from "./harness.mjs";

const session = () => ({ info: { id: "sid1" }, confirmCards: new Map() });

const request = (args = {}) => ({
  type: "confirm_request", confirm_id: "c1", tool: "project_checks",
  args: { checks: ["npm test", "eslint"], can_remember: true, ...args }, diff: null, exact: true,
});

function app() {
  const posts = [];
  const { window } = loadApp({
    fetchImpl: async (url, init) => {
      if (String(url).endsWith("/confirm")) posts.push(JSON.parse(init.body));
      return { ok: true, status: 200, json: async () => ({}), text: async () => "" };
    },
  });
  return { window, posts };
}

const tick = () => new Promise((r) => setTimeout(r, 0));

test("the card names the checks and offers to keep the answer, box ticked", () => {
  const { window } = app();
  const card = window.buildConfirmCard(session(), request());
  assert.ok(card.classList.contains("checks-card"));
  assert.match(card.textContent, /npm test, eslint/);
  assert.match(card.textContent, /checks added later/);
  assert.equal(card.querySelector("input[type=checkbox]").checked, true);
});

test("the card says in its own words what a check downloads first, and from where", () => {
  const { window } = app();
  for (const [own_sources, from] of [[false, "nuget.org"], [true, "the project's package sources"]]) {
    const card = window.buildConfirmCard(session(), request({ downloads: [{ sdks: "Some.Sdk 1.2.3", own_sources }] }));
    const line = `dotnet build first downloads the SDK Some.Sdk 1.2.3 from ${from}.`;
    assert.ok([...card.querySelectorAll(".ask-say")].some((p) => p.textContent === line), line);
  }
});

test("the page says in its own words which files were left out", () => {
  const { window } = app();
  const s = { ...session(), feedEl: window.document.createElement("div") };
  for (const [names, count, say] of [
    ["package.json", 1, "Left out, because it is a link to another computer: package.json."],
    ["a, b", 2, "Left out, because they are links to another computer: a, b."],
  ]) {
    window.handleCoderEvent(s, { type: "info", code: "links_left_out", names, count, text: "raw" });
    assert.equal(s.feedEl.lastElementChild.textContent, say);
  }
});

test("a session that cannot keep the answer offers no box and posts none", async () => {
  const { window, posts } = app();
  const card = window.buildConfirmCard(session(), request({ can_remember: false }));
  assert.equal(card.querySelector("input[type=checkbox]"), null);
  card.querySelector(".buttons button").click();
  await tick(); await tick();
  assert.deepEqual(posts, [{ confirm_id: "c1", approved: true, remember: false }]);
});

test("the answer posts the box and leaves a line that says it", async () => {
  const { window, posts } = app();
  const s = session();
  const card = window.buildConfirmCard(s, request());
  const feed = window.document.createElement("div");
  feed.append(card);
  const [run, skip] = card.querySelectorAll(".buttons button");
  skip.click();
  await tick(); await tick();
  assert.deepEqual(posts, [{ confirm_id: "c1", approved: false, remember: true }]);
  assert.match(feed.querySelector(".answer > summary").textContent, /checks will not run/);
  assert.match(feed.querySelector(".answer > .step-body").textContent, /npm test, eslint/);
  assert.ok(run.disabled);
});

test("a question that ended without an answer says so", () => {
  const { window } = app();
  const s = session();
  const feed = window.document.createElement("div");
  feed.append(window.buildConfirmCard(s, request()));
  window.resolveConfirmCard(s, "c1", false, true);
  assert.match(feed.querySelector(".answer .note.warn").textContent, /No answer: the checks did not run/);
});

test("no button of the card takes the focus by itself", () => {
  const { window } = app();
  const s = { ...session(), feedEl: window.document.body };
  const card = window.buildConfirmCard(s, request());
  window.document.body.appendChild(card);
  window.revealConfirmCard(s, card, true);
  assert.equal(window.document.activeElement, card);
});

test("the page says in its own words when the model is given the project notes", () => {
  const { window } = app();
  const s = { ...session(), feedEl: window.document.createElement("div") };
  const line = (code) => {
    window.handleCoderEvent(s, { type: "info", code, file: "LOCALCODER.md", text: "raw" });
    return s.feedEl.lastElementChild.textContent;
  };
  assert.equal(line("notes_given"), "Project notes: LOCALCODER.md is given to the model.");
  assert.equal(line("notes_info"),
    "Project notes: LOCALCODER.md is given to the model, as information only.");
  line("notes_given");
  assert.equal(s.feedEl.childElementCount, 3);
  assert.equal(line("notes_declined"), "raw");
});

test("a line about the project's check is in the page's words, with its command folded behind it", () => {
  const { window } = app();
  const s = { ...session(), feedEl: window.document.createElement("div") };
  window.handleCoderEvent(s, { type: "info", code: "check_passed", command: "python -m pytest -q", text: "verification passed: raw" });
  window.handleCoderEvent(s, { type: "info", code: "tests_failed", round: 2, count: 3, text: "raw" });
  const [passed, failed] = s.feedEl.querySelectorAll(".feed-info");
  const fold = passed.querySelector("details");
  assert.equal(fold.open, false);
  assert.equal(fold.querySelector("summary").textContent, "The project's check passed");
  assert.equal(fold.querySelector("code").textContent, "python -m pytest -q");
  assert.equal(failed.textContent, "Tests of this task fail (3). The coder corrects it (round 2)");
});
