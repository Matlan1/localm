// SPDX-License-Identifier: AGPL-3.0-or-later
// The turn-limit card: a coder task at its turn limit asks for more turns (a
// number, or no limit) or a stop, and answers through the /confirm route.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp } from "./harness.mjs";

const session = () => ({ info: { id: "sid1" }, confirmCards: new Map() });

const request = (extra = {}) => ({
  type: "confirm_request", confirm_id: "t1", tool: "turn_limit",
  args: { turns: 40, max_turns: 40, extend_by: 40 }, diff: null, ...extra,
});

function app() {
  const posts = [];
  const { window } = loadApp({
    fetchImpl: async (url, init) => {
      if (String(url).endsWith("/confirm") && init && init.method === "POST") {
        posts.push({ url: String(url), body: JSON.parse(init.body) });
      }
      return { ok: true, status: 200, json: async () => ({}), text: async () => "" };
    },
  });
  return { window, posts };
}

const tick = () => new Promise((r) => setTimeout(r, 0));

/** The line that an answered card left in the feed it stood in. */
const left = (feed) => feed.querySelector(".answer:last-child > summary").textContent;

function shown(window, s, ev) {
  const feed = window.document.createElement("div");
  feed.append(window.buildConfirmCard(s, ev));
  return { feed, card: feed.firstChild };
}

function buttons(card) {
  const [extend, unlimited, stop] = card.querySelectorAll(".turn-limit-actions button");
  return { extend, unlimited, stop, input: card.querySelector(".turn-limit-input") };
}

test("a turn_limit request renders the turn-limit card, not an approval card", () => {
  const { window } = app();
  const card = window.buildConfirmCard(session(), request());
  assert.ok(card.classList.contains("turn-limit-card"));
  assert.equal(card.querySelector(".always-allow"), null);
  assert.match(card.querySelector(".turn-limit-body").textContent, /40 of its 40 turns/);
  assert.equal(buttons(card).input.value, "40");
});

test("Continue posts the number typed, and the line it leaves says so", async () => {
  const { window, posts } = app();
  const s = session();
  const { feed, card } = shown(window, s, request());
  const b = buttons(card);
  b.input.value = "15";
  b.extend.click();
  await tick(); await tick();
  assert.equal(posts.length, 1);
  assert.match(posts[0].url, /\/api\/coder\/sessions\/sid1\/confirm$/);
  assert.deepEqual(posts[0].body, { confirm_id: "t1", approved: true, extend_by: 15 });
  assert.ok(card.classList.contains("answered"));
  assert.match(left(feed), /15 more turns/);
});

test("No limit posts 0 and Stop posts a rejection", async () => {
  const { window, posts } = app();
  const s = session();
  const first = shown(window, s, request());
  buttons(first.card).unlimited.click();
  await tick(); await tick();
  assert.deepEqual(posts[0].body, { confirm_id: "t1", approved: true, extend_by: 0 });
  assert.match(left(first.feed), /no turn limit/);
  const second = shown(window, s, request({ confirm_id: "t2" }));
  buttons(second.card).stop.click();
  await tick(); await tick();
  assert.deepEqual(posts[1].body, { confirm_id: "t2", approved: false });
  assert.match(left(second.feed), /Stopped at the turn limit/);
});

for (const bad of ["-3", "", "  ", "2.5"]) {
  test(`a "More turns" value of ${JSON.stringify(bad)} is not posted`, async () => {
    const { window, posts } = app();
    const card = window.buildConfirmCard(session(), request());
    const b = buttons(card);
    b.input.value = bad;
    b.extend.click();
    await tick();
    assert.equal(posts.length, 0);
    assert.ok(!card.classList.contains("answered"));
  });
}

test("a confirm_resolved from the server (another tab, a timeout) resolves the card", () => {
  const { window } = app();
  const s = session();
  const { feed, card } = shown(window, s, request());
  window.resolveConfirmCard(s, "t1", false, true, null, null);
  assert.ok(card.classList.contains("answered"));
  assert.match(left(feed), /No answer/);
});

test("the turn-limit lines of a final text are notes, apart from the model's reply", () => {
  const { window } = app();
  const stopped = window.splitFinalNotes(
    "All files read.\n\n[stopped by user at the turn limit (4 turns)]\n\n[session record: no files changed]");
  assert.equal(stopped.body, "All files read.");
  assert.equal(stopped.notes.length, 2);
  const ended = window.splitFinalNotes(
    "Half done.\n\n[turn limit: This task used all 3 turns of its turn limit. 0 means no turn limit.]"
    + "\n\n[max_turns=3 reached]");
  assert.equal(ended.body, "Half done.");
  assert.equal(ended.notes.length, 2);
});
