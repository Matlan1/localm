// SPDX-License-Identifier: AGPL-3.0-or-later
// The card that asks whether files may be read from another computer, and what
// its answer posts.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp } from "./harness.mjs";

const session = () => ({ info: { id: "sid1" }, confirmCards: new Map() });

const SHARE = "\\\\server\\share";
const CONNECTS = "To read them, this computer connects to that one, and Windows signs in there with your account.";

const request = (args = {}) => ({
  type: "confirm_request", confirm_id: "c1", tool: "project_links",
  args: { first: "package.json", more: 2, shares: [SHARE], include: false, can_remember: true, ...args },
  diff: null, exact: true,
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

const said = (card) => [...card.querySelectorAll("p.ask-say")].map((p) => p.textContent);

test("the card asks with the files, the share on a line of its own and the box", () => {
  const { window } = app();
  const card = window.buildConfirmCard(session(), request());
  assert.ok(card.classList.contains("links-card"));
  assert.equal(card.querySelector(".title").textContent, "Read files from another computer?");
  assert.deepEqual(said(card), [
    "package.json and 2 more files in this project are links to another computer:", SHARE, CONNECTS]);
  assert.equal(card.querySelector("p.ask-share").textContent, SHARE);
  assert.deepEqual([...card.querySelectorAll(".buttons button")].map((b) => b.textContent), ["Read", "Don't read"]);
  assert.match(card.textContent, /don't ask again for this folder/);
  assert.equal(card.querySelector("input[type=checkbox]").checked, false);
});

test("one file, one more file and an include each have their first sentence", () => {
  const { window } = app();
  const first = (args) => said(window.buildConfirmCard(session(), request(args)))[0];
  assert.equal(first({ more: 0 }), "package.json in this project is a link to another computer:");
  assert.equal(first({ more: 1 }), "package.json and 1 more file in this project are links to another computer:");
  assert.equal(first({ first: "main.cpp", more: 0, include: true }),
    "main.cpp includes a file from another computer:");
});

test("the answer posts the box and leaves a line that says it", async () => {
  const { window, posts } = app();
  const s = session();
  const card = window.buildConfirmCard(s, request());
  const feed = window.document.createElement("div");
  feed.append(card);
  const [, dont] = card.querySelectorAll(".buttons button");
  dont.click();
  await tick(); await tick();
  assert.deepEqual(posts, [{ confirm_id: "c1", approved: false, remember: false }]);
  assert.match(feed.querySelector(".answer > summary").textContent, /Read files from another computer\?/);
  assert.match(feed.querySelector(".answer > summary").textContent, /you said no/);
});

test("a session that cannot keep the answer offers no box and posts none", async () => {
  const { window, posts } = app();
  const card = window.buildConfirmCard(session(), request({ can_remember: false }));
  assert.equal(card.querySelector("input[type=checkbox]"), null);
  card.querySelector(".buttons button").click();
  await tick(); await tick();
  assert.deepEqual(posts, [{ confirm_id: "c1", approved: true, remember: false }]);
});
