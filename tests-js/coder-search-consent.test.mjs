// SPDX-License-Identifier: AGPL-3.0-or-later
// The coder's question before the first web search: the sentences and the three
// answers on the approval card, and what each answer posts.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp } from "./harness.mjs";

const offer = {
  choice_needed: true,
  wikipedia: true,
  services: [
    { id: "parallel", label: "Parallel", words: "train" },
    { id: "keenable", label: "Keenable", words: "train" },
    { id: "exa", label: "Exa", words: "train" },
    { id: "you", label: "You.com", words: "train" },
  ],
};

const request = (extra = {}) => ({
  type: "confirm_request", confirm_id: "c1", tool: "web_search",
  args: { query: "q" }, diff: null, exact: true, search_offer: offer, ...extra,
});

function app() {
  const posted = [];
  const fetchImpl = async (url, opts = {}) => {
    if (String(url).endsWith("/confirm")) posted.push(JSON.parse(opts.body));
    return { ok: true, status: 200, json: async () => ({}), text: async () => "" };
  };
  const { window } = loadApp({ fetchImpl });
  const session = { info: { id: "sid1" }, confirmCards: new Map() };
  return { window, session, posted };
}

const settle = () => new Promise((r) => setTimeout(r, 0));

test("the card says who gets the words and offers three answers", () => {
  const { window, session } = app();
  const card = window.buildConfirmCard(session, request());
  const said = [...card.querySelectorAll(".web-ask-say")].map((p) => p.textContent);
  assert.deepEqual(said, [
    "Your search words leave this computer and go to Parallel. " +
      "If it does not answer: Keenable, Exa or You.com, last Wikipedia.",
    "These companies keep your search words and may use them to train AI. " +
      "Keenable is for personal use only.",
    "Your choice is kept, also for scheduled jobs and connected apps. " +
      "Change it any time in Settings.",
  ]);
  const buttons = [...card.querySelectorAll(".buttons button")].map((b) => b.firstChild.textContent);
  assert.deepEqual(buttons, ["Choose services", "Deny", "Only Wikipedia", "Allow"]);
  assert.equal(card.querySelector(".always-allow"), null);
});

for (const [index, expected] of [
  [1, { approved: false, always_allow: false }],
  [2, { approved: true, always_allow: false, search_choice: "wikipedia" }],
  [3, { approved: true, always_allow: false, search_choice: "all" }],
]) {
  test(`answer button ${index} posts its answer`, async () => {
    const { window, session, posted } = app();
    const card = window.buildConfirmCard(session, request());
    card.querySelectorAll(".buttons button")[index].onclick();
    await settle();
    assert.deepEqual(posted, [{ confirm_id: "c1", ...expected }]);
  });
}

test("a card without an offer has two answers, and Allow names no choice", async () => {
  const { window, session, posted } = app();
  const card = window.buildConfirmCard(session, request({ search_offer: null }));
  assert.equal(card.querySelector(".web-ask-say"), null);
  const [yes, , ...more] = card.querySelectorAll(".buttons button");
  assert.equal(more.length, 0);
  yes.onclick();
  await settle();
  assert.deepEqual(posted, [{ confirm_id: "c1", approved: true, always_allow: false }]);
});
