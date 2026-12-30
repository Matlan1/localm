// SPDX-License-Identifier: AGPL-3.0-or-later
// What the server started without, on the page (app/start-notes.js): one card per note from
// GET /api/start-notes, and for a plugin left off a button that turns it on.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages } from "./harness.mjs";

const NOTES = [
  { kind: "port_moved", params: { port: 8642, instead: 8643 } },
  { kind: "start_model_gone", params: { model: "old", instead: "" } },
  { kind: "start_model_ended", params: { model: "big" } },
  { kind: "plugin_off", params: { name: "alpha" } },
];

async function page(notes) {
  const sent = [];
  const reply = (body) => ({ ok: true, status: 200, statusText: "", json: async () => body,
    text: async () => JSON.stringify(body), headers: new Map() });
  const w = loadAppWithPages({ fetchImpl: async (url, init) => {
    if (String(url) === "/api/start-notes") return reply({ notes });
    if (init?.method === "POST") sent.push(String(url));
    return reply({ notices: [] });
  } }).window;
  await w.loadStartNotes();
  return { w, sent, box: w.document.getElementById("start-notes") };
}

const buttons = (card) => [...card.querySelectorAll("button")].map((b) => b.textContent);

test("each note is a card with its own words, and a plugin left off can be turned on", async () => {
  const p = await page(NOTES);
  const cards = [...p.box.querySelectorAll(".load-notice")];
  assert.equal(p.box.hidden, false);
  assert.deepEqual(cards.map((c) => c.querySelector("p").textContent), [
    "Port 8642 was taken. LocaLM is on port 8643.",
    "The model old cannot be loaded. LocaLM runs without a model.",
    "LocaLM stopped working while it loaded the model big. The model was not loaded again.",
    "The plugin alpha ended the start and is turned off.",
  ]);
  assert.deepEqual(cards.map(buttons), [["Dismiss"], ["Dismiss"], ["Dismiss"], ["Turn on", "Dismiss"]]);
  cards[3].querySelector("button").click();
  for (let i = 0; i < 20; i++) await new Promise((r) => setTimeout(r, 1));
  assert.deepEqual(p.sent.filter((u) => u.includes("alpha")), ["/api/plugins/alpha/enable"]);
});

test("a dismissed card is gone, and with no notes there is no box", async () => {
  const p = await page(NOTES.slice(0, 1));
  p.box.querySelector("button").click();
  assert.equal(p.box.hidden, true);
  assert.equal((await page([])).box.hidden, true);
});
