// SPDX-License-Identifier: AGPL-3.0-or-later
// A chat that is held in this tab only gives nothing to the memory: neither
// /remember nor the button of the memory window sends anything from it, and the page says why.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

const SAYS = "This chat is kept in this tab only, so this was not sent to the memory.";

function page(tabOnly) {
  const sent = [];
  const { window } = loadAppWithPages({ fetchImpl: async (url, opts = {}) => {
    if ((opts.method || "GET").toUpperCase() !== "GET") sent.push([String(url), JSON.parse(opts.body || "{}"), opts.headers || {}]);
    return { ok: true, status: 200, statusText: "", text: async () => "",
      json: async () => ({ status: "appended", text: "", items: [], corrections: [], writable: true }) };
  } });
  window.__CONV__ = { id: "c1", title: "t", updated_at: 1,
    messages: [{ role: "user", content: "I am moving to Lisbon" }], ...(tabOnly ? { tabOnly } : {}) };
  runScript(window, "chat.conversations = [window.__CONV__]; chat.activeId = 'c1';");
  const memory = () => sent.filter(([url]) => url.startsWith("/api/memory"));
  const learn = async () => {
    await window.openMemoryModal();
    window.document.querySelector('#modal-body [data-act="learn"]').click();
    for (let i = 0; i < 10; i++) await new Promise((r) => setTimeout(r, 0));
    return window.document.querySelector("#modal-body .mem-note").textContent;
  };
  return { window, memory, learn, toast: () => window.document.getElementById("toast").textContent };
}

test("/remember in a chat of this tab only sends nothing, says so and gives the text back", async () => {
  const { window, memory, toast } = page(true);
  await window.rememberFact("I am moving to Lisbon");
  assert.deepEqual(memory(), []);
  assert.ok(toast().includes(SAYS), toast());
  assert.equal(window.document.getElementById("chat-input").value, "/remember I am moving to Lisbon");
});

test("the button sends nothing of a chat of this tab only and says so", async () => {
  const { memory, learn } = page(true);
  assert.equal(await learn(), SAYS);
  assert.deepEqual(memory(), []);
});

test("a chat that is saved is sent by both", async () => {
  const { window, memory, learn } = page(false);
  await window.rememberFact("I am moving to Lisbon");
  await learn();
  assert.deepEqual(memory().map(([url]) => url), ["/api/memory/append", "/api/memory/consolidate"]);
  assert.equal(memory()[1][1].messages[0].content, "I am moving to Lisbon");
  assert.deepEqual(memory().map(([, , headers]) => headers["X-Localm-Session-Mode"]), [undefined, undefined]);
});

test("while the page is in privacy mode both ask the server to treat them as private", async () => {
  const { window, memory, learn } = page(false);
  runScript(window, "chat.privacy = true;");
  await window.rememberFact("I am moving to Lisbon");
  await learn();
  assert.deepEqual(memory().map(([url, , headers]) => [url, headers["X-Localm-Session-Mode"]]),
    [["/api/memory/append", "privacy"], ["/api/memory/consolidate", "privacy"]]);
});
