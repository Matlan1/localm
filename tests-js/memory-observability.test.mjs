// SPDX-License-Identifier: AGPL-3.0-or-later
// A chat turn surfaces a "used N memories" chip built from the server's
// X-Localm-Memory response header. The chip shows the count and degrade reason,
// and opens the memory modal on click.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, runScript } from "./harness.mjs";

function headerResp(payload) {
  const raw = payload === undefined ? null : JSON.stringify(payload);
  return { headers: { get: (k) => (k === "X-Localm-Memory" ? raw : null) } };
}

test("F11: parseMemoryHeader parses the X-Localm-Memory header", () => {
  const { window } = loadApp({});
  const mem = window.parseMemoryHeader(headerResp({
    n: 2, degrade: "no_embedder",
    items: [{ id: "a", text: "User likes tea" }],
  }));
  assert.equal(mem.n, 2);
  assert.equal(mem.degrade, "no_embedder");
  assert.equal(mem.items[0].text, "User likes tea");
});

test("F11: parseMemoryHeader returns null when absent or unparseable", () => {
  const { window } = loadApp({});
  assert.equal(window.parseMemoryHeader(headerResp(undefined)), null);
  assert.equal(window.parseMemoryHeader({ headers: { get: () => "not json" } }), null);
  assert.equal(window.parseMemoryHeader(null), null);
  // n missing -> not a valid summary.
  assert.equal(window.parseMemoryHeader(headerResp({ degrade: "x" })), null);
});

test("the chip names the earlier wordings the model got", () => {
  const { window } = loadApp({});
  const chip = window.buildMemoryChip({ n: 1, degrade: null, items: [{ id: "a", text: "User lives in Munich", earlier: [{ text: "User lives in Berlin" }] }] });
  assert.match(chip.title, /- User lives in Munich\n {2}Earlier: User lives in Berlin/);
});

test("F11: buildMemoryChip shows count + facts + degrade reason and opens the modal", async () => {
  const { window } = loadApp({});
  const chip = window.buildMemoryChip({
    n: 2, degrade: "no_embedder",
    items: [{ id: "a", text: "User prefers metric units" }],
  });
  assert.equal(chip.textContent, "2");
  assert.ok(chip.querySelector('[data-icon-name="memory"]'), "shows the memory icon");
  assert.match(chip.title, /2 memories used/);
  assert.match(chip.title, /User prefers metric units/);
  assert.match(chip.title, /searched by keywords only/);   // degrade label surfaced

  // Clicking opens the memory modal.
  const modal = window.document.getElementById("modal");
  assert.equal(modal.style.display, "none");
  await chip.onclick();
  assert.equal(modal.style.display, "flex");
  assert.match(window.document.getElementById("modal-title").textContent, /Memory/);
});

test("the line under a reply says how much of a memory the model got", () => {
  const { window } = loadApp({});
  const long = { id: "a", text: "House rules", of: 12400, parts: [[0, 400], [9000, 12500]] };
  const box = (memory) => {
    const div = window.document.createElement("div");
    window.addMessageRow(div, "assistant", "hi", { memory: { degrade: null, ...memory } });
    return div;
  };
  const one = box({ n: 2, items: [long, { id: "b", text: "Tea" }] });
  assert.equal(one.querySelector(".mem-part").textContent, "The model got only part of 1 memory: 3,900 of 12,400 characters.");
  assert.match(one.querySelector("button.mem-chip").title, /only part of 1 memory/);
  const two = box({ n: 2, items: [long, { ...long, of: 100, parts: [[0, 50]] }] });
  assert.equal(two.querySelector(".mem-part").textContent, "The model got only part of 2 memories: 3,950 of 12,500 characters.");
  assert.equal(box({ n: 1, items: [{ id: "b", text: "Tea" }] }).querySelector(".mem-part"), null);
});

test("F11: addMessageRow renders the chip only when memory.n > 0", () => {
  const { window } = loadApp({});
  const doc = window.document;

  const boxN = doc.createElement("div");
  window.addMessageRow(boxN, "assistant", "hi", { memory: { n: 3, items: [], degrade: null } });
  assert.equal(boxN.querySelectorAll("button.mem-chip").length, 1);
  assert.equal(boxN.querySelector("button.mem-chip").textContent, "3");

  const boxZero = doc.createElement("div");
  window.addMessageRow(boxZero, "assistant", "hi", { memory: { n: 0, items: [] } });
  assert.equal(boxZero.querySelectorAll("button.mem-chip").length, 0);

  const boxNone = doc.createElement("div");
  window.addMessageRow(boxNone, "assistant", "hi", {});
  assert.equal(boxNone.querySelectorAll("button.mem-chip").length, 0);
});

test("F11: renderChat surfaces the chip from a persisted assistant message", () => {
  const { window } = loadApp({});
  runScript(window, `
    chat.conversations = [{ id: "c1", branches: [], messages: [
      { role: "user", content: "hello" },
      { role: "assistant", content: "hi", model: "m",
        memory: { n: 1, degrade: null, items: [{ id: "a", text: "User likes tea" }] } },
    ] }];
    chat.activeId = "c1";
    renderChat();
  `);
  const chips = window.document.querySelectorAll("#chat-messages button.mem-chip");
  assert.equal(chips.length, 1);
  assert.equal(chips[0].textContent, "1");
});

test("a remember request's outcome is parsed and shown under the reply", () => {
  const { window } = loadApp({});
  const mem = window.parseMemoryHeader(headerResp({
    n: 1, degrade: null, items: [],
    saved: { text: "i love to play rpg style games", status: "saved" },
  }));
  assert.equal(mem.saved.text, "i love to play rpg style games");
  assert.equal(mem.saved.status, "saved");
  const box = window.document.createElement("div");
  window.addMessageRow(box, "assistant", "ok", { memory: mem });
  assert.match(box.querySelector(".mem-saved").textContent,
    /Saved to memory: i love to play rpg style games/);

  for (const [status, re] of [["exists", /Already in memory/], ["full", /Memory is full/],
                              ["failed", /Could not save/]]) {
    const b = window.document.createElement("div");
    window.addMessageRow(b, "assistant", "ok",
      { memory: { n: 0, items: [], saved: { text: "t", status } } });
    assert.match(b.querySelector(".mem-saved").textContent, re);
  }
  assert.equal(window.parseMemoryHeader(headerResp({ n: 0, items: [] })).saved, undefined);
});

test("several remember requests name every fact with its own outcome", () => {
  const { window } = loadApp({});
  const text = (facts) => {
    const b = window.document.createElement("div");
    window.addMessageRow(b, "assistant", "ok", { memory: window.parseMemoryHeader(headerResp({
      n: 0, items: [], saved: { status: facts[0].status, facts } })) });
    return b.querySelector(".mem-saved").textContent;
  };
  assert.equal(text([{ text: "a", status: "saved" }, { text: "b", status: "full" }]),
    "Saved to memory: a\nNot stored, memory is full: b");
  assert.equal(text([{ text: "a", status: "exists" }, { text: "b", status: "full" }]),
    "Already in memory: a\nNot stored, memory is full: b");
  assert.equal(text([{ text: "a", status: "saved" }, { text: "b", status: "failed" },
                     { text: "c", status: "saved" }]),
    "Saved to memory: a; c\nNot stored, saving failed: b");
  assert.equal(text([{ text: "a...", status: "saved" }, { text: "b", status: "exists" }]),
    "Saved to memory: a...\nAlready in memory: b");
  assert.match(text([{ text: "a", status: "off" }, { text: "b", status: "off" }]),
    /^Not saved: memory is off/);
});

test("the chip says a configured embedding model could not be loaded", () => {
  const { window } = loadApp({});
  const chip = window.buildMemoryChip({ n: 1, degrade: "embedder_failed", items: [] });
  assert.match(chip.title, /embedding model could not be loaded/);
  assert.doesNotMatch(chip.title, /no embedding model installed/);
});

test("/remember confirms before the memory list is read again", async () => {
  const { window } = loadApp({ fetchImpl: (url) => {
    if (String(url).includes("/api/memory/append")) {
      return Promise.resolve({ ok: true, status: 200, json: async () => ({ status: "appended" }) });
    }
    if (String(url).endsWith("/api/memory")) return new Promise(() => {});
    return Promise.resolve({ ok: false, status: 404, json: async () => ({}) });
  } });
  await Promise.race([window.rememberFact("I like tea"),
    new Promise((_, reject) => setTimeout(() => reject(new Error("waited for the list")), 2000))]);
  assert.match(window.document.getElementById("toast").textContent, /Remembered/);
});
