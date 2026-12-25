// SPDX-License-Identifier: AGPL-3.0-or-later
// The memory dialog opens on a fresh copy of memory and its Save sends the
// text it showed as the base, so the server keeps facts added meanwhile.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages } from "./harness.mjs";

function makeFetch(calls, state) {
  return async (url, opts = {}) => {
    const u = String(url);
    const method = (opts.method || "GET").toUpperCase();
    let body;
    try { body = opts.body ? JSON.parse(opts.body) : null; } catch { body = opts.body; }
    calls.push({ u, method, body });
    if (u === "/api/memory" && method === "GET") {
      return { ok: true, status: 200, text: async () => "",
        json: async () => ({ text: state.text, writable: true, items: [], corrections: [] }) };
    }
    if (u === "/api/memory" && method === "PUT") {
      return { ok: true, status: 200, text: async () => "",
        json: async () => ({ status: "saved", count: 2, kept_newer: state.keptNewer, ...state.more }) };
    }
    return { ok: true, status: 200, text: async () => "", json: async () => ({}) };
  };
}

const flush = async () => { for (let i = 0; i < 4; i++) await new Promise((r) => setTimeout(r, 0)); };

test("the dialog shows memory as it is when opened, not the page-load copy", async () => {
  const calls = [];
  const state = { text: "- old fact", keptNewer: 0 };
  const { window } = loadAppWithPages({ fetchImpl: makeFetch(calls, state) });
  await window.refreshMemory();
  state.text = "- old fact\n- fact the background pass added";
  await window.openMemoryModal();
  const ta = window.document.querySelector("#modal-body textarea");
  assert.equal(ta.value, "- old fact\n- fact the background pass added");
});

test("Save sends the text the dialog showed as its base", async () => {
  const calls = [];
  const state = { text: "- old fact", keptNewer: 1 };
  const { window } = loadAppWithPages({ fetchImpl: makeFetch(calls, state) });
  await window.openMemoryModal();
  const ta = window.document.querySelector("#modal-body textarea");
  ta.value = "- old fact\n- typed fact";
  state.text = "- old fact\n- newer fact";      // changes on the server after opening
  const save = [...window.document.querySelectorAll("#modal-body button")]
    .find((b) => b.className.includes("btn-primary"));
  save.click();
  await flush();
  const put = calls.find((c) => c.method === "PUT" && c.u === "/api/memory");
  assert.ok(put, "Save sent a PUT");
  assert.deepEqual(put.body, { text: "- old fact\n- typed fact", base: "- old fact" });
  assert.match(window.document.getElementById("toast").textContent, /1 fact\(s\) added since/);
});

test("Save says that a damaged file of suggestions was deleted", async () => {
  const state = { text: "- old fact", keptNewer: 0, more: { suggestions_lost: true } };
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([], state) });
  await window.openMemoryModal();
  [...window.document.querySelectorAll("#modal-body button")]
    .find((b) => b.className.includes("btn-primary")).click();
  await flush();
  assert.match(window.document.getElementById("toast").textContent, /suggested changes was damaged/);
});

test("the dialog says what LocaLM learns from, or why it learns nothing by itself", async () => {
  const lines = {};
  for (const learning of ["logs", "saved", "recall_off", "grow_off", "not_kept", "privacy", undefined]) {
    const { window } = loadAppWithPages({ fetchImpl: async (url) => ({ ok: true, status: 200, text: async () => "",
      json: async () => (String(url) === "/api/memory"
        ? { text: "", writable: learning !== "privacy", items: [], corrections: [], learning } : {}) }) });
    await window.openMemoryModal();
    const line = window.document.getElementById("mem-learning");
    lines[learning] = line && line.textContent;
  }
  assert.match(lines.logs, /what other programs send/);
  assert.match(lines.saved, /what is saved: your chats.*other programs send is not saved/);
  assert.match(lines.recall_off, /"Memory recall" is off/);
  assert.match(lines.grow_off, /"Grow memory automatically" is off/);
  assert.match(lines.not_kept, /With this key it does not grow by itself/);
  assert.deepEqual([lines.privacy, lines.undefined], [null, null]);
});
