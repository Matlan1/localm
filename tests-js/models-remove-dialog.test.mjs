// SPDX-License-Identifier: AGPL-3.0-or-later
// Removing models on the Models page: what the dialog offers and sends, the wait before
// files can be deleted, removing a selection, and the line of models kept on disk.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const ok = (body) => ({ ok: true, status: 200, json: async () => body, text: async () => "" });

function planned(name, over = {}) {
  return { name, outcome: "delete", path: `C:\\data\\models\\${name}.gguf`,
    files: [{ path: `C:\\data\\models\\${name}.gguf`, size: 1024, frees_space: true }], size: 1024,
    used_by: [], unknown: [], projector_used_by: [], projector_of: [], listed: true, loaded: false, ...over };
}

function setup({ rows = ["a", "b"], plans = {}, kept = [], remove, active = null } = {}) {
  const calls = [];
  const fetchImpl = async (url, opts = {}) => {
    const u = String(url);
    const body = opts.body ? JSON.parse(opts.body) : null;
    if (u === "/api/models" || u.startsWith("/api/models?")) {
      return ok({ active, models: rows.map((name) => ({ name, model_type: "llm", size_bytes: 5 })) });
    }
    if (u === "/api/models/kept") return ok({ models: kept });
    if (opts.method === "POST") calls.push({ u, body });
    if (u === "/api/models/remove/preview") {
      const models = body.models.map((n) => planned(n, plans[n]));
      return ok({ id: "id-1", size: models.reduce((s, m) => s + m.size, 0), models, projectors: [] });
    }
    if (u === "/api/models/remove") return ok(remove ? remove(body) : { job_id: "j" });
    if (u === "/api/models/kept/put-back") return ok({ status: "listed", model: body.model });
    return ok({});
  };
  const { window: win } = loadAppWithPages({ fetchImpl });
  runScript(win, "streamJob = async () => ({ status: 'done' });");
  const doc = win.document;
  const modal = doc.getElementById("modal");
  const button = (text, root = modal) => [...root.querySelectorAll("button")]
    .find((b) => b.textContent.startsWith(text));
  const row = (name) => [...doc.querySelectorAll("#models-table tbody tr")]
    .find((r) => r.querySelector(".name")?.textContent === name);
  const open = async (name) => { button("remove", row(name)).onclick(); await sleep(30); };
  const removed = () => calls.filter((c) => c.u === "/api/models/remove").map((c) => c.body);
  return { win, doc, modal, button, row, open, removed, calls };
}

test("the dialog offers remove, remove and delete files, and cancel, and shows path and size", async () => {
  const s = setup();
  await s.win.refreshModelsPage();
  await s.open("a");
  assert.match(s.modal.textContent, /C:\\data\\models\\a\.gguf/);
  assert.match(s.modal.textContent, /1(\.0)? KB/);
  assert.match(s.modal.textContent, /no recycle bin/);
  assert.ok(s.button("Cancel") && s.button("Remove and delete files"));
  [...s.modal.querySelectorAll("button")].find((b) => b.textContent === "Remove").click();
  await sleep(30);
  assert.deepEqual(s.removed(), [{ models: ["a"], delete_files: false, preview_id: "id-1", unload: true }]);
});

test("deleting files works only after three seconds; Escape works at once", async () => {
  const s = setup();
  await s.win.refreshModelsPage();
  await s.open("a");
  await sleep(2700);
  const del = s.button("Remove and delete files");
  assert.equal(del.disabled, true);
  del.click();
  assert.equal(s.doc.activeElement, s.button("Cancel"), "Enter and Space reach Cancel, not the delete button");
  await sleep(20);
  assert.deepEqual(s.removed(), []);
  await sleep(600);
  assert.equal(del.disabled, false);
  assert.equal(del.textContent, "Remove and delete files");
  del.click();
  await sleep(30);
  assert.equal(s.removed()[0].delete_files, true);

  await s.open("b");
  s.doc.body.dispatchEvent(new s.win.KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
  await sleep(300);
  assert.equal(s.modal.style.display, "none");
  assert.equal(s.removed().length, 1);
});

test("a model outside localm's folder can only be taken off the list", async () => {
  const s = setup({ plans: { a: { outcome: "outside", files: [], size: 0, path: "E:\\other\\a.gguf" } } });
  await s.win.refreshModelsPage();
  await s.open("a");
  assert.equal(s.button("Remove and delete files"), undefined);
  assert.match(s.modal.textContent, /E:\\other\\a\.gguf/);
  assert.match(s.modal.textContent, /outside localm's folder/);
});

test("several ticked models are removed with one dialog and one request", async () => {
  const s = setup({ rows: ["a", "b", "c"], plans: { b: { outcome: "outside", files: [], size: 0 } } });
  await s.win.refreshModelsPage();
  const bar = s.doc.getElementById("models-remove-selected");
  assert.equal(bar.hidden, true);
  const all = s.doc.getElementById("models-select-all");
  all.checked = true;
  all.onchange();
  assert.match(bar.textContent, /3/);
  const c = s.row("c").querySelector(".model-select");
  c.checked = false;
  c.onchange();
  assert.equal(all.indeterminate, true);
  bar.onclick();
  await sleep(30);
  assert.match(s.modal.textContent, /Remove 2 models\?/);
  assert.match(s.modal.textContent, /Elsewhere/);
  [...s.modal.querySelectorAll("button")].find((b) => b.textContent === "Remove").click();
  await sleep(30);
  assert.deepEqual(s.removed().map((b) => b.models), [["a", "b"]]);
});

test("select all is not ticked any more once the last model is gone", async () => {
  const rows = ["a", "b"];
  const s = setup({ rows });
  await s.win.refreshModelsPage();
  const all = s.doc.getElementById("models-select-all");
  all.checked = true;
  all.onchange();
  assert.equal(s.doc.getElementById("models-remove-selected").hidden, false);
  rows.length = 0;
  await s.win.refreshModelsPage();
  assert.equal(all.checked, false);
  assert.equal(all.disabled, true);
  assert.equal(s.doc.getElementById("models-remove-selected").hidden, true);
});

test("a busy model asks again before its requests are stopped", async () => {
  const s = setup({ remove: (b) => (b.force ? { job_id: "j" }
    : { status: "confirm_required", model: "a", detail: "a is answering a request." }) });
  await s.win.refreshModelsPage();
  runScript(s.win, "confirmDangerAsync = async (t, m) => { window.__asked = m; return window.__yes; };");
  s.win.__yes = false;
  await s.open("a");
  [...s.modal.querySelectorAll("button")].find((b) => b.textContent === "Remove").click();
  await sleep(30);
  assert.equal(s.win.__asked, "a is answering a request.");
  assert.equal(s.removed().some((b) => b.force), false);
  s.win.__yes = true;
  await s.open("a");
  [...s.modal.querySelectorAll("button")].find((b) => b.textContent === "Remove").click();
  await sleep(30);
  assert.equal(s.removed().at(-1).force, true);
});

test("kept models are named with put back, and with delete files only where that is possible", async () => {
  const s = setup({ rows: [], kept: [{ name: "k1", path: "C:\\data\\models\\k1.gguf", size: 2048, deletable: true },
    { name: "k2", path: "D:\\lib\\k2.gguf", size: 2048, deletable: false }] });
  await s.win.refreshModelsPage();
  await sleep(30);
  const box = s.doc.getElementById("models-kept");
  assert.equal(box.hidden, false);
  assert.match(box.querySelector("summary").textContent, /2 models kept on disk/);
  const rows = [...box.querySelectorAll(".kept-model")];
  assert.deepEqual(rows.map((r) => r.querySelectorAll("button").length), [2, 1]);
  s.button("Put back", rows[1]).onclick();
  await sleep(30);
  assert.deepEqual(s.calls.at(-1), { u: "/api/models/kept/put-back", body: { model: "k2" } });
});

test("a loaded model that is off the list is still named in the sidebar", async () => {
  const s = setup({ active: "gone-from-list" });
  await s.win.refreshModelsPage();
  const select = s.doc.getElementById("model-select");
  assert.equal(select.selectedOptions[0].textContent, "gone-from-list");
});
