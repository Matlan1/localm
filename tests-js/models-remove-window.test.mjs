// SPDX-License-Identifier: AGPL-3.0-or-later
// Removing models on the Models page: what the window says and sends for one model and
// for several, its two boxes, and the models taken off the list.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

const wait = (ms = 20) => new Promise((r) => setTimeout(r, ms));
const ok = (body) => ({ ok: true, status: 200, json: async () => body, text: async () => "" });
const OWN = { path: "/m/localm/own.gguf", size_bytes: 10, exists: true, deletes: true, choice: false };
const THEIRS = { path: "/m/theirs.gguf", size_bytes: 20, exists: true, deletes: false, choice: true };

function setup({ plans = {}, always = false, off = {}, end = { status: "done" }, lines = [] } = {}) {
  const sent = [];
  const names = Object.keys(plans);
  const now = { active: "busy", hold: null, asked: 0 };
  const { window: win } = loadAppWithPages({ fetchImpl: async (url, opts = {}) => {
    const u = String(url);
    const body = opts.body ? JSON.parse(opts.body) : null;
    if (u === "/api/models") {
      const { active, hold } = now;
      now.asked += 1;
      await hold;
      return ok({ active, models: [...names, "busy"].map((name) => (
        { name, model_type: "llm", size_bytes: 1, active: name === active })) });
    }
    if (u === "/api/models/off-list") return ok({ models: [], not_connected: null, ...off });
    if (u === "/api/models/remove" && body.preview) {
      return ok({ always, models: body.models.map((name) => ({ name, ...plans[name] })) });
    }
    if (opts.method === "POST") sent.push({ u, body });
    return ok({ job_id: "j" });
  } });
  win.__end = end;
  win.__lines = lines;
  runScript(win, "streamJob = async (id, say) => { window.__lines.forEach((l) => say(pageText(l), l)); return window.__end; };");
  const doc = win.document;
  const modal = doc.getElementById("modal");
  const row = (name) => [...doc.querySelectorAll("#models-table tbody tr")]
    .find((r) => r.querySelector(".name")?.textContent === name);
  return { win, doc, modal, row, sent, now,
    said: () => [...modal.querySelectorAll(".remove-list p")].map((p) => p.textContent),
    boxes: () => [...modal.querySelectorAll("input[type=checkbox]")],
    tick(box, on) { box.checked = on; box.onchange(); },
    async open(name) {
      [...row(name).querySelectorAll("button")].find((b) => b.textContent === "remove").onclick();
      await wait();
    },
    async answer(cls) { modal.querySelector(cls).onclick(); await wait(); },
    toast: () => doc.getElementById("toast").textContent };
}

test("a file of localm's own: the window says it is deleted, without boxes", async () => {
  const s = setup({ plans: { a: OWN } });
  await s.win.refreshModelsPage();
  await s.open("a");
  assert.equal(s.modal.querySelector("#modal-title").textContent, "Remove 'a'?");
  assert.deepEqual(s.said(), ["Will be deleted from your disk: /m/localm/own.gguf (10 B)"]);
  assert.equal(s.boxes().length, 0);
  await s.answer(".btn-danger");
  assert.deepEqual(s.sent, [{ u: "/api/models/remove", body: { models: ["a"] } }]);
  assert.match(s.toast(), /Removed 'a'/);
});

test("a shared file stays unless the first box is ticked, and the line says so", async () => {
  const s = setup({ plans: { b: THEIRS } });
  await s.win.refreshModelsPage();
  await s.open("b");
  assert.deepEqual(s.said(), ["Will only be taken off the list, the file stays: /m/theirs.gguf (20 B)"]);
  const [also, always] = s.boxes();
  assert.deepEqual([also.checked, always.checked, always.disabled], [false, false, true]);
  s.tick(also, true);
  assert.deepEqual(s.said(), ["Will be deleted from your disk: /m/theirs.gguf (20 B)"]);
  s.tick(always, true);
  await s.answer(".btn-danger");
  assert.deepEqual(s.sent[0].body, { models: ["b"], delete_file: true, always: true });
});

test("always only ticks both boxes the next time, and unticking the second ends it", async () => {
  const s = setup({ plans: { b: THEIRS }, always: true });
  await s.win.refreshModelsPage();
  await s.open("b");
  assert.deepEqual(s.boxes().map((b) => b.checked), [true, true]);
  assert.match(s.said()[0], /^Will be deleted from your disk/);
  s.tick(s.boxes()[1], false);
  await s.answer(".btn-danger");
  assert.deepEqual(s.sent[0].body, { models: ["b"], delete_file: true, always: false });
  await s.open("b");
  s.tick(s.boxes()[0], false);
  await s.answer(".btn-danger");
  assert.deepEqual(s.sent[1].body, { models: ["b"] }, "keeping one file does not end always");
  await s.open("b");
  s.tick(s.boxes()[1], false);
  s.tick(s.boxes()[0], false);
  await s.answer(".btn-danger");
  assert.deepEqual(s.sent[2].body, { models: ["b"], always: false });
});

test("several at once: one window, deleted files first, one line per file", async () => {
  const s = setup({ plans: { b: THEIRS, a: OWN, a2: OWN, gone: { path: "/m/x", exists: false } } });
  await s.win.refreshModelsPage();
  const button = s.doc.getElementById("models-remove-selected");
  assert.equal(button.hidden, true);
  assert.equal(s.row("busy").querySelector(".model-tick"), null);
  for (const name of ["b", "a", "a2", "gone"]) s.tick(s.row(name).querySelector(".model-tick"), true);
  assert.equal(button.hidden, false);
  button.onclick({ currentTarget: button });
  await wait();
  assert.equal(s.modal.querySelector("#modal-title").textContent, "Remove 4 models?");
  assert.deepEqual(s.said(), ["Will be deleted from your disk: /m/localm/own.gguf (10 B)",
    "Will only be taken off the list, the file stays: /m/theirs.gguf (20 B)",
    "Will only be taken off the list, the file no longer exists: /m/x"]);
  await s.answer(".btn-danger");
  assert.deepEqual(s.sent[0].body, { models: ["b", "a", "a2", "gone"] });
  assert.match(s.toast(), /Removed 4 models/);
});

test("a ticked model that becomes the active one is not removed with the others", async () => {
  const s = setup({ plans: { a: OWN, b: OWN } });
  await s.win.refreshModelsPage();
  const button = s.doc.getElementById("models-remove-selected");
  for (const name of ["a", "b"]) s.tick(s.row(name).querySelector(".model-tick"), true);
  s.now.active = "a";
  await s.win.refreshModelsPage();
  button.onclick({ currentTarget: button });
  await wait();
  await s.answer(".btn-danger");
  assert.deepEqual(s.sent[0].body, { models: ["b"] });
});

test("a late answer of an older refresh does not untick a model", async () => {
  const s = setup({ plans: { a: OWN, b: OWN } });
  let release;
  s.now.active = "a";
  s.now.asked = 0;
  s.now.hold = new Promise((r) => { release = r; });
  const late = s.win.refreshModelsPage();
  await wait();
  assert.equal(s.now.asked, 1);    // the page's request is under way, held back
  Object.assign(s.now, { active: "busy", hold: null });
  await s.win.refreshModelsPage();
  for (const name of ["a", "b"]) s.tick(s.row(name).querySelector(".model-tick"), true);
  release();
  await late;
  const button = s.doc.getElementById("models-remove-selected");
  button.onclick({ currentTarget: button });
  await wait();
  assert.equal(s.modal.querySelector("#modal-title").textContent, "Remove 2 models?");
});

test("Cancel and a closed window send nothing", async () => {
  const s = setup({ plans: { a: OWN } });
  await s.win.refreshModelsPage();
  await s.open("a");
  await s.answer(".btn-secondary:not(.btn-danger)");
  await s.open("a");
  s.modal.style.display = "none";
  await wait(260);
  assert.deepEqual(s.sent, []);
});

for (const [written, said] of [
  ["Nothing deleted, the file is in use: /m/localm/own.gguf", "Nothing was deleted, the file is in use: /m/localm/own.gguf"],
  ["Not all files could be deleted: /m/localm/.1a2b3c4d.rm", "Not all files could be deleted: /m/localm/.1a2b3c4d.rm"],
  ["'a' is still on the list: busy", '"a" is still on the list: busy'],
  ["'a' will be listed again: /d/models-folder.json cannot be changed. Restart LocaLM, then remove it again.",
    '"a" will show up in the list again, because /d/models-folder.json cannot be changed. Restart LocaLM, then remove it again.']]) {
  test(`what went wrong is named: ${written}`, async () => {
    const s = setup({ plans: { a: OWN }, end: { status: "failed" }, lines: ["Removed 'b'.", written] });
    await s.win.refreshModelsPage();
    await s.open("a");
    await s.answer(".btn-danger");
    assert.equal(s.toast(), said);
  });
}

test("models off the list are counted and can be put back; a folder that is away is named", async () => {
  const s = setup({ off: { models: [{ key: "models/t.gguf", name: "t" }], not_connected: "E:\\LLMs" } });
  await s.win.refreshModelsPage();
  await wait();
  const box = s.doc.getElementById("models-off-list");
  assert.match(box.textContent, /Your models folder is not connected: E:\\LLMs/);
  assert.equal(box.querySelector("summary").textContent, "1 model taken off the list.");
  box.querySelector("button").onclick();
  await wait();
  assert.deepEqual(s.sent, [{ u: "/api/models/put-back", body: { key: "models/t.gguf" } }]);
});
