// SPDX-License-Identifier: AGPL-3.0-or-later
// "Change" in the row of a key opens the form with what the key has; Save sends it.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

const SOON = Date.now() / 1000 + 3 * 86400 + 60;
const KEYS = [
  { id: "a", name: "phone", scopes: ["chat", "image", "gone:plugin"], can_chat: true, expires: SOON },
  { id: "b", name: "laptop", scopes: ["coder:full"], can_chat: false },
];

async function open({ isOwner = true, status = 200, answer = {}, entries = 12, memory = true } = {}) {
  const sent = [], keys = KEYS.map((k) => ({ ...k }));
  const { window } = loadAppWithPages({ fetchImpl: async (url, opts = {}) => {
    const u = String(url), method = (opts.method || "GET").toUpperCase();
    if (method !== "GET") sent.push([method, u, JSON.parse(opts.body || "null")]);
    const plain = (body) => ({ ok: true, status: 200, headers: { get: () => null }, json: async () => body });
    if (u === "/api/capabilities") return plain({ plugins: [{ name: "memory", active: memory }] });
    if (u.endsWith("/memory")) return plain({ entries });
    const patched = method === "PATCH" && u.startsWith("/v1/keys/");
    const data = u === "/v1/keys" && method === "GET"
      ? { keys, is_owner: isOwner, presets: [] } : patched ? answer : { models: [], active: "" };
    return { ok: !patched || status < 400, status: patched ? status : 200, statusText: "",
      headers: { get: () => null }, text: async () => "", json: async () => data };
  } });
  for (let i = 0; !window.__localmModelsReady && i < 400; i++) await new Promise((r) => setTimeout(r, 5));
  await window.__localmModelsReady;
  await window.refreshPluginCommands?.();
  await window.refreshKeysPanel();
  window.scrolled = 0;
  window.Element.prototype.scrollIntoView = () => { window.scrolled++; };
  const el = (id) => window.document.getElementById(id);
  const boxes = () => [...window.document.querySelectorAll(".key-scope-cb")];
  const row = (i) => window.document.querySelectorAll("#keys-list .key-row")[i];
  return { window, el, boxes, keys, sent: () => sent.filter(([m]) => m === "PATCH"), all: sent,
    box: (s) => boxes().find((c) => c.value === s),
    ticked: () => boxes().filter((c) => c.checked).map((c) => c.value),
    change: (i) => [...row(i).querySelectorAll("button")].find((b) => b.textContent === "Change") };
}

test("the form shows the key, a right without a box too, and Save keeps what was not touched", async () => {
  const p = await open();
  p.change(0).click();
  assert.equal(p.el("key-change-title").textContent, 'Change key "phone"');
  assert.equal(p.el("key-name").value, "phone");
  assert.deepEqual(p.ticked(), ["chat", "image", "gone:plugin"]);
  assert.equal(p.el("key-expiry").value, "keep");
  assert.deepEqual([p.el("key-create").hidden, p.el("key-owner-block").hidden], [true, false]);
  await p.el("key-change-save").onclick();
  assert.deepEqual(p.sent(), [["PATCH", "/v1/keys/a", { name: "phone" }]]);
  assert.deepEqual([p.el("key-change-title").hidden, p.el("key-create").hidden, p.el("key-name").value], [true, false, ""]);
  assert.deepEqual([p.ticked(), p.box("gone:plugin"), p.el("key-expiry").value], [["chat"], undefined, ""]);
});

test("changed rights go with those the form started from", async () => {
  const p = await open();
  p.change(0).click();
  p.box("image").click();
  await p.el("key-change-save").onclick();
  assert.deepEqual(p.sent()[0][2], { name: "phone", scopes: ["chat", "gone:plugin"],
    scopes_before: ["chat", "image", "gone:plugin"] });
});

test("rights that changed meanwhile are shown, and a new language keeps what was typed", async () => {
  const p = await open();
  p.change(0).click();
  p.box("image").click();
  p.el("key-name").value = "tablet";
  runScript(p.window, "setLanguageReloadOpen(true); document.dispatchEvent(new CustomEvent('localm:language', { detail: {} }));");
  assert.deepEqual(p.ticked(), ["chat", "gone:plugin"], "before anything was read again");
  await p.window.refreshKeysPanel();
  assert.deepEqual([p.el("key-name").value, p.ticked(), p.el("key-expiry").value, p.el("key-change-ends").hidden],
    ["tablet", ["chat", "gone:plugin"], "keep", false]);
  p.keys[0] = { ...p.keys[0], scopes: ["image"] };
  await p.window.refreshKeysPanel();
  assert.deepEqual([p.ticked(), p.window.scrolled, p.el("key-name").value], [["image"], 1, "tablet"]);
  p.keys.shift();
  await p.window.refreshKeysPanel();
  assert.equal(p.el("key-change-title").hidden, true);
});

test("the expiry can be lifted or set anew", async () => {
  const p = await open();
  p.change(0).click();
  p.el("key-expiry").value = "";
  await p.el("key-change-save").onclick();
  p.change(0).click();
  p.el("key-expiry").value = "86400";
  await p.el("key-change-save").onclick();
  const [never, day] = p.sent().map(([, , body]) => body);
  assert.deepEqual([never.expires, "expires_in" in never, day.expires_in, "expires" in day], [null, false, 86400, false]);
});

test("before saving it is said that running work ends, only when a right other than chat goes", async () => {
  const p = await open();
  const said = () => !p.el("key-change-ends").hidden && p.el("key-change-ends").textContent;
  p.change(0).click();
  assert.equal(said(), false);
  p.box("chat").click();
  p.box("music").click();
  p.el("key-name").value = "tablet";
  p.el("key-expiry").value = "86400";
  p.el("key-expiry").dispatchEvent(new p.window.Event("change"));
  assert.equal(said(), false);
  p.box("image").click();
  assert.equal(said(), "What this key has running under it ends. The device stays connected.");
  p.box("admin").click();
  assert.equal(said(), false);
  p.el("key-change-cancel").click();
  assert.equal(said(), false);
  assert.deepEqual([p.sent(), p.ticked()], [[], ["chat"]]);
});

test("a refusal is shown and the form stays", async () => {
  const p = await open({ status: 409, answer: { detail: "This is the only admin key" } });
  p.change(1).click();
  await p.el("key-change-save").onclick();
  assert.match(p.el("toast").textContent, /only admin key/);
  assert.equal(p.el("key-change-title").hidden, false);
  assert.equal(p.el("key-change-save").disabled, false);
});

test("who is not the owner has no Change button", async () => {
  assert.equal((await open({ isOwner: false })).change(0), undefined);
});

const settle = () => new Promise((r) => setTimeout(r, 20));
const press = (p, text) => [...p.el("modal-body").querySelectorAll("button")].find((b) => b.textContent === text).click();

test("whose memory a key uses is chosen, saved and shown", async () => {
  const p = await open();
  p.keys[1].memory = "owner";
  await p.window.refreshKeysPanel();
  const rows = [...p.window.document.querySelectorAll("#keys-list .key-row")];
  assert.deepEqual(rows.map((r) => r.textContent.includes("uses your memory")), [false, true]);
  p.change(1).click();
  assert.equal(p.el("key-memory").value, "owner");
  p.change(0).click();
  assert.equal(p.el("key-memory").value, "own");
  p.el("key-memory").value = "owner";
  await p.el("key-change-save").onclick();
  assert.deepEqual(p.sent()[0][2], { name: "phone", memory: "owner" });
  p.el("key-name").value = "tablet";
  p.el("key-memory").value = "owner";
  await p.el("key-create").onclick();
  assert.equal(p.all.find(([m, u]) => m === "POST" && u === "/v1/keys")[2].memory, "owner");
});

test("the choice is gone for an admin key, for who is not the owner and while Memory is off", async () => {
  const p = await open();
  assert.deepEqual([p.el("key-memory-block").hidden, p.el("key-memory-forget").hidden], [false, true]);
  p.change(0).click();
  p.el("key-memory").value = "owner";
  p.box("admin").click();
  assert.equal(p.el("key-memory-block").hidden, true);
  await p.el("key-change-save").onclick();
  assert.equal("memory" in p.sent()[0][2], false);
  for (const how of [{ isOwner: false }, { memory: false }]) {
    assert.equal((await open(how)).el("key-memory-block").hidden, true);
  }
});

test("what a key remembered is deleted only after a yes that names key and number", async () => {
  const p = await open();
  p.change(0).click();
  const deleted = () => p.all.filter(([m]) => m === "DELETE").map(([, u]) => u);
  p.el("key-forget").onclick();
  await settle();
  assert.equal(p.el("modal-title").textContent, 'Delete what was remembered with "phone"?');
  assert.match(p.el("modal-body").textContent, /12 memories are deleted\. They only come back if/);
  press(p, "Cancel");
  await settle();
  assert.deepEqual(deleted(), []);
  p.el("key-forget").onclick();
  await settle();
  press(p, "Delete what it remembered");
  await settle();
  assert.deepEqual(deleted(), ["/v1/keys/a/memory"]);
});

test("removing a key deletes what it remembered only with the box ticked", async () => {
  const p = await open();
  const revoke = async (ticked) => {
    [...p.window.document.querySelectorAll("#keys-list .key-row")][0].querySelectorAll("button").forEach((b) => {
      if (b.textContent === "Revoke") b.click();
    });
    assert.equal(p.el("key-forget-too").checked, false);
    p.el("key-forget-too").checked = ticked;
    press(p, "Revoke");
    await settle();
    return p.all.filter(([m]) => m === "DELETE").at(-1)[1];
  };
  assert.equal(await revoke(false), "/v1/keys/a?last_key=ask");
  assert.equal(await revoke(true), "/v1/keys/a?last_key=ask&forget=true");
});

// ---- what a key reaches ----

const REACH = { id: "c", name: "helper", scopes: ["rag", "coder"], can_chat: false, expires: null,
  fs_access: "host", rag_roots: ["D:\\docs", "D:\\notes"], owner_provider_keys: true };

async function openReach(key = REACH, opts = {}) {
  const p = await open(opts);
  p.keys.push({ ...key });
  await p.window.refreshKeysPanel();
  p.change(2).click();
  const fields = () => [...p.el("key-folders-list").querySelectorAll("input")];
  const pick = (id, value) => { p.el(id).value = value; p.el(id).onchange(); };
  const tick = (id) => { p.el(id).checked = !p.el(id).checked; p.el(id).onchange(); };
  const save = async () => { await p.el("key-change-save").onclick(); return p.sent().at(-1)?.[2]; };
  return { ...p, fields, pick, tick, save, ends: () => !p.el("key-change-ends").hidden };
}

test("the form shows what the key reaches, and Save sends none of it untouched", async () => {
  const p = await openReach();
  assert.deepEqual([p.el("key-folders").value, p.fields().map((f) => f.value), p.el("key-files").checked, p.ends()],
    ["own", ["D:\\docs", "D:\\notes"], true, false]);
  const row = p.window.document.querySelectorAll("#keys-list .key-row")[2].textContent;
  assert.match(row, /uses the folders on this computer/);
  assert.match(row, /adds files from 2 folders/);
  assert.deepEqual(await p.save(), { name: "helper" });
});

test("fewer folders, no files and no provider keys are sent, and the form says that what runs ends", async () => {
  for (const [act, sent] of [
    [(p) => p.el("key-folders-list").querySelector(".pathlist-rm").click(), null],
    [(p) => p.tick("key-files"), { fs_access: "none" }]]) {
    const p = await openReach();
    act(p);
    // A folder less still leaves the key confined to a part of what it had.
    assert.equal(p.ends(), true);
    assert.deepEqual(await p.save(), { name: "helper",
      ...(sent || { rag_roots: ["D:\\notes"], rag_roots_before: REACH.rag_roots }) });
  }
});

test("a folder above ends nothing, the general rule in place of its own folders does", async () => {
  const p = await openReach({ ...REACH, rag_roots: ["D:\\docs\\sub"] });
  const [field] = p.fields();
  for (const [folder, ends] of [["D:/docs", false], ["D:\\doc", true], ["D:\\docs\\sub\\", false]]) {
    field.value = folder;
    field.dispatchEvent(new p.window.Event("input"));
    assert.equal(p.ends(), ends, folder);
  }
  p.pick("key-folders", "general");
  assert.deepEqual([p.ends(), p.el("key-folders-list").hidden], [true, true]);
  assert.deepEqual(await p.save(), { name: "helper", rag_roots: [], rag_roots_before: ["D:\\docs\\sub"] });
});

test("a folder taken away meanwhile leaves the open form too", async () => {
  const p = await openReach();
  p.el("key-name").value = "typed";
  p.keys[2] = { ...p.keys[2], rag_roots: ["D:\\docs"] };
  await p.window.refreshKeysPanel();
  assert.deepEqual([p.fields().map((f) => f.value), p.el("key-name").value], [["D:\\docs"], "typed"]);
});

test("only these folders with none is not saved", async () => {
  const p = await openReach({ ...REACH, rag_roots: [] });
  assert.equal(p.el("key-folders").value, "general");
  p.pick("key-folders", "own");
  assert.equal(p.el("key-folders-list").hidden, false);
  assert.equal(await p.save(), undefined);
  assert.equal(p.el("key-change-title").hidden, false, "the form stays open");
});

test("the folders are there for Knowledge only, and nothing of it for an admin key", async () => {
  const p = await openReach();
  const shown = () => ["key-folders-block", "key-folders-adds", "key-files-block"].map((id) => !p.el(id).closest("[hidden]"));
  assert.deepEqual(shown(), [true, false, true]);
  p.box("rag").click();
  assert.deepEqual(shown(), [false, false, true]);
  p.box("rag:add").click();
  p.pick("key-folders", "general");
  assert.deepEqual(shown(), [true, true, true]);
  p.box("admin").click();
  assert.deepEqual(shown(), [false, false, false]);
});

test("a device that is not the owner's is offered none of it", async () => {
  const p = await open({ isOwner: false });
  p.box("rag").click();
  assert.deepEqual([p.el("key-folders-block").hidden, p.el("key-files-block").hidden], [true, true]);
});

test("a new key is made with what the form lets it reach", async () => {
  const p = await open();
  p.el("key-name").value = "new";
  p.box("rag").click();
  p.el("key-folders").value = "own";
  p.el("key-folders").onchange();
  p.window.pickDirectory = async () => "D:\\docs";
  runScript(p.window, "pickDirectory = async () => 'D:\\\\docs';");
  await p.el("key-folders-list").querySelector(".pathlist-add").onclick();
  p.el("key-files").checked = true;
  await p.el("key-create").onclick();
  const made = p.all.find(([m, u]) => m === "POST" && u === "/v1/keys")[2];
  assert.deepEqual([made.rag_roots, made.fs_access, made.owner_provider_keys], [["D:\\docs"], "host", undefined]);
});

test("a new language draws the folder list in it and keeps the folders", async () => {
  const p = await openReach();
  runScript(p.window, "setLanguageReloadOpen(true); document.dispatchEvent(new CustomEvent('localm:language', { detail: {} }));");
  assert.deepEqual(p.fields().map((f) => f.value), ["D:\\docs", "D:\\notes"]);
  assert.equal(p.el("key-folders-list").querySelectorAll(".pathlist-add").length, 1);
});
