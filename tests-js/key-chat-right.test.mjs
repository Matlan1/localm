// SPDX-License-Identifier: AGPL-3.0-or-later
// Whether a key can chat: the form ticks Chat at first and says what the new key can
// do, each row says it and lets the owner change it, and the page of a key without
// the right says who can allow it.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

const KEYS = [
  { id: "a", name: "phone", scopes: ["chat"], can_chat: true },
  { id: "b", name: "old phone", scopes: [], can_chat: false },
  { id: "c", name: "laptop", scopes: ["admin"], can_chat: true },
];

async function open({ keys = KEYS, isOwner = true, change = {}, status = 200, capabilities = 200, models = 200 } = {}) {
  const sent = [], asked = [];
  const { window } = loadAppWithPages({ fetchImpl: async (url, opts = {}) => {
    const u = String(url), method = (opts.method || "GET").toUpperCase();
    asked.push(u);
    const failed = u === "/api/capabilities" ? capabilities : u === "/api/models?type=llm" ? models : 200;
    if (failed !== 200) {
      return { ok: false, status: failed, headers: { get: () => null }, text: async () => "", json: async () => ({}) };
    }
    if (method !== "GET") sent.push([method, u, JSON.parse(opts.body || "null")]);
    const patched = method === "PATCH" && u.startsWith("/v1/keys/");
    const data = u === "/v1/keys" && method === "GET"
      ? { keys, is_owner: isOwner, presets: [{ name: "Pictures", scopes: ["image"] }, { name: "Both", scopes: ["chat", "image"] }] }
      : patched ? change : { models: [], active: "" };
    return { ok: !patched || status < 400, status: patched ? status : 200, statusText: "", headers: { get: () => null },
      text: async () => "", json: async () => data };
  } });
  // The page's own start reads the same addresses; it is over before a test looks.
  for (let i = 0; !window.__localmModelsReady && i < 400; i++) await new Promise((r) => setTimeout(r, 5));
  assert.ok(window.__localmModelsReady, "the page never started");
  await window.__localmModelsReady;
  await window.refreshKeysPanel();
  const el = (id) => window.document.getElementById(id);
  const box = (scope) => [...window.document.querySelectorAll(".key-scope-cb")].find((c) => c.value === scope);
  const rows = () => [...window.document.querySelectorAll("#keys-list .key-row")];
  const button = (row, label) => [...row.querySelectorAll("button")].find((b) => b.textContent === label);
  return { window, sent, asked, el, box, rows, button };
}

test("Chat is the first box and ticked, and the line follows ticks and presets", async () => {
  const { window, el, box } = await open();
  assert.equal(window.document.querySelector(".key-scope-cb").value, "chat");
  assert.deepEqual([...window.document.querySelectorAll(".key-scope-cb")].filter((c) => c.checked).map((c) => c.value), ["chat"]);
  const line = () => el("key-chat-line").textContent;
  assert.equal(line(), "This key can chat.");
  box("chat").click();
  assert.equal(line(), "This key cannot chat.");
  box("admin").click();
  assert.equal(line(), "This key can chat.");
  const press = (name) => [...window.document.querySelectorAll(".key-preset-btn")].find((b) => b.textContent.startsWith(name)).onclick();
  press("Pictures");
  assert.equal(line(), "This key cannot chat.");
  press("Both");
  assert.equal(line(), "This key can chat.");
});

test("no text of the key page says that every key can chat", async () => {
  const { window } = await open();
  assert.doesNotMatch(window.document.getElementById("keys-card").textContent, /every key can chat|any key can chat|NOT needed/i);
});

test("each row says whether the key can chat, and the owner changes only that", async () => {
  const { sent, rows, button } = await open();
  const [phone, old, admin] = rows();
  assert.match(phone.textContent, /can chat/);
  assert.match(old.textContent, /cannot chat/);
  assert.match(admin.textContent, /can chat/);
  assert.equal(button(admin, "Block chat"), undefined);
  await button(old, "Allow chat").onclick();
  await button(phone, "Block chat").onclick();
  assert.deepEqual(sent.filter(([m]) => m === "PATCH"),
    [["PATCH", "/v1/keys/b", { chat: true }], ["PATCH", "/v1/keys/a", { chat: false }]]);
});

test("a refusal and a warning of the server are shown", async () => {
  const refused = await open({ change: { detail: "No such key" }, status: 404 });
  await refused.button(refused.rows()[1], "Allow chat").onclick();
  assert.match(refused.el("toast").textContent, /No such key/);
  const warned = await open({ change: { can_chat: true, warnings: ["The copies could not be saved."] } });
  await warned.button(warned.rows()[1], "Allow chat").onclick();
  assert.match(warned.el("toast").textContent, /copies could not be saved/);
});

test("who is not the owner sees the state without the button", async () => {
  const { rows, button } = await open({ isOwner: false });
  assert.match(rows()[1].textContent, /cannot chat/);
  assert.equal(button(rows()[1], "Allow chat"), undefined);
});

test("the page of a key that may not chat says who can allow it, and has its box back once allowed", async () => {
  const { window, el } = await open();
  const read = [];
  window.__read__ = (what) => read.push(what);
  runScript(window, "refreshModels = async () => __read__('models'); refreshCtxLimit = async () => __read__('config'); "
    + "connectStore = async () => __read__('saved chats');");
  const composer = window.document.querySelector("#view-chat .composer");
  const coder = window.document.querySelector("#coder-composer .composer");
  window.applyCoreTabVisibility({ chat: false });
  assert.equal(el("chat-not-allowed").textContent, "This key may not chat. The owner of this LocaLM can allow it under "
    + "Settings > Security > Keys & devices. You do not have to pair this device again.");
  assert.deepEqual([el("chat-not-allowed").hidden, composer.style.display, coder.style.display], [false, "none", ""]);
  el("chat-input").value = "typed before";
  read.length = 0;
  window.applyCoreTabVisibility({ chat: true });
  assert.deepEqual([el("chat-not-allowed").hidden, composer.style.display, el("chat-input").value], [true, "", "typed before"]);
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(read, ["models", "config", "saved chats"]);
  window.applyCoreTabVisibility({ chat: true });
  assert.equal(read.length, 3);
});

test("an empty chat of such a key shows the sentence instead of the invitation", async () => {
  const { window } = await open();
  runScript(window, "chat.conversations = []; chat.activeId = null; renderChat(); renderConvList();");
  const middle = () => window.document.querySelector("#chat-messages .empty-hint").textContent;
  const side = () => window.document.querySelector("#conversations").textContent;
  assert.match(middle(), /Type \/ for commands/);
  assert.match(side(), /Start one with the \+/);
  window.applyCoreTabVisibility({ chat: false });
  await new Promise((r) => setTimeout(r, 20));
  assert.match(middle(), /This key may not chat\./);
  assert.doesNotMatch(middle(), /Type \/|Chat with/);
  assert.doesNotMatch(side(), /Start one with/);
});

test("that such a key cannot list models is not said beside the sentence", async () => {
  const { window, el } = await open({ models: 403 });
  await window.refreshModels();
  assert.equal(el("model-status").hidden, false);
  window.applyCoreTabVisibility({ chat: false });
  await window.refreshModels();
  assert.equal(el("model-status").hidden, true);
});

test("the note on the boxes stands above them", async () => {
  const { window, el } = await open();
  const after = window.Node.DOCUMENT_POSITION_FOLLOWING;
  assert.ok(el("key-scope-note").compareDocumentPosition(el("key-scopes")) & after);
});

test("an answer without the flag leaves the message box alone", async () => {
  const { window, el } = await open();
  window.applyCoreTabVisibility({ models: true });
  assert.equal(el("chat-not-allowed").hidden, true);
});

test("without the right a message offers no action that sends or takes back", async () => {
  const { window } = await open();
  window.__CONV__ = { id: "c1", title: "t", messages: [{ role: "user", content: "hi" }, { role: "assistant", content: "ok" }] };
  runScript(window, "chat.conversations = [window.__CONV__]; chat.activeId = 'c1'; renderChat();");
  const offered = () => ["Edit", "Revert", "Regenerate"].filter((name) =>
    [...window.document.querySelectorAll("#chat-messages button")].some((b) => new RegExp(name, "i").test(b.textContent + b.title)));
  assert.deepEqual(offered(), ["Edit", "Revert", "Regenerate"]);
  window.applyCoreTabVisibility({ chat: false });
  assert.deepEqual(offered(), []);
  window.applyCoreTabVisibility({ chat: true });
  assert.deepEqual(offered(), ["Edit", "Revert", "Regenerate"]);
});

test("the page goes on asking for the right after a read that failed", async () => {
  const { window, asked } = await open({ capabilities: 500 });
  const waits = [];
  runScript(window, "window.__setTimeout__ = setTimeout;");
  window.setTimeout = (fn, ms) => (ms === 30000 ? waits.push(fn) : window.__setTimeout__(fn, 0));
  window.applyCoreTabVisibility({ chat: false });
  assert.equal(waits.length, 1);
  asked.length = 0;
  await waits[0]();
  assert.ok(asked.includes("/api/capabilities"));
  assert.equal(waits.length, 2);
});
