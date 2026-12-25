// SPDX-License-Identifier: AGPL-3.0-or-later
// The page of a key that may only chat: it knows the one model that answers, sends
// chats to whichever model the owner has in use, and offers neither a choice of
// models nor web access nor the memory switch.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

const ROW = { name: "gemma", model_type: "llm", active: true, loaded: true };
const NOTHING = { owner: false, settings: false, models: false, plugins: false, web: false };

function open({ limited = true, models = [ROW], active = "gemma", may = NOTHING, stored = {} } = {}) {
  const asked = [];
  const { window } = loadAppWithPages({ fetchImpl: async (url, opts = {}) => {
    const u = String(url);
    asked.push([u, opts.body ? JSON.parse(opts.body) : null]);
    const data = u.startsWith("/api/models") ? { models, active, ...(limited ? { limited } : {}) }
      : u === "/api/capabilities" ? { plugins: [], core: { chat: true }, may }
      : u.startsWith("/api/conversations/") ? stored : {};
    return { ok: true, status: 200, statusText: "", text: async () => "", json: async () => data,
      headers: { get: () => null } };
  } });
  window.maybeCompactConversation = async () => {};
  window.readSSE = async (_r, onData) => {
    onData(JSON.stringify({ choices: [{ delta: { content: "ok" }, finish_reason: "stop" }] }));
    onData("[DONE]");
  };
  const chat = async (conv = {}) => {
    window.__CONV__ = { id: "c1", title: "t", messages: [{ role: "user", content: "hi" }], ...conv };
    runScript(window, "chat.conversations = [window.__CONV__]; chat.activeId = 'c1'; chat.persist = true;");
    asked.length = 0;
    await window.runCompletion(window.__CONV__);
    return asked.find(([u]) => u === "/v1/chat/completions")[1];
  };
  const row = (id) => window.document.getElementById(id).closest(".check-row").style.display;
  return { window, asked, chat, row, el: (id) => window.document.getElementById(id) };
}

test("the model box shows the one model and cannot be opened", async () => {
  const { window, el } = open();
  await window.refreshModels();
  assert.equal(el("model-select").disabled, true);
  assert.equal(el("model-select").value, "gemma");
  assert.equal(el("sidebar-unload-btn").hidden, true);
});

test("with the right to list models the box and Unload stay as they are", async () => {
  const { window, el, chat } = open({ limited: false });
  await window.refreshModels();
  assert.equal(el("model-select").disabled, false);
  assert.equal(el("sidebar-unload-btn").hidden, false);
  assert.equal((await chat()).model, "gemma");
});

test("a chat goes to the model in use, a pinned one to its own", async () => {
  const { window, chat } = open();
  await window.refreshModels();
  assert.equal((await chat()).model, "localm");
  const pinned = await chat({ pinnedModel: "qwen" });
  assert.deepEqual([pinned.model, pinned.pin_model], ["qwen", true]);
});

test("a pin outside the short list is not called gone, and follows a rename", async () => {
  const { window } = open({ stored: { pinned_model: "qwen-new" } });
  await window.refreshModels();
  assert.equal(window.isModelGone("qwen"), false);
  runScript(window, "chat.persist = true;");
  const conv = { id: "c1", messages: [], pinnedModel: "qwen" };
  assert.equal(await window.resolvePinnedModel(conv), true);
  assert.equal(conv.pinnedModel, "qwen-new");
  const same = { id: "c1", messages: [], pinnedModel: "gemma" };
  assert.equal(await window.resolvePinnedModel(same), true);
  assert.equal(same.pinnedModel, "gemma");
});

test("nothing loaded: the page names who can load a model", async () => {
  const { window, el } = open({ models: [], active: "" });
  await window.refreshModels();
  assert.equal(window.refuseWithoutModel(), true);
  assert.ok(el("toast").textContent.includes("The owner of this LocaLM has to load one."));
});

test("Web access and Memory are offered only to who can use them", async () => {
  const none = open();
  await none.window.refreshPluginCommands();
  assert.deepEqual([none.row("p-web"), none.row("p-memory")], ["none", "none"]);
  none.el("p-web").checked = true;
  assert.equal(none.window.webAccessOn(), false);

  const web = open({ may: { ...NOTHING, web: true } });
  await web.window.refreshPluginCommands();
  assert.deepEqual([web.row("p-web"), web.row("p-memory")], ["", "none"]);
  web.el("p-web").checked = true;
  assert.equal(web.window.webAccessOn(), true);
  web.window.applyWebPolicy({ net_mode: "off" });
  assert.deepEqual([web.row("p-web"), web.window.webAccessOn()], ["none", false]);
});
