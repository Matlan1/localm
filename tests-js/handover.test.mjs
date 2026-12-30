// SPDX-License-Identifier: AGPL-3.0-or-later
// app/handover.js: the page loads itself anew after a restart into another
// version and keeps what only this tab holds.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, runScript } from "./harness.mjs";
import { makeServer } from "./chat-store-server.mjs";
import { makeIndexedDB } from "./fake-indexeddb.mjs";

const settle = (ms = 0) => new Promise((r) => setTimeout(r, ms));
async function waitFor(fn, timeout = 15000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) { if (fn()) return true; await settle(15); }
  return false;
}
const plain = (x) => JSON.parse(JSON.stringify(x));
const answer = (body, status = 200) => ({ ok: status < 400, status,
  json: async () => body, text: async () => JSON.stringify(body) });

/** A server that keeps hand-overs. *cut* answers that break off before one arrives;
 *  *refuse* the status a hand-over is refused with. */
function keeper({ cut = 0, refuse = 0 } = {}) {
  const state = { kept: new Map(), posted: [], fetched: 0, forgotten: 0, cut, who: null };
  state.fetch = async (url, init = {}) => {
    const path = String(url);
    if (path === "/api/handover") {
      if (refuse) return answer({ detail: "no" }, refuse);
      state.posted.push(JSON.parse(init.body));
      state.kept.set("id-1", init.body);
      return answer({ id: "id-1" });
    }
    if (path.startsWith("/api/handover/")) {
      const id = path.split("/").pop();
      if (!state.kept.has(id)) return answer({ detail: "nothing" }, 404);
      if (init.method === "DELETE") { state.kept.delete(id); state.forgotten += 1; return answer({ gone: true }); }
      state.fetched += 1;
      if (state.cut > 0) {
        state.cut -= 1;
        return { ok: true, status: 200, json: async () => { throw new SyntaxError("cut off"); } };
      }
      return answer(JSON.parse(state.kept.get(id)));
    }
    if (path === "/whoami" && state.who) return answer({ ...state.who });
    return answer({ models: [], active: "", instance_id: "old-proc" });
  };
  return state;
}

async function page(server, { privacy = true } = {}) {
  const { window } = loadApp({ fetchImpl: server.fetch });
  await waitFor(() => window.__localmLocked !== undefined);
  await settle(60);
  runScript(window, `window.chat = chat; chat.modeKnown = true; chat.privacy = ${privacy};
    chat.conversations = []; chat.activeId = null; window.__reloads = 0;`);
  window.resetServiceWorkerAndCaches = async () => { window.__reloads += 1; };
  return window;
}

const box = (window, id) => window.document.getElementById(id);
function typeIn(window, id, text) {
  const node = box(window, id);
  node.value = text;
  node.dispatchEvent(new window.Event("input", { bubbles: true }));
}
// What the listener gets for input the person made; a script cannot send one.
function personTypes(window, id, text) {
  box(window, id).value = text;
  window._noteChange({ isTrusted: true, target: box(window, id) });
}
function privateChat(window) {
  window.chat.conversations = [{ id: "c1", title: "Secret", messages: [
    { role: "user", content: "the private words" }],
    branches: [], params: { temperature: "0.3" } }];
  window.chat.activeId = "c1";
  window.chat.attachments = [{ name: "a.png", dataUri: "data:image/png;base64,AAAA" }];
  typeIn(window, "chat-input", "half a sentence");
  typeIn(window, "coder-input", "a task for later");
}

test("what only the tab holds is given to the server before it loads anew", async () => {
  const server = keeper();
  const window = await page(server);
  privateChat(window);

  assert.equal(await window.reloadKeeping(), true);

  const [sent] = server.posted;
  assert.equal(sent.chat.conversations[0].messages[0].content, "the private words");
  assert.equal(sent.chat.activeId, "c1");
  assert.equal(sent.chat.drafts[0][1].text, "half a sentence");
  assert.equal(sent.chat.drafts[0][1].attachments[0].name, "a.png");
  assert.equal(sent.boxes["coder-input"], "a task for later");
  assert.equal(window.__reloads, 1);
  assert.equal(window.sessionStorage.getItem("localm.handover"), "id-1");
  const stored = JSON.stringify({ ...window.localStorage }) + JSON.stringify({ ...window.sessionStorage });
  assert.doesNotMatch(stored, /private words|half a sentence|a task for later/);
});

test("the page stays when the server does not take it", async () => {
  const server = keeper({ refuse: 413 });
  const window = await page(server);
  privateChat(window);

  assert.equal(await window.reloadKeeping(), false);

  assert.equal(window.__reloads, 0);
  assert.equal(window.sessionStorage.getItem("localm.handover"), null);
  assert.equal(box(window, "chat-input").value, "half a sentence");
});

test("a tab holding something else keeps its page and gives nothing away", async () => {
  const holds = {
    "a coder attachment": (w) => runScript(w, 'coder.docs.push({ name: "n", text: "t" });'),
    "a recording": (w) => runScript(w, "voice.rec = {};"),
    "a changed media setting": (w) => personTypes(w, "img-width", "512"),
    "a typed field outside the list": (w) => personTypes(w, "setup-system", "always run the tests"),
    "feedback not sent": (w) => typeIn(w, "feedback-text", "it works"),
  };
  for (const [name, hold] of Object.entries(holds)) {
    const server = keeper();
    const window = await page(server);
    privateChat(window);
    hold(window);

    assert.equal(await window.reloadKeeping(), false, name);
    assert.equal(server.posted.length, 0, name);
    assert.equal(window.__reloads, 0, name);
  }
});

test("a search term, an emptied field and the page's own events do not keep the page", async () => {
  const server = keeper();
  const window = await page(server);
  personTypes(window, "conv-search", "old chats");
  personTypes(window, "setup-system", "typed");
  personTypes(window, "setup-system", "");
  typeIn(window, "img-width", "512");

  assert.equal(await window.reloadKeeping(), true);
  assert.equal(server.posted.length, 0, "nothing to give");
  assert.equal(window.__reloads, 1);
});

test("with chats saved, only the boxes are handed over", async () => {
  const server = keeper();
  const window = await page(server, { privacy: false });
  window.chat.conversations = [{ id: "c1", title: "Stored", messages: [{ role: "user", content: "kept" }] }];
  typeIn(window, "img-prompt", "a fox");

  assert.equal(await window.reloadKeeping(), true);

  assert.equal(server.posted[0].chat, null);
  assert.equal(server.posted[0].boxes["img-prompt"], "a fox");
});

test("after the reload everything is back, private, and then forgotten by the server", async () => {
  const server = keeper();
  const first = await page(server);
  privateChat(first);
  await first.reloadKeeping();

  const window = await page(server);
  window.sessionStorage.setItem("localm.handover", "id-1");
  await window.restoreHandover();

  const conv = window.chat.conversations.find((c) => c.id === "c1");
  assert.equal(conv.messages[0].content, "the private words");
  assert.equal(conv.tabOnly, true);
  assert.deepEqual(plain(conv.params), { temperature: "0.3" });
  assert.equal(window.chat.activeId, "c1");
  assert.equal(box(window, "chat-input").value, "half a sentence");
  assert.equal(window.chat.attachments[0].name, "a.png");
  assert.equal(box(window, "coder-input").value, "a task for later");
  assert.equal(server.forgotten, 1);
  assert.equal(window.sessionStorage.getItem("localm.handover"), null);
});

test("an answer that breaks off is asked again and brings everything", async () => {
  const server = keeper({ cut: 1 });
  const first = await page(server);
  privateChat(first);
  await first.reloadKeeping();

  const window = await page(server);
  window.sessionStorage.setItem("localm.handover", "id-1");
  await window.restoreHandover();

  assert.equal(server.fetched, 2);
  assert.equal(window.chat.conversations.find((c) => c.id === "c1").messages[0].content, "the private words");
  assert.equal(server.forgotten, 1);
});

test("saving mode writes the drafts to the browser store and hands none over", async () => {
  const server = makeServer();
  const kept = keeper();
  const idb = makeIndexedDB();
  const { window } = loadApp({ seedLocalStorage: { "localm.instanceId": server.instance },
    fetchImpl: (url, init) => String(url).startsWith("/api/handover")
      ? kept.fetch(url, init) : server.fetch(url, init) });
  window.indexedDB = idb.api;
  runScript(window, `window.chat = chat;
    Object.defineProperty(window, "__restored", { get: () => _draftsRestored });`);
  assert.ok(await waitFor(() => window.chat.modeKnown && window.__restored));
  window.resetServiceWorkerAndCaches = async () => {};
  typeIn(window, "chat-input", "a saved draft");
  typeIn(window, "img-prompt", "a fox");

  assert.equal(await window.reloadKeeping(), true);

  assert.equal(kept.posted[0].chat, null);
  assert.equal(kept.posted[0].boxes["img-prompt"], "a fox");
});

test("without a browser store the drafts are handed over in saving mode too", async () => {
  const server = keeper();
  const window = await page(server, { privacy: false });
  typeIn(window, "chat-input", "not lost");

  assert.equal(await window.reloadKeeping(), true);

  assert.equal(server.posted[0].chat.drafts[0][1].text, "not lost");
});

test("a chat that cannot be written down keeps the tab", async () => {
  const server = keeper();
  const window = await page(server);
  privateChat(window);
  runScript(window, "chat.conversations[0].messages[0].self = chat.conversations[0];");

  assert.equal(await window.reloadKeeping(), false);
  assert.equal(window.__reloads, 0);
});

test("an answer of another shape restores nothing and is not asked again", async () => {
  const server = keeper();
  server.kept.set("id-1", "null");
  const window = await page(server);
  window.sessionStorage.setItem("localm.handover", "id-1");

  await window.restoreHandover();

  assert.equal(server.fetched, 1);
  assert.equal(window.sessionStorage.getItem("localm.handover"), null);
});

test("when it cannot all be restored the server keeps it", async () => {
  const server = keeper();
  server.kept.set("id-1", JSON.stringify({ chat: null, boxes: { "no-such-box": "words" } }));
  const window = await page(server);
  window.sessionStorage.setItem("localm.handover", "id-1");

  await window.restoreHandover();

  assert.equal(server.forgotten, 0);
  assert.equal(window.sessionStorage.getItem("localm.handover"), "id-1");
});

// ---- who loads anew, and when ----------------------------------------------

async function restarted({ version, asked }) {
  const server = keeper();
  const window = await page(server);
  privateChat(window);
  const poll = { fn: null };
  window.setInterval = (fn) => { poll.fn = fn; return 42; };
  window.clearInterval = () => {};
  server.who = { instance_id: "new-proc", version };
  if (asked) window.onServerUnreachable({ priorInstanceId: "old-proc", wait: null });
  else window.onRestartStep({ type: "restart", step: "restart", instance_id: "old-proc", version: "1.0.0" });
  await poll.fn();
  await settle(80);
  return { window, server };
}

test("a listening tab loads anew only when another version answers", async () => {
  const same = await restarted({ version: "1.0.0", asked: false });
  assert.equal(same.server.posted.length, 0);
  assert.equal(same.window.__reloads, 0);

  const other = await restarted({ version: "1.0.1", asked: false });
  assert.equal(other.server.posted.length, 1);
  assert.equal(other.window.__reloads, 1);
});

test("the tab that asked hands over before it loads anew", async () => {
  const { window, server } = await restarted({ version: "1.0.0", asked: true });

  assert.equal(server.posted[0].chat.conversations[0].messages[0].content, "the private words");
  assert.equal(window.__reloads, 1);
});

test("the tab that asked comes back as it was when it holds something else", async () => {
  const server = keeper();
  const window = await page(server);
  privateChat(window);
  runScript(window, 'coder.docs.push({ name: "n", text: "t" });');
  const poll = { fn: null };
  window.setInterval = (fn) => { poll.fn = fn; return 42; };
  window.clearInterval = () => {};
  server.who = { instance_id: "new-proc", version: "1.0.1" };
  window.onServerUnreachable({ priorInstanceId: "old-proc", wait: null });
  await poll.fn();
  await settle(80);

  assert.equal(window.__reloads, 0);
  assert.equal(window.__localmLocked, false);
  assert.equal(box(window, "chat-input").value, "half a sentence");
});
