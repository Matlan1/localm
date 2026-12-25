// SPDX-License-Identifier: AGPL-3.0-or-later
// Each message the user types carries an id of its own (`turn`), by which the server keeps
// when it was said. What the page writes itself, and "continue", carries none.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, runScript } from "./harness.mjs";
import { makeServer } from "./chat-store-server.mjs";

function open() {
  const sent = [];
  const { window } = loadApp({ fetchImpl: async (url, opts = {}) => {
    if (String(url) === "/v1/chat/completions") sent.push(JSON.parse(opts.body));
    return { ok: true, status: 200, body: null, headers: { get: () => null }, text: async () => "",
      json: async () => ({ hits: [{ source: "doc.txt", pos: 1, text: "excerpt" }] }) };
  } });
  window.maybeCompactConversation = async () => {};
  window.readSSE = async (_r, onData) => {
    onData(JSON.stringify({ choices: [{ delta: { content: "reply" }, finish_reason: "stop" }] }));
  };
  const conv = { id: "c1", title: "t", messages: [] };
  window.__conv = conv;
  runScript(window, "modelCache.active = 'test-model'; chat.conversations = [window.__conv]; chat.activeId = 'c1';");
  return { window, conv, sent };
}

const typed = (conv) => conv.messages.filter((m) => m.role === "user");

test("each message typed gets an id of its own, also the same words twice, and the model never sees it", async () => {
  const { window, conv, sent } = open();
  await window.dispatchChatTurn(conv, "hello there");
  await window.dispatchChatTurn(conv, "hello there");
  const ids = typed(conv).map((m) => m.turn);
  assert.equal(new Set(ids).size, 2);
  for (const id of ids) assert.match(id, /^[\w.-]{1,40}$/);
  assert.ok(sent.length >= 2);
  assert.doesNotMatch(JSON.stringify(sent), /"turn"/);
});

test("a document and a request to go on carry no id", async () => {
  const { window, conv } = open();
  await window.dispatchChatTurn(conv, "read this", [], [{ name: "a.txt", text: "a document", content: "a document" }]);
  assert.deepEqual(typed(conv).map((m) => [m.tag === "doc", !!m.turn]), [[true, false], [false, true]]);
  await window.dispatchChatTurn(conv, "continue");
  assert.deepEqual([typed(conv).at(-1).continues, typed(conv).at(-1).turn], [true, undefined]);
});

test("the archive of a compaction keeps the id and that a message was refused", () => {
  const { window } = open();
  const copy = window.archiveCopy({ role: "user", content: "hi", turn: "abc", refused: true });
  assert.deepEqual([copy.turn, copy.refused], ["abc", true]);
});

async function waitFor(fn, timeout = 6000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) { if (fn()) return true; await new Promise((r) => setTimeout(r, 15)); }
  return false;
}

/** A page with the chat "One" open, whose message "a" is stored. */
async function withStoredChat() {
  const server = makeServer();
  server.put("c1", { title: "One", updated_at: 5, messages: [{ role: "user", content: "a", turn: "ta" }] });
  const { window: win } = loadApp({ fetchImpl: server.fetch, seedLocalStorage: { "localm.instanceId": server.instance } });
  runScript(win, "window.chat = chat;");
  assert.ok(await waitFor(() => win.chat.modeKnown && win.chat.conversations.some((c) => c.id === "c1")));
  [...win.document.querySelectorAll("#conv-list .conv-item")].find((r) => r.textContent.includes("One")).click();
  const conv = win.chat.conversations.find((c) => c.id === "c1");
  assert.ok(await waitFor(() => (conv.messages || []).length === 1));
  return { server, win, conv, say: (content, turn) => {
    conv.messages.push({ role: "user", content, turn });
    win.saveConversations(conv);
  } };
}

test("a version kept beside the stored one carries the id only of what was not stored before", async () => {
  const { server, say } = await withStoredChat();
  server.put("c1", { title: "One", updated_at: 9, messages: [{ role: "user", content: "a", turn: "ta" },
    { role: "user", content: "theirs", turn: "tt" }] });
  say("mine", "tm");
  assert.ok(await waitFor(() => server.files.size === 2));
  const copy = [...server.files.values()].find((c) => c.id !== "c1");
  assert.deepEqual(copy.messages.map((m) => [m.content, m.turn]), [["a", undefined], ["mine", "tm"]]);
  assert.deepEqual(server.files.get("c1").messages.map((m) => m.turn), ["ta", "tt"]);
});

test("a chat whose file is gone is stored again with the id only of what is new", async () => {
  const { server, say } = await withStoredChat();
  server.files.delete("c1");
  say("new", "tn");
  assert.ok(await waitFor(() => (server.files.get("c1") || { messages: [] }).messages.length === 2));
  assert.deepEqual(server.files.get("c1").messages.map((m) => m.turn), [undefined, "tn"]);
});
