// SPDX-License-Identifier: AGPL-3.0-or-later
// Each message the user types carries a name of its own (`turn`), and the request that asks
// for its answer sends it, so the memory finds the message in the saved chat. What the page
// writes itself, and "continue", carries none.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, runScript } from "./harness.mjs";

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

test("each message typed gets a name of its own, also the same words twice, and is sent with it once", async () => {
  const { window, conv, sent } = open();
  await window.dispatchChatTurn(conv, "hello there");
  await window.dispatchChatTurn(conv, "hello there");
  const names = typed(conv).map((m) => m.turn);
  assert.equal(new Set(names).size, 2);
  for (const name of names) assert.match(name, /^[\w.-]{1,40}$/);
  assert.deepEqual(sent.map((body) => body.messages.filter((m) => m.role === "user").map((m) => m.turns)),
    [[[names[0]]], [undefined, [names[1]]]]);
  assert.equal(sent[1].messages.at(-1).again, undefined);
  window.regenerate(conv);
  for (let i = 0; sent.length < 3 && i < 200; i++) await new Promise((r) => setTimeout(r, 5));
  const last = sent[2].messages.findLast((m) => m.role === "user");
  assert.deepEqual([last.again, last.turns], [true, [names[1]]]);
});

test("messages without an answer between them, or with a failed one, are sent with all their names, in a chat of this tab only with none", async () => {
  const { window, conv, sent } = open();
  conv.messages.push({ role: "user", content: "first", turn: "t1" }, { role: "user", content: "refused", turn: "t2", refused: true });
  await window.dispatchChatTurn(conv, "second");
  const names = ["t1", typed(conv).at(-1).turn];
  assert.deepEqual(sent[0].messages.at(-1).turns, names);
  conv.messages.at(-1).failed = true;
  await window.dispatchChatTurn(conv, "third");
  assert.deepEqual(sent[1].messages.at(-1).turns, [...names, typed(conv).at(-1).turn]);
  conv.tabOnly = true;
  await window.dispatchChatTurn(conv, "for this tab");
  assert.doesNotMatch(JSON.stringify(sent[2]), /"turns"/);
});

test("a document and a request to go on carry no name", async () => {
  const { window, conv } = open();
  await window.dispatchChatTurn(conv, "read this", [], [{ name: "a.txt", text: "a document", content: "a document" }]);
  assert.deepEqual(typed(conv).map((m) => [m.tag === "doc", !!m.turn]), [[true, false], [false, true]]);
  await window.dispatchChatTurn(conv, "continue");
  assert.deepEqual([typed(conv).at(-1).continues, typed(conv).at(-1).turn], [true, undefined]);
});

test("the archive of a compaction keeps the name and that a message was refused", () => {
  const { window } = open();
  const copy = window.archiveCopy({ role: "user", content: "hi", turn: "abc", refused: true });
  assert.deepEqual([copy.turn, copy.refused], ["abc", true]);
});
