// SPDX-License-Identifier: AGPL-3.0-or-later
// Privacy mode switched on while something is being made in a chat: that chat
// stays in the tab until it is finished and after, and nothing of it is written.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, runScript } from "./harness.mjs";
import { makeServer } from "./chat-store-server.mjs";
import { makeIndexedDB } from "./fake-indexeddb.mjs";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function waitFor(fn, what, timeout = 15000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) { if (fn()) return; await sleep(15); }
  assert.fail("timed out: " + what);
}

/** A reply that is fed by hand: part(text) adds words, finish(text) ends it. */
function streamed() {
  const q = [];
  let wake = null;
  const out = { signal: null };
  const push = (text) => { q.push(text); if (wake) wake(); };
  const frame = (content, finish) =>
    `data: ${JSON.stringify({ choices: [{ delta: { content }, finish_reason: finish }] })}\n\n`;
  out.part = (text) => push(frame(text, null));
  out.finish = (text) => { push(frame(text, "stop")); push("data: [DONE]\n\n"); push(null); };
  out.fail = () => push(new Error("connection lost"));
  out.reply = async (_body, opts) => {
    out.signal = opts.signal;
    const stopped = new Promise((_, no) => opts.signal.addEventListener("abort",
      () => no(Object.assign(new Error("aborted"), { name: "AbortError" }))));
    stopped.catch(() => {});
    return { ok: true, status: 200, headers: { get: () => null }, json: async () => ({}), text: async () => "",
      body: { getReader: () => ({
        read: async () => {
          while (!q.length) await Promise.race([new Promise((r) => (wake = r)), stopped]);
          const v = q.shift();
          if (v instanceof Error) throw v;
          return v === null ? { done: true } : { done: false, value: new TextEncoder().encode(v) };
        },
        cancel: async () => {}, releaseLock() {} }) } };
  };
  return out;
}

/** The page with a saved chat "Bee", and chat "alpha q" with a reply on its way. */
async function boot({ saved = true, notLoaded = null } = {}) {
  const server = makeServer();
  server.active = "tiny";
  server.put("b1", { title: "Bee", updated_at: 1,
    messages: [{ role: "user", content: "bee q" }, { role: "assistant", content: "bee a" }] });
  if (notLoaded) {
    server.put("n1", { title: notLoaded, updated_at: 0,
      messages: [{ role: "user", content: "old q" }, { role: "assistant", content: "old a" }] });
  }
  const stream = streamed();
  server.chatReply = stream.reply;
  const idb = makeIndexedDB();
  const { window: win } = loadApp({ fetchImpl: server.fetch,
    seedLocalStorage: { "localm.instanceId": server.instance } });
  win.indexedDB = idb.api;
  runScript(win, "window.chat = chat; window.__model = () => modelCache.active;");
  await waitFor(() => win.chat.modeKnown && win.chat.persist && win.__model(), "the page is ready");
  await sleep(100);
  const $ = (id) => win.document.getElementById(id);
  const type = (v) => {
    $("chat-input").value = v;
    $("chat-input").dispatchEvent(new win.Event("input", { bubbles: true }));
  };
  const enter = () => $("chat-input").dispatchEvent(
    new win.KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }));
  const open = async (conv) => {
    win.document.querySelectorAll("#conv-list .conv-item")[win.chat.conversations.indexOf(conv)].click();
    await sleep(100);
  };
  // Lists made here, not in the page: deepEqual tells the two apart.
  const named = (title) => [...win.chat.conversations].filter((c) => c.title === title);
  if (!saved) server.failPut = 500;
  $("new-conv").click();
  type("alpha q");
  $("chat-send").click();
  await waitFor(() => stream.signal, "the request");
  stream.part("PART1 ");
  const a = named("alpha q")[0];
  await waitFor(() => (saved ? !a.unsaved && server.files.has(a.id) : server.puts.length > 0), "the save");
  await sleep(100);

  const texts = (c) => [...c.messages].map((m) => (typeof m.content === "string" ? m.content : m.content[0].text));
  const shown = () => [...win.document.querySelectorAll("#chat-messages .msg-body")].map((n) => n.textContent.trim());
  let from = 0;
  const setMode = async (mode) => {
    server.failPut = 0;
    server.mode = mode;
    from = server.calls.length;
    await win.refreshCtxLimit();
    await sleep(100);
  };
  const inBrowser = () => JSON.stringify([Object.entries(win.localStorage), [...idb.rows().values()]]);
  /** Fails when words of a chat were sent to the store or kept in the browser. */
  const nothingWritten = () => {
    assert.deepEqual(server.calls.slice(from).filter((c) => /^(PUT|DELETE|POST) \/api\/conversations/.test(c)), []);
    assert.doesNotMatch(inBrowser(), /alpha|PART/);
  };
  return { win, $, server, stream, a, open, named, type, enter, texts, shown, setMode, inBrowser, nothingWritten };
}

const list = (c) => [...c.win.chat.conversations].map((x) => x.title);

for (const [name, saved, queued] of [["saved", true, false], ["not saved yet", false, false],
  ["with a message that waits", true, true]]) {
  test(`another chat on screen, the answering one ${name}: it stays with its reply`, async () => {
    const c = await boot({ saved });
    if (queued) {
      c.type("alpha next");
      c.enter();
      await waitFor(() => c.win.chat.queue.length === 1, "the message waits");
    }
    await c.open(c.named("Bee")[0]);
    await c.setMode("privacy");
    assert.equal(c.win.document.querySelectorAll("#chat-messages .msg-row").length, 0,
      "with no chat open nothing of it is shown");
    assert.deepEqual(list(c), ["alpha q"], "the saved chat leaves the list, the answering one stays");
    assert.equal(c.a.tabOnly, true);
    assert.equal(c.stream.signal.aborted, false);
    await c.open(c.a);
    await waitFor(() => c.shown()[1] === "PART1", "its reply goes on there");
    c.stream.finish("PART2");
    await waitFor(() => c.a.messages.length > 1, "the reply");
    await sleep(100);
    assert.deepEqual(c.texts(c.a).slice(0, 2), ["alpha q", "PART1 PART2"]);
    c.nothingWritten();
    if (queued) return;

    await c.setMode("full");
    await waitFor(() => c.win.chat.persist, "the store again");
    await waitFor(() => c.named("Bee").length === 1, "the saved chats are listed again");
    const held = c.named("alpha q").filter((x) => x.tabOnly);
    assert.deepEqual(held.map(c.texts), [["alpha q", "PART1 PART2"]]);
    assert.deepEqual([...c.server.files.values()].filter((r) => r.id !== "b1").map((r) => r.messages.length),
      saved ? [1] : [], "the reply is not written afterwards either");
    assert.doesNotMatch(c.inBrowser(), /PART/);
  });
}

test("the answering chat on screen: it stays and its reply goes on", async () => {
  const c = await boot();
  await c.setMode("privacy");
  assert.deepEqual(list(c), ["alpha q"]);
  assert.equal(c.win.chat.activeId, c.a.id);
  await waitFor(() => c.shown()[1] === "PART1", "the reply is there");
  c.stream.part("PART2 ");
  await waitFor(() => c.shown()[1] === "PART1 PART2", "it goes on");
  c.stream.finish("end");
  await waitFor(() => c.a.messages.length > 1, "the reply");
  c.nothingWritten();
});

test("a reply that is stopped or fails after the switch frees the page", async () => {
  for (const end of ["stop", "fail"]) {
    const c = await boot();
    await c.open(c.named("Bee")[0]);
    await c.setMode("privacy");
    if (end === "stop") c.$("chat-send").click();
    else c.stream.fail();
    await waitFor(() => !c.win.chat.busy, end);
    await sleep(100);
    assert.equal(c.$("chat-send").classList.contains("stop"), false, end);
    assert.deepEqual(list(c), ["alpha q"], end);
    assert.match(c.texts(c.a)[1], /^PART1/, end);
    c.nothingWritten();
  }
});

test("a chat in which a picture is being made stays, too", async () => {
  const c = await boot();
  c.stream.finish("done");
  await waitFor(() => !c.win.chat.busy && !c.a.unsaved, "the first reply");
  let ready;
  c.win.streamJob = () => new Promise((r) => (ready = r));
  c.win.checkModelsBeforeGenerate = async () => true;
  c.type("/generate-image a lighthouse");
  c.enter();
  await waitFor(() => ready && !c.a.unsaved, "the picture is being made and the chat is saved");
  await c.open(c.named("Bee")[0]);
  await c.setMode("privacy");
  assert.deepEqual(list(c), ["alpha q"]);
  ready({ status: "done", result: "lighthouse.png" });
  await waitFor(() => c.a.messages.length === 4, "the picture");
  assert.match(c.a.messages[3].content[1].image_url.url, /lighthouse\.png$/);
  await c.open(c.a);
  assert.equal(c.shown().length, 4);
  c.nothingWritten();
});

test("what is typed in the answering chat and not sent stays with it", async () => {
  const c = await boot();
  c.type("half a thought");
  await c.open(c.named("Bee")[0]);
  assert.equal(c.$("chat-input").value, "");
  await c.setMode("privacy");
  assert.equal(c.$("chat-input").value, "");
  await c.open(c.a);
  assert.equal(c.$("chat-input").value, "half a thought");
  c.stream.finish("done");
  await waitFor(() => !c.win.chat.busy, "the reply");
  assert.doesNotMatch(c.inBrowser(), /half a thought/);
});

test("a message that is just being sent: its chat stays and is not written, also after privacy mode is off", async () => {
  const c = await boot();
  c.stream.finish("done");
  await waitFor(() => !c.win.chat.busy && !c.a.unsaved, "the first reply is saved");
  c.a.pinnedModel = "tiny";
  let release;
  const asked = new Promise((r) => (release = r));
  c.server.hold = (_m, u) => (u.startsWith("/api/models") ? asked : null);
  c.type("a private question");
  c.enter();
  await sleep(50);
  assert.equal(c.a.messages.length, 2, "still on its way");
  await c.open(c.named("Bee")[0]);
  await c.setMode("privacy");
  assert.deepEqual(list(c), ["alpha q"]);
  c.server.hold = null;
  release();
  await waitFor(() => c.win.chat.busy, "the second reply");
  c.stream.part("PRIVATE ");
  await sleep(100);
  await c.setMode("full");
  c.stream.finish("ANSWER");
  await waitFor(() => !c.win.chat.busy, "its end");
  await sleep(400);
  assert.deepEqual(c.texts(c.a).slice(2), ["a private question", "PRIVATE ANSWER"]);
  assert.doesNotMatch(JSON.stringify([...c.server.files.values()]) + c.inBrowser(), /private|PRIVATE/);
});

test("a message on its way while another chat is answered waits in its own chat after the switch", async () => {
  const c = await boot();
  const bee = c.named("Bee")[0];
  await c.open(bee);
  bee.pinnedModel = "tiny";
  let release;
  const asked = new Promise((r) => (release = r));
  c.server.hold = (_m, u) => (u.startsWith("/api/models") ? asked : null);
  c.type("bee private");
  c.enter();
  await sleep(50);
  await c.setMode("privacy");
  assert.deepEqual(list(c).sort(), ["Bee", "alpha q"]);
  c.server.hold = null;
  release();
  await waitFor(() => c.win.chat.queue.length === 1, "the message waits");
  await waitFor(() => c.win.document.querySelectorAll("#chat-messages .msg-row.queued").length === 1, "shown in its chat");
  c.stream.finish("done");
  await waitFor(() => bee.messages.length === 3, "it is sent when its turn comes");
  assert.equal(c.texts(bee)[2], "bee private");
  c.nothingWritten();
});

test("a chat that privacy mode took out of the list is not written again", async () => {
  const c = await boot();
  const bee = c.named("Bee")[0];
  await c.open(bee);
  await waitFor(() => bee.messages.length === 2, "Bee is loaded");
  await c.open(c.a);
  await c.setMode("privacy");
  bee.messages.push({ role: "user", content: "came later" });
  c.stream.finish("done");
  await waitFor(() => !c.win.chat.busy, "the reply");
  await c.setMode("full");
  await waitFor(() => c.win.chat.persist, "the store again");
  c.win.saveConversations(bee);
  await sleep(1500);
  assert.doesNotMatch(JSON.stringify([...c.server.files.values()]) + c.inBrowser(), /came later/);
});

test("a message that waits for its chat to be loaded is in the message box after the switch", async () => {
  const c = await boot({ notLoaded: "Sea" });
  c.stream.finish("done");
  await waitFor(() => !c.win.chat.busy && !c.a.unsaved, "the reply is saved");
  let release;
  const slow = new Promise((r) => (release = r));
  c.server.hold = (_m, u) => (u.endsWith("/api/conversations/n1") ? slow : null);
  await c.open(c.named("Sea")[0]);
  for (const text of ["a long question", "and one more"]) {
    c.type(text);
    c.enter();
    await sleep(50);
  }
  c.type("typed on");
  await waitFor(() => c.win.chat.queue.length === 2, "they wait");
  await c.setMode("privacy");
  c.server.hold = null;
  release();
  await sleep(200);
  assert.deepEqual(list(c), []);
  assert.equal(c.win.chat.queue.length, 0);
  assert.equal(c.$("chat-input").value, "a long question\nand one more\ntyped on");
  assert.doesNotMatch(c.inBrowser(), /a long question/);
});

test("a save on its way at the switch is the last one", async () => {
  const c = await boot({ saved: true });
  let release;
  const slow = new Promise((r) => (release = r));
  c.stream.finish("done");
  await waitFor(() => !c.win.chat.busy, "the first reply");
  c.type("next");
  c.enter();
  await waitFor(() => c.win.chat.busy, "the second reply");
  c.server.hold = (m) => (m === "PUT" ? slow : null);
  await waitFor(() => c.server.calls.at(-1).startsWith("PUT") || !c.a.unsaved, "a save");
  await c.open(c.named("Bee")[0]);
  await c.setMode("privacy");
  c.server.hold = null;
  release();
  c.stream.finish("LATER");
  await waitFor(() => !c.win.chat.busy, "its end");
  await sleep(300);
  assert.equal(c.a.tabOnly, true);
  c.nothingWritten();
  await c.setMode("full");
  await sleep(400);
  assert.doesNotMatch(JSON.stringify([...c.server.files.values()]) + c.inBrowser(), /LATER/);
});

test("with nothing being made every saved chat leaves the list", async () => {
  const c = await boot();
  c.stream.finish("done");
  await waitFor(() => !c.win.chat.busy && !c.a.unsaved, "the reply is saved");
  await sleep(100);
  await c.setMode("privacy");
  assert.deepEqual(list(c), []);
  c.nothingWritten();
});
