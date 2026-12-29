// SPDX-License-Identifier: AGPL-3.0-or-later
// Privacy mode switched on while something is being made in a chat: that chat
// stays in the tab until it is finished and after, and nothing of it is written.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, runScript } from "./harness.mjs";
import { makeServer } from "./chat-store-server.mjs";
import { makeIndexedDB } from "./fake-indexeddb.mjs";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function waitFor(fn, what, timeout = 6000) {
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
async function boot({ saved = true } = {}) {
  const server = makeServer();
  server.active = "tiny";
  server.put("b1", { title: "Bee", updated_at: 1,
    messages: [{ role: "user", content: "bee q" }, { role: "assistant", content: "bee a" }] });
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
  const named = (title) => win.chat.conversations.filter((c) => c.title === title);
  if (!saved) server.failPut = 500;
  $("new-conv").click();
  type("alpha q");
  $("chat-send").click();
  await waitFor(() => stream.signal, "the request");
  stream.part("PART1 ");
  const a = named("alpha q")[0];
  await waitFor(() => (saved ? !a.unsaved && server.files.has(a.id) : server.puts.length > 0), "the save");
  await sleep(100);

  const texts = (c) => c.messages.map((m) => (typeof m.content === "string" ? m.content : m.content[0].text));
  const shown = () => [...win.document.querySelectorAll("#chat-messages .msg-body")].map((n) => n.textContent.trim());
  let from = 0;
  const setMode = async (mode) => {
    server.failPut = 0;
    server.mode = mode;
    from = server.calls.length;
    await win.refreshCtxLimit();
    await sleep(100);
  };
  /** Fails when words of a chat were sent to the store or kept in the browser. */
  const nothingWritten = () => {
    assert.deepEqual(server.calls.slice(from).filter((c) => /^(PUT|DELETE|POST) \/api\/conversations/.test(c)), []);
    const kept = JSON.stringify([Object.entries(win.localStorage), [...idb.rows().values()]]);
    assert.doesNotMatch(kept, /alpha|PART/);
  };
  return { win, $, server, stream, a, open, named, type, enter, texts, shown, setMode, nothingWritten };
}

const list = (c) => [...c.win.chat.conversations].map((x) => x.title);

for (const [name, saved, queued] of [["saved", true, false], ["not saved yet", false, false],
  ["with a message that waits", true, true]]) {
  test(`another chat on screen, the answering one ${name}: it stays with its reply`, async () => {
    const c = await boot({ saved });
    if (queued) {
      c.type("alpha next");
      c.enter();
      await sleep(50);
      assert.equal(c.win.chat.queue.length, 1);
    }
    await c.open(c.named("Bee")[0]);
    await c.setMode("privacy");
    assert.deepEqual(list(c), ["alpha q"], "the saved chat leaves the list, the answering one stays");
    assert.equal(c.a.tabOnly, true);
    assert.equal(c.stream.signal.aborted, false);
    await c.open(c.a);
    assert.equal(c.shown()[1], "PART1", "its reply goes on there");
    c.stream.finish("PART2");
    await waitFor(() => c.a.messages.length > 1, "the reply");
    await sleep(100);
    assert.deepEqual(c.texts(c.a).slice(0, 2), ["alpha q", "PART1 PART2"]);
    c.nothingWritten();
    if (queued) return;

    await c.setMode("full");
    await waitFor(() => c.win.chat.persist, "the store again");
    await sleep(300);
    const held = c.named("alpha q").filter((x) => x.tabOnly);
    assert.deepEqual(held.map(c.texts), [["alpha q", "PART1 PART2"]]);
    assert.deepEqual([...c.server.files.values()].filter((r) => r.id !== "b1").map((r) => r.messages.length),
      saved ? [1] : [], "the reply is not written afterwards either");
  });
}

test("the answering chat on screen: it stays and its reply goes on", async () => {
  const c = await boot();
  await c.setMode("privacy");
  assert.deepEqual(list(c), ["alpha q"]);
  assert.equal(c.win.chat.activeId, c.a.id);
  assert.equal(c.shown()[1], "PART1");
  c.stream.part("PART2 ");
  await sleep(150);
  assert.equal(c.shown()[1], "PART1 PART2");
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

test("with nothing being made every saved chat leaves the list", async () => {
  const c = await boot();
  c.stream.finish("done");
  await waitFor(() => !c.win.chat.busy && !c.a.unsaved, "the reply is saved");
  await sleep(100);
  await c.setMode("privacy");
  assert.deepEqual(list(c), []);
  c.nothingWritten();
});
