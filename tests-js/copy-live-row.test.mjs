// SPDX-License-Identifier: AGPL-3.0-or-later
// Copy on a message row gives the text the row shows at the moment of the click,
// for rows that are painted after they are built: a streaming or failed chat
// reply, a Coder reply and a media generation's end line. With no reply text yet
// the clipboard is left alone and the button does not say "copied".
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, runScript } from "./harness.mjs";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function waitFor(cond, timeout = 15000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) {
    if (cond()) return true;
    await sleep(5);
  }
  return !!cond();
}

const json = (data, status = 200) => ({
  ok: status < 400, status, statusText: "status " + status,
  json: async () => data, text: async () => JSON.stringify(data),
  headers: { get: () => null },
});

// A server-sent-event response the test feeds by hand.
function sse() {
  const enc = new TextEncoder();
  const queue = [];
  let waiter = null;
  let ended = false;
  const wake = () => { if (waiter) { const w = waiter; waiter = null; w(); } };
  return {
    push(obj) { queue.push(enc.encode("data: " + JSON.stringify(obj) + "\n\n")); wake(); },
    delta(d, finish) { this.push({ choices: [{ delta: d, finish_reason: finish || null }] }); },
    end() { ended = true; wake(); },
    response: {
      ok: true, status: 200,
      headers: { get: () => null },
      body: {
        getReader: () => ({
          read: () => new Promise((resolve) => {
            const next = () => {
              if (queue.length) resolve({ done: false, value: queue.shift() });
              else if (ended) resolve({ done: true });
              else waiter = next;
            };
            next();
          }),
          releaseLock() {},
          cancel: async () => {},
        }),
      },
    },
  };
}

async function boot(route) {
  const fetchImpl = async (url, opts = {}) => (route && route(String(url), opts)) || json({});
  const { window: win } = loadApp({ fetchImpl });
  await sleep(60);
  const writes = [];
  Object.defineProperty(win.navigator, "clipboard", {
    configurable: true,
    value: { writeText: (t) => { writes.push(t); return Promise.resolve(); } },
  });
  return { win, writes };
}

const lastReply = (win) =>
  [...win.document.querySelectorAll("#chat-messages .msg-row.assistant")].pop();

async function copyOf(row, writes) {
  writes.length = 0;
  const btn = row.querySelector(".msg-meta .copy-btn");
  btn.textContent = "copy";
  await btn.onclick();
  return { written: [...writes], label: btn.textContent };
}

const nothing = { written: [], label: "copy" };
const copied = (text) => ({ written: [text], label: "copied" });

function emptyRow(win) {
  return win.addMessageRow(win.document.getElementById("chat-messages"), "assistant", "");
}

test("a row painted after it was built copies what it was last painted with", async () => {
  const { win, writes } = await boot();
  const { row, body } = emptyRow(win);
  win.renderMarkdown(body, "first words");
  assert.deepEqual(await copyOf(row, writes), copied("first words"));
  win.renderMarkdown(body, "first words and more");
  assert.deepEqual(await copyOf(row, writes), copied("first words and more"));
});

test("a row with no reply text yet leaves the clipboard alone", async () => {
  const { win, writes } = await boot();
  const { row, body } = emptyRow(win);
  assert.deepEqual(await copyOf(row, writes), nothing);
  win.mountStatusIndicator(body, "Processing prompt");
  assert.deepEqual(await copyOf(row, writes), nothing);
});

test("reasoning is copied without its tags, and left out once there is an answer", async () => {
  const { win, writes } = await boot();
  const { row, body } = emptyRow(win);
  win.renderMarkdown(body, win.liveThinkText("weighing it", ""));
  assert.deepEqual(await copyOf(row, writes), copied("weighing it"));
  win.renderMarkdown(body, win.liveThinkText("weighing it", "The answer."));
  assert.deepEqual(await copyOf(row, writes), copied("The answer."));
});

test("Copy while a chat reply is being written gives the reply so far", async () => {
  const stream = sse();
  const { win, writes } = await boot((url) =>
    url.includes("/v1/chat/completions") ? stream.response : null);
  runScript(win, "modelCache.active = 'stand-in';");
  win.document.getElementById("chat-input").value = "say something long";
  const turn = win.sendChat();
  assert.ok(await waitFor(() => lastReply(win)), "the live row appears");
  const row = lastReply(win);
  assert.deepEqual(await copyOf(row, writes), nothing);
  stream.delta({ content: "Hello, this reply " });
  stream.delta({ content: "is still being written." });
  assert.ok(await waitFor(() => row.textContent.includes("still being written")));
  assert.deepEqual(await copyOf(row, writes), copied("Hello, this reply is still being written."));
  stream.delta({}, "stop");
  stream.end();
  await turn;
});

test("a failed reply copies the error it shows", async () => {
  const { win, writes } = await boot((url) =>
    url.includes("/v1/chat/completions") ? json({ detail: "the stand-in refuses" }, 500) : null);
  runScript(win, "modelCache.active = 'stand-in';");
  win.document.getElementById("chat-input").value = "fail please";
  await win.sendChat();
  const row = lastReply(win);
  assert.ok(row.textContent.includes("the stand-in refuses"));
  const got = await copyOf(row, writes);
  assert.equal(got.label, "copied");
  assert.match(got.written[0], /the stand-in refuses/);
});

test("a Coder reply copies its text while it streams and after it ends", async () => {
  const { win, writes } = await boot();
  const feed = win.document.createElement("div");
  win.document.body.appendChild(feed);
  const session = { feedEl: feed, liveBody: null, info: { id: "s1" }, busy: true };
  win.handleCoderEvent(session, { type: "token", text: "The coder " });
  win.handleCoderEvent(session, { type: "token", text: "wrote this." });
  win.paintLiveBlock(session);
  const row = feed.querySelector(".msg-row.assistant");
  assert.deepEqual(await copyOf(row, writes), copied("The coder wrote this."));
  win.flushAssistantBlock(session);
  assert.deepEqual(await copyOf(row, writes), copied("The coder wrote this."));
});

test("a generation that did not finish shows and copies only its end line", async () => {
  const events = sse();
  const { win, writes } = await boot((url) => {
    if (url.startsWith("/api/imagine")) return json({ job_id: "j1" });
    if (url.startsWith("/api/jobs/j1/events")) return events.response;
    return null;
  });
  runScript(win, "modelCache.active = 'stand-in';");
  const run = win.runImagineInChat("a red door");
  assert.ok(await waitFor(() => lastReply(win)), "the progress row appears");
  const row = lastReply(win);
  events.push({ type: "line", seq: 1, text: "sampling step 3" });
  assert.ok(await waitFor(() => row.textContent.includes("sampling step 3")));
  assert.deepEqual(await copyOf(row, writes), nothing);
  events.push({ type: "end", seq: 2, status: "failed" });
  events.end();
  await run;
  const shown = row.querySelector(".msg-body").textContent.trim();
  assert.ok(!shown.includes("sampling step 3"), shown);
  assert.deepEqual(await copyOf(row, writes), copied(shown));
});
