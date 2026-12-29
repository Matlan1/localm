// SPDX-License-Identifier: AGPL-3.0-or-later
// The rows of a reply on its way stand in the chat it belongs to: not in another
// one opened meanwhile, and again when its own chat is opened.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const J = (o, status = 200) => ({ ok: status < 400, status, headers: { get: () => null },
  json: async () => o, text: async () => JSON.stringify(o) });
const enc = (s) => new TextEncoder().encode(s);
const data = (text, stop) => enc(`data: ${JSON.stringify({ choices: [{ delta: { content: text },
  finish_reason: stop ? "stop" : null }] })}\n\n`);

/** Two chats, A and B, each with one answered message; A is open. */
async function boot() {
  const s = { sent: 0, holdLoad: null, manual: false, fail: null, holdReply: null, queue: [], wake: null };
  let active = "old";
  const push = (x) => { s.queue.push(x); if (s.wake) s.wake(); };
  const fetchImpl = async (url, opts = {}) => {
    const u = String(url);
    if (u.startsWith("/v1/chat/completions")) {
      s.sent += 1;
      await s.holdReply;
      if (s.fail) return J({ detail: s.fail }, 500);
      const chunks = s.manual ? s.queue : [data("ok", true), null];
      const stopped = new Promise((_, no) => opts.signal?.addEventListener("abort",
        () => no(Object.assign(new Error("aborted"), { name: "AbortError" }))));
      stopped.catch(() => {});
      return { ...J({}), body: { getReader: () => ({
        read: async () => {
          while (!chunks.length) await Promise.race([new Promise((r) => (s.wake = r)), stopped]);
          const v = chunks.shift();
          return v ? { done: false, value: v } : { done: true };
        },
        cancel: async () => {}, releaseLock() {} }) } };
    }
    if (u.startsWith("/api/models/load")) {
      await s.holdLoad;
      active = "tiny";
      return J({ status: "loaded", model: "tiny", active });
    }
    if (u.startsWith("/api/models")) return J({ models: [{ name: "old" }, { name: "tiny" }], active });
    if (u.startsWith("/v1/config")) return J({ chat_system_prompt: "DEFAULT", net_mode: "allow" });
    return J({});
  };
  const { window: win } = loadAppWithPages({ fetchImpl });
  const $ = (id) => win.document.getElementById(id);
  runScript(win, "window.chat = chat;");
  await sleep(400);
  const fire = (id, type) => $(id).dispatchEvent(new win.Event(type, { bubbles: true }));
  $("p-web").checked = false;
  fire("p-web", "change");
  const send = (text) => {
    $("chat-input").value = text;
    fire("chat-input", "input");
    $("chat-send").click();
  };
  const make = async (name) => {
    await sleep(5);
    $("new-conv").click();
    const id = win.chat.activeId;
    send("in" + name);
    await sleep(250);
    return id;
  };
  const open = async (id) => {
    const i = win.chat.conversations.findIndex((c) => c.id === id);
    win.document.querySelectorAll("#conv-list .conv-item")[i].click();
    await sleep(60);
  };
  // Each row as "who: text", without its buttons.
  const rows = () => [...$("chat-messages").children].map((n) => {
    const c = n.cloneNode(true);
    c.querySelectorAll("button, .msg-avatar, .msg-head > :first-child:not(.msg-role)").forEach((x) => x.remove());
    const role = c.querySelector(".msg-role")?.textContent.replace(/ \(.*\)$/, "");
    const text = (c.querySelector(".msg-body") || c).textContent.trim().replace(/\d+:\d\d$/, "").trim();
    return role ? `${role}: ${text}` : text;
  });
  const button = (text) => [...win.document.querySelectorAll("#chat-messages button")]
    .find((b) => b.textContent === text);
  const a = await make("A");
  const b = await make("B");
  await open(a);
  s.sent = 0;
  s.manual = true;
  const startLoad = () => {
    let release;
    s.holdLoad = new Promise((r) => (release = r));
    $("model-select").value = "tiny";
    fire("model-select", "change");
    return release;
  };
  const words = async (w, stop) => { push(data(w, stop)); if (stop) push(null); await sleep(200); };
  return { win, $, s, a, b, open, send, startLoad, rows, words, button };
}

const A = ["You: inA", "old: ok"];
const B = ["You: inB", "old: ok"];

test("another chat opened while a model loads: the reply stays in its own chat", async () => {
  const c = await boot();
  const release = c.startLoad();
  await sleep(50);
  c.send("hi");
  await sleep(100);
  const waiting = [...A, "You: hi", "tiny: Waiting for tiny to load"];
  assert.deepEqual(c.rows().map((r) => r.replace(/[….]+$/, "")), waiting);
  await c.open(c.b);
  assert.deepEqual(c.rows(), B, "while the model loads");
  await c.open(c.a);
  assert.deepEqual(c.rows().map((r) => r.replace(/[….]+$/, "")), waiting, "its own chat, opened again");
  await c.open(c.b);
  runScript(c.win, "chat.stick = false;");
  release();
  await sleep(300);
  assert.equal(c.s.sent, 1);
  assert.equal(c.win.chat.stick, false, "the chat on screen is not scrolled along");
  assert.deepEqual(c.rows(), B, "before the first word");
  await c.words("W1 ", false);
  assert.deepEqual(c.rows(), B, "while the words come");
  await c.open(c.a);
  assert.deepEqual(c.rows(), [...A, "You: hi", "tiny: W1"]);
  await c.words("W2 ", false);
  assert.deepEqual(c.rows(), [...A, "You: hi", "tiny: W1 W2"]);
  await c.open(c.b);
  await c.words("end", true);
  assert.deepEqual(c.rows(), B, "after its end");
  await c.open(c.a);
  assert.deepEqual(c.rows(), [...A, "You: hi", "switched to tiny", "tiny: W1 W2 end"], "once, as the stored reply");
});

test("another chat opened after the request left: the running reply is there again in its own chat", async () => {
  const c = await boot();
  c.send("hi");
  await sleep(100);
  await c.open(c.b);
  const box = c.$("chat-messages");
  await c.words("W1 ", false);
  assert.deepEqual(c.rows(), B);
  await c.open(c.a);
  assert.deepEqual(c.rows(), [...A, "You: hi", "old: W1"]);
  c.send("later");
  await sleep(50);
  assert.deepEqual(c.rows(), [...A, "You: hi", "old: W1", "You: later"], "above the message that waits");
  assert.equal(box.querySelectorAll(".msg-row.queued").length, 1);
  await c.open(c.b);
  await c.open(c.a);
  assert.deepEqual(c.rows(), [...A, "You: hi", "old: W1", "You: later"]);
  await c.words("end", true);
  assert.deepEqual(c.rows().slice(0, 5), [...A, "You: hi", "old: W1 end", "You: later"]);
  await c.words("done", true);
});

test("a reply that starts late stands above a message that waits", async () => {
  const c = await boot();
  const release = c.startLoad();
  await sleep(50);
  c.send("hi");
  await sleep(50);
  c.send("later");
  await sleep(50);
  release();
  await sleep(300);
  await c.words("W1 ", false);
  assert.deepEqual(c.rows(), [...A, "You: hi", "tiny: W1", "You: later"]);
  await c.words("end", true);
  await c.words("done", true);
});

test("the waiting clock goes on while another chat is on screen", async () => {
  const c = await boot();
  c.send("hi");
  await sleep(100);
  await c.open(c.b);
  await sleep(2200);
  await c.open(c.a);
  await sleep(1100);
  const clock = c.win.document.querySelector("#chat-messages .status-timer").textContent;
  assert.match(clock, /^0:0[3-9]$/);
  await c.words("end", true);
});

test("a failed request says so in its own chat until the next message there", async () => {
  const c = await boot();
  let release;
  c.s.holdReply = new Promise((r) => (release = r));
  c.s.fail = "out of luck";
  c.send("hi");
  await sleep(100);
  await c.open(c.b);
  release();
  await sleep(150);
  assert.deepEqual(c.rows(), B);
  for (const turn of ["first", "second"]) {
    await c.open(c.a);
    assert.equal(c.rows().length, 4, turn);
    assert.match(c.rows()[3], /error: 500: out of luck/, turn);
    await c.open(c.b);
    assert.deepEqual(c.rows(), B, turn);
  }
  await c.open(c.a);
  c.s.fail = null;
  c.send("again");
  await sleep(100);
  await c.words("fine", true);
  assert.deepEqual(c.rows(), [...A, "You: hi", "You: again", "old: fine"]);
});

test("a failed second try is not shown under the older reply", async () => {
  const c = await boot();
  c.s.fail = "out of luck";
  c.button("regenerate").click();
  await sleep(150);
  assert.match(c.rows().at(-1), /out of luck/);
  const back = [...c.win.document.querySelectorAll("#chat-messages button")].find((b) => b.textContent.includes("‹"));
  back.click();
  await sleep(50);
  assert.deepEqual(c.rows(), A);
});

test("Stop while another chat is on screen leaves nothing there", async () => {
  const c = await boot();
  c.send("hi");
  await sleep(100);
  await c.words("W1 ", false);
  await c.open(c.b);
  c.$("chat-send").click();
  await sleep(150);
  assert.deepEqual(c.rows(), B);
  assert.equal(c.win.chat.busy, false);
  await c.open(c.a);
  assert.equal(c.rows().length, 4);
  assert.match(c.rows()[3], /^old: W1\s+\[/);
});

test("a chat deleted while it answers leaves no row behind", async () => {
  const c = await boot();
  c.send("hi");
  await sleep(100);
  runScript(c.win, `removeDeleted(chat.conversations.find((x) => x.id === ${JSON.stringify(c.a)}));`);
  await sleep(150);
  assert.deepEqual(c.rows(), B);
  await c.words("late", true);
  assert.deepEqual(c.rows(), B);
});
