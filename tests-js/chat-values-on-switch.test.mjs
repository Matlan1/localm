// SPDX-License-Identifier: AGPL-3.0-or-later
// A chat request carries the system prompt and temperature of the chat whose
// message it answers, also when another chat is opened in between.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const J = (o) => ({ ok: true, status: 200, headers: { get: () => null },
  json: async () => o, text: async () => JSON.stringify(o) });

async function boot(web) {
  const s = { sent: [], cfgDelay: 0, holdLoad: null, holdChat: null, holdPage: null, replies: [] };
  let active = "old";
  const fetchImpl = async (url, opts = {}) => {
    const u = String(url);
    if (u.startsWith("/v1/chat/completions")) {
      s.sent.push(JSON.parse(opts.body));
      await s.holdChat;
      const chunk = { choices: [{ delta: { content: s.replies.shift() || "ok" }, finish_reason: "stop" }] };
      const chunks = [new TextEncoder().encode(`data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`)];
      return { ...J({}), body: { getReader: () => ({
        read: async () => (chunks.length ? { done: false, value: chunks.shift() } : { done: true }),
        cancel: async () => {}, releaseLock() {} }) } };
    }
    if (u.startsWith("/api/models/load")) {
      await s.holdLoad;
      active = "tiny";
      return J({ status: "loaded", model: "tiny", active });
    }
    if (u.startsWith("/api/models")) return J({ models: [{ name: "old" }, { name: "tiny" }], active });
    if (u.startsWith("/api/web/")) {
      s.lookedUp = true;
      await s.holdPage;
      return J({ text: "PAGE" });
    }
    if (u.startsWith("/v1/config")) {
      if (s.cfgDelay) await sleep(s.cfgDelay);
      return J({ chat_system_prompt: "DEFAULT", net_mode: "allow" });
    }
    return J({});
  };
  const { window: win } = loadAppWithPages({ fetchImpl });
  const $ = (id) => win.document.getElementById(id);
  runScript(win, "window.chat = chat;");
  await sleep(400);
  const fire = (id, type) => $(id).dispatchEvent(new win.Event(type, { bubbles: true }));
  const type = (id, v) => { $(id).value = v; fire(id, "input"); };
  $("p-web").checked = web;
  fire("p-web", "change");
  const send = (text) => { type("chat-input", text); $("chat-send").click(); };
  const make = async (system, temperature) => {
    await sleep(5);
    $("new-conv").click();
    const id = win.chat.activeId;
    type("p-system", system);
    type("p-temperature", temperature);
    send("first in " + system);
    await sleep(200);
    return id;
  };
  const open = (id) => {
    const i = win.chat.conversations.findIndex((c) => c.id === id);
    win.document.querySelectorAll("#conv-list .conv-item")[i].click();
  };
  const a = await make("A", "0.1");
  const b = await make("B", "1.9");
  open(a);
  await sleep(100);
  s.sent.length = 0;
  const startLoad = () => {
    let release;
    s.holdLoad = new Promise((r) => (release = r));
    $("model-select").value = "tiny";
    fire("model-select", "change");
    return release;
  };
  const regen = () => {
    const button = [...win.document.querySelectorAll("#chat-messages button.action")]
      .find((x) => x.textContent === "regenerate");
    assert.ok(button, "chat A shows a regenerate button");
    button.click();
  };
  return { s, a, b, open, send, startLoad, regen };
}

// What the one request held, or why there is no single request.
function carried(c) {
  if (c.s.sent.length !== 1) return `${c.s.sent.length} requests`;
  const m = c.s.sent[0].messages;
  const of = m.some((x) => x.role === "user" && String(x.content).includes("first in A")) ? "" : " not A's messages";
  return `${m[0].content.split("\n")[0]} ${c.s.sent[0].temperature}${of}`;
}

async function whileLoading(web, leave) {
  const c = await boot(web);
  const release = c.startLoad();
  await sleep(50);
  c.send("hello");
  await sleep(100);
  const early = c.s.sent.length ? " sent during load" : "";
  leave(c);
  await sleep(100);
  release();
  await sleep(300);
  return carried(c) + early;
}

async function rightAfter(web, act) {
  const c = await boot(web);
  c.s.cfgDelay = 200;
  act(c);
  await sleep(20);
  c.open(c.b);
  await sleep(600);
  return carried(c);
}

async function afterRequest(web) {
  const c = await boot(web);
  let release;
  c.s.holdChat = new Promise((r) => (release = r));
  c.send("hello");
  await sleep(300);
  c.open(c.b);
  await sleep(50);
  release();
  await sleep(300);
  return carried(c);
}

async function duringLookup() {
  const c = await boot(true);
  let release;
  c.s.holdPage = new Promise((r) => (release = r));
  c.s.replies = ['<tool_call>{"name": "fetch_url", "args": {"url": "https://example.com/"}}</tool_call>'];
  c.send("hello");
  await sleep(300);
  assert.ok(c.s.lookedUp, "the page was asked for");
  c.open(c.b);
  await sleep(50);
  release();
  await sleep(300);
  assert.equal(c.s.sent.length, 2, "the question and the round after the lookup");
  c.s.sent.shift();
  return carried(c);
}

test("each request carries the values of its own chat", async () => {
  const cases = {};
  for (const web of [false, true]) {
    const w = web ? "on" : "off";
    cases[`${w} load stay`] = await whileLoading(web, () => {});
    cases[`${w} load B`] = await whileLoading(web, (c) => c.open(c.b));
    cases[`${w} load B,A`] = await whileLoading(web, (c) => { c.open(c.b); c.open(c.a); });
    cases[`${w} send B`] = await rightAfter(web, (c) => c.send("hello"));
    cases[`${w} regen B`] = await rightAfter(web, (c) => c.regen());
    cases[`${w} sent B`] = await afterRequest(web);
  }
  cases["lookup B"] = await duringLookup();
  const wrong = Object.entries(cases).filter(([, v]) => v !== "A 0.1");
  const right = Object.keys(cases).filter((k) => cases[k] === "A 0.1");
  assert.ok(wrong.length === 0,
    `wrong: ${wrong.map(([k, v]) => `[${k}: ${v}]`).join(" ")}\nright: ${right.join(", ")}`);
});
