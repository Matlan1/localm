// SPDX-License-Identifier: AGPL-3.0-or-later
// A fact that is too long is refused with its length in the page's words, and the
// text stays where the person can shorten it.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, loadAppWithPages, runScript } from "./harness.mjs";

const TOO_LONG = { detail: "Not saved: server words",
  too_long: { chars: 612, limit: 500, begins: "How we write reports: first the" } };
const flush = async () => { for (let i = 0; i < 6; i++) await new Promise((r) => setTimeout(r, 0)); };

function page(refusal) {
  return loadAppWithPages({ fetchImpl: async (url, opts = {}) => {
    const answer = (status, data) => ({ ok: status < 400, status, statusText: "", text: async () => "",
      json: async () => data });
    const method = (opts.method || "GET").toUpperCase();
    if (String(url).startsWith("/api/memory") && method !== "GET") return refusal ? answer(413, refusal) : answer(200, { status: "exists" });
    if (String(url) === "/api/memory") return answer(200, { text: "- old fact", writable: true, items: [], corrections: [] });
    return answer(200, {});
  } }).window;
}

test("/remember names the length and the text goes back into the message box", async () => {
  const window = page(TOO_LONG);
  await window.rememberFact("How we write reports");
  const said = window.document.getElementById("toast").textContent;
  assert.match(said, /^Could not save: this text has 612 characters, and one memory can have at most 500\./);
  assert.equal(window.document.getElementById("chat-input").value, "/remember How we write reports");
});

test("/remember says so when the fact is already there and leaves the box empty", async () => {
  const window = page(null);
  await window.rememberFact("I like tea");
  assert.match(window.document.getElementById("toast").textContent, /Already in memory: I like tea/);
  assert.equal(window.document.getElementById("chat-input").value, "");
});

test("the reply names what was too long and what was not saved", () => {
  const window = page(null);
  const shown = (saved) => {
    const row = window.document.createElement("div");
    window.addMessageRow(row, "assistant", "ok", { memory: window.parseMemoryHeader(
      { headers: { get: () => JSON.stringify({ n: 0, items: [], saved }) } }) });
    return row.querySelector(".mem-saved").textContent;
  };
  assert.equal(shown({ text: "I take the blue pill", status: "saved", rest: { text: "The white one only with food." } }),
    "Saved to memory: I take the blue pill\nNot saved: The white one only with food.");
  assert.match(shown({ text: "long...", status: "too_long", chars: 612, limit: 500 }),
    /^Not saved to memory: that fact has 612 characters, and one fact can have at most 500\./);
  assert.equal(shown({ status: "saved", facts: [{ text: "a", status: "saved" },
    { text: "b...", status: "too_long", chars: 612, limit: 500 }] }),
    "Saved to memory: a\nNot saved, it has 612 characters and one fact can have at most 500: b...");
});

async function answered(saved) {
  const { window } = loadApp({ fetchImpl: async (url) => ({ ok: true, status: 200, text: async () => "",
    json: async () => ({}), headers: { get: (name) => name === "X-Localm-Memory" && String(url).includes("/v1/chat/completions")
      ? JSON.stringify({ n: 0, items: [], saved }) : null } }) });
  window.maybeCompactConversation = async () => {};
  window.readSSE = async (_r, onData) => {
    onData(JSON.stringify({ choices: [{ delta: { content: "ok" }, finish_reason: "stop" }] }));
    onData("[DONE]");
  };
  window.document.getElementById("p-web").checked = false;
  window.__testConv = { id: "c1", title: "t", messages: [{ role: "user", content: "Remember ..." }] };
  runScript(window, "chat.conversations = [window.__testConv]; chat.activeId = window.__testConv.id;");
  await window.runCompletion(window.__testConv);
  const toast = window.document.getElementById("toast");
  return { said: toast.textContent, alarm: toast.classList.contains("error"), recorded: JSON.stringify(window.recentGuiErrors()) };
}

test("a saved fact is no error when a part of the message was not saved", async () => {
  const { said, alarm, recorded } = await answered(
    { text: "I take the blue pill", status: "saved", rest: { text: "The white one only with food." } });
  assert.match(said, /blue pill[^]*Not saved: The white one only with food\./);
  assert.equal(alarm, false);
  assert.doesNotMatch(recorded, /memory|remember|pill|white/i);
});

test("a fact that was not saved is an error, without the person's words in the recent errors", async () => {
  const long = { text: "The white one only", status: "too_long", chars: 612, limit: 500 };
  const some = await answered({ status: "saved", facts: [{ text: "I take the blue pill", status: "saved" }, long] });
  assert.equal(some.alarm, true);
  assert.match(some.recorded, /Part of a remember request was not saved/);
  const none = await answered(long);
  assert.equal(none.alarm, true);
  assert.match(none.recorded, /Could not save this to memory/);
  assert.doesNotMatch(some.recorded + none.recorded, /pill|white/);
});

test("/remember with the text on the next line saves the text", async () => {
  const sent = [];
  const { window } = loadAppWithPages({ fetchImpl: async (url, opts = {}) => {
    if (String(url) === "/api/memory/append") sent.push(JSON.parse(opts.body).text);
    return { ok: true, status: 200, text: async () => "", json: async () => ({ status: "appended" }) };
  } });
  const box = window.document.getElementById("chat-input");
  for (const gap of [" ", "\n", "\n\n", "\t"]) {
    box.value = `/remember${gap}My train\n7:12 platform 3`;
    await window.sendChat();
    await flush();
  }
  assert.deepEqual(sent, Array(4).fill("My train\n7:12 platform 3"));
  assert.equal(box.value, "");
});

test("a command that does not exist goes back into the message box", async () => {
  const window = page(null);
  const box = window.document.getElementById("chat-input");
  box.value = "/rember\nMy train: 7:12, platform 3";
  await window.sendChat();
  assert.match(window.document.getElementById("toast").textContent, /Unknown command: \/rember$/);
  assert.equal(box.value, "/rember\nMy train: 7:12, platform 3");
});

test("a command that cannot be carried out now goes back into the message box", async () => {
  const { window } = loadAppWithPages({ fetchImpl: async () => ({ ok: true, status: 200, text: async () => "", json: async () => ({}) }) });
  const box = window.document.getElementById("chat-input");
  for (const text of ["/web when does the train leave", "/folder Travel"]) {
    box.value = text;
    await window.sendChat();
    assert.equal(box.value, text);
  }
  runScript(window, `pluginCommands.map = { "generate-image": { plugin: "image", active: false } };
    pluginCommands.suggest = true;`);
  box.value = "/imagine a red house";
  await window.sendChat();
  assert.equal(box.value, "/imagine a red house");
});

test("a remember request that was not understood gets a line and a button that saves the message", async () => {
  const sent = [], long = "the wifi password " + "x".repeat(300);
  const { window } = loadAppWithPages({ fetchImpl: async (url, opts = {}) => {
    const chat = String(url).includes("/v1/chat/completions"), ask = String(url) === "/api/memory/from-message";
    if (ask) sent.push(JSON.parse(opts.body).text);
    return { ok: true, status: 200, text: async () => "", json: async () => (ask ? { saved: { text: long, status: "saved" } } : {}),
      headers: { get: (name) => (chat && name === "X-Localm-Memory"
        ? JSON.stringify({ n: 0, items: [], saved: { text: long.slice(0, 197) + "...", status: "not_understood" } }) : null) } };
  } });
  window.maybeCompactConversation = async () => {};
  window.readSSE = async (_r, onData) => {
    onData(JSON.stringify({ choices: [{ delta: { content: "ok" }, finish_reason: "stop" }] }));
    onData("[DONE]");
  };
  window.document.getElementById("p-web").checked = false;
  const conv = window.__testConv = { id: "c1", title: "t", messages: [{ role: "user", content: "Remember " + long }] };
  runScript(window, "chat.conversations = [window.__testConv]; chat.activeId = window.__testConv.id;");
  await window.runCompletion(conv);
  const line = () => window.document.querySelector(".mem-saved");
  assert.equal(line().firstChild.textContent, "Nothing was saved to memory.");
  assert.equal(window.document.getElementById("toast").classList.contains("error"), false);
  line().querySelector("button").click();
  await flush();
  assert.deepEqual(sent, ["Remember " + long]);
  assert.match(line().textContent, /^Saved to memory: the wifi password x+\.\.\.$/);
  assert.equal(line().querySelector("button"), null);
  assert.equal(conv.messages.at(-1).memory.saved.ask, undefined);
});

test("a request with nothing behind it gets the line without a button", async () => {
  const { said, alarm } = await answered({ text: "", status: "not_understood" });
  assert.equal(alarm, false);
  assert.doesNotMatch(said, /Could not save/);
});
