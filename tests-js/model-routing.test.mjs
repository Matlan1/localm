// SPDX-License-Identifier: AGPL-3.0-or-later
// The chat request lets the server answer with a model that has what the
// request needs (capability routing) unless the conversation is pinned to a
// model; a routed reply records and shows which model answered; a
// conversation that outgrows the selected model's trained window asks for a
// roomier installed model instead of being compacted, when that model can also
// read the images the conversation sends; a compaction summary is written by
// the model that answers the conversation.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { loadApp, runScript } from "./harness.mjs";

const DE = JSON.parse(readFileSync(
  new URL("../localm/plugins/gui/static/i18n/de.json", import.meta.url), "utf-8"));

function activateConv(window, conv) {
  window.__testConv = conv;
  runScript(window, "chat.conversations = [window.__testConv]; chat.activeId = window.__testConv.id;");
}

function setup({ routingHeader = null, models = null, active = "plain", headers: extra = {} } = {}) {
  const calls = [];
  const impl = async (url, opts = {}) => {
    let body;
    try { body = opts.body ? JSON.parse(opts.body) : null; } catch { body = opts.body; }
    calls.push({ url: String(url), body });
    const headers = {
      get: (k) => (k === "X-Localm-Model-Routing" && routingHeader
        ? JSON.stringify(routingHeader) : (extra[k] ?? null)),
    };
    const reply = String(url) === "/v1/config" ? { net_mode: "allow" } : {};
    return { ok: true, status: 200, headers, json: async () => reply, text: async () => "" };
  };
  const { window } = loadApp({ fetchImpl: impl });
  window.readSSE = async (_r, onData) => {
    onData(JSON.stringify({ choices: [{ delta: { content: "an answer" } }] }));
    onData(JSON.stringify({ choices: [{ delta: {}, finish_reason: "stop" }] }));
  };
  const doc = window.document;
  doc.getElementById("p-speak").checked = false;
  doc.getElementById("p-memory").checked = false;
  doc.getElementById("p-web").checked = false;
  const select = doc.getElementById("model-select");
  for (const name of ["plain", "seer", "roomy"]) {
    const opt = doc.createElement("option");
    opt.value = name;
    select.appendChild(opt);
  }
  select.value = active;
  window.__models = models || [];
  runScript(window, `modelCache.active = ${JSON.stringify(active)}; modelCache.models = window.__models;`);
  return { window, calls, doc };
}

const chatPosts = (calls) => calls.filter((c) => c.url === "/v1/chat/completions");

test("an unpinned chat sends the selected model as a preference, not a pin", async () => {
  const { window, calls } = setup();
  const conv = { id: "c1", title: "t", messages: [{ role: "user", content: "hi" }] };
  activateConv(window, conv);
  await window.runCompletion(conv);
  const [post] = chatPosts(calls);
  assert.equal(post.body.model, "plain");
  assert.equal(post.body.pin_model, false,
    "a request that is not pinned must let the server route it");
});

test("a pinned chat always names its pinned model and pins it", async () => {
  const { window, calls } = setup({ active: "seer" });
  const conv = { id: "c1", title: "t", pinnedModel: "plain",
                 messages: [{ role: "user", content: "hi" }] };
  activateConv(window, conv);
  await window.runCompletion(conv);
  const [post] = chatPosts(calls);
  assert.equal(post.body.model, "plain", "the pinned model, not the sidebar's selection");
  assert.equal(post.body.pin_model, true);
});

test("web access alone never asks for another model", async () => {
  const { window, calls, doc } = setup();
  doc.getElementById("p-web").checked = true;
  const conv = { id: "c1", title: "t", messages: [{ role: "user", content: "good evening" }] };
  activateConv(window, conv);
  await window.runCompletion(conv);
  const [post] = chatPosts(calls);
  assert.equal(post.body.required_capabilities, undefined);
  assert.equal(post.body.model, "plain");
});

test("without web access no capability is requested", async () => {
  const { window, calls } = setup();
  const conv = { id: "c1", title: "t", messages: [{ role: "user", content: "hi" }] };
  activateConv(window, conv);
  await window.runCompletion(conv);
  const [post] = chatPosts(calls);
  assert.equal(post.body.required_capabilities, undefined);
});

test("a routed reply records the model that answered and why, and shows it", async () => {
  const { window, doc } = setup({ routingHeader: {
    resolved: "seer", requested: "plain", routed: true, pinned: false,
    gaps: { vision: "absent" }, unmet: [] } });
  const conv = { id: "c1", title: "t", messages: [{ role: "user", content: "what is this?" }] };
  activateConv(window, conv);
  await window.runCompletion(conv);
  const reply = conv.messages[conv.messages.length - 1];
  assert.equal(reply.model, "seer", "the transcript names the model that actually answered");
  assert.deepEqual(JSON.parse(JSON.stringify(reply.routed)),
                   { from: "plain", gaps: ["vision"] });
  const chip = doc.querySelector(".routed-chip");
  assert.ok(chip, "the routed reply carries a chip");
  assert.match(chip.textContent, /plain/);
  assert.match(chip.title, /reading images/);
});

test("a routed reply from a model loaded partly on the CPU says so on its chip", async () => {
  const { window, doc } = setup({ routingHeader: {
    resolved: "seer", requested: "plain", routed: true, pinned: false,
    gaps: { tool_use: "absent" }, unmet: [],
    placement: { gpu_layers: 12, total_layers: 32 } } });
  const conv = { id: "c1", title: "t", messages: [{ role: "user", content: "hi" }] };
  activateConv(window, conv);
  await window.runCompletion(conv);
  const reply = conv.messages[conv.messages.length - 1];
  assert.deepEqual(JSON.parse(JSON.stringify(reply.routed)),
                   { from: "plain", gaps: ["tool_use"], placement: { gpu: 12, total: 32 } });
  const chip = doc.querySelector(".routed-chip");
  assert.match(chip.textContent, /partly on CPU/);
  assert.match(chip.title, /12 of 32 layers on the GPU/);
});

test("a routed reply from a model with MoE experts in system RAM names them on its chip", async () => {
  const { window, doc } = setup({ routingHeader: {
    resolved: "seer", requested: "plain", routed: true, pinned: false,
    gaps: { tool_use: "absent" }, unmet: [],
    placement: { gpu_layers: 48, total_layers: 48, moe_cpu_layers: 18 } } });
  const conv = { id: "c1", title: "t", messages: [{ role: "user", content: "hi" }] };
  activateConv(window, conv);
  await window.runCompletion(conv);
  const reply = conv.messages[conv.messages.length - 1];
  assert.deepEqual(JSON.parse(JSON.stringify(reply.routed.placement)),
                   { gpu: 48, total: 48, moe: 18 });
  const chip = doc.querySelector(".routed-chip");
  assert.match(chip.textContent, /partly on CPU/);
  assert.match(chip.title, /routed experts of 18 of its 48 layers in system RAM/);
  assert.doesNotMatch(chip.title, /48 of 48 layers on the GPU/);
});

test("a routed reply with no placement field shows no CPU note", async () => {
  const { window, doc } = setup({ routingHeader: {
    resolved: "seer", requested: "plain", routed: true, pinned: false,
    gaps: { tool_use: "absent" }, unmet: [] } });
  const conv = { id: "c1", title: "t", messages: [{ role: "user", content: "hi" }] };
  activateConv(window, conv);
  await window.runCompletion(conv);
  const chip = doc.querySelector(".routed-chip");
  assert.doesNotMatch(chip.textContent, /CPU/);
  assert.doesNotMatch(chip.title, /CPU/);
});

test("a reply that was not routed records the selected model and no chip", async () => {
  const { window, doc } = setup({ routingHeader: {
    resolved: "plain", requested: "plain", routed: false, pinned: true,
    gaps: { tool_use: "absent" }, unmet: [] } });
  const conv = { id: "c1", title: "t", messages: [{ role: "user", content: "hi" }] };
  activateConv(window, conv);
  await window.runCompletion(conv);
  const reply = conv.messages[conv.messages.length - 1];
  assert.equal(reply.model, "plain");
  assert.equal(reply.routed, undefined);
  assert.equal(doc.querySelector(".routed-chip"), null);
});

test("an ask-mode reply records the suggested model, shows a chip, and the chip selects it", async () => {
  const { window, doc } = setup({ routingHeader: {
    resolved: "plain", requested: "plain", routed: false, pinned: false,
    gaps: { tool_use: "absent" }, unmet: [], suggested: "seer" } });
  const conv = { id: "c1", title: "t", messages: [{ role: "user", content: "hi" }] };
  activateConv(window, conv);
  await window.runCompletion(conv);
  const reply = conv.messages[conv.messages.length - 1];
  assert.equal(reply.model, "plain", "the selected model answered");
  assert.deepEqual(JSON.parse(JSON.stringify(reply.routed)),
                   { from: "plain", suggest: "seer", gaps: ["tool_use"] });
  const chip = doc.querySelector(".routed-suggest");
  assert.ok(chip, "the reply offers the better model");
  assert.equal(chip.tagName, "BUTTON");
  assert.match(chip.textContent, /seer/);
  assert.match(chip.title, /tool calls/);
  const select = doc.getElementById("model-select");
  assert.equal(select.value, "plain");
  chip.click();
  assert.equal(select.value, "seer", "clicking the chip selects the suggested model");
});

test("a suggestion chip's tooltip says why the server did not switch", async () => {
  const { window, doc } = setup({ routingHeader: {
    resolved: "plain", requested: "plain", routed: false, pinned: false,
    gaps: { tool_use: "absent" }, unmet: [], suggested: "seer",
    ask_reason: "it would run on the CPU only" } });
  const conv = { id: "c1", title: "t", messages: [{ role: "user", content: "hi" }] };
  activateConv(window, conv);
  await window.runCompletion(conv);
  const reply = conv.messages[conv.messages.length - 1];
  assert.equal(reply.routed.askReason, "it would run on the CPU only");
  assert.match(doc.querySelector(".routed-suggest").title, /CPU only/);
});

test("the reason is worded in the language of the page, from the figures the server sends", async () => {
  const { window, doc } = setup({ routingHeader: {
    resolved: "plain", requested: "plain", routed: false, pinned: false,
    gaps: { vision: "absent" }, unmet: [], suggested: "seer",
    ask_reason: "loading it unloads plain", fit: "gpu", evicts: ["plain"] } });
  const conv = { id: "c1", title: "t", messages: [{ role: "user", content: "hi" }] };
  activateConv(window, conv);
  await window.runCompletion(conv);
  assert.match(doc.querySelector(".routed-suggest").title,
    /Not switched automatically\. Loading it would unload 'plain'\.$/);
  const inner = window.fetch;
  window.fetch = async (url, opts) => (String(url).includes("/i18n/de.json")
    ? { ok: true, status: 200, json: async () => DE } : inner(url, opts));
  runScript(window, 'window.__p = applyLanguage("de");');
  await window.__p;
  const { title } = window.buildRoutedChip(conv.messages.at(-1).routed);
  assert.ok(title.endsWith(DE["chat.routed.ask.unloads"].replace("{names}", "„plain“")), title);
  assert.doesNotMatch(title, /unloads/);
  const why = (askFacts) => {
    const said = window.askReasonText({ askReason: "x", askFacts });
    const start = DE["chat.routed.ask.notSwitched"] + " ";
    assert.ok(said.startsWith(start), said);
    return said.slice(start.length);
  };
  assert.equal(why({ fit: "disk", gb: 7.5 }), DE["chat.routed.ask.diskSized"].replace("{gb}", "7,5"));
  assert.equal(why({ fit: "disk" }), DE["chat.routed.ask.disk"]);
  assert.equal(why({ fit: "cpu_only", layers: 0 }), DE["chat.routed.ask.cpuBySetting"].replace("{layers}", "0"));
  assert.equal(why({ fit: "cpu_only" }), DE["chat.routed.ask.cpu"]);
  assert.equal(why({ fit: "unsized" }), DE["chat.routed.ask.unsized"]);
  assert.equal(why({ fit: "disk", evicts: ["a"] }),
    `${DE["chat.routed.ask.unloads"].replace("{names}", "„a“")} ${DE["chat.routed.ask.disk"]}`);
  assert.equal(window.askReasonText({}), "");
});

test("a pinned chat never shows a suggestion chip", async () => {
  const { window, doc } = setup({ routingHeader: {
    resolved: "plain", requested: "plain", routed: false, pinned: true,
    gaps: { tool_use: "absent" }, unmet: [], suggested: "seer" } });
  const conv = { id: "c1", title: "t", messages: [{ role: "user", content: "hi" }] };
  activateConv(window, conv);
  await window.runCompletion(conv);
  assert.equal(doc.querySelector(".routed-suggest"), null);
});

test("a reply answered by the selected model because a capable model was skipped says why", async () => {
  const note = "kept plain (tool_use=absent); big was skipped because its last load "
    + "failed at 14:08 (the native model-loading process crashed); it is tried "
    + "again after 14:18 or when its load settings change";
  const { window, doc } = setup({ routingHeader: {
    resolved: "plain", requested: "plain", routed: false, pinned: false,
    gaps: { tool_use: "absent" }, unmet: ["tool_use"],
    skipped: [{ model: "big", failed_at: 1, retry_at: 2, reason: "crashed" }], note } });
  const conv = { id: "c1", title: "t", messages: [{ role: "user", content: "hi" }] };
  activateConv(window, conv);
  await window.runCompletion(conv);
  const reply = conv.messages[conv.messages.length - 1];
  assert.equal(reply.model, "plain");
  assert.deepEqual(JSON.parse(JSON.stringify(reply.routed)), { fallback: note, gaps: [] });
  const chip = doc.querySelector(".routed-chip");
  assert.ok(chip, "a fallback to a model that may lack the capability is not silent");
  assert.match(chip.textContent, /capable model was not used/);
  assert.equal(chip.title, note, "the chip carries the server's explanation");
});

test("an unpinned reply with nothing skipped and nothing failed shows no chip", async () => {
  const { window, doc } = setup({ routingHeader: {
    resolved: "plain", requested: "plain", routed: false, pinned: false,
    gaps: { tool_use: "absent" }, unmet: ["tool_use"] } });
  const conv = { id: "c1", title: "t", messages: [{ role: "user", content: "hi" }] };
  activateConv(window, conv);
  await window.runCompletion(conv);
  const reply = conv.messages[conv.messages.length - 1];
  assert.equal(reply.routed, undefined);
  assert.equal(doc.querySelector(".routed-chip"), null);
});

test("parseRoutingHeader reads the header and survives junk", () => {
  const { window } = setup();
  const resp = (raw) => ({ headers: { get: () => raw } });
  const r = window.parseRoutingHeader(resp(JSON.stringify({
    resolved: "b", requested: "a", routed: true, pinned: false,
    gaps: { vision: "absent", tool_use: "unknown" } })));
  assert.deepEqual(JSON.parse(JSON.stringify(r)),
                   { resolved: "b", requested: "a", routed: true, pinned: false,
                     gaps: ["vision", "tool_use"], unmet: [] });
  const partial = window.parseRoutingHeader(resp(JSON.stringify({
    resolved: "seer", requested: "smol", routed: true, pinned: false,
    gaps: { vision: "absent", tool_use: "unknown" }, unmet: ["tool_use"] })));
  assert.deepEqual(JSON.parse(JSON.stringify(partial.gaps)), ["vision"],
                   "the chip names only what the answering model provides");
  assert.deepEqual(JSON.parse(JSON.stringify(partial.unmet)), ["tool_use"]);
  const asked = window.parseRoutingHeader(resp(JSON.stringify({
    resolved: "a", requested: "a", routed: false, pinned: false,
    gaps: { tool_use: "absent" }, suggested: "b" })));
  assert.equal(asked.suggested, "b");
  assert.equal(window.parseRoutingHeader(resp(JSON.stringify({
    resolved: "a", requested: "a", gaps: {}, suggested: 5 }))).suggested, undefined);
  assert.equal(window.parseRoutingHeader(resp(JSON.stringify({
    resolved: "b", requested: "a", routed: true, gaps: {},
    placement: { gpu_layers: "x", total_layers: 32 } }))).placement, undefined);
  assert.equal(window.parseRoutingHeader(resp(null)), null);
  assert.equal(window.parseRoutingHeader(resp("not json")), null);
  assert.equal(window.parseRoutingHeader(null), null);
});

// ---- the per-chat pin ----

test("pinning pins the conversation to the selected model and saves it", async () => {
  const { window, calls, doc } = setup({ active: "seer" });
  runScript(window, "chat.persist = true;");
  const conv = { id: "c1", title: "t", messages: [{ role: "user", content: "hi" }] };
  activateConv(window, conv);
  const box = doc.getElementById("p-pin-model");
  box.checked = true;
  box.dispatchEvent(new window.Event("change"));
  assert.equal(conv.pinnedModel, "seer");
  assert.equal(doc.getElementById("p-pin-model-name").textContent, "seer");
  await new Promise((r) => setTimeout(r, 700));
  const put = calls.find((c) => c.url === "/api/conversations/c1");
  assert.ok(put, "the pin is pushed to the server store");
  assert.equal(put.body.pinned_model, "seer");

  box.checked = false;
  box.dispatchEvent(new window.Event("change"));
  assert.equal(conv.pinnedModel, undefined, "unpinning removes it");
});

test("the pin checkbox follows the conversation on screen", () => {
  const { window, doc } = setup({ active: "seer" });
  activateConv(window, { id: "a", title: "t", pinnedModel: "plain", messages: [] });
  runScript(window, "renderChat();");
  assert.equal(doc.getElementById("p-pin-model").checked, true);
  assert.equal(doc.getElementById("p-pin-model-name").textContent, "plain");
  activateConv(window, { id: "b", title: "t", messages: [] });
  runScript(window, "renderChat();");
  assert.equal(doc.getElementById("p-pin-model").checked, false);
  assert.equal(doc.getElementById("p-pin-model-name").textContent, "seer");
});

// ---- a longer conversation than the selected model was trained for ----

const LONG = "word ".repeat(4000);   // about 5000 estimated tokens

function longConv(extra = {}) {
  return {
    id: "c1", title: "t", ...extra,
    messages: [
      { role: "user", content: LONG }, { role: "assistant", content: "ok" },
      { role: "user", content: "a" }, { role: "assistant", content: "b" },
      { role: "user", content: "c" }, { role: "assistant", content: "d" },
      { role: "user", content: "and now?" },
    ],
  };
}

test("a conversation that outgrows the selected model asks for a roomier one instead of compacting", async () => {
  const { window, calls } = setup({ models: [
    { name: "plain", model_type: "llm", context_length: 4096 },
    { name: "roomy", model_type: "llm", context_length: 32768 },
  ] });
  runScript(window, "chat.ctxMax = 4096;");
  const conv = longConv();
  activateConv(window, conv);
  await window.runCompletion(conv);
  const posts = chatPosts(calls);
  assert.equal(posts.length, 1, "no summarisation request: the conversation was not compacted");
  assert.ok(posts[0].body.min_context > 4096,
    "the request states the window it needs, above the selected model's");
  assert.equal(posts[0].body.pin_model, false);
  assert.equal(conv.messages[0].content, LONG, "the history is intact");
});

test("after the server compacts a conversation, the GUI compacts it itself instead of deferring again", async () => {
  const { window, calls } = setup({ models: [
    { name: "plain", model_type: "llm", context_length: 4096 },
    { name: "roomy", model_type: "llm", context_length: 32768 },
  ], headers: { "X-Localm-Context-Compacted": "1" } });
  runScript(window, "chat.ctxMax = 4096;");
  const conv = longConv();
  activateConv(window, conv);
  await window.runCompletion(conv);
  assert.equal(chatPosts(calls).length, 1, "the first turn defers to the roomier model");
  assert.equal(conv.serverCompacted, true, "the reply said the server compacted");
  await window.runCompletion(conv);
  const posts = chatPosts(calls);
  assert.equal(posts.length, 3, "the second turn compacts first: summary request, then the reply");
  assert.equal(posts[2].body.min_context, undefined, "the reply no longer asks for a roomier model");
});

test("without that header a long conversation keeps deferring to the roomier model", async () => {
  const { window, calls } = setup({ models: [
    { name: "plain", model_type: "llm", context_length: 4096 },
    { name: "roomy", model_type: "llm", context_length: 32768 },
  ] });
  runScript(window, "chat.ctxMax = 4096;");
  const conv = longConv();
  activateConv(window, conv);
  await window.runCompletion(conv);
  await window.runCompletion(conv);
  const posts = chatPosts(calls);
  assert.equal(posts.length, 2, "no summarisation request on either turn");
  assert.ok(posts[1].body.min_context > 4096);
  assert.equal(conv.serverCompacted, undefined);
});

test("with no roomier model installed it still compacts", async () => {
  const { window, calls } = setup({ models: [
    { name: "plain", model_type: "llm", context_length: 4096 },
    { name: "embedder", model_type: "embedding", context_length: 32768 },
  ] });
  runScript(window, "chat.ctxMax = 4096;");
  const conv = longConv();
  activateConv(window, conv);
  await window.runCompletion(conv);
  const posts = chatPosts(calls);
  assert.equal(posts.length, 2, "one summarisation request, then the reply");
  assert.equal(posts[1].body.min_context, undefined);
});

test("a pinned conversation compacts rather than asking for another model", async () => {
  const { window, calls } = setup({ models: [
    { name: "plain", model_type: "llm", context_length: 4096 },
    { name: "roomy", model_type: "llm", context_length: 32768 },
  ] });
  runScript(window, "chat.ctxMax = 4096;");
  const conv = longConv({ pinnedModel: "plain" });
  activateConv(window, conv);
  await window.runCompletion(conv);
  const posts = chatPosts(calls);
  assert.equal(posts.length, 2, "compacted: the pin is honored");
  assert.equal(posts[1].body.min_context, undefined);
  assert.equal(posts[1].body.pin_model, true);
});

test("a selected model whose window is unknown compacts as before", async () => {
  const { window, calls } = setup({ models: [
    { name: "plain", model_type: "llm" },
    { name: "roomy", model_type: "llm", context_length: 32768 },
  ] });
  runScript(window, "chat.ctxMax = 4096;");
  const conv = longConv();
  activateConv(window, conv);
  await window.runCompletion(conv);
  assert.equal(chatPosts(calls).length, 2);
});

// ---- a longer conversation that also sends an image ----

const PHOTO = { role: "user", content: [
  { type: "text", text: "what is this?" },
  { type: "image_url", image_url: { url: "data:image/png;base64,AAAA" } },
] };
const GENERATED = { role: "assistant", content: [
  { type: "text", text: "here it is" },
  { type: "image_url", image_url: { url: "/api/images/cat.png" } },
] };

function longConvWith(...turns) {
  const conv = longConv();
  conv.messages.splice(1, 0, ...turns);
  return conv;
}

for (const [label, roomy] of [
  ["cannot read images", { name: "roomy", model_type: "llm", context_length: 32768, vision: false }],
  ["is not known to read images", { name: "roomy", model_type: "llm", context_length: 32768 }],
]) {
  test(`a conversation with an image compacts when the roomier model ${label}`, async () => {
    const { window, calls } = setup({ active: "seer", models: [
      { name: "seer", model_type: "llm", context_length: 4096, vision: true },
      roomy,
    ] });
    runScript(window, "chat.ctxMax = 4096;");
    const conv = longConvWith(PHOTO, { role: "assistant", content: "a cat" });
    activateConv(window, conv);
    await window.runCompletion(conv);
    const posts = chatPosts(calls);
    assert.equal(posts.length, 2,
      "one summarisation request, then the reply: no model can take both the image and the length");
    assert.equal(posts[1].body.min_context, undefined);
  });
}

test("a conversation with an image asks for a roomier model that reads images", async () => {
  const { window, calls } = setup({ active: "seer", models: [
    { name: "seer", model_type: "llm", context_length: 4096, vision: true },
    { name: "roomy", model_type: "llm", context_length: 32768, vision: true },
  ] });
  runScript(window, "chat.ctxMax = 4096;");
  const conv = longConvWith(PHOTO, { role: "assistant", content: "a cat" });
  activateConv(window, conv);
  await window.runCompletion(conv);
  const posts = chatPosts(calls);
  assert.equal(posts.length, 1, "no summarisation request: the conversation was not compacted");
  assert.ok(posts[0].body.min_context > 4096);
});

test("a generated image is sent as text, so a roomier text-only model still takes the conversation", async () => {
  const { window, calls } = setup({ models: [
    { name: "plain", model_type: "llm", context_length: 4096 },
    { name: "roomy", model_type: "llm", context_length: 32768, vision: false },
  ] });
  runScript(window, "chat.ctxMax = 4096;");
  const conv = longConvWith(GENERATED);
  activateConv(window, conv);
  await window.runCompletion(conv);
  const posts = chatPosts(calls);
  assert.equal(posts.length, 1, "no summarisation request: the conversation was not compacted");
  assert.ok(posts[0].body.min_context > 4096);
});

// ---- the model that writes a compaction summary ----

test("a pinned conversation's summary is written by its pinned model, pinned", async () => {
  const { window, calls } = setup({ active: "seer", models: [
    { name: "plain", model_type: "llm", context_length: 4096 },
    { name: "seer", model_type: "llm", context_length: 4096 },
  ] });
  runScript(window, "chat.ctxMax = 4096;");
  const conv = longConv({ pinnedModel: "plain" });
  activateConv(window, conv);
  await window.runCompletion(conv);
  const [summary, reply] = chatPosts(calls);
  assert.match(summary.body.messages[0].content, /^Summarise the following conversation/);
  assert.equal(summary.body.model, "plain", "the pinned model, not the sidebar's selection");
  assert.equal(summary.body.pin_model, true);
  assert.equal(reply.body.model, "plain");
  assert.equal(reply.body.pin_model, true);
});

test("an unpinned conversation's summary names the selected model as a preference", async () => {
  const { window, calls } = setup({ models: [
    { name: "plain", model_type: "llm", context_length: 4096 },
  ] });
  runScript(window, "chat.ctxMax = 4096;");
  const conv = longConv();
  activateConv(window, conv);
  await window.runCompletion(conv);
  const [summary, reply] = chatPosts(calls);
  assert.match(summary.body.messages[0].content, /^Summarise the following conversation/);
  assert.equal(summary.body.model, "plain");
  assert.equal(summary.body.pin_model, false);
  assert.equal(summary.body.model, reply.body.model, "the model that answers writes the summary");
  assert.equal(summary.body.pin_model, reply.body.pin_model);
});

test("a compacted reply that failed does not stop routing to a roomier model", async () => {
  const { window } = setup({ models: [
    { name: "plain", model_type: "llm", context_length: 4096 },
    { name: "roomy", model_type: "llm", context_length: 32768 },
  ], headers: { "X-Localm-Context-Compacted": "1" } });
  window.readSSE = async (_r, onData) => {
    onData(JSON.stringify({ choices: [{ delta: { content: "Prompt (9000 tokens) exceeds the model's maximum context capacity (4096 tokens)." } }] }));
    onData(JSON.stringify({ choices: [{ delta: {}, finish_reason: "error" }] }));
  };
  runScript(window, "chat.ctxMax = 4096;");
  const conv = longConv();
  activateConv(window, conv);
  await window.runCompletion(conv);
  assert.equal(conv.serverCompacted, undefined);
});

test("a compacted reply whose stream ends in a refusal does not mark the conversation compacted", async () => {
  const { window } = setup({ headers: { "X-Localm-Context-Compacted": "1" } });
  window.readSSE = async (_r, onData) => {
    onData(JSON.stringify({ localm_error: { status: 503, detail: "the model could not be loaded" } }));
  };
  const conv = { id: "c1", title: "t", messages: [{ role: "user", content: "hi" }] };
  activateConv(window, conv);
  await window.runCompletion(conv);
  assert.equal(conv.serverCompacted, undefined);
});

test("a compacted reply cut at its first tool call still marks the conversation compacted", async () => {
  const { window, doc } = setup({ headers: { "X-Localm-Context-Compacted": "1" } });
  const inner = window.fetch;
  let lastSignal = null;
  window.fetch = async (url, opts = {}) => {
    if (String(url) === "/v1/chat/completions") lastSignal = opts.signal;
    return inner(url, opts);
  };
  const block = '<tool_call>{"name": "web_search", "args": {"query": "q"}}</tool_call>';
  let reads = 0;
  // Like a browser's fetch body: reading after the request was aborted throws AbortError.
  window.readSSE = async (_r, onData) => {
    reads += 1;
    for (const part of reads === 1 ? [block + "\n", "and then some prose"] : ["done"]) {
      onData(JSON.stringify({ choices: [{ delta: { content: part } }] }));
      if (lastSignal && lastSignal.aborted) {
        throw new window.DOMException("The operation was aborted.", "AbortError");
      }
    }
    onData(JSON.stringify({ choices: [{ delta: {}, finish_reason: "stop" }] }));
  };
  let flagWhenCalled;
  window.runWebLookups = async (c) => {
    flagWhenCalled = c.serverCompacted;
    return { events: [], stopped: false };
  };
  doc.getElementById("p-web").checked = true;
  const conv = { id: "c1", title: "t", messages: [{ role: "user", content: "hi" }] };
  activateConv(window, conv);
  await window.runCompletion(conv);
  assert.equal(flagWhenCalled, true, "the cut reply's compaction was recorded before its call ran");
  const first = conv.messages.find((m) => m.role === "assistant");
  assert.equal(first.stopped, undefined, "the cut is not a user Stop");
  assert.equal((first.content.match(/<tool_call>/g) || []).length, 1);
});

function setupRefusal({ routing, pinned = false, status = 400, refusal = "image",
                        detail = "plain cannot read images", netConfig = {} }) {
  const calls = [];
  const server = { active: "plain" };
  let posts = 0;
  const impl = async (url, opts = {}) => {
    let body;
    try { body = opts.body ? JSON.parse(opts.body) : null; } catch { body = opts.body; }
    calls.push({ url: String(url), body });
    if (String(url).startsWith("/api/models")) {
      const data = { models: [
        { name: "plain", active: server.active === "plain" },
        { name: "seer", vision: true, active: server.active === "seer" }],
                     active: server.active };
      return { ok: true, status: 200, headers: { get: () => null },
        json: async () => data, text: async () => "" };
    }
    if (String(url) === "/v1/chat/completions" && posts++ === 0) {
      const headers = { get: (k) => (k === "X-Localm-Refusal" ? refusal
        : (k === "X-Localm-Model-Routing" && routing ? JSON.stringify(routing) : null)) };
      return { ok: false, status, headers,
        json: async () => ({ detail }), text: async () => "" };
    }
    return { ok: true, status: 200, headers: { get: () => null },
      json: async () => (String(url) === "/v1/config" ? netConfig : {}), text: async () => "" };
  };
  const { window } = loadApp({ fetchImpl: impl });
  window.readSSE = async (_r, onData) => {
    onData(JSON.stringify({ choices: [{ delta: { content: "a red square" } }] }));
    onData(JSON.stringify({ choices: [{ delta: {}, finish_reason: "stop" }] }));
  };
  const doc = window.document;
  for (const id of ["p-speak", "p-memory", "p-web"]) doc.getElementById(id).checked = false;
  const select = doc.getElementById("model-select");
  for (const name of ["plain", "seer"]) {
    const opt = doc.createElement("option");
    opt.value = name;
    select.appendChild(opt);
  }
  select.value = "plain";
  runScript(window, 'modelCache.active = "plain"; modelCache.models = [];');
  const image = { type: "image_url", image_url: { url: "data:image/png;base64,AAAA" } };
  const conv = { id: "c1", title: "t", messages: [{ role: "user",
    content: [{ type: "text", text: "what colour?" }, image] }] };
  if (pinned) conv.pinnedModel = "plain";
  activateConv(window, conv);
  return { window, doc, calls, conv, select, image, server };
}

const ASK_ROUTING = { resolved: "plain", requested: "plain", routed: false, pinned: false,
  gaps: { vision: "absent" }, unmet: ["vision"], suggested: "seer" };

test("an ask-mode image refusal offers the suggested model; one click answers with it and the image", async () => {
  const { window, doc, calls, conv, select, image } = setupRefusal({ routing: ASK_ROUTING });
  await window.runCompletion(conv);
  assert.equal(window.msgImages(conv.messages[0]).length, 1, "the image stays in the chat");
  const offer = doc.querySelector(".media-offer .routed-suggest");
  assert.ok(offer, "the refusal offers the model that can read the image");
  assert.match(offer.textContent, /seer/);
  assert.equal(select.value, "plain", "nothing switches until the user clicks");
  offer.click();
  assert.equal(select.value, "seer", "the click selects the suggested model");
  for (let i = 0; i < 50 && chatPosts(calls).length < 2; i++) await new Promise((r) => setTimeout(r, 10));
  for (let i = 0; i < 50 && conv.messages.length < 2; i++) await new Promise((r) => setTimeout(r, 10));
  const resend = chatPosts(calls)[1];
  assert.ok(resend, "the conversation is sent again");
  assert.equal(resend.body.model, "seer");
  const parts = resend.body.messages.find((m) => m.role === "user").content;
  assert.ok(Array.isArray(parts) && parts.some((p) => p.type === "image_url"
    && p.image_url.url === image.image_url.url), "the image is sent again");
  assert.equal(conv.messages[conv.messages.length - 1].content, "a red square");
  assert.equal(doc.querySelector(".media-offer"), null);
});

test("an image refusal names why the server did not switch on its own", async () => {
  const routing = { ...ASK_ROUTING, ask_reason: "loading it unloads plain" };
  const { window, doc, conv } = setupRefusal({ routing });
  await window.runCompletion(conv);
  const why = doc.querySelector(".media-offer .media-offer-why");
  assert.ok(why, "the offer carries the reason");
  assert.match(why.textContent, /loading it unloads plain/);
});

test("a refusal that is not about an attachment still offers the suggested model, keeping the message", async () => {
  const routing = { resolved: "plain", requested: "plain", routed: false, pinned: false,
    gaps: { context_length: "absent" }, unmet: ["context_length"], suggested: "seer",
    ask_reason: "it does not fit in this machine's VRAM and RAM" };
  const { window, doc, conv, select, calls } = setupRefusal({ routing, status: 413, refusal: null });
  await window.runCompletion(conv);
  assert.ok(Array.isArray(conv.messages[0].content), "nothing is stripped");
  const offer = doc.querySelector(".media-offer .routed-suggest");
  assert.ok(offer, "the refusal offers the suggested model");
  assert.match(doc.querySelector(".media-offer .media-offer-why").textContent, /VRAM and RAM/);
  offer.click();
  assert.equal(select.value, "seer");
  for (let i = 0; i < 50 && chatPosts(calls).length < 2; i++) await new Promise((r) => setTimeout(r, 10));
  assert.equal(chatPosts(calls)[1].body.model, "seer");
});

test("an image refusal whose text says the image would be ignored is not retried as a grammar refusal", async () => {
  const { window, doc, calls, conv } = setupRefusal({
    routing: ASK_ROUTING, netConfig: { net_mode: "allow" },
    detail: "This model cannot accept image input (it is text-only), so the attached image would be ignored." });
  doc.getElementById("p-web").checked = true;
  runScript(window, "chat.toolGrammar = true; chat.toolGrammarUnsupported = false;");
  await window.runCompletion(conv);
  const posts = chatPosts(calls);
  assert.equal(posts.length, 1, "the refused request is not sent again");
  assert.equal(posts[0].body.grammar_lazy, true, "the request carried the tool grammar");
});

test("an image refusal with no suggestion offers nothing", async () => {
  const { window, doc, conv } = setupRefusal({ routing: { ...ASK_ROUTING, suggested: undefined } });
  await window.runCompletion(conv);
  assert.equal(window.msgImages(conv.messages[0]).length, 1, "the image stays in the chat");
  assert.equal(doc.querySelector(".media-offer"), null);
});

test("a pinned chat's image refusal never offers another model", async () => {
  const { window, doc, conv } = setupRefusal({ routing: ASK_ROUTING, pinned: true });
  await window.runCompletion(conv);
  assert.equal(doc.querySelector(".media-offer"), null);
});

const IMAGES_KEPT = /images stay in this conversation but are not sent to plain again/;

for (const [name, opts] of [
  ["suggested model", { routing: ASK_ROUTING }],
  ["no suggestion", { routing: { ...ASK_ROUTING, suggested: undefined } }],
  ["pinned chat", { routing: ASK_ROUTING, pinned: true }],
]) {
  test(`an image refusal toast says the images stay and are not sent to that model (${name})`, async () => {
    const { window, doc, conv } = setupRefusal(opts);
    await window.runCompletion(conv);
    const text = doc.getElementById("toast").textContent;
    assert.match(text, IMAGES_KEPT, text);
    assert.doesNotMatch(text, /removed/, text);
  });
}

test("an image refusal keeps the images of earlier turns; the refusing model gets none, another model gets all", async () => {
  const { window, conv, calls, select, image, server } = setupRefusal({ routing: ASK_ROUTING });
  conv.messages.unshift(
    { role: "user", content: [{ type: "text", text: "first" }, image] },
    { role: "assistant", content: "ok" });
  await window.runCompletion(conv);
  const kept = conv.messages.filter((m) => Array.isArray(m.content)
    && m.content.some((p) => p.type === "image_url"));
  assert.equal(kept.length, 2, "both images stay in the conversation");

  conv.messages.push({ role: "user", content: "just text now" });
  await window.runCompletion(conv);
  const images = (post) => post.body.messages.flatMap((m) =>
    Array.isArray(m.content) ? m.content.filter((p) => p.type === "image_url") : []);
  assert.equal(images(chatPosts(calls).pop()).length, 0, "plain is sent no image");

  server.active = "seer";
  select.value = "seer";
  conv.messages.push({ role: "user", content: "and you, seer?" });
  await window.runCompletion(conv);
  const toSeer = chatPosts(calls).pop();
  assert.equal(toSeer.body.model, "seer");
  assert.equal(images(toSeer).length, 2, "seer is sent both images");
});

// ---- a pin follows its model through a rename ----

test("a pin found by its model id sends the current name even when another model took the old one", async () => {
  const models = [{ name: "renamed", model_id: "id-1", former_names: ["plain"] },
                  { name: "plain", model_id: "id-2", former_names: [] }];
  const { window, calls } = setup({ active: "seer", models });
  const conv = { id: "c1", title: "t", pinnedModel: "plain", pinnedModelId: "id-1",
                 messages: [{ role: "user", content: "hi" }] };
  activateConv(window, conv);
  await window.runCompletion(conv);
  const [post] = chatPosts(calls);
  assert.equal(post.body.model, "renamed");
  assert.equal(post.body.pin_model, true);
  assert.equal(conv.pinnedModel, "renamed");
});

test("a pin saved before ids existed finds its model by a former name", async () => {
  const models = [{ name: "renamed", model_id: "id-1", former_names: ["plain"] }];
  const { window, calls } = setup({ active: "seer", models });
  const conv = { id: "c1", title: "t", pinnedModel: "plain",
                 messages: [{ role: "user", content: "hi" }] };
  activateConv(window, conv);
  await window.runCompletion(conv);
  const [post] = chatPosts(calls);
  assert.equal(post.body.model, "renamed");
  assert.equal(conv.pinnedModelId, "id-1", "the id is recorded once the model is found");
});

test("a pin no installed model matches keeps its name, so the server refuses it by that name", async () => {
  const models = [{ name: "other", model_id: "id-9", former_names: [] }];
  const { window, calls } = setup({ active: "seer", models });
  const conv = { id: "c1", title: "t", pinnedModel: "plain", pinnedModelId: "id-1",
                 messages: [{ role: "user", content: "hi" }] };
  activateConv(window, conv);
  await window.runCompletion(conv);
  assert.equal(chatPosts(calls)[0].body.model, "plain");
});

test("the pin label shows the current name after a rename", () => {
  const models = [{ name: "renamed", model_id: "id-1", former_names: ["plain"] }];
  const { window, doc } = setup({ active: "renamed", models });
  activateConv(window, { id: "a", title: "t", pinnedModel: "plain", pinnedModelId: "id-1", messages: [] });
  runScript(window, "renderChat();");
  assert.equal(doc.getElementById("p-pin-model-name").textContent, "renamed");
  assert.equal(doc.getElementById("pin-mismatch").hidden, true,
    "the loaded model is the pinned one, under its new name");
});
