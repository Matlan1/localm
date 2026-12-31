// SPDX-License-Identifier: AGPL-3.0-or-later
// A message whose text the model's tokenizer refuses (a 400 with
// X-Localm-Refusal: input-latest) stays in the chat, marked with the reason,
// and is left out of every later request, so the next message is answered
// instead of refused again. A refusal of text earlier in the chat (input) is
// said to be that, and marks nothing.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, runScript } from "./harness.mjs";

const RUN = "a".repeat(100);
const DETAIL = "This model's pre-tokenizer (gpt-oss) crashes on an unbroken run of "
  + "more than 64 letters; this input has a run of 100.";

/** A fetch that refuses every /v1/chat/completions carrying RUN with a 400 and
 *  *refusal*, and answers every other one. */
function refusingFetch(refusal) {
  const calls = [];
  const impl = async (url, opts = {}) => {
    let body;
    try { body = opts.body ? JSON.parse(opts.body) : null; } catch { body = opts.body; }
    calls.push({ url: String(url), body });
    if (String(url) === "/v1/chat/completions") {
      if (JSON.stringify(body.messages).includes(RUN)) {
        return { ok: false, status: 400, json: async () => ({ detail: DETAIL }),
          text: async () => DETAIL,
          headers: { get: (k) => (k === "X-Localm-Refusal" ? refusal : null) } };
      }
      return { ok: true, status: 200, json: async () => ({}), text: async () => "" };
    }
    return { ok: true, status: 200, json: async () => ({ models: [] }), text: async () => "" };
  };
  return { impl, calls };
}

async function setup(refusal) {
  const { impl, calls } = refusingFetch(refusal);
  const { window } = loadApp({ fetchImpl: impl });
  window.maybeCompactConversation = async () => {};
  window.readSSE = async (_r, onData) => {
    for (const d of [
      { choices: [{ delta: { content: "Hello there." } }] },
      { choices: [{ delta: {}, finish_reason: "stop" }] },
    ]) onData(JSON.stringify(d));
  };
  const doc = window.document;
  doc.getElementById("p-speak").checked = false;
  doc.getElementById("p-memory").checked = false;
  doc.getElementById("p-web").checked = false;
  const select = doc.getElementById("model-select");
  const opt = doc.createElement("option");
  opt.value = "gpt-oss";
  select.appendChild(opt);
  select.value = "gpt-oss";
  runScript(window, `modelCache.active = "gpt-oss"; modelCache.models = [{ name: "gpt-oss" }];`);
  const toasts = [];
  runScript(window, "toast = (m) => window.__toasts.push(String(m));");
  window.__toasts = toasts;
  return { window, calls, toasts };
}

/** Makes *conv* the active conversation (chat is a top-level const, reachable
 *  only from a script in the page's realm). */
function activate(window, conv) {
  window.__testConv = conv;
  runScript(window, "chat.conversations = [window.__testConv]; chat.activeId = window.__testConv.id;");
}

const posted = (calls) => calls.filter((c) => c.url === "/v1/chat/completions");

test("a refused turn is marked, kept, and never sent again; the next message is answered", async () => {
  const { window, calls, toasts } = await setup("input-latest");
  const conv = { id: "c1", title: "t", messages: [{ role: "user", content: RUN }] };
  activate(window, conv);
  await window.runCompletion(conv);

  assert.equal(conv.messages.length, 1, "no reply is saved for the refused turn");
  assert.equal(conv.messages[0].content, RUN, "the refused message stays in the chat");
  assert.equal(conv.messages[0].refused, DETAIL, "and carries why it was refused");
  assert.ok(toasts.some((m) => m.includes("was not sent") && m.includes("pre-tokenizer")),
    `the user is told what happened: ${JSON.stringify(toasts)}`);

  conv.messages.push({ role: "user", content: "hi" });
  await window.runCompletion(conv);

  const last = posted(calls).pop();
  assert.equal(JSON.stringify(last.body.messages).includes(RUN), false,
    "the refused message is not resent");
  assert.ok(last.body.messages.some((m) => m.role === "user" && m.content === "hi"),
    "the new message is sent");
  assert.ok(conv.messages.some((m) => m.role === "assistant" && /Hello there/.test(m.content)),
    "and answered");
  assert.equal(posted(calls).length, 2, "one refused request, one answered: no loop");
});

test("the refused turn shows its reason in the transcript", async () => {
  const { window } = await setup("input-latest");
  const conv = { id: "c1", title: "t", messages: [{ role: "user", content: RUN }] };
  activate(window, conv);
  await window.runCompletion(conv);
  window.renderChat();

  const text = window.document.getElementById("chat-messages").textContent;
  assert.match(text, /not sent to the model/);
  assert.match(text, /pre-tokenizer/);
});

test("a refusal of earlier text says so and marks nothing", async () => {
  const { window, toasts } = await setup("input");
  const conv = { id: "c1", title: "t", messages: [
    { role: "user", content: "say it" },
    { role: "assistant", content: RUN },
    { role: "user", content: "hi" },
  ] };
  activate(window, conv);
  await window.runCompletion(conv);

  assert.equal(conv.messages.some((m) => m.refused), false, "nothing is marked");
  assert.ok(toasts.some((m) => m.includes("earlier in this chat")),
    `the toast names where the refused text is: ${JSON.stringify(toasts)}`);
});

test("a refused message is not used as the knowledge-search context", async () => {
  const { window } = await setup("input-latest");
  const conv = { id: "c1", title: "t", messages: [
    { role: "user", content: "what is a tokenizer" },
    { role: "assistant", content: "It splits text." },
    { role: "user", content: RUN, refused: DETAIL },
    { role: "user", content: "hi" },
  ] };
  assert.equal(window.previousUserText(conv, "hi"), "what is a tokenizer");
});

test("a refused turn ending in a web result marks both, and neither is resent", async () => {
  const { window, calls } = await setup("input-latest");
  const conv = { id: "c1", title: "t", messages: [
    { role: "user", content: "look it up" },
    { role: "assistant", content: "Searching." },
    { role: "user", content: "/search letters" },
  ] };
  runScript(window, `window.__ev = newToolEvent({ tool: "search", status: "done",
    query: "letters", text: "${RUN}" });`);
  conv.messages.push(window.__ev);
  activate(window, conv);
  await window.runCompletion(conv);

  assert.ok(conv.messages[3].refused, "the web result is marked");
  assert.ok(conv.messages[2].refused, "and the user row before it");
  assert.equal(conv.messages[1].refused, undefined, "the earlier reply is not");

  conv.messages.push({ role: "user", content: "hi" });
  await window.runCompletion(conv);
  assert.equal(JSON.stringify(posted(calls).pop().body.messages).includes(RUN), false,
    "the refused rows are not resent");
});

test("the memory pass gets a reply that repeated itself up to its first round", async () => {
  const { window } = await setup("input-latest");
  const conv = { id: "c1", title: "t", messages: [{ role: "user", content: "hi" },
    { role: "assistant", content: "One. " + "Two. ".repeat(50), repeated: 9 }] };
  assert.equal(window.memoryConversation(conv)[1].content, "One. Two.");
});

test("refused rows are left out of the memory pass and the token estimate", async () => {
  const { window } = await setup("input-latest");
  const plain = { id: "c1", title: "t", messages: [{ role: "user", content: "hi" }] };
  const withRefused = { id: "c2", title: "t", messages: [
    { role: "user", content: RUN.repeat(40), refused: DETAIL },
    { role: "user", content: "hi" },
  ] };
  assert.equal(JSON.stringify(window.memoryConversation(withRefused)).includes(RUN), false);
  assert.equal(window.estimateConvTokens(withRefused), window.estimateConvTokens(plain));
});
