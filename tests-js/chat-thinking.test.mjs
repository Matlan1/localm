// SPDX-License-Identifier: AGPL-3.0-or-later
// The list "Thinking" under the message box: what each choice sends, that it stays with
// its chat, and the line under a reply that did not go as chosen.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { loadAppWithPages, runScript } from "./harness.mjs";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function until(check) {
  const end = Date.now() + 15000;
  for (;;) {
    try { return check(); } catch (e) {
      if (Date.now() > end) throw e;
      await sleep(20);
    }
  }
}
const J = (o) => ({ ok: true, status: 200, headers: { get: () => null },
  json: async () => o, text: async () => JSON.stringify(o) });

async function boot({ thinking = "auto", mode = "full", peers = {}, web = false, seedLocalStorage = {} } = {}) {
  const s = { sent: [], replies: [], config: { thinking, effective_mode: mode, net_mode: "allow", instance_id: "i" }, active: "old",
              hold: null };
  const fetchImpl = async (url, opts = {}) => {
    const u = String(url);
    if (u.startsWith("/v1/chat/completions")) {
      const sent = JSON.parse(opts.body);
      s.sent.push(sent);
      // What the server says was in force; an older one says nothing.
      const own = sent.chat_template_kwargs?.enable_thinking;
      const force = s.silent ? null : own === undefined
        ? (sent.sampler_options.saved_thinking === false ? "auto" : s.config.thinking) : own ? "on" : "off";
      const { think = "", text = "ok", end = true, repeating, finish } = s.replies.shift() || {};
      const line = (delta, finish_reason) => new TextEncoder().encode(
        `data: ${JSON.stringify({ choices: [{ delta, ...(finish_reason ? { finish_reason } : {}) }],
          ...(finish_reason && repeating !== undefined ? { localm_repeating: repeating } : {}) })}\n\n`);
      const chunks = [...(s.early ? [new TextEncoder().encode(
        `data: ${JSON.stringify({ localm_headers: { "X-Localm-Thinking": force }, choices: [] })}\n\n`)] : []),
        line({ reasoning_content: think, content: text }, !end ? null : finish || (s.finish === undefined ? "stop" : s.finish))];
      if (end) chunks.push(new TextEncoder().encode("data: [DONE]\n\n"));
      return { ...J({}), headers: { get: (k) => (k === "X-Localm-Thinking" && !s.early ? force : null) },
        body: { getReader: () => ({
        read: () => (chunks.length ? Promise.resolve({ done: false, value: chunks.shift() })
          : end ? Promise.resolve({ done: true })
          : new Promise((_, no) => opts.signal.addEventListener("abort",
            () => no(Object.assign(new Error("stop"), { name: "AbortError" }))))),
        cancel: async () => {}, releaseLock() {} }) } };
    }
    if (u.startsWith("/api/models")) {
      return J({ models: [{ name: "old" }, { name: "tiny" }], active: s.active, peer_routes: peers });
    }
    if (u.startsWith("/api/web/")) return J({ text: "PAGE" });
    if (u.startsWith("/v1/config")) return J(s.config);
    return J({});
  };
  const { window: win } = loadAppWithPages({ fetchImpl, seedLocalStorage });
  const $ = (id) => win.document.getElementById(id);
  runScript(win, "window.chat = chat; window.__model = () => modelCache.active; window.__config = () => refreshCtxLimit(); window.__models = () => refreshModels();");
  await until(() => assert.ok(win.chat.modeKnown && win.__model()));
  await sleep(100);
  const fire = (id, type) => $(id).dispatchEvent(new win.Event(type, { bubbles: true }));
  $("p-web").checked = web;
  fire("p-web", "change");
  const conv = () => win.chat.conversations.find((c) => c.id === win.chat.activeId);
  const ask = async (reply = {}, text = "hi") => {
    s.replies.push(reply);
    const before = s.sent.length;
    $("chat-input").value = text;
    fire("chat-input", "input");
    $("chat-send").click();
    await until(() => assert.ok(s.sent.length > before && !win.chat.busy));
    return s.sent.at(-1);
  };
  return { win, $, s, fire, conv, ask,
    fresh: async () => { await sleep(5); $("new-conv").click(); await sleep(20); return win.chat.activeId; },
    open: async (id) => {
      const i = win.chat.conversations.findIndex((c) => c.id === id);
      win.document.querySelectorAll("#conv-list .conv-item")[i].click();
      await sleep(40);
    },
    choose: (value) => { $("p-thinking").value = value; fire("p-thinking", "change"); },
    words: () => $("p-thinking").selectedOptions[0].textContent,
    notes: () => [...win.document.querySelectorAll("#chat-messages .msg-row")]
      .flatMap((r) => r.textContent.match(/Thinking was (?:on|off); [^\]]*\./g) || []) };
}

const said = (body) => [body.chat_template_kwargs?.enable_thinking, body.sampler_options.saved_thinking,
  body.sampler_options.use_saved];

test("each choice goes out in its own way, and an untouched chat leaves it to Settings", async () => {
  const c = await boot();
  await c.fresh();
  assert.deepEqual(said(await c.ask()), [undefined, undefined, true]);
  for (const [choice, wanted] of [["on", [true, undefined, true]], ["off", [false, undefined, true]],
    ["auto", [undefined, false, true]], ["", [undefined, undefined, true]]]) {
    c.choose(choice);
    assert.deepEqual(said(await c.ask()), wanted, choice || "as in Settings");
  }
});

test("the choice belongs to its chat, is stored with it and shown again", async () => {
  const c = await boot();
  const a = await c.fresh();
  await c.ask();
  c.choose("off");
  assert.equal(c.conv().params.thinking, "off");
  const b = await c.fresh();
  assert.equal(c.$("p-thinking").value, "");
  await c.ask();
  assert.equal(c.conv().params, undefined, "a new chat starts as in Settings");
  await c.open(a);
  assert.equal(c.words(), "Thinking: off");
  assert.equal(said(await c.ask())[0], false);
  await c.open(b);
  assert.equal(said(await c.ask())[0], undefined);
  c.conv().params = { thinking: "sideways" };
  await c.open(a);
  await c.open(b);
  assert.equal(c.$("p-thinking").value, "", "a value that is no choice counts as untouched");
});

test("typing another value or applying a persona keeps the choice", async () => {
  const c = await boot();
  await c.fresh();
  await c.ask();
  c.choose("on");
  c.$("p-temperature").value = "0.3";
  c.fire("p-temperature", "input");
  assert.deepEqual({ ...c.conv().params }, { temperature: "0.3", thinking: "on" });
  runScript(c.win, `personaCache = [{ name: "P", system: "be brief", params: {} }]; applyPersona("P");`);
  assert.equal(c.conv().params.thinking, "on");
});

test("the first entry names the value of Settings and follows it", async () => {
  const c = await boot({ thinking: "on" });
  await c.fresh();
  assert.equal(c.words(), "Thinking: as in Settings (on)");
  for (const [value, words] of [["off", "(off)"], ["auto", "(as the model does by itself)"]]) {
    c.s.config.thinking = value;
    await c.win.__config();
    assert.equal(c.words(), "Thinking: as in Settings " + words);
  }
  delete c.s.config.thinking;
  await c.win.__config();
  assert.equal(c.words(), "Thinking: as in Settings", "a server that does not say");
});

test("another LocaLM that answers has its own Settings", async () => {
  const c = await boot({ thinking: "on", peers: { old: { host: "x" } } });
  await c.fresh();
  await until(() => assert.equal(c.words(), "Thinking: as in Settings"));
  c.s.silent = true;
  await c.ask();
  assert.deepEqual(c.notes(), [], "nothing is known about what was in force there");
  c.choose("on");
  await c.ask();
  assert.deepEqual(c.notes(), ["Thinking was on; old answered without it."]);
});

test("a reply that did not go as chosen says so once for a model and a choice", async () => {
  const c = await boot({ thinking: "on" });
  const a = await c.fresh();
  await c.ask();
  assert.deepEqual(c.notes(), ["Thinking was on; old answered without it."], "the value of Settings counts too");
  await c.ask();
  assert.equal(c.notes().length, 1, "not again");
  await c.fresh();
  await c.ask();
  assert.deepEqual(c.notes(), [], "in another chat neither");
  c.choose("off");
  await c.ask({ think: "hm" });
  assert.deepEqual(c.notes(), ["Thinking was off; old thought anyway."]);
  await c.ask({ text: "[THINK]hm[/THINK]ok" });
  assert.equal(c.notes().length, 1);
  await c.ask();
  await c.ask({ think: "hm" });
  assert.equal(c.notes().length, 2, "news again after one that went as chosen");
  await c.open(a);
  assert.equal(c.notes().length, 1, "it stands with its reply");
  assert.equal(c.conv().messages[1].thinkingNote, "without");
});

// localm run follows the same table (tests/test_thinking_setting.py).
const LINES = JSON.parse(readFileSync(new URL("./fixtures/thinking-lines.json", import.meta.url), "utf8"));

test("the line under a reply on the page", async () => {
  const c = await boot();
  await c.fresh();
  runScript(c.win, `window.__line = (step, first) => {
    if (first) _told = "";
    const reply = { model: step.model };
    noteThinking(reply, step.asked, hasThinking(step.think, step.text), step.finished);
    return reply.thinkingNote || null;
  };`);
  for (const [name, steps] of Object.entries(LINES)) {
    steps.forEach((step, n) => assert.equal(c.win.__line(step, n === 0), step.line, `${name}, step ${n}`));
  }
});

test("marks the page does not draw as thinking count as thinking", async () => {
  const c = await boot();
  await c.fresh();
  await c.ask();
  c.choose("on");
  for (const text of ["[THINK]a[/THINK]b", "<thought>a</thought>b", "<think>a</think>b"]) {
    await c.ask({ text });
    assert.deepEqual(c.notes(), [], text);
  }
  await c.ask({ think: "a" });
  assert.deepEqual(c.notes(), []);
});

test("a round of web lookups that thought counts for the whole answer", async () => {
  const c = await boot({ web: true });
  await c.fresh();
  c.choose("on");
  c.s.replies.push({ think: "I look it up", text: '<tool_call>{"name": "fetch_url", "args": {"url": "https://example.com"}}</tool_call>' });
  await c.ask({ text: "It says so." });
  await until(() => assert.equal(c.s.sent.length, 2));
  assert.deepEqual(c.s.sent.map((b) => b.chat_template_kwargs?.enable_thinking), [true, true]);
  await until(() => assert.equal(c.win.chat.busy, false));
  assert.deepEqual(c.notes(), []);
});

test("a round of web lookups whose thinking never ended says nothing", async () => {
  const c = await boot({ web: true });
  await c.fresh();
  c.choose("on");
  c.s.replies.push({ text: '[THINK]I look it up <tool_call>{"name": "fetch_url", "args": {"url": "https://example.com"}}</tool_call>' });
  await c.ask({ text: "It says so." });
  await until(() => assert.equal(c.s.sent.length, 2));
  await until(() => assert.equal(c.win.chat.busy, false));
  assert.deepEqual(c.notes(), []);
  await c.ask({ text: "Short answer." });
  assert.deepEqual(c.notes(), ["Thinking was on; old answered without it."], "one round without any is told");
});

test("the server's word counts, not what the page knew of Settings", async () => {
  for (const early of [false, true]) {
    const c = await boot({ thinking: "on" });
    c.s.early = early;
    await c.fresh();
    c.s.config.thinking = "off";   // changed in another window, not read here yet
    await c.ask();
    assert.deepEqual(c.notes(), [], "without thinking, as Settings say now");
    await c.ask({ think: "hm" });
    assert.deepEqual(c.notes(), ["Thinking was off; old thought anyway."]);
  }
});

test("a reply that was cut off or failed, and thought although off, says so", async () => {
  for (const [finish, mark] of [[null, "cut"], ["error", "failed"], ["length", "truncated"]]) {
    const c = await boot();
    await c.fresh();
    c.choose("on");
    c.s.finish = finish;
    await c.ask({ text: "some text" });
    assert.equal(c.conv().messages.at(-1)[mark], true);
    assert.deepEqual(c.notes(), [], `${mark}: its thinking may be missing`);
    c.choose("off");
    await c.ask({ think: "hm", text: "some text" });
    assert.deepEqual(c.notes(), ["Thinking was off; old thought anyway."], mark);
  }
});

test("what was said last holds after a reload and in another window", async () => {
  const c = await boot({ seedLocalStorage: { "localm.instanceId": "i", "localm.thinkingTold": '["old","on"]' } });
  await c.fresh();
  c.choose("on");
  await c.ask();
  assert.deepEqual(c.notes(), []);
  const tell = (value) => c.win.dispatchEvent(new c.win.StorageEvent("storage", { key: "localm.thinkingTold", newValue: value }));
  tell('["old","off"]');
  await c.ask();
  assert.equal(c.notes().length, 1, "another window said something else since");
  tell(null);
  tell('["old","on"]');
  await c.ask();
  assert.equal(c.notes().length, 1);
});

test("a stopped reply is not said to be without thinking, but one that thought is told", async () => {
  const c = await boot();
  await c.fresh();
  await c.ask();
  for (const [choice, reply, notes] of [["on", { text: "first part", end: false }, 0],
    ["off", { think: "hm", text: "second part", end: false }, 1]]) {
    c.choose(choice);
    c.s.replies.push(reply);
    c.$("chat-input").value = "go";
    c.fire("chat-input", "input");
    c.$("chat-send").click();
    await until(() => assert.ok(c.$("chat-messages").textContent.includes(reply.text)));
    c.$("chat-send").click();
    await until(() => assert.equal(c.win.chat.busy, false));
    assert.equal(c.conv().messages.at(-1).stopped, true);
    assert.equal(c.notes().length, notes, choice);
  }
});

test("what was said last is kept in the browser, and not in privacy mode", async () => {
  for (const [mode, kept] of [["full", '["old","on"]'], ["privacy", null]]) {
    const c = await boot({ mode, thinking: "on" });
    await c.fresh();
    await c.ask();
    assert.equal(c.notes().length, 1);
    await sleep(50);
    assert.equal(c.win.localStorage.getItem("localm.thinkingTold"), kept, mode);
    await c.ask();
    assert.equal(c.notes().length, 1);
  }
});

const LINE = "[stopped - the same text came again and again]";
const BUTTON = "Answer without thinking";
const stuck = { think: "hm hm hm", text: "", finish: "length", repeating: 0 };
const shown = (c) => c.$("chat-messages").textContent;
const button = (c) => [...c.$("chat-messages").querySelectorAll("button")].find((b) => b.textContent === BUTTON);

test("thinking that only repeated itself: one line, and a button that answers once without it", async () => {
  const c = await boot();
  await c.fresh();
  c.choose("on");
  await c.ask(stuck);
  assert.ok(shown(c).includes(LINE));
  assert.ok(!shown(c).includes("Max tokens"), "not the advice to raise the limit");
  c.s.replies.push({ text: "145 minutes." });
  button(c).click();
  await until(() => assert.ok(c.s.sent.length === 2 && !c.win.chat.busy));
  assert.equal(c.s.sent[1].chat_template_kwargs.enable_thinking, false);
  assert.ok(shown(c).includes("145 minutes.") && shown(c).includes("2/2"));
  assert.equal(button(c), undefined);
  assert.deepEqual(c.notes(), []);
  assert.equal(c.$("p-thinking").value, "on", "the chat's own choice stays");
  await c.ask();
  assert.equal(c.s.sent[2].chat_template_kwargs.enable_thinking, true);
});

test("the choice of the button holds through the lookups of that answer", async () => {
  const c = await boot({ web: true });
  await c.fresh();
  c.choose("on");
  await c.ask(stuck);
  c.s.replies.push({ text: '<tool_call>{"name": "fetch_url", "args": {"url": "https://example.com"}}</tool_call>' }, { text: "It says so." });
  button(c).click();
  await until(() => assert.ok(c.s.sent.length === 3 && !c.win.chat.busy));
  assert.deepEqual(c.s.sent.map((b) => b.chat_template_kwargs?.enable_thinking), [true, false, false]);
});

test("an answer that repeated itself without thinking has the line and no button", async () => {
  const c = await boot();
  await c.fresh();
  await c.ask({ text: "One. Two. Two. Two.", finish: "length", repeating: 9 });
  assert.ok(shown(c).includes(LINE) && shown(c).includes("Two. Two. Two."), "it stays whole on the screen");
  assert.equal(button(c), undefined);
  await c.ask();
  assert.equal(c.s.sent[1].messages.find((m) => m.role === "assistant").content, "One. Two.");
});

test("no lookup starts from a reply that only repeated itself", async () => {
  const c = await boot({ web: true });
  await c.fresh();
  await c.ask({ think: '<tool_call>{"name": "fetch_url", "args": {"url": "https://example.com"}}</tool_call> hm hm', text: "", finish: "length", repeating: 0 });
  await sleep(100);
  assert.equal(c.s.sent.length, 1);
});

test("the reply limit keeps its own line", async () => {
  const c = await boot();
  await c.fresh();
  await c.ask({ text: "One. Two.", finish: "length" });
  assert.ok(shown(c).includes("Max tokens") && !shown(c).includes(LINE));
});

test("only the last reply has the button, and it needs the right to chat", async () => {
  const c = await boot();
  await c.fresh();
  await c.ask(stuck);
  c.win.chat.allowed = false;
  runScript(c.win, "renderChat()");
  assert.equal(button(c), undefined);
  c.win.chat.allowed = true;
  runScript(c.win, "renderChat()");
  assert.ok(button(c));
  await c.ask();
  assert.equal(button(c), undefined);
  assert.ok(shown(c).includes(LINE));
  runScript(c.win, "window.__archived = archiveCopy({ role: 'assistant', content: 'x', repeated: 0 })");
  assert.equal(c.win.__archived.repeated, 0);
});
