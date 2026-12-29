// SPDX-License-Identifier: AGPL-3.0-or-later
// The optional samplers (DRY, XTC, min-p, ...) in the chat drawer and in Settings:
// the list, the rows, what a chat keeps, what a request carries and what the row
// says about the last reply.
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, loadAppWithPages, runScript } from "./harness.mjs";

const BREAKERS = ["\n", ":", '"', "*"];
const START = {
  dry_multiplier: 0.8, dry_base: 1.75, dry_allowed_length: 2, dry_penalty_last_n: 1024,
  dry_sequence_breakers: BREAKERS, top_n_sigma: 1, typical_p: 0.95, xtc_probability: 0.5,
  xtc_threshold: 0.1, dynatemp_range: 0.5, dynatemp_exponent: 1, adaptive_target: 0.55,
  adaptive_decay: 0.9, mirostat: 2, mirostat_tau: 5, mirostat_eta: 0.1, min_p: 0.05,
};
const OFF = { dry_multiplier: 0, top_n_sigma: -1, typical_p: 1, xtc_probability: 0,
              dynatemp_range: 0, adaptive_target: -1, mirostat: 0, min_p: null };
const config = (saved = {}) => ({ ...START, ...OFF, ...saved, sampler_start: START,
                                  repeat_penalty: 1.1 });
const plain = (v) => JSON.parse(JSON.stringify(v));
const DRY = { dry_multiplier: 0.8, dry_base: 1.75, dry_allowed_length: 2,
              dry_penalty_last_n: 1024, dry_sequence_breakers: BREAKERS };

function boot(saved = {}) {
  const posts = [];
  const { window: win } = loadApp({ fetchImpl: async (url, opts = {}) => {
    if (String(url) === "/v1/chat/completions") posts.push(JSON.parse(opts.body));
    return { ok: true, status: 200, headers: { get: () => null },
             json: async () => (String(url) === "/v1/config" ? config(saved) : {}),
             text: async () => "" };
  } });
  win.maybeCompactConversation = async () => {};
  runScript(win, 'window.chat = chat; window.smp = () => chatSamplers;');
  win.smp().config(config(saved));
  const doc = win.document;
  for (const id of ["p-speak", "p-memory", "p-web"]) doc.getElementById(id).checked = false;
  const box = doc.getElementById("p-samplers");
  const row = (id) => box.querySelector(`[data-sampler="${id}"]`);
  const field = (name) => box.querySelector(`[id$="-${name}"]`);
  const pick = (text) => {
    if (box.querySelector(".smp-list").hidden) box.querySelector(".smp-open").click();
    [...box.querySelectorAll(".smp-pick")].find((b) => b.textContent.includes(text)).click();
  };
  const type = (input, v) => {
    input.value = v;
    input.dispatchEvent(new win.Event("input", { bubbles: true }));
    input.dispatchEvent(new win.Event("change", { bubbles: true }));
  };
  const plus = async () => {
    await new Promise((r) => setTimeout(r, 3));
    doc.getElementById("new-conv").click();
    return win.chat.activeId;
  };
  const open = (id) => doc.querySelectorAll("#conv-list .conv-item")[
    win.chat.conversations.findIndex((c) => c.id === id)].click();
  const conv = () => win.chat.conversations.find((c) => c.id === win.chat.activeId);
  const send = async (chunks) => {
    win.readSSE = async (_r, onData) => chunks.forEach((c) => onData(JSON.stringify(c)));
    runScript(win, 'modelCache.active = "tiny";');
    conv().messages.push({ role: "user", content: "hi" });
    await win.runCompletion(conv());
    return posts.at(-1);
  };
  return { win, doc, box, row, field, pick, type, plus, open, conv, send };
}

const said = { choices: [{ delta: { content: "hello" } }] };
const stop = { choices: [{ delta: {}, finish_reason: "stop" }] };
const reported = (report) => [{ choices: [{ delta: {}, finish_reason: null }],
  localm_headers: { "X-Localm-Samplers": JSON.stringify(report) } }, said, stop];
const sampled = (body) => Object.fromEntries(Object.entries(body).filter(([k]) => k in START));

test("a chat without samplers shows one button, keeps nothing and sends nothing", async () => {
  const a = boot();
  await a.plus();
  assert.equal(a.box.querySelectorAll(".smp-row").length, 0);
  assert.equal(a.box.querySelector(".smp-list").hidden, true);
  assert.equal(a.conv().params, undefined);
  assert.deepEqual(sampled(await a.send([said, stop])), {});
  assert.equal(a.conv().messages.at(-1).samplers, undefined);
  assert.equal(a.doc.getElementById("p-advanced").open, false);
});

test("the list names every sampler once and closes with Escape", async () => {
  const a = boot();
  await a.plus();
  a.box.querySelector(".smp-open").click();
  assert.deepEqual([...a.box.querySelectorAll(".smp-pick b")].map((b) => b.textContent), [
    "Stop repeated phrases (DRY)", "Less predictable wording (XTC)", "Min-p",
    "Dynamic temperature", "Typical-p", "Top-n-sigma", "Mirostat 2", "Mirostat 1", "Adaptive-p"]);
  a.box.dispatchEvent(new a.win.KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
  assert.equal(a.box.querySelector(".smp-list").hidden, true);
  assert.equal(a.doc.activeElement, a.box.querySelector(".smp-open"));
});

for (const [text, want] of [
  ["DRY", DRY],
  ["XTC", { xtc_probability: 0.5, xtc_threshold: 0.1 }],
  ["Min-p", { min_p: 0.05 }],
  ["Dynamic", { dynatemp_range: 0.5, dynatemp_exponent: 1 }],
  ["Typical", { typical_p: 0.95 }],
  ["sigma", { top_n_sigma: 1 }],
  ["Mirostat 2", { mirostat: 2, mirostat_tau: 5, mirostat_eta: 0.1 }],
  ["Mirostat 1", { mirostat: 1, mirostat_tau: 5, mirostat_eta: 0.1 }],
  ["Adaptive", { adaptive_target: 0.55, adaptive_decay: 0.9 }],
]) {
  test(`${text}: added in a chat, the request carries every value of it; x takes it away`, async () => {
    const a = boot();
    await a.plus();
    a.pick(text);
    assert.deepEqual(sampled(await a.send([said, stop])), want);
    a.box.querySelector(".smp-x").click();
    assert.deepEqual(sampled(await a.send([said, stop])), {});
    assert.equal(a.conv().params, undefined);
  });
}

test("one value changed in the chat keeps the saved others", async () => {
  const a = boot({ dry_multiplier: 0.4, dry_penalty_last_n: 300, dry_sequence_breakers: [" ", "\\n"] });
  await a.plus();
  assert.match(a.row("dry").textContent, /from Settings/);
  assert.deepEqual(sampled(await a.send([said, stop])), {}, "the server adds the saved values");
  a.type(a.field("dry_base"), "2");
  assert.doesNotMatch(a.row("dry").textContent, /from Settings/);
  assert.deepEqual(sampled(await a.send([said, stop])), {
    ...DRY, dry_multiplier: 0.4, dry_base: 2, dry_penalty_last_n: 300,
    dry_sequence_breakers: [" ", "\\n"] });
});

for (const [id, saved, off] of [["dry", { dry_multiplier: 0.8 }, { dry_multiplier: 0 }],
                                ["typical", { typical_p: 0.9 }, { typical_p: 1 }],
                                ["min_p", { min_p: 0.2 }, { min_p: 0 }]]) {
  test(`${id} saved in Settings can be switched off in one chat and used again`, async () => {
    const a = boot(saved);
    await a.plus();
    a.row(id).querySelector(".smp-head button").click();
    assert.match(a.row(id).textContent, /off in this chat/);
    assert.deepEqual(sampled(await a.send([said, stop])), off);
    a.row(id).querySelector(".smp-head button").click();
    assert.match(a.row(id).textContent, /from Settings/);
    assert.deepEqual(sampled(await a.send([said, stop])), {});
  });
}

test("values stay within their limits and a blank box means the start value", async () => {
  const a = boot();
  await a.plus();
  a.pick("XTC");
  a.type(a.field("xtc_probability"), "7");
  a.type(a.field("xtc_threshold"), "");
  assert.equal(a.field("xtc_probability").value, "1");
  assert.deepEqual(sampled(await a.send([said, stop])), { xtc_probability: 1, xtc_threshold: 0.1 });
});

test("breakers survive the text form, and unusable ones are left out", () => {
  const { win } = boot();
  const all = ["\n", "\t", " ", "\\", "\\n", "a b", "ä", "\u3000", "\u00a0x", "\f", "\u2028", "\\u00a0"];
  assert.deepEqual(plain(win.textToBreakers(win.breakersToText(all))), all);
  assert.deepEqual(plain(win.textToBreakers(`x  x ${"y".repeat(41)}`)), ["x"]);
  const many = Array.from({ length: 70 }, (_, i) => `w${i}`);
  assert.equal(win.textToBreakers(many.join(" ")).length, 64);
});

test("a sampler belongs to its chat: other chats stay clean, and it comes back", async () => {
  const a = boot();
  const first = await a.plus();
  a.pick("DRY");
  a.type(a.field("dry_multiplier"), "1.2");
  await a.plus();
  assert.equal(a.row("dry"), null);
  assert.deepEqual(plain(a.win.chatParams().samplers), {});
  a.open(first);
  assert.equal(a.field("dry_multiplier").value, "1.2");
  assert.equal(a.doc.getElementById("p-advanced").open, true);
  assert.match(a.doc.querySelector("#p-advanced .adv-fold-count").textContent, /1/);
  assert.ok(Object.values(a.conv().params).every((v) => typeof v === "string"));
});

test("two chats in two tabs: a sampler added in one stays out of the other", async () => {
  const one = boot();
  const two = boot();
  const mine = await one.plus();
  one.pick("DRY");
  const stored = plain(one.conv());

  const theirs = await two.plus();
  two.pick("XTC");
  two.win.chat.conversations.push({ id: mine, title: "t", messages: [] });
  two.win.applyConvMeta(two.win.chat.conversations.at(-1), stored);
  assert.equal(two.win.chat.activeId, theirs);
  assert.equal(two.row("dry"), null);
  assert.deepEqual(sampled(await two.send([said, stop])), { xtc_probability: 0.5, xtc_threshold: 0.1 });
  two.win.renderConvList();
  two.open(mine);
  assert.ok(two.row("dry"), "the chat itself has it in both tabs");
  assert.equal(two.row("xtc"), null);
});

test("a copy arriving from another tab leaves the box being typed in alone", async () => {
  const a = boot();
  await a.plus();
  a.pick("DRY");
  a.row("dry").querySelector("details").open = true;
  const typed = a.field("dry_base");
  typed.focus();
  typed.value = "1.5";
  a.win.applyConvMeta(a.conv(), { params: { ...a.conv().params, dry_multiplier: "0.5" } });
  a.win.smp().config(config());
  assert.equal(a.doc.activeElement, typed);
  assert.equal(typed.value, "1.5");
  assert.equal(a.field("dry_multiplier").value, "0.5");
  assert.equal(a.row("dry").querySelector("details").open, true);
});

test("a request in a chat that is not on screen takes that chat's samplers", async () => {
  const a = boot({ xtc_probability: 0.3 });
  await a.plus();
  const first = a.conv();
  a.pick("DRY");
  a.type(a.field("dry_multiplier"), "0.6");
  a.row("xtc").querySelector("button").click();
  const own = plain(a.win.chatParams().samplers);
  assert.deepEqual(own, { ...DRY, dry_multiplier: 0.6, xtc_probability: 0 });
  await a.plus();
  a.pick("Mirostat");
  const second = plain(a.win.chatParams().samplers);
  assert.equal(second.mirostat, 2);
  assert.deepEqual(plain(a.win.chatParams(first).samplers), own);
  assert.deepEqual(plain(a.win.chatParams().samplers), second, "the chat on screen keeps its own");
  assert.equal(a.row("dry"), null);
});

test("a persona keeps the samplers and brings them back", async () => {
  const a = boot();
  await a.plus();
  a.pick("DRY");
  let put;
  a.win.promptText = async () => "calm";
  const before = a.win.fetch;
  a.win.fetch = async (url, opts = {}) => {
    if (opts.method === "PUT" && String(url).startsWith("/api/prompts/")) put = JSON.parse(opts.body);
    return before(url, opts);
  };
  await a.doc.getElementById("persona-save").onclick();
  assert.equal(put.params.dry_multiplier, "0.8");
  await a.plus();
  a.win.__params = put.params;
  runScript(a.win, 'personaCache = [{ name: "calm", system: "", params: window.__params }]; applyPersona("calm");');
  assert.deepEqual(plain(a.win.chatParams().samplers), DRY);
  runScript(a.win, 'personaCache = [{ name: "bare", system: "", params: {} }]; applyPersona("bare");');
  assert.equal(a.row("dry"), null);
});

test("the row says whether the last reply used it, and why not", async () => {
  const a = boot();
  const first = await a.plus();
  a.pick("DRY");
  a.pick("XTC");
  await a.send(reported({ used: ["dry", "typical"], skipped: { xtc: "temperature" } }));
  assert.match(a.row("dry").textContent, /Used in the last reply\./);
  assert.match(a.row("xtc").textContent, /Not used in the last reply: temperature is 0/);
  assert.match(a.box.textContent, /Also used in the last reply: Typical-p\./);
  await a.plus();
  assert.doesNotMatch(a.box.textContent, /last reply/);
  a.open(first);
  assert.match(a.row("dry").textContent, /Used in the last reply\./);
});

for (const [reason, text] of [["mirostat", /together with Mirostat/], ["model", /this model/],
  ["runtime", /Settings > System > Updates > Inference runtime/], ["coding", /not used for code/], ["format", /bound to a format/],
  ["dry_penalty_last_n", /"Looks back \(tokens\)" switches it off/]]) {
  test(`the reason ${reason} is said in words`, async () => {
    const a = boot({ dry_multiplier: 0.8 });
    await a.plus();
    await a.send(reported({ used: [], skipped: { dry: reason } }));
    assert.match(a.row("dry").textContent, text);
  });
}

test("a finished reply without a report says the other LocaLM is too old", async () => {
  const a = boot();
  await a.plus();
  a.pick("DRY");
  await a.send([said, stop]);
  assert.match(a.row("dry").textContent, /too old/);
  await a.send([said]);
  assert.doesNotMatch(a.row("dry").textContent, /too old/, "a cut reply says nothing about it");
});

test("DRY says what the repeat penalty does, except at 1.0", async () => {
  const a = boot();
  await a.plus();
  a.pick("DRY");
  assert.match(a.row("dry").textContent, /repeat penalty of 1\.1 already/);
  a.type(a.doc.getElementById("p-repeat-penalty"), "1");
  assert.doesNotMatch(a.row("dry").textContent, /already stops/);
});

test("Mirostat and a sampler it replaces cannot be chosen together", async () => {
  const a = boot();
  await a.plus();
  a.pick("XTC");
  a.box.querySelector(".smp-open").click();
  const of = (text) => [...a.box.querySelectorAll(".smp-pick")].find((b) => b.textContent.includes(text));
  assert.equal(of("Mirostat 2").disabled, true);
  assert.match(of("Mirostat 2").textContent, /together with Less predictable wording/);
  assert.equal(of("DRY").disabled, false);
});

test("a saved sampler gives way to one of the chat, and the request never carries both", async () => {
  const a = boot({ xtc_probability: 0.5 });
  await a.plus();
  a.pick("Mirostat 2");
  assert.match(a.row("xtc").textContent, /Not used: not possible together with Mirostat/);
  assert.equal(a.field("xtc_probability").disabled, true);
  a.row("mirostat").querySelector(".smp-x").click();
  assert.equal(a.field("xtc_probability").disabled, false);

  const b = boot({ mirostat: 2 });
  await b.plus();
  b.pick("XTC");
  assert.match(b.row("mirostat").textContent, /Not used: not possible together with Less predictable/);
  assert.equal(b.field("mirostat").disabled, true);

  const both = boot();
  await both.plus();
  both.win.smp().set({ mirostat: "2", xtc_probability: "0.5" });
  assert.deepEqual(plain(both.win.chatParams().samplers), { mirostat: 2, mirostat_tau: 5, mirostat_eta: 0.1 });
  assert.match(both.row("xtc").textContent, /Not used: not possible together with Mirostat/);
});

test("what a row shows is what the request carries, also for values a chat does not hold", async () => {
  const a = boot({ dry_multiplier: 0.8, dry_penalty_last_n: 99 });
  await a.plus();
  a.win.smp().set({ dry_multiplier: "1" });
  assert.equal(a.field("dry_penalty_last_n").value, "99");
  assert.deepEqual(plain(a.win.chatParams().samplers), { ...DRY, dry_multiplier: 1, dry_penalty_last_n: 99 });
});

test("reading the settings again leaves the open list and its focus alone", async () => {
  const a = boot();
  await a.plus();
  a.box.querySelector(".smp-open").click();
  const third = a.box.querySelectorAll(".smp-pick")[2];
  third.focus();
  a.win.smp().config(config());
  assert.equal(a.doc.activeElement, third);
  a.win.smp().config(config({ xtc_probability: 0.5 }));
  assert.equal(a.doc.activeElement, a.box.querySelector(".smp-open"));
});

test("0 typed as the main value stays a row that says so; over a saved one it is off here", async () => {
  const a = boot();
  await a.plus();
  a.pick("XTC");
  a.type(a.field("xtc_probability"), "0");
  a.win.smp().config(config());
  assert.match(a.row("xtc").textContent, /Not used: "Chance" switches it off/);
  const b = boot({ xtc_probability: 0.5 });
  await b.plus();
  b.field("xtc_probability").focus();
  b.type(b.field("xtc_probability"), "0");
  assert.match(b.row("xtc").textContent, /off in this chat/);
  await new Promise((r) => setTimeout(r, 1));
  assert.equal(b.doc.activeElement, b.row("xtc").querySelector("button"));
});

test("settings that arrive after the chat open the fold for a sampler switched off in it", async () => {
  const a = boot();
  await a.plus();
  a.win.smp().set({ dry_multiplier: "0" });
  const fold = a.doc.getElementById("p-advanced");
  fold.open = false;
  a.box.hidden = true;
  a.win.smp().config(config({ dry_multiplier: 0.8 }));
  assert.equal(fold.open, true);
  assert.match(fold.querySelector(".adv-fold-count").textContent, /1/);
  fold.open = false;
  a.win.smp().config(config({ dry_multiplier: 0.8 }));
  assert.equal(fold.open, false, "a fold the person closed stays closed");
});

test("every button of a row names its sampler", async () => {
  const a = boot({ dry_multiplier: 0.8, xtc_probability: 0.5 });
  await a.plus();
  const names = () => ["dry", "xtc"].map((id) => a.row(id).querySelector("button").getAttribute("aria-label"));
  assert.deepEqual(names(), ["Turn off in this chat: Stop repeated phrases (DRY)",
                             "Turn off in this chat: Less predictable wording (XTC)"]);
  a.row("dry").querySelector("button").click();
  a.row("xtc").querySelector("button").click();
  assert.deepEqual(names(), ["Use again: Stop repeated phrases (DRY)", "Use again: Less predictable wording (XTC)"]);
});

test("a grammar in the drawer says at once that saved samplers do not count", async () => {
  const a = boot({ dry_multiplier: 0.8 });
  await a.plus();
  a.pick("XTC");
  a.type(a.doc.getElementById("p-grammar"), 'root ::= "a"');
  assert.match(a.row("dry").textContent, /bound to a format/);
  assert.doesNotMatch(a.row("xtc").textContent, /bound to a format/);
  a.type(a.doc.getElementById("p-grammar"), "");
  assert.doesNotMatch(a.row("dry").textContent, /bound to a format/);
});

test("a server without samplers shows no button", () => {
  const a = boot();
  assert.equal(a.box.hidden, false);
  a.win.smp().config({});
  assert.equal(a.box.hidden, true);
});

async function settings(saved) {
  const cfg = config(saved);
  const patches = [];
  const fields = Object.keys(START).map((key) => ({ key, widget: "hidden", label: key, help: "",
    group: "Chat", owner: "core", default: cfg[key] }));
  const { window: win } = loadAppWithPages({ fetchImpl: async (url, opts = {}) => {
    let body = { models: [], active: "", conversations: [], plugins: [] };
    if (url === "/v1/config/schema") body = { fields };
    else if (url === "/v1/config") {
      if (opts.method === "PATCH") {
        patches.push(JSON.parse(opts.body));
        Object.assign(cfg, patches.at(-1));
      }
      body = cfg;
    }
    return { ok: true, status: 200, headers: { get: () => null }, json: async () => plain(body), text: async () => "" };
  } });
  const settle = async () => { for (let i = 0; i < 20; i++) await new Promise((r) => setTimeout(r, 0)); };
  await settle();
  runScript(win, "refreshSettingsPage();");
  await settle();
  const panel = () => win.document.getElementById("settings-sec-samplers");
  const pick = (text) => {
    panel().querySelector(".smp-open").click();
    [...panel().querySelectorAll(".smp-pick")].find((b) => b.textContent.includes(text)).click();
  };
  const save = async () => { panel().querySelector(".settings-save").click(); await settle(); };
  return { win, panel, pick, save, patches, settle };
}

test("Settings saves an added sampler, and x saves it as off", async () => {
  const s = await settings({});
  assert.equal(s.panel().querySelectorAll(".smp-row").length, 0);
  assert.equal(s.win.settingsDirty(), false);
  s.pick("DRY");
  assert.equal(s.win.settingsDirty(), true);
  await s.save();
  assert.deepEqual(s.patches, [{ dry_multiplier: 0.8 }]);
  assert.ok(s.panel().querySelector('[data-sampler="dry"]'));
  s.panel().querySelector(".smp-x").click();
  await s.save();
  assert.deepEqual(s.patches.at(-1), { dry_multiplier: 0 });
  s.pick("Min-p");
  await s.save();
  assert.deepEqual(s.patches.at(-1), { min_p: 0.05 });
  s.panel().querySelector(".smp-x").click();
  await s.save();
  assert.deepEqual(s.patches.at(-1), { min_p: null });
});

test("an unsaved sampler in Settings survives a redraw and can be discarded", async () => {
  const s = await settings({ xtc_probability: 0.5 });
  s.pick("DRY");
  runScript(s.win, "refreshSettingsPage();");
  await s.settle();
  assert.ok(s.panel().querySelector('[data-sampler="dry"]'));
  assert.equal(s.win.settingsDirty(), true);
  s.win.discardSettingsEdits();
  assert.equal(s.panel().querySelector('[data-sampler="dry"]'), null);
  assert.ok(s.panel().querySelector('[data-sampler="xtc"]'));
  assert.equal(s.win.settingsDirty(), false);
});

test("the search of Settings finds the panel by the name of a sampler", async () => {
  const s = await settings({});
  const box = s.win.document.getElementById("settings-filter");
  for (const [query, shown] of [["DRY", true], ["mirostat", true], ["min-p", true], ["zzz", false]]) {
    box.value = query;
    box.dispatchEvent(new s.win.Event("input", { bubbles: true }));
    await new Promise((r) => setTimeout(r, 250));
    assert.equal(s.panel().classList.contains("active"), shown, query);
  }
});

test("a saved pair that cannot run together is shown with the reason", async () => {
  const s = await settings({ xtc_probability: 0.5, mirostat: 2 });
  assert.match(s.panel().querySelector('[data-sampler="xtc"]').textContent, /together with Mirostat/);
});
