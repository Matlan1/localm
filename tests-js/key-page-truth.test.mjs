// SPDX-License-Identifier: AGPL-3.0-or-later
// The page of a key with some rights: it asks for nothing the key may not have, offers the
// commands the key may use, says of the rest who can allow it, and speaks the language of
// the browser or the one chosen in it. The stand-in server refuses as the real one does.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { loadAppWithPages, runScript } from "./harness.mjs";

const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const DE = JSON.parse(readFileSync(new URL("../localm/plugins/gui/static/i18n/de.json", import.meta.url)));
// The right each route needs that a page start, a language change or a poll may ask for.
const NEEDS = [[/^\/api\/(load-notices|setup-card|gpus|vram-estimate|media\/runtimes)/, "models:read"],
  [/^\/api\/models\/pulls\/interrupted/, "models:write"], [/^\/api\/plugins/, "plugins:read"],
  [/^\/api\/(start-notes|backend|integrity|update\/|instances|uploads|doctor|runtime|comfy)/, "config:read"],
  [/^\/v1\/(config\/schema|media|plugins|comfy)/, "config:read"], [/^\/v1\/keys/, "keys:admin"],
  [/^\/api\/pairing/, "admin"], [/^\/api\/companion/, "config:read"],
  [/^\/api\/(image|imagine)\//, "image"], [/^\/api\/music\//, "music"], [/^\/api\/video\//, "video"],
  [/^\/api\/conversations/, "chat"], [/^\/api\/models(\?|$)/, "chat|models:read"], [/^\/v1\/config$/, "chat|config:read"],
  [/^\/api\/voice\//, "voice"], [/^\/api\/memory/, "memory"], [/^\/api\/rag\//, "rag"]];
const PLUGINS = ["chat", "image", "music", "video", "web", "memory", "voice", "rag"];

async function open(rights, { config = {}, languages = ["en-GB"], stored = {}, answers = true, models = {}, view = "" } = {}) {
  const owner = rights === "owner", has = (r) => owner || r.split("|").some((one) => rights.includes(one));
  const core = () => ({ chat: has("chat"), models: has("models:read"), plugins: has("plugins:read"), settings: has("config:read") });
  const server = { gone: false };
  const refused = [], asked = [];
  const J = (data, status = 200) => ({ ok: status < 400, status, statusText: "", json: async () => data,
    text: async () => "", headers: { get: () => null } });
  const { window } = loadAppWithPages({ fetchImpl: async (url, opts = {}) => {
    const u = String(url), method = opts.method || "GET";
    if (server.gone) throw new TypeError("Failed to fetch");
    asked.push(`${method} ${u}`);
    if (u.startsWith("/i18n/")) return J(u.includes("/de.") ? DE : {});
    const need = method === "PATCH" && u === "/v1/config" ? "config:write" : NEEDS.find(([re]) => re.test(u))?.[1];
    if (need && !has(need)) { refused.push(u); return J({ detail: `Key lacks required scope: ${need}` }, 403); }
    if (u === "/api/session") return J({ authed: true, required: true, csrf: "c", core: core() });
    if (u === "/api/capabilities") {
      if (answers === "never") return new Promise(() => {});
      const late = answers === "late" && asked.filter((a) => a.endsWith("/capabilities")).length < 4;
      return late || !answers ? J({}, 503) : J({ plugins: PLUGINS.filter(has).map((name) => ({ name, active: true, commands: [], builtin: true })),
        core: core(),
        may: { owner, settings: has("config:write"), models: has("models:write"), web: has("web"), keys: has("keys:admin"), plugins: owner },
        update_available: true });
    }
    if (u.startsWith("/api/models")) return J({ models: [], active: "", ...(has("models:read") ? {} : { limited: true }), ...models });
    if (u === "/v1/config") return J({ instance_id: "i", ...config });
    if (u === "/v1/config/schema") return J({ fields: [{ key: "voice_stt_model", widget: "text", label: "Model",
      help: "", group: "Voice", owner: "voice", default: "" }] });
    return J({});
  } });
  Object.defineProperty(window.navigator, "languages", { value: languages });
  for (const [k, v] of Object.entries(stored)) window.localStorage.setItem(k, v);
  if (view) window.showView(view);
  await wait(400);
  // The first request asks whether this browser is signed in at all; a refusal answers that.
  if (refused[0] === "/api/models") refused.shift();
  const $ = (id) => window.document.getElementById(id);
  const type = (text) => { $("chat-input").value = text; $("chat-input").dispatchEvent(new window.Event("input", { bubbles: true })); };
  const menu = () => { type("/"); const all = [...window.document.querySelectorAll("#view-chat .slash-menu .cmd")]
    .map((c) => c.textContent.split(" ")[0]); type(""); return all; };
  const choose = async (list, id) => { $(list).value = id; $(list).onchange(); await wait(200); };
  return { window, server, refused, asked, wait, $, menu, choose, lang: () => window.document.documentElement.lang };
}

for (const rights of [["image"], ["models:read"], ["config:read"], ["rag"], [], ["chat"], ["chat", "models:read"], ["chat", "config:read"], ["chat", "plugins:read", "image"]]) {
  test(`a key with ${rights.join() || "no right"} asks for nothing it may not have, at the start and in another language`, async () => {
    const { window, refused, asked, $, choose, lang } = await open(rights);
    assert.deepEqual(refused, []);
    await choose("key-lang-select", "de");
    assert.equal(lang(), "de");
    assert.deepEqual(refused, []);
    window.document.dispatchEvent(new window.Event("visibilitychange"));
    await window.refreshModels();
    if (rights.includes("image")) window.showView("images");
    if (rights.includes("config:read")) window.showView("settings");
    await wait(100);
    assert.deepEqual(refused, []);
    assert.equal($("key-language").hidden, false);
    assert.equal(asked.some((a) => a.startsWith("PATCH")), false);
  });
}

for (const rights of [["image"], ["chat"]]) {
  test(`the page of a key with ${rights} notices that the server is gone`, async () => {
    const { window, server, $ } = await open(rights);
    const shown = () => !!$("reconnect-overlay") && $("reconnect-overlay").style.display !== "none";
    await window.refreshModels();
    assert.equal(shown(), false);
    server.gone = true;
    await window.refreshModels();
    assert.equal(shown(), true);
  });
}

test("a key that gets the right to chat while its page is open sees chats and models then", async () => {
  const rights = ["image"];
  const { window, refused, asked } = await open(rights);
  const read = () => ["/api/conversations", "/api/models?type=llm", "/v1/config"].map((u) => asked.some((a) => a.startsWith(`GET ${u}`)));
  assert.deepEqual([read(), refused], [[false, false, false], []]);
  rights.push("chat");
  await window.refreshPluginCommands();
  await wait(100);
  assert.deepEqual([read(), refused], [[true, true, true], []]);
});

test("the owner's page asks for all of it and has no second language list", async () => {
  const { asked, $ } = await open("owner");
  for (const route of ["load-notices", "setup-card", "gpus", "vram-estimate", "media/runtimes", "models/pulls/interrupted",
    "start-notes", "backend", "integrity", "update/rollback", "update/old-backup", "update/parts"]) {
    assert.ok(asked.some((a) => a.startsWith(`GET /api/${route}`)), route);
  }
  assert.equal($("key-language").hidden, true);
});

test("only the commands this key may use are offered, and the rest says who can allow it", async () => {
  const none = await open(["chat"]);
  assert.deepEqual(none.menu().filter((c) => /generate|web|memory|remember/.test(c)), []);
  assert.ok(none.menu().includes("/export"));
  assert.ok(!none.$("chat-messages").textContent.includes("/generate-image"));
  for (const typed of ["/generate-image a cat", "/imagine a cat", "/web news", "/remember tea", "/memory"]) {
    const box = none.$("chat-input");
    box.value = "";
    none.window.handleSlashSubmit(typed, none.window.execChatCommand, box);
    assert.match(none.$("toast").textContent, /^This key cannot use \/[a-z-]+\. The owner of this LocaLM can allow it under Settings > Security > /, typed);
    assert.equal(box.value, typed);
  }
  assert.deepEqual(none.asked.filter((a) => a.startsWith("POST") && a !== "POST /api/gui-error"), []);

  const draws = await open(["chat", "image", "memory"]);
  assert.deepEqual(draws.menu().filter((c) => /generate|web|memory|remember/.test(c)), ["/generate-image", "/remember", "/memory"]);
  assert.ok(draws.$("chat-messages").textContent.includes("/generate-image"));
  assert.equal((await open("owner")).menu().length, 15);
});

test("the microphone says that this key cannot dictate, not that it is not installed", async () => {
  const { $, choose } = await open(["chat"]);
  assert.match($("chat-mic").title, /^This key cannot use dictation\./);
  await choose("key-lang-select", "de");
  assert.match($("chat-mic").title, /^Mit diesem Schl\u00fcssel ist das Diktieren nicht m\u00f6glich\./);
});

test("without an answer about the rights everything is offered as before", async () => {
  const { menu, $ } = await open(["chat"], { answers: false });
  assert.equal(menu().length, 15);
  assert.ok(!/This key cannot/.test($("chat-mic").title));
});

test("the language of such a page: chosen here, else the browser's, else the owner's", async () => {
  const start = async (o, rights = ["chat"]) => (await open(rights, o)).lang();
  assert.equal(await start({ languages: ["pt-BR", "de-AT"], config: { language: "fr" } }), "de");
  assert.equal(await start({ languages: ["pt-BR"], config: { language: "de" } }), "de");
  assert.equal(await start({ languages: ["pt-BR"] }), "en");
  assert.equal(await start({ languages: ["de"], stored: { "localm.languageChoice": "en" } }), "en");
  assert.equal(await start({ languages: ["en"], config: { language: "de" } }, "owner"), "de", "the owner's stays the recorded one");
});

test("a key that only reads the settings keeps its choice in this browser, from either list", async () => {
  for (const list of ["lang-select", "key-lang-select"]) {
    const { window, choose, asked, $ } = await open(["chat", "config:read"], { config: { language: "en" } });
    await choose(list, "de");
    assert.equal(window.localStorage.getItem("localm.languageChoice"), "de");
    assert.deepEqual([$("lang-select").value, $("key-lang-select").value], ["de", "de"]);
    assert.equal(asked.some((a) => a.startsWith("PATCH")), false);
    runScript(window, "window.__sync = syncLanguageFromConfig();");
    await window.__sync;
    assert.equal(window.document.documentElement.lang, "de", "still so at the next start");
  }
});

test("while a model loads long, only who reads the settings asks about the engine", async () => {
  for (const [rights, asks] of [[["chat"], false], ["owner", true]]) {
    const models = {}, later = [];
    const { window, asked } = await open(rights, { models });
    models.loading = "a";
    window.setTimeout = (fn, ms) => { if (ms === 15000) later.push(fn); return 1; };
    await window.refreshModels();
    for (const fn of later) await fn();
    assert.equal(asked.some((a) => a.startsWith("GET /api/backend?loading=")), asks);
  }
});

test("rights that come late still bring the language of the key", async () => {
  const { lang, $ } = await open(["chat"], { answers: "late", languages: ["en"], config: { language: "fr" },
    stored: { "localm.languageChoice": "de" } });
  await wait(6500);
  assert.deepEqual([lang(), $("key-lang-select").value], ["de", "de"]);
});

test("without any answer about the rights the page starts its reads all the same", async () => {
  const { asked } = await open("owner", { answers: "never" });
  assert.equal(asked.some((a) => a.startsWith("GET /api/start-notes")), false);
  await wait(2200);
  assert.ok(asked.some((a) => a.startsWith("GET /api/start-notes")));
});

test("an unknown stored choice counts as none, and the help in Settings says where it is kept", async () => {
  const { lang, $ } = await open(["chat", "config:read"], { languages: ["de"], stored: { "localm.languageChoice": "xx" } });
  assert.equal(lang(), "de");
  assert.match($("lang-help").textContent, /^Die Sprache dieser Seite\. Mit diesem Schl/);
  assert.match((await open("owner")).$("lang-help").textContent, /^The language the interface is shown in\./);
});

test("Settings opened with the page asks for nothing before the rights are known", async () => {
  const { refused, window } = await open(["chat", "config:read"], { view: "settings" });
  assert.deepEqual(refused, []);
  assert.match(window.document.querySelector(".voice-setup-status").textContent, /^This key cannot use dictation\./);
  assert.ok((await open("owner", { view: "settings" })).asked.some((a) => a.startsWith("GET /api/vram-estimate")));
});
