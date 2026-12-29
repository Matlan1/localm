// SPDX-License-Identifier: AGPL-3.0-or-later
// Every sentence of the sign-in screen follows the language, also when the screen was shown
// before the language file arrived.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { loadApp } from "./harness.mjs";

const STATIC = new URL("../localm/plugins/gui/static/", import.meta.url);
const german = JSON.parse(readFileSync(new URL("i18n/de.json", STATIC), "utf8"));
const reply = (status, body = {}, headers = {}) => ({
  ok: status >= 200 && status < 300, status, json: async () => body, text: async () => "",
  headers: { get: (k) => headers[k] ?? null },
});
async function until(fn, timeout = 15000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) { if (fn()) return true; await new Promise((r) => setTimeout(r, 15)); }
  return false;
}

for (const [name, key, boot] of [
  ["without an API key, from another computer", "keygate.otherComputer",
    { answer: () => reply(403), url: "https://llm.example.internal/", door: {} }],
  ["with settings that cannot be read", "keygate.configUnreadable",
    { answer: () => reply(401, {}, { "X-Localm-Config-Unreadable": "1" }) }],
  ["with an API key", "keygate.required", { answer: () => reply(401) }],
]) {
  test(`the sign-in screen ${name} is in the chosen language`, async () => {
    const { window } = loadApp({ url: boot.url, door: boot.door, fetchImpl: async (url) =>
      (String(url).startsWith("/i18n/") ? reply(200, german) : boot.answer()) });
    assert.ok(await until(() => window.__localmLocked === true));
    const said = () => window.document.getElementById("key-gate-msg").textContent;
    assert.equal(said(), window.eval("I18N_EN")[key]);
    await window.applyLanguage("de");
    assert.equal(said(), german[key]);
  });
}

for (const key of ["keygate.sessionEnded", "models.keyRequired", "keygate.keyCreated"]) {
  test(`the sentence ${key} follows the language too`, async () => {
    const { window } = loadApp({ fetchImpl: async (url) =>
      (String(url).startsWith("/i18n/") ? reply(200, german) : reply(200, { models: [], active: "" })) });
    window.showKeyGate(key);
    await window.applyLanguage("de");
    assert.equal(window.document.getElementById("key-gate-msg").textContent, german[key]);
  });
}

test("every caller gives the sign-in screen a sentence of the catalog", () => {
  const { window } = loadApp({ fetchImpl: async () => reply(200, {}) });
  const given = ["app/init.js", "app/models-sidebar.js", "pages/models.js"].flatMap((file) =>
    [...readFileSync(new URL(file, STATIC), "utf8").matchAll(/(?<!function )\b(?:lockUI|showKeyGate)\(((?:[^()]|\([^()]*\))*)\)/g)]
      .flatMap((m) => [...m[1].matchAll(/"([^"]+)"/g)].map((k) => k[1])));
  assert.ok(given.length >= 7, given.join());
  for (const key of given) assert.ok(window.eval("I18N_EN")[key], key);
});

test("the hidden label of the model search stays inside its row", () => {
  const css = readFileSync(new URL("style.css", STATIC), "utf8");
  const rule = (name) => css.slice(css.indexOf(`\n${name} {`)).split("}")[0];
  assert.match(rule(".models-search-label"), /position: absolute/);
  assert.match(rule(".models-search-row"), /position: relative/);
});
