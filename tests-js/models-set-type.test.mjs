// SPDX-License-Identifier: AGPL-3.0-or-later
// The Models page one-click set-type control. Every row, including a
// type='unknown' model that has no other actionable controls, gets a type
// <select>; changing it POSTs the chosen type to /api/models/type.
//
// Both fixtures hold one 'unknown' model, a type with no tab of its own, so it
// sits on the Other tab; each test navigates there first.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { loadAppWithPages, runScript } from "./harness.mjs";

function makeFetch(models, calls) {
  return async (url, opts = {}) => {
    const u = String(url);
    if (u.startsWith("/api/models/type")) {
      const body = opts.body ? JSON.parse(opts.body) : {};
      calls.push({ url: u, body });
      return {
        ok: true, status: 200,
        json: async () => ({ status: "typed", model: body.model, model_type: body.model_type }),
        text: async () => "",
      };
    }
    if (u === "/api/models" || u.startsWith("/api/models?")) {
      return {
        ok: true, status: 200,
        json: async () => ({ models, active: models.find((m) => m.active)?.name || null }),
      };
    }
    return { ok: true, status: 200, json: async () => ({}), text: async () => "" };
  };
}

test("models-set-type: an unknown-type row shows a type control preset to 'unknown'", async () => {
  const models = [
    { name: "mystery", active: false, loaded: false, model_type: "unknown", size_bytes: 100 },
  ];
  const { window } = loadAppWithPages({ fetchImpl: makeFetch(models, []) });
  await window.refreshModelsPage();
  await new Promise((r) => setTimeout(r, 0));
  window.document.querySelector('#models-tab-nav .tab-btn[data-type="other"]').click();
  await new Promise((r) => setTimeout(r, 0));

  const row = window.document.querySelector("#models-table tbody tr");
  assert.ok(row, "the unknown model renders a row");
  const sel = row.querySelector("select");
  assert.ok(sel, "the unknown row exposes a set-type <select> (it has no other controls)");
  assert.equal(sel.value, "unknown", "the control reflects the model's current type");
  const opts = [...sel.querySelectorAll("option")].map((o) => o.value);
  assert.ok(opts.includes("llm") && opts.includes("unknown"),
    "the control offers the real model types");
});

test("models-set-type: changing the control POSTs the chosen type once", async () => {
  const calls = [];
  const models = [
    { name: "mystery", active: false, loaded: false, model_type: "unknown", size_bytes: 100 },
  ];
  const { window } = loadAppWithPages({ fetchImpl: makeFetch(models, calls) });
  await window.refreshModelsPage();
  await new Promise((r) => setTimeout(r, 0));
  window.document.querySelector('#models-tab-nav .tab-btn[data-type="other"]').click();
  await new Promise((r) => setTimeout(r, 0));

  const sel = window.document.querySelector("#models-table tbody tr select");
  sel.value = "llm";
  sel.dispatchEvent(new window.Event("change"));
  await new Promise((r) => setTimeout(r, 0));

  assert.equal(calls.length, 1, "changing the type posted exactly once");
  assert.equal(calls[0].url.replace(/\?.*/, ""), "/api/models/type");
  assert.deepEqual(calls[0].body, { model: "mystery", model_type: "llm" },
    "the control posts the model name and the chosen type");
});

test("models-set-type: a type is shown by its name in the language of the page and sent as the registry writes it", async () => {
  const de = JSON.parse(readFileSync(new URL("../localm/plugins/gui/static/i18n/de.json", import.meta.url), "utf8"));
  const calls = [];
  const models = [
    { name: "flux", active: false, loaded: false, model_type: "diffusion-unet", size_bytes: 100 },
  ];
  const rest = makeFetch(models, calls);
  const { window } = loadAppWithPages({ fetchImpl: async (url, opts) => (String(url).includes("/i18n/de.json")
    ? { ok: true, status: 200, json: async () => de, text: async () => JSON.stringify(de) } : rest(url, opts)) });
  const tick = () => new Promise((r) => setTimeout(r, 0));
  await window.refreshModelsPage();
  await tick();
  const select = () => window.document.querySelector("#models-table tbody tr select");
  const shown = () => Object.fromEntries([...select().options].map((o) => [o.value, o.textContent]));
  assert.equal(shown()["diffusion-unet"], "Image, video and music");
  runScript(window, 'window.__p = applyLanguage("de");');
  await window.__p;
  await window.refreshModelsPage();
  await tick();
  const names = shown();
  assert.equal(select().value, "diffusion-unet");
  assert.equal(names["diffusion-unet"], de["models.tab.diffusionUnet"], "the column uses the name of the tab");
  assert.equal(names["text-encoder"], "Text-Encoder");
  assert.equal(names.unknown, "Unbekannt");
  for (const [type, name] of Object.entries(names)) {
    const key = "models.type." + type.replace(/-([a-z])/g, (_, c) => c.toUpperCase());
    assert.equal(name, de[key], `${type} has a name of its own`);
  }

  select().value = "text-encoder";
  select().dispatchEvent(new window.Event("change"));
  await tick();
  assert.deepEqual(calls[0].body, { model: "flux", model_type: "text-encoder" });
  assert.equal(window.document.getElementById("toast").textContent, "„flux“ ist jetzt vom Typ Text-Encoder");
});
