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

const REGISTRY = readFileSync(new URL("../localm/model_manager/registry.py", import.meta.url), "utf8");
const MODEL_TYPES = [...REGISTRY.match(/^MODEL_TYPES = frozenset\(\{([^}]*)\}\)/m)[1].matchAll(/'([^']+)'/g)]
  .map((found) => found[1]);

for (const lang of ["en", "de", "es", "fr"]) {
  test(`models-set-type: ${lang} shows each registry type as its plain name`, async () => {
    const catalog = lang === "en" ? null
      : JSON.parse(readFileSync(new URL(`../localm/plugins/gui/static/i18n/${lang}.json`, import.meta.url), "utf8"));
    const calls = [];
    const models = [
      { name: "flux", active: false, loaded: false, model_type: "diffusion-unet", size_bytes: 100 },
    ];
    const list = makeFetch(models, calls);
    let detailType = null;
    const { window } = loadAppWithPages({ fetchImpl: async (url, opts) => {
      const u = String(url);
      if (catalog && u.includes(`/i18n/${lang}.json`)) {
        return { ok: true, status: 200, json: async () => catalog, text: async () => JSON.stringify(catalog) };
      }
      if (u.startsWith("/v1/models/")) {
        return { ok: true, status: 200, json: async () => ({ aliases: [], model_type: detailType }), text: async () => "" };
      }
      return list(url, opts);
    } });
    const tick = () => new Promise((r) => setTimeout(r, 0));
    if (catalog) {
      runScript(window, `window.__p = applyLanguage("${lang}");`);
      await window.__p;
      assert.equal(window.document.querySelector('[data-i18n="models.table.title"]').textContent,
        catalog["models.table.title"], `the page is in ${lang}`);
    }
    await window.refreshModelsPage();
    await tick();
    const select = () => window.document.querySelector("#models-table tbody tr select");
    const names = [...select().options].map((o) => [o.value, o.textContent]);
    assert.deepEqual(names.map(([value]) => value).sort(), [...MODEL_TYPES].sort());
    for (const [value, name] of names) assert.equal(name, value, `the drop-down names ${value}`);

    const tabbed = window.typesWithOwnTab();
    for (const type of MODEL_TYPES) {
      if (!tabbed.has(type)) assert.equal(window.typeLabel(type), type, `the group heading names ${type}`);
      detailType = type;
      await window.showModelDetail("flux");
      await tick();
      assert.equal(window.document.querySelector("#modal-body .type-badge").textContent, type, `the details name ${type}`);
    }

    select().value = "text-encoder";
    select().dispatchEvent(new window.Event("change"));
    await tick();
    assert.deepEqual(calls[0].body, { model: "flux", model_type: "text-encoder" });
    assert.match(window.document.getElementById("toast").textContent, / text-encoder$/);
  });
}
