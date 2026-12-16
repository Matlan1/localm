// SPDX-License-Identifier: AGPL-3.0-or-later
// Every place a person picks a model shows the scan problem of a model in
// brackets before its name and, when the pick is made, the warning the load
// would print in the notice under the sidebar dropdown, where it stays until it
// is dismissed or a model without a warning is picked: the Coder setup and
// session controls, the Knowledge embedding picker, the chat pin and every model
// switch (the Models page Use button goes through switchModel).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { loadApp, loadAppWithPages, runScript } from "./harness.mjs";

const STATIC = join(dirname(fileURLToPath(import.meta.url)), "..", "localm", "plugins", "gui", "static");
const WARNING = "loading model bad although its integrity scan found 1 problem(s): x; details: localm scan bad";
const BAD = { name: "bad", scan_problem: "unsafe-file", load_warning: WARNING, active: false };
const FINE = { name: "fine", active: false };

const settle = async () => { for (let i = 0; i < 10; i++) await new Promise((r) => setTimeout(r, 0)); };
const notice = (w) => w.document.getElementById("model-scan-warn");
const shown = (w) => !notice(w).hidden && notice(w).querySelector(".scan-pick-warn-text").textContent;
const pick = (w, select, value) => {
  select.value = value;
  select.dispatchEvent(new w.Event("change"));
};

function ok(data) { return { ok: true, status: 200, json: async () => data, text: async () => "" }; }

test("the notice shows the warning of a picked model and stays until it is dismissed", () => {
  const { window: w } = loadApp();
  runScript(w, `modelCache.models = ${JSON.stringify([BAD, FINE])};`);
  assert.ok(notice(w), "the sidebar has the notice element");
  assert.ok(notice(w).hidden, "it starts hidden");
  w.warnOnModelPick("bad");
  assert.equal(shown(w), WARNING);
  w.warnOnModelPick("bad");
  assert.equal(notice(w).querySelectorAll(".scan-pick-warn-text").length, 1, "one copy, not stacked");
  assert.equal(notice(w).getAttribute("role"), "alert");
  notice(w).querySelector(".scan-pick-warn-close").click();
  assert.ok(notice(w).hidden, "the close button dismisses it");
});

test("the notice clears when a model without a warning is picked", () => {
  const { window: w } = loadApp();
  runScript(w, `modelCache.models = ${JSON.stringify([BAD, FINE])};`);
  w.warnOnModelPick("bad");
  w.warnOnModelPick("fine");
  assert.ok(notice(w).hidden);
  assert.equal(notice(w).children.length, 0);
});

test("the notice writes the warning as text, never as markup", () => {
  const { window: w } = loadApp();
  const evil = { name: "e", scan_problem: "unreadable", load_warning: "<img src=x onerror=alert(1)> e: scan record unreadable" };
  runScript(w, `modelCache.models = ${JSON.stringify([evil])};`);
  w.warnOnModelPick("e");
  assert.equal(notice(w).querySelector("img"), null);
  assert.match(shown(w), /<img src=x onerror=alert\(1\)>/);
});

test("a model switch shows the warning of the model it loads", async () => {
  const { window: w } = loadApp({
    fetchImpl: async (url) => ok(String(url).startsWith("/api/models/load") ? { status: "loaded", model: "bad" } : {}),
  });
  runScript(w, `modelCache.models = ${JSON.stringify([BAD, FINE])};`);
  await w.switchModel("bad");
  assert.equal(shown(w), WARNING, "the Models page Use button and every other load go through switchModel");
});

test("Coder setup: the model select marks a problem model and picking it shows the warning", () => {
  const { window: w } = loadAppWithPages();
  runScript(w, `modelCache.models = ${JSON.stringify([FINE, BAD])}; modelCache.active = "";`);
  w.populateSetupModels();
  const sel = w.document.getElementById("setup-model");
  const texts = [...sel.options].map((o) => o.textContent);
  assert.ok(texts.includes("[unsafe file] bad"), texts.join(" | "));
  assert.ok(texts.includes("fine"));
  pick(w, sel, "bad");
  assert.equal(shown(w), WARNING);
  pick(w, sel, "fine");
  assert.ok(notice(w).hidden);
});

test("Coder session controls: the model select marks a problem model and picking it shows the warning", () => {
  const { window: w } = loadAppWithPages();
  runScript(w, `
    coder.sessions.set("s1", { info: { id: "s1", cwd: "/p/alpha", model: "fine", total_tokens: 0, turns: 0,
      patch_mode: false, backend_info: { backend: "local" } }, busy: false, feedEl: document.createElement("div") });
    activateSession("s1");
    modelCache.models = ${JSON.stringify([{ ...FINE, active: true }, BAD])};
  `);
  w.openSessionControls();
  const sel = w.document.getElementById("ctl-model");
  const texts = [...sel.options].map((o) => o.textContent);
  assert.ok(texts.includes("[unsafe file] bad"), texts.join(" | "));
  assert.ok(texts.some((t) => /^fine \(/.test(t)), "the active tag is kept: " + texts.join(" | "));
  pick(w, sel, "bad");
  assert.equal(shown(w), WARNING);
});

test("Knowledge: the embedding picker marks a problem model and picking it shows the warning", async () => {
  const bad = { ...BAD, model_type: "embedding" };
  const { window: w } = loadAppWithPages({
    fetchImpl: async (url) => {
      const u = String(url);
      if (u === "/api/models" || u.startsWith("/api/models?")) return ok({ models: [bad, { name: "ok-embed", model_type: "embedding" }], active: null });
      if (u === "/api/rag/embedding") return ok({ status: "ready", model: "bge", dim: 3, internal: ["bge"], error: null });
      return ok({ collections: [] });
    },
  });
  await w.refreshEmbeddingPanel();
  const sel = w.document.getElementById("kb-embed-model");
  const texts = [...sel.options].map((o) => o.textContent);
  assert.ok(texts.some((t) => t.startsWith("[unsafe file] ")), texts.join(" | "));
  assert.ok(texts.some((t) => !t.startsWith("[") && t.includes("ok-embed")));
  pick(w, sel, "bad");
  assert.equal(shown(w), WARNING);
});

test("the chat pin to a problem model shows the warning", () => {
  const { window: w } = loadApp();
  runScript(w, `modelCache.models = ${JSON.stringify([BAD])}; modelCache.active = "bad";`);
  w.setConversationPin(true);
  assert.equal(w.currentConv().pinnedModel, "bad");
  assert.equal(shown(w), WARNING);
});

test("the Jobs plugin gets the picker helpers through its context", () => {
  const src = readFileSync(join(STATIC, "app", "settings-perf.js"), "utf-8");
  const ctx = src.match(/const ctx = \{[^}]*\}/);
  assert.ok(ctx, "the plugin context is built in settings-perf.js");
  assert.match(ctx[0], /modelOptionText/);
  assert.match(ctx[0], /warnOnModelPick/);
});

test("every model pick-list built from /api/models rows uses the shared option text", () => {
  const sources = {
    "app/coder.js": readFileSync(join(STATIC, "app", "coder.js"), "utf-8"),
    "pages/knowledge.js": readFileSync(join(STATIC, "pages", "knowledge.js"), "utf-8"),
    "../../builtin/jobs/static/jobs.js": readFileSync(join(STATIC, "..", "..", "builtin", "jobs", "static", "jobs.js"), "utf-8"),
  };
  for (const [file, text] of Object.entries(sources)) {
    assert.match(text, /modelOptionText|scanProblemPrefix/, `${file} builds its model options with the shared helper`);
    assert.match(text, /warnOnModelPick/, `${file} warns when a model is picked`);
  }
});
