// SPDX-License-Identifier: AGPL-3.0-or-later
// Every place a person picks a model shows the scan problem of a model in
// brackets before its name and, when the pick is made, the warning the load
// would print where it stays until it is dismissed or a model without a warning
// is picked: in the notice under the sidebar dropdown for a pick there, and in a
// notice right after the control for a pick on a page (the Coder setup and
// session controls, the Knowledge embedding picker, the chat pin, the Models
// page Use button), so a collapsed or off-screen sidebar hides nothing.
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
const after = (el) => {
  const next = el.nextElementSibling;
  return next && next.classList.contains("scan-pick-warn-local") && !next.hidden
    ? next.querySelector(".scan-pick-warn-text").textContent : null;
};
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
  assert.equal(after(sel), WARNING, "the notice follows the select the pick was made on");
  assert.ok(notice(w).hidden, "the sidebar notice is not the one used");
  pick(w, sel, "fine");
  assert.equal(after(sel), null);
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
  assert.equal(after(sel), WARNING);
  assert.ok(notice(w).hidden);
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
  assert.equal(after(sel), WARNING);
  assert.ok(notice(w).hidden);
});

test("the chat pin to a problem model shows the warning", () => {
  const { window: w } = loadApp();
  runScript(w, `modelCache.models = ${JSON.stringify([BAD])}; modelCache.active = "bad";`);
  w.setConversationPin(true);
  assert.equal(w.currentConv().pinnedModel, "bad");
  const row = w.document.getElementById("p-pin-model").closest(".check-row");
  assert.equal(after(row), WARNING, "the notice follows the pin toggle, where the pin is made");
  assert.ok(notice(w).hidden);
  w.setConversationPin(false);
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

test("a notice beside a control is dismissed on its own and the sidebar one is left alone", () => {
  const { window: w } = loadApp();
  runScript(w, `modelCache.models = ${JSON.stringify([BAD, FINE])};`);
  const anchor = w.document.createElement("select");
  w.document.body.appendChild(anchor);
  w.warnOnModelPick("bad");
  w.warnOnModelPick("bad", null, anchor);
  w.warnOnModelPick("bad", null, anchor);
  assert.equal(w.document.querySelectorAll(".scan-pick-warn-local").length, 1, "one notice per control, not stacked");
  assert.equal(after(anchor), WARNING);
  assert.equal(shown(w), WARNING, "the sidebar notice keeps its own pick");
  anchor.nextElementSibling.querySelector(".scan-pick-warn-close").click();
  assert.equal(after(anchor), null);
  assert.equal(shown(w), WARNING);
});

test("a model switch started from a page shows the warning beside the control it was started on", async () => {
  const { window: w } = loadApp({
    fetchImpl: async (url) => ok(String(url).startsWith("/api/models/load") ? { status: "loaded", model: "bad" } : {}),
  });
  runScript(w, `modelCache.models = ${JSON.stringify([BAD, FINE])};`);
  const anchor = w.document.createElement("div");
  w.document.body.appendChild(anchor);
  await w.switchModel("bad", { anchor });
  assert.equal(after(anchor), WARNING);
  assert.ok(notice(w).hidden);
  const models = readFileSync(join(STATIC, "pages", "models.js"), "utf-8");
  assert.match(models, /switchModel\(m\.name, \{ anchor: \$\("models-tab-nav"\) \}\)/, "the Models page Use button passes its own anchor");
});

const PEER = { instance_id: "peer-1", host: "127.0.0.1", port: 9555, scheme: "http", model: "bad", requires_key: false };
const LIST = (u) => (u.startsWith("/api/models?") ? ok({ models: [BAD, FINE], active: "" }) : null);

test("a model that is routed to a peer shows no warning of the local model of that name", async () => {
  const { window: w } = loadApp({
    fetchImpl: async (url) => {
      const u = String(url);
      if (LIST(u)) return LIST(u);
      if (u === "/v1/models/bad/peer-offer") return ok({ available: true, peer: PEER });
      if (u === "/v1/models/bad/peer-route") return ok({ status: "routed", model: "bad", peer: PEER });
      return ok({});
    },
  });
  runScript(w, `modelCache.models = ${JSON.stringify([BAD, FINE])};`);
  w.warnOnModelPick("bad");
  assert.equal(shown(w), WARNING, "a warning of an earlier pick is showing");
  const pending = w.switchModel("bad");
  await settle();
  const choice = [...w.document.querySelectorAll("#modal button")].find((b) => b.textContent === "Use it");
  assert.ok(choice, "the peer dialog is open: " + [...w.document.querySelectorAll("#modal button")].map((b) => b.textContent).join(" | "));
  assert.ok(notice(w).hidden === false, "nothing is cleared while the dialog is open");
  choice.click();
  await pending;
  await settle();
  assert.ok(notice(w).hidden, "routed to the peer: the local model's warning is gone");
});

test("declining the peer dialog loads nothing and shows no warning", async () => {
  const { window: w } = loadApp({
    fetchImpl: async (url) => {
      const u = String(url);
      if (u === "/v1/models/bad/peer-offer") return ok({ available: true, peer: PEER });
      return ok({});
    },
  });
  runScript(w, `modelCache.models = ${JSON.stringify([BAD, FINE])};`);
  const pending = w.switchModel("bad");
  await settle();
  w.document.getElementById("modal-close").click();
  const res = await pending;
  assert.equal(res.status, "cancelled");
  assert.ok(notice(w).hidden, "a declined switch leaves no warning");
});

test("the local choice in the peer dialog shows the warning of the local model", async () => {
  const { window: w } = loadApp({
    fetchImpl: async (url) => {
      const u = String(url);
      if (LIST(u)) return LIST(u);
      if (u === "/v1/models/bad/peer-offer") return ok({ available: true, peer: PEER });
      if (u.startsWith("/api/models/load")) return ok({ status: "loaded", model: "bad" });
      return ok({});
    },
  });
  runScript(w, `modelCache.models = ${JSON.stringify([BAD, FINE])};`);
  const pending = w.switchModel("bad");
  await settle();
  assert.ok(notice(w).hidden, "not before the choice is made");
  const local = [...w.document.querySelectorAll("#modal button")].find((b) => b.textContent === "Load here instead");
  assert.ok(local, [...w.document.querySelectorAll("#modal button")].map((b) => b.textContent).join(" | "));
  local.click();
  await pending;
  assert.equal(shown(w), WARNING);
});

const NOTE_EN = JSON.parse(readFileSync(join(STATIC, "app", "remedies.js"), "utf-8")
  .match(/"models\.bundledCodeNote", "says": \[\s*("(?:[^"\\]|\\.)*")/)[1]) + ".";
const DE = JSON.parse(readFileSync(join(STATIC, "i18n", "de.json"), "utf-8"));

test("a notice that is showing is written again in the new language", async () => {
  const flagged = { name: "bad", scan_problem: "unreadable", load_warning: `loading model bad: ${NOTE_EN} (end)`, active: false };
  const { window: w } = loadApp({
    fetchImpl: async (url) => String(url).includes("/i18n/de.json")
      ? { ok: true, status: 200, json: async () => DE }
      : ok({}),
  });
  runScript(w, `modelCache.models = ${JSON.stringify([flagged])};`);
  const anchor = w.document.createElement("select");
  w.document.body.appendChild(anchor);
  w.warnOnModelPick("bad");
  w.warnOnModelPick("bad", null, anchor);
  const closeOf = (box) => box.querySelector(".scan-pick-warn-close");
  assert.equal(closeOf(notice(w)).title, "Dismiss");
  assert.ok(shown(w).includes(NOTE_EN.slice(0, 40)));
  runScript(w, 'window.__p = applyLanguage("de");');
  assert.equal(await w.__p, true);
  for (const box of [notice(w), anchor.nextElementSibling]) {
    assert.equal(closeOf(box).title, "Schlie\u00dfen", "the dismiss button follows the language");
    assert.equal(closeOf(box).getAttribute("aria-label"), "Schlie\u00dfen");
    assert.ok(box.querySelector(".scan-pick-warn-text").textContent.includes(DE["models.bundledCodeNote"].slice(0, 40)),
      "the warning text follows the language");
  }
  notice(w).querySelector(".scan-pick-warn-close").click();
  runScript(w, 'window.__q = applyLanguage("en");');
  await w.__q;
  assert.ok(notice(w).hidden, "a dismissed notice stays dismissed");
});
