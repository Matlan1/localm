// SPDX-License-Identifier: AGPL-3.0-or-later
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

// "Model at start" and "Thinking" on the Settings page: the choices in words, the installed
// chat models by name, and what is saved.

const START = { key: "start_model", widget: "text", label: "Model at start", group: "Engine",
  owner: "core", help: "The model LocaLM loads when it starts.", shipped_default: null };
const THINKING = { key: "thinking", widget: "select", label: "Thinking", group: "Chat", owner: "chat",
  help: "x", options: ["auto", "on", "off"], shipped_default: "auto" };

async function drain(times = 30) {
  for (let i = 0; i < times; i++) await new Promise((r) => setTimeout(r, 0));
}

async function page({ start = null, last = null, problem = "", missing = "", thinking = "auto", models = ["alpha", "first", "none"], modelsStatus = 200 } = {}) {
  const server = { start_model: start, thinking };
  const patches = [];
  const json = (data, status = 200) => ({
    ok: status < 400, status, statusText: "", json: async () => data, text: async () => "" });
  const { window: win } = loadAppWithPages({ fetchImpl: async (url, opts = {}) => {
    if (url === "/v1/config/schema") {
      return json({ fields: [{ ...START, default: server.start_model,
        problem: server.start_model === start ? problem : "" }, { ...THINKING, default: server.thinking },
        ...[["settings_view", "basic"], ["settings_custom", []], ["settings_help", "short"], ["last_model", last]].map(([key, value]) => (
          { key, widget: "hidden", label: key, help: "", group: "General", owner: "core", default: value }))] });
    }
    if (url === "/v1/config" && opts.method === "PATCH") {
      const sent = JSON.parse(opts.body);
      patches.push(sent);
      Object.assign(server, sent);
      return json({});
    }
    if (url === "/api/models?type=llm") return json({ models: models.map((name) => ({ name, missing: name === missing })) }, modelsStatus);
    if (url === "/api/capabilities") return json({ plugins: [], core: null, fs_access: "host" });
    return json({ models: [], active: "", conversations: [], plugins: [] });
  } });
  await drain(12);
  runScript(win, "refreshSettingsPage();");
  await drain();
  const row = (key) => win.document.querySelector(`[data-field-key="${key}"]`);
  const pick = (key) => row(key).querySelector("select");
  const choose = async (key, text) => {
    const at = [...pick(key).options].findIndex((o) => o.textContent === text);
    assert.ok(at >= 0, `${key} offers ${text}`);
    pick(key).selectedIndex = at;
    pick(key).dispatchEvent(new win.Event("change", { bubbles: true }));
    row(key).closest(".settings-section").querySelector(".settings-section-save").click();
    await drain();
  };
  return { win, row, pick, choose, patches, says: (key) => pick(key).selectedOptions[0].textContent,
    texts: (key) => [...pick(key).options].map((o) => o.textContent) };
}

test("Model at start offers none, the last one, and every chat model by its own name", async () => {
  const p = await page();
  assert.deepEqual(p.texts("start_model"),
    ["None, I pick one myself", "The last one loaded", "alpha", "first", "none"]);
  assert.equal(p.says("start_model"), "None, I pick one myself", "nothing chosen is none");
  assert.equal(p.win.settingsDirty(), false);
  assert.equal(p.row("start_model").classList.contains("view-hidden"), false, "it is in Basic");

  await p.choose("start_model", "alpha");
  await p.choose("start_model", "none");
  await p.choose("start_model", "The last one loaded");
  await p.choose("start_model", "None, I pick one myself");
  assert.deepEqual(p.patches.map((sent) => sent.start_model), ["alpha", "none", ":last", ":none"]);
  assert.equal(p.says("start_model"), "None, I pick one myself");
  assert.equal(p.win.settingsDirty(), false);
});

test("the last one loaded is named, with why it cannot load", async () => {
  const fine = await page({ start: ":last", last: "alpha" });
  assert.equal(fine.says("start_model"), "The last one loaded: alpha");
  assert.equal(fine.row("start_model").querySelector(".start-model-problem"), null);
  assert.equal(fine.texts("start_model").filter((text) => text.includes("alpha")).length, 2, "it is in the list as well");
  const gone = await page({ start: ":last", last: "beta", problem: "file" });
  assert.equal(gone.says("start_model"), "The last one loaded: beta (file not found)");
  assert.equal(gone.row("start_model").querySelector(".start-model-problem").textContent, "LocaLM starts without a model.");
  const none = await page({ start: ":last" });
  assert.equal(none.says("start_model"), "The last one loaded", "none was loaded yet");
  assert.equal(none.win.settingsDirty(), false);
});

test("a start model that is gone, or a list that cannot be read, keeps the choice", async () => {
  for (const extra of [{}, { modelsStatus: 403 }]) {
    const p = await page({ start: "beta", ...extra });
    assert.equal(p.says("start_model"), "beta");
    assert.equal(p.win.settingsDirty(), false);
  }
});

test("a start model that cannot load says why, and what the start does, until another is picked", async () => {
  const words = { removed: "beta (no longer in LocaLM)", file: "beta (file not found)", kind: "beta (cannot chat)" };
  for (const [problem, text] of Object.entries(words)) {
    const p = await page({ start: "beta", problem });
    const line = () => p.row("start_model").querySelector(".start-model-problem");
    assert.equal(p.says("start_model"), text);
    assert.deepEqual(p.texts("start_model").slice(2), [text, "alpha", "first", "none"]);
    assert.equal(line().textContent, "LocaLM starts without a model.");
    assert.equal(p.win.settingsDirty(), false);
    for (const [at, hidden] of [[3, true], [2, false]]) {
      p.pick("start_model").selectedIndex = at;
      p.pick("start_model").dispatchEvent(new p.win.Event("change", { bubbles: true }));
      assert.equal(line().hidden, hidden);
    }
    await p.choose("start_model", "alpha");
    assert.deepEqual(p.patches, [{ start_model: "alpha" }]);
    assert.ok(!line() || line().hidden);
  }
  const other = await page({ start: "alpha", missing: "first" });
  assert.deepEqual(other.texts("start_model").slice(2), ["alpha", "first (file not found)", "none"]);
  const fine = await page({ start: "alpha" });
  assert.equal(fine.row("start_model").querySelector(".start-model-problem"), null);
});

test("Thinking is a choice in words", async () => {
  const p = await page();
  assert.deepEqual(p.texts("thinking"), ["As each model does by itself", "On", "Off"]);
  assert.equal(p.row("thinking").classList.contains("view-hidden"), false, "it is in Basic");
  await p.choose("thinking", "Off");
  await p.choose("thinking", "As each model does by itself");
  assert.deepEqual(p.patches, [{ thinking: "off" }, { thinking: "auto" }]);
});

test("a text that is as short as it gets has no More, a longer one has it", async () => {
  const p = await page();
  assert.equal(p.row("thinking").querySelector(".setting-help-more"), null);
  assert.ok(p.row("start_model").querySelector(".setting-help-more"));
  for (const key of ["start_model", "thinking"]) {
    assert.equal(p.pick(key).classList.contains("auto-detected"), false, "drawn like the other choices of Basic");
  }
});
