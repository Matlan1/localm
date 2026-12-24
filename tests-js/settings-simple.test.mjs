// SPDX-License-Identifier: AGPL-3.0-or-later
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

// The simple forms of the Basic view, driven through the real page: what a choice shows
// must be what the saved settings mean, and what it saves must be what it says.

const SHIPPED = {
  n_ctx: 4096, n_ctx_max: 16384, ctx_auto: true, n_gpu_layers: 99, n_gpu_layers_auto: true,
  mtp_enabled: false, spec_source: null, idle_unload_seconds: 0, model_autoswitch: "image",
  temperature: 0.8, max_tokens: 4096, n_ctx_grow: 4096, repeat_penalty: 1.1,
  models_show_scan_marks: false,
};
const SELECTS = {
  spec_source: ["", "off", "mtp", "ngram", "draft"],
  model_autoswitch: ["off", "image", "ask", "loaded", "auto", "eager"],
};
const GROUPS = { model_autoswitch: "Models", models_show_scan_marks: "Models",
  temperature: "Chat", max_tokens: "Chat", repeat_penalty: "Chat" };
// A setting without a form in the section of each form.
const BESIDE = { switch: ["models_show_scan_marks", true], style: ["repeat_penalty", 1.2],
  length: ["repeat_penalty", 1.2] };

function schema(saved, view, custom) {
  const list = Object.keys(SHIPPED).map((key) => ({
    key, label: key, help: `Help of ${key}.`, group: GROUPS[key] || "Engine", owner: "core",
    widget: SELECTS[key] ? "select" : typeof SHIPPED[key] === "boolean" ? "toggle" : "number",
    options: SELECTS[key], default: saved[key], shipped_default: SHIPPED[key],
  }));
  for (const [key, value] of [["settings_view", view], ["settings_custom", custom], ["settings_help", "full"]]) {
    list.push({ key, widget: "hidden", label: key, help: "", group: "General", owner: "core", default: value });
  }
  return list;
}

async function drain(times = 30) {
  for (let i = 0; i < times; i++) await new Promise((r) => setTimeout(r, 0));
}

/** The Settings page with the values *saved* on top of the shipped ones. */
async function page(saved = {}, { view = "basic", custom = [] } = {}) {
  const server = { ...SHIPPED, ...saved };
  const patches = [];
  const json = (data) => ({ ok: true, status: 200, statusText: "", json: async () => data, text: async () => "" });
  const { window: win } = loadAppWithPages({ fetchImpl: async (url, opts = {}) => {
    if (url === "/v1/config/schema") return json({ fields: schema(server, view, custom) });
    if (url === "/v1/config" && opts.method === "PATCH") {
      const sent = JSON.parse(opts.body);
      if (!("settings_view" in sent)) { patches.push(sent); Object.assign(server, sent); }
      return json({});
    }
    if (url === "/api/capabilities") return json({ plugins: [], core: null, fs_access: "host" });
    return json({ models: [], active: "", conversations: [], plugins: [] });
  } });
  await drain(12);
  runScript(win, "refreshSettingsPage();");
  await drain();
  const doc = win.document;
  const form = (name) => doc.querySelector(`[data-view-item="s:${name}"]`);
  const raw = (key) => doc.querySelector(`[data-view-item="f:${key}"]`);
  const says = (name) => {
    const pick = form(name).querySelector("select");
    return pick.selectedOptions[0].textContent;
  };
  const choose = (name, text) => {
    const pick = form(name).querySelector("select");
    const at = [...pick.options].findIndex((o) => o.textContent === text);
    assert.ok(at >= 0, `${name} offers "${text}"`);
    pick.selectedIndex = at;
    pick.dispatchEvent(new win.Event("change", { bubbles: true }));
  };
  const type = (key, value) => {
    const input = raw(key).querySelector("[data-key]");
    if (input.type === "checkbox") input.checked = value; else input.value = value;
    input.dispatchEvent(new win.Event("change", { bubbles: true }));
  };
  const save = async (name) => {
    form(name).closest(".settings-section").querySelector(".settings-section-save").click();
    await drain();
  };
  const seen = (node) => !node.classList.contains("view-hidden") && !node.classList.contains("filter-hidden");
  const search = (q) => {
    const box = doc.getElementById("settings-filter");
    box.value = q;
    box.dispatchEvent(new win.Event("input", { bubbles: true }));
  };
  const press = (v) => doc.querySelector(`#settings-views [data-view="${v}"]`).click();
  return { win, doc, patches, server, form, raw, says, choose, type, save, seen, search, press,
    dirty: () => win.settingsDirty() };
}

// form, choice, what it saves on a new install
const CHOICES = [
  ["context", "About 32,000 tokens (80 pages)", { n_ctx: 32768 }],
  ["context", "About 64,000 tokens (160 pages)", { n_ctx: 65536 }],
  ["gpu", "Do not use it", { n_gpu_layers: 0 }],
  ["mtp", "On", { mtp_enabled: true }],
  ["idle", "After 5 minutes", { idle_unload_seconds: 300 }],
  ["idle", "After 15 minutes", { idle_unload_seconds: 900 }],
  ["idle", "After 1 hour", { idle_unload_seconds: 3600 }],
  ["switch", "Never", { model_autoswitch: "off" }],
  ["switch", "Ask me first", { model_autoswitch: "ask" }],
  ["switch", "Whenever the model lacks something", { model_autoswitch: "auto" }],
  ["style", "More precise (0.3)", { temperature: 0.3 }],
  ["style", "More creative (1.1)", { temperature: 1.1 }],
  ["length", "Long (about 40 pages)", { max_tokens: 16384 }],
  ["length", "No limit", { max_tokens: 0 }],
];
const FIRST = {
  context: "Automatic", gpu: "Automatic", mtp: "Off", idle: "Never",
  switch: "Only for pictures and sound the model cannot read", style: "Balanced (0.8)",
  length: "Normal (about 10 pages)",
};

test("a new install shows a choice in every form, with nothing to save", async () => {
  const p = await page();
  for (const [name, text] of Object.entries(FIRST)) {
    assert.equal(p.says(name), text);
    assert.equal([...p.form(name).querySelectorAll("option")].some((o) => /As set/.test(o.textContent)), false);
  }
  assert.equal(p.dirty(), false);
});

test("each choice saves exactly what it says, shows it afterwards, and goes back", async () => {
  for (const [name, text, sent] of CHOICES) {
    const p = await page();
    p.choose(name, text);
    assert.equal(p.dirty(), true, `${name}: ${text} is an edit`);
    p.choose(name, FIRST[name]);
    assert.equal(p.dirty(), false, `${name}: back to the first choice is none`);
    p.choose(name, text);
    await p.save(name);
    assert.deepEqual(p.patches, [sent], `${name}: ${text}`);
    assert.equal(p.says(name), text);
    p.choose(name, FIRST[name]);
    await p.save(name);
    for (const key of Object.keys(sent)) assert.equal(p.server[key], SHIPPED[key], `${key} is as shipped again`);
    assert.equal(p.says(name), FIRST[name]);
  }
});

// form, saved values, what it says
const SET_IN_ADVANCED = [
  ["context", { n_ctx: 8192, ctx_auto: false, n_ctx_max: 24576 }, "starts at 8,192, at most 24,576 tokens"],
  ["context", { ctx_auto: false, n_ctx_max: 0 }, "starts at 4,096 tokens, no upper limit"],
  ["context", { n_ctx: 8192 }, "starts at 8,192 tokens"],
  ["context", { n_ctx: 32768, ctx_auto: false }, "starts at 32,768 tokens"],
  ["context", { ctx_auto: null }, "starts at 4,096, at most 16,384 tokens"],
  ["gpu", { n_gpu_layers_auto: null }, "all layers"],
  ["gpu", { n_gpu_layers: 40 }, "40 layers"],
  ["gpu", { n_gpu_layers: 999 }, "all layers"],
  ["gpu", { n_gpu_layers_auto: false }, "all layers"],
  ["mtp", { spec_source: "draft", mtp_enabled: true }, "a smaller model guesses ahead"],
  ["mtp", { spec_source: "ngram" }, "repeats of earlier text are guessed ahead"],
  ["idle", { idle_unload_seconds: 1200 }, "after 1,200 seconds"],
  ["switch", { model_autoswitch: "loaded" }, "only to models that are loaded"],
  ["switch", { model_autoswitch: "eager" }, "also to models whose abilities are unknown"],
  ["style", { temperature: 0.65 }, "0.65"],
  ["length", { max_tokens: 2048 }, "2,048 tokens"],
];

test("a value of Advanced is shown as it is and never saved over", async () => {
  for (const [name, saved, text] of SET_IN_ADVANCED) {
    const p = await page(saved);
    assert.equal(p.says(name), `As set in Advanced: ${text}`);
    assert.equal(p.dirty(), false);

    p.choose(name, FIRST[name]);
    assert.equal(p.dirty(), true);
    p.choose(name, `As set in Advanced: ${text}`);
    assert.equal(p.dirty(), false, `${name}: its own value can be chosen again`);

    const [key, value] = BESIDE[name] || ["n_ctx_grow", 512];
    p.type(key, value);
    await p.save(name);
    assert.deepEqual(p.patches, [{ [key]: value }], `${name}: saving something else leaves it alone`);
  }
});

test("what counts is shown, not the field beside it", async () => {
  const cases = [
    ["mtp", { spec_source: "off", mtp_enabled: true }, "Off"],
    ["mtp", { spec_source: "mtp", mtp_enabled: false }, "On"],
    ["mtp", { spec_source: "", mtp_enabled: true }, "On"],
    ["gpu", { n_gpu_layers: 0, n_gpu_layers_auto: false }, "Do not use it"],
    ["context", { n_ctx_max: 8192 }, "Automatic"],
  ];
  for (const [name, saved, text] of cases) assert.equal((await page(saved)).says(name), text);

  const p = await page({ spec_source: "off" });
  p.choose("mtp", "On");
  p.choose("mtp", "Off");
  assert.equal(p.dirty(), false, "the choice that was saved puts the saved values back");
  p.choose("mtp", "On");
  await p.save("mtp");
  assert.deepEqual(p.patches, [{ mtp_enabled: true, spec_source: null }]);
});

test("a form and its fields in Advanced are one setting", async () => {
  const p = await page();
  p.choose("context", "About 32,000 tokens (80 pages)");
  p.press("advanced");
  assert.equal(p.raw("n_ctx").querySelector("input").value, "32768");
  assert.equal(p.seen(p.form("context")), false, "the form is not in Advanced");

  p.type("n_ctx", "9216");
  p.type("ctx_auto", false);
  p.press("basic");
  assert.equal(p.says("context"), "As set in Advanced: starts at 9,216, at most 16,384 tokens");
  for (const key of ["n_ctx", "ctx_auto"]) {
    assert.equal(p.seen(p.raw(key)), false, `${key} stays behind its form while it is edited`);
  }
  p.type("n_ctx_max", "20480");
  p.press("basic");
  assert.equal(p.says("context"), "As set in Advanced: starts at 9,216, at most 20,480 tokens");
  assert.equal(p.seen(p.raw("n_ctx_max")), true, "an edit no choice stands for shows itself");
});

test("Apply in Live tuning is shown in the form at once, and can be taken back", async () => {
  const p = await page();
  const slider = p.doc.getElementById("perf-gpu-layers");
  slider.value = "0";
  slider.dispatchEvent(new p.win.Event("input", { bubbles: true }));
  p.doc.getElementById("perf-apply").click();
  await drain();
  assert.equal(p.server.n_gpu_layers, 0);
  assert.equal(p.says("gpu"), "Do not use it");
  p.choose("gpu", "Automatic");
  await p.save("gpu");
  assert.equal(p.server.n_gpu_layers, 99);
});

test("Discard and a redraw keep form and fields together", async () => {
  const p = await page();
  for (const [name, text] of CHOICES) p.choose(name, text);
  runScript(p.win, "refreshSettingsPage();");
  await drain();
  assert.equal(p.dirty(), true);
  assert.equal(p.says("switch"), "Whenever the model lacks something");
  assert.equal(p.says("context"), "About 64,000 tokens (160 pages)");

  p.win.discardSettingsEdits();
  for (const [name, text] of Object.entries(FIRST)) assert.equal(p.says(name), text);
  assert.equal(p.raw("model_autoswitch").querySelector("select").value, "image");
  assert.equal(p.dirty(), false);
});

test("the search finds a setting once: its form where the view has it, else its fields", async () => {
  const p = await page();
  p.search("temperature");
  assert.equal(p.seen(p.form("style")), true);
  assert.equal(p.seen(p.raw("temperature")), false);
  p.search("n_ctx_max");
  assert.equal(p.seen(p.raw("n_ctx_max")), true, "a field is found by its own name");
  p.search("");

  p.press("advanced");
  p.search("temperature");
  assert.equal(p.seen(p.form("style")), false);
  assert.equal(p.seen(p.raw("temperature")), true);
  p.search("80 pages");
  assert.equal(p.form("context").closest(".settings-section").classList.contains("active"), false,
    "the words of a form find nothing where it does not show");
});

test("Custom shows a form where it is ticked, and the fields where they are", async () => {
  const p = await page({}, { view: "custom", custom: ["s:context", "f:temperature"] });
  assert.equal(p.seen(p.form("context")), true);
  assert.equal(p.seen(p.raw("n_ctx")), false);
  assert.equal(p.seen(p.form("style")), false);
  assert.equal(p.seen(p.raw("temperature")), true);

  p.doc.getElementById("settings-view-edit").click();
  assert.ok(p.seen(p.form("style")) && p.form("style").querySelector(".view-tick"), "Edit offers every form");
});
