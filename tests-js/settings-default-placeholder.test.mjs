// SPDX-License-Identifier: AGPL-3.0-or-later
// NEW-DEFAULT-VALUE-PLACEHOLDER: schema-driven Settings fields used to write
// every field's shipped default straight in as a solid value, indistinguishable
// from something the user actually typed. buildSettingControl now compares the
// current value against a separate `shipped_default` (from
// tests/test_settings_schema.py::TestShippedDefaultAnnotation on the server
// side) and renders NUMBER/TEXT fields blank+placeholder and SELECT fields
// dimmed, mirroring the chat-drawer/image-gen precedent - while a REAL
// override still renders solid, and clearing a real override still sends an
// explicit null (the regression this whole fix is careful not to introduce).
// Same harness/fetch-mock style as settings-save-dirty.test.mjs.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

const SCHEMA_FRESH = {
  fields: [
    { key: "n_ctx", widget: "number", label: "Context window", help: "",
      group: "Engine", owner: "core", min: 512, step: 512,
      default: 4096, shipped_default: 4096 },
    { key: "net_mode", widget: "select", label: "Network access", help: "",
      group: "Server", owner: "core", options: ["off", "ask", "on"],
      default: "ask", shipped_default: "ask" },
    { key: "mdns_name", widget: "text", label: "Network name (mDNS)", help: "",
      group: "Server", owner: "core", default: "localm", shipped_default: "localm" },
  ],
};

// Same three fields, each carrying a REAL user override (current != shipped).
const SCHEMA_OVERRIDDEN = {
  fields: [
    { key: "n_ctx", widget: "number", label: "Context window", help: "",
      group: "Engine", owner: "core", min: 512, step: 512,
      default: 8192, shipped_default: 4096 },
    { key: "net_mode", widget: "select", label: "Network access", help: "",
      group: "Server", owner: "core", options: ["off", "ask", "on"],
      default: "off", shipped_default: "ask" },
    { key: "mdns_name", widget: "text", label: "Network name (mDNS)", help: "",
      group: "Server", owner: "core", default: "my-box", shipped_default: "localm" },
  ],
};

function makeFetch(schema, patches) {
  return async (url, opts = {}) => {
    if (url === "/v1/config/schema") {
      return { ok: true, status: 200, json: async () => schema, text: async () => "" };
    }
    if (url === "/v1/config" && (opts.method || "GET") === "PATCH") {
      patches.push(JSON.parse(opts.body));
      return { ok: true, status: 200, json: async () => ({}), text: async () => "" };
    }
    return {
      ok: true, status: 200, text: async () => "",
      json: async () => ({ models: [], active: "", conversations: [], plugins: [] }),
    };
  };
}

async function render(win) {
  runScript(win, "refreshSettingsPage();");
  await new Promise((r) => setTimeout(r, 0));
}

// ---------------------------------------------------------------- //
//  Rendering: still-default fields are blank/dimmed                //
// ---------------------------------------------------------------- //

test("a NUMBER field still at its shipped default renders BLANK with the value in the placeholder", async () => {
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(SCHEMA_FRESH, []) });
  await render(win);
  const el = win.document.querySelector('input[data-key="n_ctx"]');
  assert.equal(el.value, "", "no solid value");
  assert.match(el.placeholder, /default \(4096\)/);
});

test("a SELECT field still at its shipped default gets the dimmed .auto-detected class, keeps its real selected value", async () => {
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(SCHEMA_FRESH, []) });
  await render(win);
  const el = win.document.querySelector('select[data-key="net_mode"]');
  assert.equal(el.value, "ask", "the option shown IS the default - a dropdown can't be blank");
  assert.ok(el.classList.contains("auto-detected"), "dimmed via the shared grey-default class");
});

test("a TEXT field still at its shipped default renders BLANK with the value in the placeholder", async () => {
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(SCHEMA_FRESH, []) });
  await render(win);
  const el = win.document.querySelector('input[data-key="mdns_name"]');
  assert.equal(el.value, "", "no solid 'localm' value pre-filled");
  assert.match(el.placeholder, /default \(localm\)/);
});

// ---------------------------------------------------------------- //
//  Rendering: a REAL override still renders solid, unstyled         //
// ---------------------------------------------------------------- //

test("a NUMBER field with a real override renders its SOLID value, no placeholder trick", async () => {
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(SCHEMA_OVERRIDDEN, []) });
  await render(win);
  const el = win.document.querySelector('input[data-key="n_ctx"]');
  assert.equal(el.value, "8192", "the user's real value shows solid");
});

test("a SELECT field with a real override does NOT get the dimmed class", async () => {
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(SCHEMA_OVERRIDDEN, []) });
  await render(win);
  const el = win.document.querySelector('select[data-key="net_mode"]');
  assert.equal(el.value, "off");
  assert.ok(!el.classList.contains("auto-detected"), "a real choice must never read as 'default'");
});

test("a TEXT field with a real override renders its SOLID value, no placeholder trick", async () => {
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(SCHEMA_OVERRIDDEN, []) });
  await render(win);
  const el = win.document.querySelector('input[data-key="mdns_name"]');
  assert.equal(el.value, "my-box");
});

// ---------------------------------------------------------------- //
//  Save payload: an untouched default is OMITTED, never sent as a  //
//  value indistinguishable from a real choice                      //
// ---------------------------------------------------------------- //

test("saving without touching a still-default NUMBER/TEXT field omits both keys from the PATCH", async () => {
  const patches = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(SCHEMA_FRESH, patches) });
  await render(win);
  // Touch ONLY the select (a real change), leave n_ctx/mdns_name untouched.
  const sel = win.document.querySelector('select[data-key="net_mode"]');
  sel.value = "off";
  sel.dispatchEvent(new win.Event("change"));
  runScript(win, 'saveSettingsSection([...document.querySelectorAll(".settings-section")]' +
    '.find((s) => s.querySelector(\'[data-key="net_mode"]\')).dataset.sec);');
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(patches.length, 1);
  assert.equal(patches[0].net_mode, "off", "the actually-changed field is sent");
  assert.ok(!("n_ctx" in patches[0]), "an untouched default NUMBER field must be omitted");
  assert.ok(!("mdns_name" in patches[0]), "an untouched default TEXT field must be omitted");
});

test("an untouched still-default SELECT is ALSO omitted, not silently pinned by a sibling field's save", async () => {
  // The coordinator's review point: NUMBER/TEXT already omit an untouched
  // default, but SELECT's grey styling alone would be a visual promise the
  // payload did not keep - saving any OTHER field in the same SECTION would
  // silently convert "never chosen" into "explicitly set to today's default",
  // stranding a future DEFAULT_CONFIG change. net_mode here is untouched and
  // still shows its shipped default; mdns_name (its OWN section, group=
  // "Server", unlike n_ctx which is group="Engine" and would never reach the
  // same PATCH regardless) is the one actually touched.
  const patches = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(SCHEMA_FRESH, patches) });
  await render(win);
  const mdns = win.document.querySelector('input[data-key="mdns_name"]');
  mdns.value = "my-new-name";
  mdns.dispatchEvent(new win.Event("input"));
  const secId = mdns.closest(".settings-section").dataset.sec;
  runScript(win, `saveSettingsSection(${JSON.stringify(secId)});`);
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(patches.length, 1);
  assert.equal(patches[0].mdns_name, "my-new-name", "the actually-changed field is sent");
  assert.ok(!("net_mode" in patches[0]),
    "an untouched default SELECT must be omitted too - grey styling promises " +
    "'still inheriting', so the payload must actually still be inheriting");
});

test("a SELECT with a real override is not re-sent when another field of its card is saved", async () => {
  // A save sends only edited values, so a stale tab cannot put back an override
  // another tab changed. mdns_name is in net_mode's own section (both
  // group="Server").
  const patches = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(SCHEMA_OVERRIDDEN, patches) });
  await render(win);
  const mdns = win.document.querySelector('input[data-key="mdns_name"]');
  mdns.value = "changed-again";
  mdns.dispatchEvent(new win.Event("input"));
  const secId = mdns.closest(".settings-section").dataset.sec;
  runScript(win, `saveSettingsSection(${JSON.stringify(secId)});`);
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(patches[0].mdns_name, "changed-again", "the edited field is sent");
  assert.ok(!("net_mode" in patches[0]), "the untouched override is not re-sent");
});

test("typing a NUMBER field back to blank after focusing it still omits it (still reads as unchanged)", async () => {
  const patches = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(SCHEMA_FRESH, patches) });
  await render(win);
  const el = win.document.querySelector('input[data-key="n_ctx"]');
  el.value = "9999";
  el.dispatchEvent(new win.Event("input"));
  el.value = "";
  el.dispatchEvent(new win.Event("input"));
  const secId = el.closest(".settings-section").dataset.sec;
  runScript(win, `saveSettingsSection(${JSON.stringify(secId)});`);
  await new Promise((r) => setTimeout(r, 0));
  if (patches.length) assert.ok(!("n_ctx" in patches[0]));
});

// ---------------------------------------------------------------- //
//  THE REGRESSION GUARD: clearing a REAL override still sends an   //
//  explicit null - this fix must never turn "I cleared my custom   //
//  value" into a silent no-op.                                     //
// ---------------------------------------------------------------- //

test("clearing a TEXT field that had a real override sends its shipped default (real clear, not omitted)", async () => {
  const patches = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(SCHEMA_OVERRIDDEN, patches) });
  await render(win);
  const el = win.document.querySelector('input[data-key="mdns_name"]');
  assert.equal(el.value, "my-box", "starts as the real override, solid");
  el.value = "";
  el.dispatchEvent(new win.Event("input"));
  const secId = el.closest(".settings-section").dataset.sec;
  runScript(win, `saveSettingsSection(${JSON.stringify(secId)});`);
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(patches.length, 1);
  assert.equal(patches[0].mdns_name, "localm",
    "an explicit clear of a REAL customization reaches the server as the shipped " +
    "default (as a cleared number box does), never silently dropped - dropping it " +
    "would strand the old override forever");
});

test("legacy schema rows with no shipped_default key behave exactly as before (solid, no crash)", async () => {
  // A media-per-plugin control (renderMediaSubsection) never sets
  // shipped_default at all - confirm buildSettingControl tolerates its total
  // absence rather than crashing on `field.shipped_default` access.
  const schema = { fields: [
    { key: "n_ctx", widget: "number", label: "Context window", help: "",
      group: "Engine", owner: "core", default: 4096 },   // no shipped_default at all
  ] };
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(schema, []) });
  await render(win);
  const el = win.document.querySelector('input[data-key="n_ctx"]');
  assert.equal(el.value, "4096", "no shipped_default -> always renders solid, old behavior");
});

test("blanking a NUMBER field that held a real override resets it to the shipped default", async () => {
  const patches = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(SCHEMA_OVERRIDDEN, patches) });
  await render(win);
  const el = win.document.querySelector('input[data-key="n_ctx"]');
  assert.equal(el.value, "8192", "starts as the real override, solid");
  el.value = "";
  el.dispatchEvent(new win.Event("input"));
  const secId = el.closest(".settings-section").dataset.sec;
  runScript(win, `saveSettingsSection(${JSON.stringify(secId)});`);
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(patches.length, 1);
  assert.equal(patches[0].n_ctx, 4096,
    "a blanked override must reach the server as the default, never be dropped from the PATCH");
});

test("blanking a nullable NUMBER field that held a real override sends null", async () => {
  const patches = [];
  const schema = { fields: [
    { key: "embedding_gpu_layers", widget: "number", label: "Embedding GPU layers", help: "",
      group: "Engine", owner: "core", min: 0, default: 12, shipped_default: null },
  ] };
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(schema, patches) });
  await render(win);
  const el = win.document.querySelector('input[data-key="embedding_gpu_layers"]');
  assert.equal(el.value, "12");
  el.value = "";
  el.dispatchEvent(new win.Event("input"));
  const secId = el.closest(".settings-section").dataset.sec;
  runScript(win, `saveSettingsSection(${JSON.stringify(secId)});`);
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(patches.length, 1);
  assert.equal(patches[0].embedding_gpu_layers, null);
});

// ---------------------------------------------------------------- //
//  A field whose setting is a choice even at the default value      //
// ---------------------------------------------------------------- //

function choiceSchema(value, chosen) {
  return { fields: [{ key: "embedding_model", widget: "text", label: "Embedding model",
    help: "", group: "Server", owner: "core", default: value,
    shipped_default: "bge-small-en-v1.5", chosen }] };
}

async function saveChoice(schema, value) {
  const patches = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(schema, patches) });
  await render(win);
  const input = win.document.querySelector('input[data-key="embedding_model"]');
  const shown = input.value;
  if (value !== undefined) {
    input.value = value;
    input.dispatchEvent(new win.Event("input"));
  }
  runScript(win, 'saveSettingsSection([...document.querySelectorAll(".settings-section")]' +
    '.find((s) => s.querySelector(\'[data-key="embedding_model"]\')).dataset.sec);');
  await new Promise((r) => setTimeout(r, 0));
  return { shown, patches };
}

test("a cleared choice is sent as null, whether it was another model or the default", async () => {
  for (const chosen of ["nomic-embed-text-v1.5", "bge-small-en-v1.5"]) {
    const { shown, patches } = await saveChoice(choiceSchema(chosen, true), "");
    assert.equal(shown, chosen, "a choice renders solid");
    assert.deepEqual(patches, [{ embedding_model: null }]);
  }
});

test("the default's own name typed into an unset field is sent as a choice", async () => {
  const { shown, patches } = await saveChoice(
    choiceSchema("bge-small-en-v1.5", false), "bge-small-en-v1.5");
  assert.equal(shown, "");
  assert.deepEqual(patches, [{ embedding_model: "bge-small-en-v1.5" }]);
});

test("an untouched field sends nothing, chosen or not", async () => {
  for (const [value, chosen] of [["bge-small-en-v1.5", false], ["bge-small-en-v1.5", true],
                                 ["nomic-embed-text-v1.5", true]]) {
    const { patches } = await saveChoice(choiceSchema(value, chosen));
    assert.deepEqual(patches, []);
  }
});

// ---------------------------------------------------------------- //
//  A SELECT whose setting is a choice even at the default value     //
// ---------------------------------------------------------------- //

function modeSchema(value, chosen) {
  return { fields: [{ key: "mode", widget: "select", label: "Session persistence",
    help: "", group: "Privacy", owner: "core", options: ["privacy", "log", "full"],
    default: value, shipped_default: "privacy", chosen }] };
}

async function saveMode(schema, value) {
  const patches = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(schema, patches) });
  await render(win);
  const sel = win.document.querySelector('select[data-key="mode"]');
  const shown = sel.value;
  const labels = [...sel.options].map((o) => o.textContent);
  if (value !== undefined) {
    sel.value = value;
    sel.dispatchEvent(new win.Event("change"));
  }
  runScript(win, 'saveSettingsSection([...document.querySelectorAll(".settings-section")]' +
    '.find((s) => s.querySelector(\'[data-key="mode"]\')).dataset.sec);');
  await new Promise((r) => setTimeout(r, 0));
  return { shown, labels, patches };
}

test("an unchosen default SELECT offers the default as its own option and saves picking it", async () => {
  const { shown, labels, patches } = await saveMode(modeSchema("privacy", false), "privacy");
  assert.equal(shown, "", "nothing chosen is shown as the default option");
  assert.deepEqual(labels, ["Default: Keep nothing", "Keep nothing", "Keep a log", "Keep everything"]);
  assert.deepEqual(patches, [{ mode: "privacy" }]);
});

test("a chosen SELECT shows its choice and an untouched one sends nothing", async () => {
  for (const [value, chosen] of [["privacy", true], ["privacy", false], ["log", true]]) {
    const { shown, labels, patches } = await saveMode(modeSchema(value, chosen));
    assert.equal(shown, chosen ? value : "");
    assert.equal(labels.length, chosen ? 3 : 4);
    assert.deepEqual(patches, []);
  }
});
