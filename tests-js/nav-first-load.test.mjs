// SPDX-License-Identifier: AGPL-3.0-or-later
// The sidebar rail is built from /api/capabilities. A failed first answer, a throwing
// follow-up step or a slow client module must not leave an active plugin tab such as
// Coder out of the rail until a reload.
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, loadAppWithPages, runScript } from "./harness.mjs";

const CODER = { name: "coder", scope: "coder", active: true, tab: "coder", label: "Coder", icon: "code" };
const SLOW = { name: "slow", scope: "slow", active: true, tab: "slow", label: "Slow", icon: "plugins",
               client_entry: "s.js", assets_base: "/plugins/slow" };

const ok = (plugins) => ({
  ok: true, status: 200,
  json: async () => ({ plugins, core: {}, suggest_plugins: true }),
  text: async () => "",
});
const tick = (ms) => new Promise((r) => setTimeout(r, ms));

function quiet(win) {
  const seen = { warn: [], error: [] };
  win.console.warn = (...a) => seen.warn.push(String(a[0]));
  win.console.error = (...a) => seen.error.push(String(a[0]));
  runScript(win, "PLUGIN_REFRESH_RETRY_MS.length = 0; PLUGIN_REFRESH_RETRY_MS.push(5, 5, 5);");
  return seen;
}

test("a non-ok first answer is retried and the Coder entry appears", async () => {
  let calls = 0;
  const fetchImpl = async (url) => {
    if (!String(url).startsWith("/api/capabilities")) return ok([]);
    calls++;
    if (calls <= 2) return { ok: false, status: 503, json: async () => ({}), text: async () => "" };
    return ok([CODER]);
  };
  const { window: win } = loadApp({ fetchImpl });
  const seen = quiet(win);
  await win.refreshPluginCommands();
  assert.ok(win.document.getElementById("nav-coder"), "Coder is in the rail after the retries");
  assert.ok(seen.warn.some((m) => m.includes("503")), "each failed answer is logged");
});

test("a failure that outlasts every retry is reported, not silent", async () => {
  const fetchImpl = async (url) => {
    if (!String(url).startsWith("/api/capabilities")) return ok([]);
    throw new TypeError("Failed to fetch");
  };
  const { window: win } = loadApp({ fetchImpl });
  const seen = quiet(win);
  await win.refreshPluginCommands();
  assert.ok(seen.error.some((m) => m.includes("/api/capabilities failed")), "final failure on the console");
  assert.equal(win.document.getElementById("nav-coder"), null);
});

test("a step that throws after the answer does not stop the rail", async () => {
  const { window: win } = loadApp({ fetchImpl: async (u) => (String(u).startsWith("/api/capabilities") ? ok([CODER]) : ok([])) });
  const seen = quiet(win);
  await tick(100);
  runScript(win, `setPreviewAllowed = () => { throw new Error("boom"); };
                  document.getElementById("nav-plugin-slot").replaceChildren();`);
  await win.refreshPluginCommands();
  assert.ok(win.document.getElementById("nav-coder"), "Coder is rendered despite the throwing step");
  assert.ok(seen.error.some((m) => m.includes("canvas settings failed")), "the throw is logged");
});

test("a client module that never settles does not hold Coder out of the rail", async () => {
  const { window: win } = loadApp({ fetchImpl: async (u) => (String(u).startsWith("/api/capabilities") ? ok([CODER, SLOW]) : ok([])) });
  quiet(win);
  runScript(win, `window.__pendingLoads = [];
                  _loadClientPlugin = (p) => { window.__pendingLoads.push(p.name); return new Promise(() => {}); };`);
  await tick(100);
  assert.ok(win.__pendingLoads.includes("slow"), "the page load started the slow plugin's module load");
  assert.ok(win.document.getElementById("nav-coder"), "Coder shows while another plugin's module is still loading");
  assert.equal(win.document.getElementById("nav-slow"), null, "the pending plugin waits for its view");
});

function failingThen(answers) {
  let calls = 0;
  return async (url) => {
    if (!String(url).startsWith("/api/capabilities")) return ok([]);
    calls++;
    const next = answers[calls - 1];
    if (next) return ok(next);
    return { ok: false, status: 503, json: async () => ({}), text: async () => "" };
  };
}

test("a failing first read does not hold the page load; the retries go on", async () => {
  const { window: win } = loadApp({ fetchImpl: failingThen([]) });
  win.console.warn = () => {};
  win.console.error = () => {};
  runScript(win, `PLUGIN_REFRESH_RETRY_MS.length = 0; PLUGIN_REFRESH_RETRY_MS.push(2000, 2000, 2000);
                  window.__ready = false; window.__loaded = false;
                  capsReady.then(() => { window.__ready = true; });
                  capsLoaded.then(() => { window.__loaded = true; });`);
  await tick(300);
  assert.equal(win.__ready, true, "capsReady settles after the first failed attempt");
  assert.equal(win.__loaded, false, "the retries are still running");
});

test("an answer a retry brings after a failed first read is announced as the first answer", async () => {
  const { window: win } = loadApp({ fetchImpl: failingThen([null, null, [CODER]]) });
  quiet(win);
  const events = [];
  win.addEventListener("localm:plugins-changed", (e) => events.push(e.detail));
  await tick(200);
  assert.ok(win.document.getElementById("nav-coder"), "Coder is in the rail once the retry answers");
  assert.equal(events.length, 1);
  assert.equal(events[0].firstAnswer, true);
});

test("Browse during the retries waits for the answer instead of refusing", async () => {
  let calls = 0;
  const fetchImpl = async (url) => {
    if (!String(url).startsWith("/api/capabilities")) return ok([]);
    calls++;
    if (calls <= 2) return { ok: false, status: 503, json: async () => ({}), text: async () => "" };
    return { ok: true, status: 200, text: async () => "",
             json: async () => ({ plugins: [], core: {}, suggest_plugins: true, fs_access: "host" }) };
  };
  const { window: win } = loadAppWithPages({ fetchImpl });
  win.console.warn = () => {};
  win.console.error = () => {};
  runScript(win, `PLUGIN_REFRESH_RETRY_MS.length = 0; PLUGIN_REFRESH_RETRY_MS.push(300, 300, 300);
                  window.__picked = 0; pickDirectory = async () => { window.__picked++; return null; };`);
  await tick(150);
  win.document.getElementById("pull-browse").click();
  await tick(800);
  assert.equal(win.__picked, 1, "the folder picker opens once the answer grants host access");
  assert.doesNotMatch(["toast", "toast-errors"].map((id) => win.document.getElementById(id)?.textContent || "").join(" "), /this sign-in cannot read/);
});

test("a late first answer renders a dirty Settings page once its edits are discarded", async () => {
  const { window: win } = loadAppWithPages({ fetchImpl: async () => ok([]) });
  quiet(win);
  await tick(100);
  runScript(win, `window.__renders = 0; window.__dirty = true;
                  refreshSettingsPage = async () => { window.__renders++; };
                  settingsDirty = () => window.__dirty;
                  window.isSettingsView = () => true;
                  window.__localmLocked = false;`);
  const first = () => win.dispatchEvent(new win.CustomEvent("localm:plugins-changed",
    { detail: { firstAnswer: true } }));
  first();
  assert.equal(win.__renders, 0, "unsaved edits are not redrawn under the cursor");
  win.__dirty = false;
  win.discardSettingsEdits();
  assert.equal(win.__renders, 1, "the page is drawn from the answer once the edits are gone");
  win.discardSettingsEdits();
  assert.equal(win.__renders, 1, "only once");
  win.dispatchEvent(new win.CustomEvent("localm:plugins-changed", { detail: {} }));
  assert.equal(win.__renders, 1, "a later plugin change does not redraw the page");
  first();
  assert.equal(win.__renders, 2, "a clean page is drawn at once");
});
