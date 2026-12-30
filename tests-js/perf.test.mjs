// SPDX-License-Identifier: AGPL-3.0-or-later
// jsdom tests for the Settings "Performance" card (setupPerfCard /
// refreshPerfEstimate in app.js): the GPU-layers + context sliders seed from
// /v1/config, the live VRAM readout reflects /api/vram-estimate, and Apply
// PATCHes the two engine keys. Also covers the "Split across GPUs" checkbox
// row (refreshGpuSplitCheckboxes / onGpuSplitChange / setupGpuSplitCheckboxes
// in app/settings-perf.js), which sits right below the Main GPU selector and
// shares its GET /api/gpus data source and single-GPU-hides-row gate, plus
// the ratio-weight inputs beside it (renderGpuSplitRatioRow) that expose
// gpu_split_ratios.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp } from "./harness.mjs";

const GIB = 1024 ** 3;
const settle = (ms = 0) => new Promise((r) => setTimeout(r, ms));
async function waitFor(fn, timeout = 15000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) { if (fn()) return true; await settle(15); }
  return false;
}

// Records calls; serves config + estimate + the bootstrap endpoints.
function makeFetch(calls, { fits = true, gpus = [], gpuSplitIndices = null,
                            gpuSplitRatios = null, free = 11 * GIB, held = undefined,
                            active = "", unloadStatus = "unloaded", loadFails = false,
                            config = { n_ctx: 8192, n_gpu_layers: 99 }, configFails = false } = {}) {
  return async (url, opts = {}) => {
    const u = String(url);
    const method = (opts.method || "GET").toUpperCase();
    calls.push({ u, method, body: opts.body });
    if (u.includes("/api/gpus"))
      return { ok: true, status: 200,
        json: async () => ({ gpus, main_gpu_index: null, gpu_split_indices: gpuSplitIndices,
                              gpu_split_ratios: gpuSplitRatios }) };
    if (u.includes("/api/vram-estimate"))
      return { ok: true, status: 200, json: async () => ({
        model: "m", model_bytes: 4 * GIB, weights: 4 * GIB, kv_cache: 0.6 * GIB,
        overhead: 1.5 * GIB, needed: 6.1 * GIB, free, total: 16 * GIB,
        fits, approximate: true, ...(held === undefined ? {} : { held }) }) };
    if (u.includes("/api/models/unload") && method === "POST")
      return { ok: true, status: 200, json: async () => ({ status: unloadStatus }) };
    if (u.includes("/api/models/load") && method === "POST") {
      if (loadFails)
        return { ok: false, status: 500, statusText: "Server Error", json: async () => ({ detail: "boom" }) };
      const body = JSON.parse(opts.body || "{}");
      return { ok: true, status: 200, json: async () => ({ status: "loaded", model: body.model }) };
    }
    if (u.endsWith("/v1/config") && method === "GET")
      return configFails ? { ok: false, status: 500, json: async () => ({}) }
        : { ok: true, status: 200, json: async () => config };
    if (u.endsWith("/v1/config") && method === "PATCH")
      return { ok: true, status: 200, json: async () => ({ ok: true }) };
    if (u.includes("/api/models"))
      return { ok: true, status: 200, json: async () => ({
        models: active ? [{ name: active, active: true, size_bytes: 4 * GIB }] : [], active }) };
    if (u.includes("/api/plugins"))
      return { ok: true, status: 200, json: async () => ({ plugins: [] }) };
    return { ok: true, status: 200, json: async () => ({}) };
  };
}

function setPerf(window, id, value) {
  const control = window.document.getElementById(id);
  if (value !== undefined) control.value = value;
  control.dispatchEvent(new window.Event("input", { bubbles: true }));
}
const patches = (calls) => calls.filter((c) => c.u.endsWith("/v1/config") && c.method === "PATCH");

test("perf card seeds sliders from config and renders the estimate", async () => {
  const calls = [];
  const { window } = loadApp({ fetchImpl: makeFetch(calls) });
  const ctx = window.document.getElementById("perf-ctx");
  const est = window.document.getElementById("perf-estimate");
  assert.ok(await waitFor(() => ctx.value === "8192"), "ctx slider seeded from config (8192)");
  // GPU layers is now an editable number input (id perf-gpu-layers), not a span
  // showing "all" - it seeds its value from config (n_gpu_layers 99 -> "99").
  assert.ok(await waitFor(() => window.document.getElementById("perf-gpu-layers").value === "99"),
    "gpu-layers input seeded from config (99)");
  assert.ok(await waitFor(() => /needed/.test(est.textContent)), "VRAM estimate rendered");
  assert.match(est.textContent, /fits/);
});

test("moving the context slider refetches the estimate", async () => {
  const calls = [];
  const { window } = loadApp({ fetchImpl: makeFetch(calls) });
  await waitFor(() => /needed/.test(window.document.getElementById("perf-estimate").textContent));
  const before = calls.filter((c) => c.u.includes("/api/vram-estimate")).length;
  const ctx = window.document.getElementById("perf-ctx");
  ctx.value = "16384";
  ctx.dispatchEvent(new window.Event("input", { bubbles: true }));
  assert.equal(window.document.getElementById("perf-ctx-val").textContent, "16384",
    "label updates immediately");
  assert.ok(await waitFor(
    () => calls.filter((c) => c.u.includes("/api/vram-estimate")).length > before),
    "a new estimate is fetched after the slider moves");
});

test("switching the model via the dropdown refreshes the VRAM estimate", async () => {
  const calls = [];
  const { window } = loadApp({ fetchImpl: makeFetch(calls) });
  await waitFor(() => /needed/.test(window.document.getElementById("perf-estimate").textContent));
  const before = calls.filter((c) => c.u.includes("/api/vram-estimate")).length;
  const sel = window.document.getElementById("model-select");
  // The select is normally populated by refreshModels() from /api/models; add
  // the option this test switches to directly so .value actually takes (jsdom,
  // like a real browser, ignores setting .value to a value with no matching
  // <option>).
  const opt = window.document.createElement("option");
  opt.value = "other-model";
  sel.appendChild(opt);
  sel.value = "other-model";
  sel.dispatchEvent(new window.Event("change", { bubbles: true }));
  assert.ok(await waitFor(
    () => calls.some((c) => c.u.includes("/api/models/load") && c.method === "POST")),
    "the dropdown change issues a model-load request");
  assert.ok(await waitFor(
    () => calls.filter((c) => c.u.includes("/api/vram-estimate")).length > before),
    "a fresh estimate is fetched after the model switch");
});

test("refreshModels() picks up an externally-switched active model and refreshes the VRAM estimate", async () => {
  // The other side of the "switching via the dropdown refreshes the estimate"
  // test above: here nothing in THIS client calls switchModel() at all - another
  // tab, another device, the CLI, or an MCP client changed the server's active
  // model instead. The only thing that ever learns about that is the 30s
  // refreshModels() poll (app/init.js's setInterval), so it has to carry the
  // estimate refresh too or a tab already sitting on Settings is stuck showing
  // the previous model's numbers indefinitely.
  const calls = [];
  let active = "m1";
  const fetchImpl = async (url, opts = {}) => {
    const u = String(url);
    const method = (opts.method || "GET").toUpperCase();
    calls.push({ u, method });
    if (u.includes("/api/vram-estimate"))
      return { ok: true, status: 200, json: async () => ({
        model: active, model_bytes: GIB, weights: GIB, kv_cache: 0.1 * GIB,
        overhead: 1.4 * GIB, needed: 2.5 * GIB, free: 10 * GIB, total: 16 * GIB,
        fits: true, approximate: true }) };
    if (u.endsWith("/v1/config") && method === "GET")
      return { ok: true, status: 200, json: async () => ({ n_ctx: 4096, n_gpu_layers: 99 }) };
    if (u.includes("/api/models"))
      return { ok: true, status: 200, json: async () => ({
        models: [
          { name: "m1", active: active === "m1", size_bytes: GIB },
          { name: "m2", active: active === "m2", size_bytes: 4 * GIB },
        ],
        active,
      }) };
    if (u.includes("/api/plugins"))
      return { ok: true, status: 200, json: async () => ({ plugins: [] }) };
    return { ok: true, status: 200, json: async () => ({}) };
  };
  const { window } = loadApp({ fetchImpl });
  await waitFor(() => /needed/.test(window.document.getElementById("perf-estimate").textContent));
  const before = calls.filter((c) => c.u.includes("/api/vram-estimate")).length;

  active = "m2";                    // an external client switches the server's active model
  await window.refreshModels();     // the real 30s poll function, called directly

  assert.ok(calls.filter((c) => c.u.includes("/api/vram-estimate")).length > before,
    "an externally-detected active-model change refetches the VRAM estimate");
  assert.equal(window.document.getElementById("model-select").value, "m2",
    "the dropdown also reflects the external switch (pre-existing behaviour)");
});

test("refreshModels() does NOT refetch the VRAM estimate when the active model is unchanged", async () => {
  // Negative case for the fix above: a routine poll tick with nothing changed
  // must not turn into an extra estimate fetch every 30s.
  const calls = [];
  const fetchImpl = async (url, _opts = {}) => {
    const u = String(url);
    calls.push({ u });
    if (u.includes("/api/vram-estimate"))
      return { ok: true, status: 200, json: async () => ({
        model: "m1", model_bytes: GIB, weights: GIB, kv_cache: 0.1 * GIB,
        overhead: 1.4 * GIB, needed: 2.5 * GIB, free: 10 * GIB, total: 16 * GIB,
        fits: true, approximate: true }) };
    if (u.endsWith("/v1/config"))
      return { ok: true, status: 200, json: async () => ({ n_ctx: 4096, n_gpu_layers: 99 }) };
    if (u.includes("/api/models"))
      return { ok: true, status: 200, json: async () => ({
        models: [{ name: "m1", active: true, size_bytes: GIB }], active: "m1" }) };
    return { ok: true, status: 200, json: async () => ({}) };
  };
  const { window } = loadApp({ fetchImpl });
  await waitFor(() => /needed/.test(window.document.getElementById("perf-estimate").textContent));
  const before = calls.filter((c) => c.u.includes("/api/vram-estimate")).length;

  await window.refreshModels();     // routine poll tick, nothing changed

  assert.equal(calls.filter((c) => c.u.includes("/api/vram-estimate")).length, before,
    "an unchanged active model must not trigger a redundant estimate refetch");
});

test("refreshModels() refreshes the estimate when the active model is externally UNLOADED", async () => {
  // A truthy-both-sides guard (previousActive && modelCache.active && ...) looks
  // like it only skips the boot-time call, but "" is also the value /api/models
  // legitimately reports after an external unload (another tab's Unload button,
  // the CLI, an MCP client) - so that guard shape drops this transition too,
  // leaving the panel showing the unloaded model's stale (and now WRONG, not
  // just outdated) numbers while the status line correctly says "no model".
  const calls = [];
  let active = "m1";
  const fetchImpl = async (url, _opts = {}) => {
    const u = String(url);
    calls.push({ u });
    if (u.includes("/api/vram-estimate"))
      return { ok: true, status: 200, json: async () => ({
        model: active, model_bytes: active ? GIB : 0, weights: active ? GIB : 0,
        kv_cache: 0.1 * GIB, overhead: 1.4 * GIB, needed: 1.5 * GIB, free: 10 * GIB,
        total: 16 * GIB, fits: true, approximate: true }) };
    if (u.endsWith("/v1/config"))
      return { ok: true, status: 200, json: async () => ({ n_ctx: 4096, n_gpu_layers: 99 }) };
    if (u.includes("/api/models"))
      return { ok: true, status: 200, json: async () => ({
        models: [{ name: "m1", active: active === "m1", size_bytes: GIB }], active }) };
    return { ok: true, status: 200, json: async () => ({}) };
  };
  const { window } = loadApp({ fetchImpl });
  await waitFor(() => /needed/.test(window.document.getElementById("perf-estimate").textContent));
  const before = calls.filter((c) => c.u.includes("/api/vram-estimate")).length;

  active = "";                      // an external client unloads the active model
  await window.refreshModels();     // the real 30s poll function, called directly

  assert.ok(calls.filter((c) => c.u.includes("/api/vram-estimate")).length > before,
    "an externally-detected unload refetches the VRAM estimate");
  assert.equal(window.document.getElementById("status-text").textContent, "no model",
    "the status line reflects the unload too (pre-existing behaviour)");
});

test("refreshModels() refreshes the estimate when a model is loaded after being unloaded (mirror case)", async () => {
  // The other half of the unload gap: previousActive can ALSO legitimately be ""
  // right after an unload poll, which a truthy-both-sides guard cannot tell apart
  // from the one-time boot sentinel - so the NEXT external switch (unload -> load
  // of a different model) would be silently dropped too, leaving the panel stuck
  // on the model that was active before the unload, forever.
  const calls = [];
  let active = "";
  const fetchImpl = async (url, _opts = {}) => {
    const u = String(url);
    calls.push({ u });
    if (u.includes("/api/vram-estimate"))
      return { ok: true, status: 200, json: async () => ({
        model: active, model_bytes: active ? GIB : 0, weights: active ? GIB : 0,
        kv_cache: 0.1 * GIB, overhead: 1.4 * GIB, needed: 1.5 * GIB, free: 10 * GIB,
        total: 16 * GIB, fits: true, approximate: true }) };
    if (u.endsWith("/v1/config"))
      return { ok: true, status: 200, json: async () => ({ n_ctx: 4096, n_gpu_layers: 99 }) };
    if (u.includes("/api/models"))
      return { ok: true, status: 200, json: async () => ({
        models: active ? [{ name: active, active: true, size_bytes: GIB }] : [], active }) };
    return { ok: true, status: 200, json: async () => ({}) };
  };
  const { window } = loadApp({ fetchImpl });
  // Boot with nothing active (the harmless sentinel case) - this call must NOT
  // count as "the transition to compare against" for the real switch below.
  assert.ok(await waitFor(() => window.__localmModelsReady), "the page has started");
  await window.__localmModelsReady;
  const before = calls.filter((c) => c.u.includes("/api/vram-estimate")).length;

  active = "m1";                    // an external client loads a model from a no-model state
  await window.refreshModels();     // the real 30s poll function, called directly

  assert.ok(calls.filter((c) => c.u.includes("/api/vram-estimate")).length > before,
    "loading a model from a previously-empty active state refetches the VRAM estimate");
  assert.equal(window.document.getElementById("model-select").value, "m1");
});

test("Apply PATCHes n_ctx and n_gpu_layers to /v1/config", async () => {
  const calls = [];
  const { window } = loadApp({ fetchImpl: makeFetch(calls) });
  await waitFor(() => window.document.getElementById("perf-ctx").value === "8192");
  setPerf(window, "perf-ctx", "16384");
  setPerf(window, "perf-gpu-layers", "50");
  window.document.getElementById("perf-apply").click();
  assert.ok(await waitFor(() => patches(calls).length > 0), "Apply issues a PATCH");
  assert.deepEqual(JSON.parse(patches(calls)[0].body), { n_gpu_layers: 50, n_ctx: 16384 });
});

test("Apply keeps a saved context window above the slider's range", async () => {
  const calls = [];
  const { window } = loadApp({ fetchImpl: makeFetch(calls, { config: { n_ctx: 65536, n_gpu_layers: 99 } }) });
  const ctx = window.document.getElementById("perf-ctx");
  assert.ok(await waitFor(() => ctx.value === "65536"), `the slider shows the saved value, got ${ctx.value}`);
  setPerf(window, "perf-gpu-layers", "50");
  window.document.getElementById("perf-apply").click();
  assert.ok(await waitFor(() => patches(calls).length > 0));
  assert.deepEqual(JSON.parse(patches(calls)[0].body), { n_gpu_layers: 50 },
    "a GPU layers change does not write the context window");
});

test("Apply keeps a saved context window the slider's step would round", async () => {
  const calls = [];
  const { window } = loadApp({ fetchImpl: makeFetch(calls, { config: { n_ctx: 5000, n_gpu_layers: 99 } }) });
  await waitFor(() => window.document.getElementById("perf-ctx").value !== "4096");
  assert.equal(window.document.getElementById("perf-ctx-val").textContent, "5000",
    "the help names the saved value, not the slider's rounded one");
  assert.ok(await waitFor(() => calls.some((c) => c.u.includes("/api/vram-estimate?n_ctx=5000"))),
    "the estimate uses the saved value");
  setPerf(window, "perf-gpu-layers", "50");
  window.document.getElementById("perf-apply").click();
  assert.ok(await waitFor(() => patches(calls).length > 0));
  assert.equal("n_ctx" in JSON.parse(patches(calls)[0].body), false);
});

test("Apply with an unread config never writes the markup's 999 and turns auto-fit off", async () => {
  const calls = [];
  const toasts = [];
  const { window } = loadApp({ fetchImpl: makeFetch(calls, { configFails: true }) });
  window.toast = (msg) => toasts.push(String(msg));
  await waitFor(() => calls.some((c) => c.u.endsWith("/v1/config")));
  await settle(30);
  assert.equal(window.document.getElementById("perf-gpu-layers").value, "999", "precondition: the markup default");
  window.document.getElementById("perf-apply").click();
  await settle(50);
  assert.deepEqual(patches(calls), []);
  assert.ok(toasts.some((m) => /Nothing to apply/.test(m)), JSON.stringify(toasts));
});

test("Apply with nothing changed and a model loaded writes nothing and reloads nothing", async () => {
  const calls = [];
  const toasts = [];
  const { window } = loadApp({ fetchImpl: makeFetch(calls, { active: "m" }) });
  window.toast = (msg) => toasts.push(String(msg));
  await waitFor(() => window.document.getElementById("perf-ctx").value === "8192");
  assert.ok(await waitFor(() => window.document.getElementById("model-select").value === "m"));
  window.document.getElementById("perf-apply").click();
  assert.ok(await waitFor(() => toasts.some((m) => /Nothing to apply/.test(m))), JSON.stringify(toasts));
  await settle(50);
  assert.equal(calls.filter((c) => c.u.includes("/api/models/load") && c.method === "POST").length, 0);
  assert.deepEqual(patches(calls), []);
});

test("Apply after a control is moved away and back writes nothing", async () => {
  const calls = [];
  const toasts = [];
  const { window } = loadApp({ fetchImpl: makeFetch(calls, { active: "m" }) });
  window.toast = (msg) => toasts.push(String(msg));
  await waitFor(() => window.document.getElementById("perf-gpu-layers").value === "99");
  setPerf(window, "perf-gpu-layers", "50");
  setPerf(window, "perf-gpu-layers", "99");
  window.document.getElementById("perf-apply").click();
  assert.ok(await waitFor(() => toasts.some((m) => /Nothing to apply/.test(m))), JSON.stringify(toasts));
  assert.deepEqual(patches(calls), []);
});

test("Apply with the GPU layers box cleared is refused, not saved as 0", async () => {
  const calls = [];
  const toasts = [];
  const { window } = loadApp({ fetchImpl: makeFetch(calls) });
  window.toast = (msg) => toasts.push(String(msg));
  await waitFor(() => window.document.getElementById("perf-gpu-layers").value === "99");
  setPerf(window, "perf-gpu-layers", "");
  window.document.getElementById("perf-apply").click();
  await settle(50);
  assert.deepEqual(patches(calls), []);
  assert.ok(toasts.some((m) => /whole number from 0 to 999/.test(m)), JSON.stringify(toasts));
});

test("with no model loaded the estimate says so instead of sizing nothing", async () => {
  const calls = [];
  const base = makeFetch(calls);
  const fetchImpl = async (url, opts) => (String(url).includes("/api/vram-estimate")
    ? { ok: true, status: 200, json: async () => ({ model: "", model_bytes: 0, weights: 0, kv_cache: 0.1 * GIB,
        overhead: 1.4 * GIB, needed: 1.5 * GIB, free: 15 * GIB, total: 16 * GIB, fits: true }) }
    : base(url, opts));
  const { window } = loadApp({ fetchImpl });
  const est = window.document.getElementById("perf-estimate");
  assert.ok(await waitFor(() => /No model is loaded/.test(est.textContent)), est.textContent);
  assert.doesNotMatch(est.textContent, /fits|needed/);
});

test("a redraw shows a value another card saved, and keeps a value being edited", async () => {
  const calls = [];
  const config = { n_ctx: 8192, n_gpu_layers: 99 };
  const { window } = loadApp({ fetchImpl: makeFetch(calls, { config }) });
  const gl = window.document.getElementById("perf-gpu-layers");
  const ctx = window.document.getElementById("perf-ctx");
  assert.ok(await waitFor(() => gl.value === "99"));
  config.n_gpu_layers = 20;
  config.n_ctx = 16384;
  setPerf(window, "perf-ctx", "4096");
  window.refreshPerfEstimate();
  assert.ok(await waitFor(() => gl.value === "20"), `the untouched box shows the saved 20, got ${gl.value}`);
  assert.equal(ctx.value, "4096", "the slider being edited keeps its value");
});

test("the Reload model help is hidden with its button", async () => {
  const { window } = loadApp({ fetchImpl: makeFetch([]) });
  await settle(30);
  window.syncPerfReloadButton();
  assert.equal(window.document.getElementById("perf-reload").hidden, true);
  assert.equal(window.document.getElementById("perf-reload-help").hidden, true);
});

test("a refused Max resident models save puts the saved value back", async () => {
  const calls = [];
  const base = makeFetch(calls, { config: { n_ctx: 8192, n_gpu_layers: 99, max_resident_models: 2 } });
  const fetchImpl = async (url, opts = {}) => ((opts.method || "GET") === "PATCH"
    ? { ok: false, status: 403, statusText: "Forbidden", json: async () => ({ detail: "Key lacks config:write" }) }
    : base(url, opts));
  const { window } = loadApp({ fetchImpl });
  const cap = window.document.getElementById("perf-max-resident");
  assert.ok(await waitFor(() => cap.value === "2"));
  cap.value = "5";
  cap.dispatchEvent(new window.Event("change"));
  await waitFor(() => cap.value === "2");
  assert.equal(cap.value, "2", "the field shows what the server holds");
});

test("estimate flags a model that may not fit (negative)", async () => {
  const calls = [];
  const { window } = loadApp({ fetchImpl: makeFetch(calls, { fits: false }) });
  const est = window.document.getElementById("perf-estimate");
  assert.ok(await waitFor(() => /may not fit/.test(est.textContent)),
    "a non-fitting model is flagged");
  assert.ok(est.classList.contains("perf-warn"), "warn styling applied");
});

test("a card the installed engine cannot use says so beside its name, in both places", async () => {
  const gpus = [{ index: 0, name: "New", total: 12 * GIB },
                { index: 1, name: "Old", total: 8 * GIB, left_out: "code" },
                { index: 2, name: "Older", total: 8 * GIB, left_out: "driver" }];
  const { window } = loadApp({ fetchImpl: makeFetch([], { gpus, gpuSplitIndices: [0, 1] }) });
  const list = window.document.getElementById("perf-gpu-split-list");
  const select = window.document.getElementById("perf-main-gpu");
  assert.ok(await waitFor(() => list.children.length === 3 && select.options.length === 4));
  for (const rows of [[...list.children], [...select.options].slice(1)]) {
    assert.deepEqual(rows.map((r) => r.textContent.trim()), [
      "0: New (12.0 GB)",
      "1: Old (8.0 GB): not used for GGUF models, the installed engine does not support it",
      "2: Older (8.0 GB): not used for GGUF models, the installed engine needs a newer NVIDIA driver for it"]);
  }
});

test("ticking a card the engine cannot use claims no load on it", async () => {
  const gpus = [{ index: 0, name: "New", total: 12 * GIB }, { index: 1, name: "Old", total: 8 * GIB, left_out: "code" }];
  const { window } = loadApp({ fetchImpl: makeFetch([], { gpus, gpuSplitIndices: [1] }) });
  const $ = (id) => window.document.getElementById(id);
  assert.ok(await waitFor(() => $("perf-gpu-split-list").children.length === 2));
  assert.equal($("perf-gpu-single-hint").hidden, true);
  const [first, old] = $("perf-gpu-split-list").querySelectorAll("input");
  first.checked = true;
  first.onchange();
  assert.ok(await waitFor(() => $("perf-gpu-ratio-list").children.length === 2));
  assert.equal($("perf-gpu-split-order").hidden, true, "one card is left for a GGUF load");
  assert.ok(await waitFor(() => /^Saved/.test($("toast").textContent)));
  $("toast").textContent = "";
  first.checked = false;
  first.onchange();
  assert.ok(await waitFor(() => $("toast").textContent));
  assert.equal($("toast").textContent, "Saved - applies on the next model load");
  first.checked = true;
  old.checked = false;
  old.onchange();
  assert.ok(await waitFor(() => /loads on GPU 0/.test($("perf-gpu-single-hint").textContent)));
});

test("estimate shows 'free VRAM unknown' and no fit verdict when free is withheld", async () => {
  // free:null + fits:null is what the backend returns when the VRAM reading is
  // stale or process-blind: an untrustworthy free must not drive a fit verdict.
  const calls = [];
  const { window } = loadApp({ fetchImpl: makeFetch(calls, { free: null, fits: null }) });
  const est = window.document.getElementById("perf-estimate");
  assert.ok(await waitFor(() => /free VRAM unknown/.test(est.textContent)),
    "a withheld free renders as 'free VRAM unknown', not a number");
  assert.doesNotMatch(est.textContent, /fits|may not fit/,
    "no fit verdict is claimed without a trustworthy free");
  assert.equal(est.classList.contains("perf-warn"), false,
    "no warn styling when fit is genuinely unknown");
});

test("two detected GPUs with a configured split: the checkbox row shows, both boxes pre-checked, ratios pre-filled", async () => {
  const calls = [];
  const gpus = [
    { index: 0, name: "GPU A", total: 24 * GIB, free: 20 * GIB },
    { index: 1, name: "GPU B", total: 12 * GIB, free: 10 * GIB },
  ];
  const { window } = loadApp({ fetchImpl: makeFetch(calls,
    { gpus, gpuSplitIndices: [0, 1], gpuSplitRatios: [3, 1] }) });
  const row = window.document.getElementById("perf-gpu-split-row");
  const list = window.document.getElementById("perf-gpu-split-list");
  const ratioList = window.document.getElementById("perf-gpu-ratio-list");
  assert.ok(await waitFor(() => row.hidden === false), "split row becomes visible for 2+ GPUs");
  const boxes = [...list.querySelectorAll("input[type=checkbox]")];
  assert.equal(boxes.length, 2, "one checkbox per detected GPU");
  assert.ok(boxes.every((cb) => cb.checked), "both checkboxes pre-checked from gpu_split_indices");
  const ratioInputs = [...ratioList.querySelectorAll("input[type=number]")];
  assert.equal(ratioInputs.length, 2, "one ratio input per checked GPU");
  assert.deepEqual(ratioInputs.map((i) => i.value), ["3", "1"],
    "ratio inputs pre-fill from gpu_split_ratios, position-paired with gpu_split_indices");
});

test("the split row explains the automatic free-VRAM share sizing, and no longer tells users to hand-edit config.json", () => {
  // Since the auto-split feature, each checked card's share follows its free
  // VRAM at load time (equal split only as the unmeasurable fallback or via a
  // pinned weight). A user staring at unequal cards must be able to tell the
  // small/busy one will not be handed an oversized equal share. gpu_split_ratios
  // now has a real widget (the ratio-weight inputs beside each checkbox), so
  // the row must no longer send anyone to config.json for it. Loads the REAL
  // index.html via the harness, so this pins the shipped copy, not a fixture.
  const { window } = loadApp({ fetchImpl: makeFetch([], {}) });
  const row = window.document.getElementById("perf-gpu-split-row");
  assert.match(row.textContent, /free VRAM/,
    "the split row must mention that shares follow free VRAM");
  assert.doesNotMatch(row.textContent, /config\.json/,
    "the row must not send users to hand-edit config.json now that a widget exists");
});

test("a single detected GPU keeps the split checkbox row hidden", async () => {
  const calls = [];
  const gpus = [{ index: 0, name: "Solo GPU", total: 16 * GIB, free: 12 * GIB }];
  const { window } = loadApp({ fetchImpl: makeFetch(calls, { gpus, gpuSplitIndices: null }) });
  const row = window.document.getElementById("perf-gpu-split-row");
  const list = window.document.getElementById("perf-gpu-split-list");
  // The row starts `hidden` in the markup; poison it visible so the wait
  // below can only succeed if the refresher actually ran and hid it again.
  row.hidden = false;
  assert.ok(await waitFor(() => row.hidden === true),
    "refresher ran and hid the split row on a single-GPU box");
  assert.equal(list.querySelectorAll("input[type=checkbox]").length, 0,
    "checkbox list left unpopulated for a single GPU");
});

test("unchecking down to 1 checked saves that one GPU and shows it as a single-GPU choice", async () => {
  const calls = [];
  const gpus = [
    { index: 0, name: "GPU A", total: 24 * GIB, free: 20 * GIB },
    { index: 1, name: "GPU B", total: 12 * GIB, free: 10 * GIB },
  ];
  const { window } = loadApp({ fetchImpl: makeFetch(calls,
    { gpus, gpuSplitIndices: [0, 1], gpuSplitRatios: [3, 1] }) });
  const list = window.document.getElementById("perf-gpu-split-list");
  const hint = window.document.getElementById("perf-gpu-single-hint");
  const ratioList = window.document.getElementById("perf-gpu-ratio-list");
  assert.ok(await waitFor(() => list.querySelectorAll("input[type=checkbox]").length === 2),
    "checkbox list populated");
  assert.equal(hint.hidden, true, "no single-GPU note while two GPUs are checked");
  const boxes = [...list.querySelectorAll("input[type=checkbox]")];
  boxes[0].checked = false;
  boxes[0].dispatchEvent(new window.Event("change", { bubbles: true }));
  assert.ok(await waitFor(() => calls.some(
    (c) => c.u.endsWith("/v1/config") && c.method === "PATCH")), "unchecking issues a PATCH");
  const patch = calls.filter((c) => c.u.endsWith("/v1/config") && c.method === "PATCH").at(-1);
  const body = JSON.parse(patch.body);
  assert.deepEqual(body.gpu_split_indices, [1],
    "one checked GPU is saved as a 1-entry gpu_split_indices (load on that GPU only)");
  assert.equal(body.gpu_split_ratios, null, "a single GPU carries no split ratios");
  assert.equal(hint.hidden, false, "the single-GPU note is shown");
  assert.match(hint.textContent, /GPU 1 \(GPU B\)/, "the note names the chosen GPU");
  assert.equal(ratioList.querySelectorAll("input[type=number]").length, 0,
    "no ratio inputs for a single GPU");
});

test("unchecking every GPU PATCHes gpu_split_indices to null (automatic placement)", async () => {
  const calls = [];
  const gpus = [
    { index: 0, name: "GPU A", total: 24 * GIB, free: 20 * GIB },
    { index: 1, name: "GPU B", total: 12 * GIB, free: 10 * GIB },
  ];
  const { window } = loadApp({ fetchImpl: makeFetch(calls, { gpus, gpuSplitIndices: [1] }) });
  const list = window.document.getElementById("perf-gpu-split-list");
  const hint = window.document.getElementById("perf-gpu-single-hint");
  assert.ok(await waitFor(() => list.querySelectorAll("input[type=checkbox]").length === 2),
    "checkbox list populated");
  const boxes = [...list.querySelectorAll("input[type=checkbox]")];
  assert.deepEqual(boxes.map((cb) => cb.checked), [false, true],
    "a stored 1-entry gpu_split_indices pre-checks that one box");
  assert.equal(hint.hidden, false, "a stored single GPU shows the single-GPU note");
  boxes[1].checked = false;
  boxes[1].dispatchEvent(new window.Event("change", { bubbles: true }));
  assert.ok(await waitFor(() => calls.some(
    (c) => c.u.endsWith("/v1/config") && c.method === "PATCH")), "unchecking issues a PATCH");
  const patch = calls.filter((c) => c.u.endsWith("/v1/config") && c.method === "PATCH").at(-1);
  const body = JSON.parse(patch.body);
  assert.equal(body.gpu_split_indices, null, "no GPU checked clears the setting");
  assert.equal(body.gpu_split_ratios, null);
  assert.equal(hint.hidden, true, "the single-GPU note is hidden again");
});

test("2 checked boxes PATCH gpu_split_indices with both selected indices", async () => {
  const calls = [];
  const gpus = [
    { index: 0, name: "GPU A", total: 24 * GIB, free: 20 * GIB },
    { index: 1, name: "GPU B", total: 12 * GIB, free: 10 * GIB },
  ];
  const { window } = loadApp({ fetchImpl: makeFetch(calls, { gpus, gpuSplitIndices: null }) });
  const list = window.document.getElementById("perf-gpu-split-list");
  assert.ok(await waitFor(() => list.querySelectorAll("input[type=checkbox]").length === 2),
    "checkbox list populated");
  const boxes = [...list.querySelectorAll("input[type=checkbox]")];
  assert.ok(boxes.every((cb) => !cb.checked), "neither box starts checked (no configured split)");
  boxes[0].checked = true;
  boxes[0].dispatchEvent(new window.Event("change", { bubbles: true }));
  boxes[1].checked = true;
  boxes[1].dispatchEvent(new window.Event("change", { bubbles: true }));
  assert.ok(await waitFor(() => calls.some(
    (c) => c.u.endsWith("/v1/config") && c.method === "PATCH")), "checking issues a PATCH");
  const patch = calls.filter((c) => c.u.endsWith("/v1/config") && c.method === "PATCH").at(-1);
  const body = JSON.parse(patch.body);
  assert.deepEqual(body.gpu_split_indices, [0, 1],
    "PATCH carries both checked GPU indices once 2 are checked");
});

const THREE_GPUS = [
  { index: 0, name: "GPU A", total: 24 * GIB, free: 20 * GIB },
  { index: 1, name: "GPU B", total: 12 * GIB, free: 10 * GIB },
  { index: 2, name: "GPU C", total: 16 * GIB, free: 14 * GIB },
];

function lastSplitPatch(calls) {
  const patch = calls.filter((c) => c.u.endsWith("/v1/config") && c.method === "PATCH").at(-1);
  return patch ? JSON.parse(patch.body).gpu_split_indices : undefined;
}

async function toggle(window, calls, box, checked) {
  const before = calls.length;
  box.checked = checked;
  box.dispatchEvent(new window.Event("change", { bubbles: true }));
  assert.ok(await waitFor(() => calls.slice(before).some(
    (c) => c.u.endsWith("/v1/config") && c.method === "PATCH")), "the toggle issues a PATCH");
}

test("checked GPUs are saved in the order they were checked, and the load order is shown", async () => {
  const calls = [];
  const { window } = loadApp({ fetchImpl: makeFetch(calls, { gpus: THREE_GPUS, gpuSplitIndices: null }) });
  const list = window.document.getElementById("perf-gpu-split-list");
  const order = window.document.getElementById("perf-gpu-split-order");
  assert.ok(await waitFor(() => list.querySelectorAll("input[type=checkbox]").length === 3),
    "checkbox list populated");
  assert.equal(order.hidden, true, "no load order line with nothing checked");
  const boxes = [...list.querySelectorAll("input[type=checkbox]")];
  await toggle(window, calls, boxes[2], true);
  assert.deepEqual(lastSplitPatch(calls), [2]);
  await toggle(window, calls, boxes[0], true);
  assert.deepEqual(lastSplitPatch(calls), [2, 0], "GPU 2 was checked first, so it loads first");
  assert.equal(order.hidden, false);
  assert.match(order.textContent, /GPU 2, GPU 0/);
  const ratioIdx = [...window.document.querySelectorAll("#perf-gpu-ratio-list input[type=number]")]
    .map((i) => i.dataset.gpuIndex);
  assert.deepEqual(ratioIdx, ["2", "0"], "the ratio inputs follow the load order");
});

test("a stored load order is kept when another GPU is checked or one is unchecked", async () => {
  const calls = [];
  const { window } = loadApp({ fetchImpl: makeFetch(calls, { gpus: THREE_GPUS, gpuSplitIndices: [2, 0] }) });
  const list = window.document.getElementById("perf-gpu-split-list");
  const order = window.document.getElementById("perf-gpu-split-order");
  assert.ok(await waitFor(() => order.hidden === false), "the stored order is shown");
  assert.match(order.textContent, /GPU 2, GPU 0/);
  const boxes = [...list.querySelectorAll("input[type=checkbox]")];
  await toggle(window, calls, boxes[1], true);
  assert.deepEqual(lastSplitPatch(calls), [2, 0, 1], "a newly checked GPU goes last");
  await toggle(window, calls, boxes[0], false);
  assert.deepEqual(lastSplitPatch(calls), [2, 1]);
  await toggle(window, calls, boxes[0], true);
  assert.deepEqual(lastSplitPatch(calls), [2, 1, 0], "checking a GPU again moves it to the end");
  assert.match(order.textContent, /GPU 2, GPU 1, GPU 0/);
});

test("a weight typed for every checked GPU PATCHes gpu_split_ratios, position-paired with gpu_split_indices", async () => {
  const calls = [];
  const gpus = [
    { index: 0, name: "GPU A", total: 24 * GIB, free: 20 * GIB },
    { index: 1, name: "GPU B", total: 12 * GIB, free: 10 * GIB },
  ];
  const { window } = loadApp({ fetchImpl: makeFetch(calls, { gpus, gpuSplitIndices: [0, 1] }) });
  const ratioList = window.document.getElementById("perf-gpu-ratio-list");
  assert.ok(await waitFor(() => ratioList.querySelectorAll("input[type=number]").length === 2),
    "ratio inputs populated for the pre-checked pair");
  const inp0 = ratioList.querySelector('input[data-gpu-index="0"]');
  const inp1 = ratioList.querySelector('input[data-gpu-index="1"]');
  inp0.value = "3";
  inp0.dispatchEvent(new window.Event("change", { bubbles: true }));
  inp1.value = "1";
  inp1.dispatchEvent(new window.Event("change", { bubbles: true }));
  assert.ok(await waitFor(() => {
    const last = calls.filter((c) => c.u.endsWith("/v1/config") && c.method === "PATCH").at(-1);
    return last && JSON.parse(last.body).gpu_split_ratios != null;
  }), "typing both weights issues a PATCH carrying gpu_split_ratios");
  const patch = calls.filter((c) => c.u.endsWith("/v1/config") && c.method === "PATCH").at(-1);
  const body = JSON.parse(patch.body);
  assert.deepEqual(body.gpu_split_indices, [0, 1]);
  assert.deepEqual(body.gpu_split_ratios, [3, 1],
    "ratios PATCH in the same order as the indices they weight");
});

test("leaving every weight blank saves gpu_split_ratios as null (automatic sizing)", async () => {
  const calls = [];
  const gpus = [
    { index: 0, name: "GPU A", total: 24 * GIB, free: 20 * GIB },
    { index: 1, name: "GPU B", total: 12 * GIB, free: 10 * GIB },
  ];
  const { window } = loadApp({ fetchImpl: makeFetch(calls,
    { gpus, gpuSplitIndices: [0, 1], gpuSplitRatios: [3, 1] }) });
  const ratioList = window.document.getElementById("perf-gpu-ratio-list");
  assert.ok(await waitFor(() => ratioList.querySelectorAll("input[type=number]").length === 2));
  for (const inp of ratioList.querySelectorAll("input[type=number]")) {
    inp.value = "";
    inp.dispatchEvent(new window.Event("change", { bubbles: true }));
  }
  assert.ok(await waitFor(() => calls.some(
    (c) => c.u.endsWith("/v1/config") && c.method === "PATCH")), "blanking a weight issues a PATCH");
  const patch = calls.filter((c) => c.u.endsWith("/v1/config") && c.method === "PATCH").at(-1);
  const body = JSON.parse(patch.body);
  assert.equal(body.gpu_split_ratios, null,
    "every weight blank clears gpu_split_ratios rather than guessing one");
});

test("a partially filled ratio row is not saved, and the checked GPUs still save normally", async () => {
  const calls = [];
  const gpus = [
    { index: 0, name: "GPU A", total: 24 * GIB, free: 20 * GIB },
    { index: 1, name: "GPU B", total: 12 * GIB, free: 10 * GIB },
  ];
  const { window } = loadApp({ fetchImpl: makeFetch(calls, { gpus, gpuSplitIndices: [0, 1] }) });
  const ratioList = window.document.getElementById("perf-gpu-ratio-list");
  assert.ok(await waitFor(() => ratioList.querySelectorAll("input[type=number]").length === 2));
  const inp0 = ratioList.querySelector('input[data-gpu-index="0"]');
  inp0.value = "3";                              // only ONE of the two weighted
  inp0.dispatchEvent(new window.Event("change", { bubbles: true }));
  assert.ok(await waitFor(() => calls.some(
    (c) => c.u.endsWith("/v1/config") && c.method === "PATCH")), "the partial edit still issues a PATCH");
  const patch = calls.filter((c) => c.u.endsWith("/v1/config") && c.method === "PATCH").at(-1);
  const body = JSON.parse(patch.body);
  assert.deepEqual(body.gpu_split_indices, [0, 1],
    "the checked-device selection saves even though the ratio row is incomplete");
  assert.ok(!("gpu_split_ratios" in body),
    "gpu_split_ratios is left out entirely rather than sending a half-guessed pairing");
  const toastEl = window.document.getElementById("toast");
  // The PATCH call is recorded (synchronously, inside the fetch mock) before
  // _saveGpuSplit's own `await fetch(...)` resolves and reaches its toast()
  // call, so the toast text needs its own wait rather than being ready the
  // instant the PATCH shows up in `calls`.
  assert.ok(await waitFor(() => /weight/i.test(toastEl.textContent)),
    "the user is told a weight is missing rather than the save silently doing something unexpected");
});

test("unchecking a GPU down to 1 clears the ratio-weight row too", async () => {
  const calls = [];
  const gpus = [
    { index: 0, name: "GPU A", total: 24 * GIB, free: 20 * GIB },
    { index: 1, name: "GPU B", total: 12 * GIB, free: 10 * GIB },
  ];
  const { window } = loadApp({ fetchImpl: makeFetch(calls,
    { gpus, gpuSplitIndices: [0, 1], gpuSplitRatios: [3, 1] }) });
  const list = window.document.getElementById("perf-gpu-split-list");
  const ratioList = window.document.getElementById("perf-gpu-ratio-list");
  assert.ok(await waitFor(() => ratioList.querySelectorAll("input[type=number]").length === 2));
  const boxes = [...list.querySelectorAll("input[type=checkbox]")];
  boxes[0].checked = false;
  boxes[0].dispatchEvent(new window.Event("change", { bubbles: true }));
  assert.ok(await waitFor(() => ratioList.querySelectorAll("input[type=number]").length === 0),
    "fewer than 2 checked GPUs leaves no ratio inputs to fill in");
});

test("an estimate taken while the model loads gives no verdict and refreshes once it has loaded", async () => {
  const calls = [];
  const base = makeFetch(calls, { free: 3.5 * GIB, held: 7.6 * GIB });
  let estimates = 0;
  const fetchImpl = async (url, opts) => {
    if (String(url).includes("/api/vram-estimate") && ++estimates === 1)
      return { ok: true, status: 200, json: async () => ({
        model: "m", model_bytes: 4 * GIB, weights: 4 * GIB, kv_cache: 0.6 * GIB,
        overhead: 1.5 * GIB, needed: 6.1 * GIB, free: 3.5 * GIB, held: null,
        available: null, total: 16 * GIB, fits: null, loading: true, approximate: true }) };
    return base(url, opts);
  };
  const { window } = loadApp({ fetchImpl });
  const est = window.document.getElementById("perf-estimate");
  assert.ok(await waitFor(() => /still loading/.test(est.textContent)),
    "a mid-load estimate says the model is loading");
  assert.doesNotMatch(est.textContent, /fits|may not fit/,
    "no fit verdict while the load is in flight");
  assert.equal(est.classList.contains("perf-warn"), false);
  assert.ok(await waitFor(() => /held by this model/.test(est.textContent)),
    "the estimate is fetched again after the load and shows the held share");
  assert.match(est.textContent, /fits/);
});

test("estimate counts what the running model holds beside the free VRAM", async () => {
  const calls = [];
  const { window } = loadApp({ fetchImpl: makeFetch(calls, { free: 3.5 * GIB, held: 7.6 * GIB }) });
  const est = window.document.getElementById("perf-estimate");
  assert.ok(await waitFor(() => /held by this model/.test(est.textContent)),
    "the running model's own share is shown");
  assert.match(est.textContent, /3\.5 GB free \+ 7\.6 GB held by this model/);
  assert.match(est.textContent, /fits/);
});

test("Apply reloads the running model after saving", async () => {
  const calls = [];
  const { window } = loadApp({ fetchImpl: makeFetch(calls, { active: "m" }) });
  await waitFor(() => window.document.getElementById("perf-ctx").value === "8192");
  assert.ok(await waitFor(() => window.document.getElementById("model-select").value === "m"),
    "the running model is known to the page");
  setPerf(window, "perf-ctx", "16384");
  window.document.getElementById("perf-apply").click();
  assert.ok(await waitFor(() => calls.some(
    (c) => c.u.includes("/api/models/load") && c.method === "POST")), "the model is loaded again");
  const order = calls.filter((c) => c.method !== "GET").map((c) =>
    c.u.endsWith("/v1/config") ? "patch" : c.u.includes("/api/models/unload") ? "unload"
      : c.u.includes("/api/models/load") ? "load" : "other");
  assert.deepEqual(order.filter((o) => o !== "other"), ["patch", "unload", "load"]);
  const unload = calls.find((c) => c.u.includes("/api/models/unload"));
  assert.equal(JSON.parse(unload.body).model, "m");
});

test("Apply with no running model only saves", async () => {
  const calls = [];
  const { window } = loadApp({ fetchImpl: makeFetch(calls) });
  await waitFor(() => window.document.getElementById("perf-ctx").value === "8192");
  setPerf(window, "perf-ctx", "16384");
  window.document.getElementById("perf-apply").click();
  assert.ok(await waitFor(() => calls.some(
    (c) => c.u.endsWith("/v1/config") && c.method === "PATCH")), "Apply issues a PATCH");
  await settle(100);
  assert.equal(calls.some((c) => c.u.includes("/api/models/unload")), false);
  assert.equal(calls.some((c) => c.u.includes("/api/models/load") && c.method === "POST"), false);
});

test("Apply on a busy running model saves and does not load it again", async () => {
  const calls = [];
  const { window } = loadApp({ fetchImpl: makeFetch(calls, { active: "m", unloadStatus: "in_use" }) });
  await waitFor(() => window.document.getElementById("model-select").value === "m");
  setPerf(window, "perf-ctx", "16384");
  window.document.getElementById("perf-apply").click();
  assert.ok(await waitFor(() => calls.some((c) => c.u.includes("/api/models/unload"))));
  await settle(100);
  assert.equal(calls.some((c) => c.u.includes("/api/models/load") && c.method === "POST"), false);
});

test("Apply whose reload fails leaves the status on the failure, not on loading", async () => {
  const calls = [];
  const { window } = loadApp({ fetchImpl: makeFetch(calls, { active: "m", loadFails: true }) });
  await waitFor(() => window.document.getElementById("model-select").value === "m");
  setPerf(window, "perf-ctx", "16384");
  window.document.getElementById("perf-apply").click();
  const toastEl = window.document.getElementById("toast");
  assert.ok(await waitFor(() => /reloading m failed: boom/.test(toastEl.textContent)),
    "the failed reload is shown");
  await settle(100);
  const status = window.document.getElementById("status-text");
  assert.doesNotMatch(status.textContent, /loading/i, "the status does not stay on loading");
});

// The readout starts from the server's estimate, then asks for the figure the
// runtime reports once the sliders have rested.
function measuringFetch(calls, { measuredFigures = true } = {}) {
  const base = makeFetch(calls);
  return async (url, opts = {}) => {
    const u = String(url);
    if (u.includes("/api/vram-estimate") && u.includes("measure=true") && measuredFigures) {
      calls.push({ u, method: "GET", body: undefined });
      return { ok: true, status: 200, json: async () => ({
        model: "m", model_bytes: 4 * GIB, weights: 4.2 * GIB, kv_cache: 0.4 * GIB,
        overhead: 2.1 * GIB, needed: 6.7 * GIB, free: 11 * GIB, total: 16 * GIB,
        fits: true, approximate: false, measured: true }) };
    }
    return base(url, opts);
  };
}

test("the readout shows the runtime's own figure once the sliders rest", async () => {
  const calls = [];
  const { window } = loadApp({ fetchImpl: measuringFetch(calls) });
  const est = window.document.getElementById("perf-estimate");
  assert.ok(await waitFor(() => /needed/.test(est.textContent)), "the estimate shows first");
  assert.match(est.textContent, /^~/, "the first figure is marked approximate");
  assert.ok(await waitFor(() => /measured/.test(est.textContent)),
    "the measured figure replaces it");
  assert.doesNotMatch(est.textContent, /^~/);
  assert.match(est.textContent, /6\.7 GB needed/);
  assert.equal(calls.filter((c) => c.u.includes("measure=true")).length, 1);
});

test("moving a slider restarts the wait before the runtime is asked", async () => {
  const calls = [];
  const { window } = loadApp({ fetchImpl: measuringFetch(calls) });
  const est = window.document.getElementById("perf-estimate");
  await waitFor(() => /needed/.test(est.textContent));
  const ctx = window.document.getElementById("perf-ctx");
  for (const value of ["12288", "16384", "20480"]) {
    ctx.value = value;
    ctx.dispatchEvent(new window.Event("input", { bubbles: true }));
    await settle(300);
  }
  assert.equal(calls.filter((c) => c.u.includes("measure=true")).length, 0,
    "the runtime is not asked while the slider keeps moving");
  assert.ok(await waitFor(() => calls.some((c) => c.u.includes("measure=true"))));
  assert.match(calls.filter((c) => c.u.includes("measure=true")).pop().u, /n_ctx=20480/);
});

test("a runtime that cannot answer is asked once and the estimate stays", async () => {
  const calls = [];
  const { window } = loadApp({ fetchImpl: measuringFetch(calls, { measuredFigures: false }) });
  const est = window.document.getElementById("perf-estimate");
  await waitFor(() => /needed/.test(est.textContent));
  assert.ok(await waitFor(() => calls.some((c) => c.u.includes("measure=true"))));
  await settle(1600);
  assert.equal(calls.filter((c) => c.u.includes("measure=true")).length, 1);
  assert.match(est.textContent, /^~/);
});

test("the readout says where the experts go and what window is kept", async () => {
  const calls = [];
  const base = makeFetch(calls);
  const fetchImpl = async (url, opts = {}) => {
    if (String(url).includes("/api/vram-estimate"))
      return { ok: true, status: 200, json: async () => ({
        model: "m", model_bytes: 4 * GIB, weights: 4 * GIB, kv_cache: 0.4 * GIB,
        overhead: 2 * GIB, needed: 6.4 * GIB, free: 11 * GIB, total: 16 * GIB,
        fits: true, approximate: false, measured: true,
        moe_cpu_layers: 31, room_ctx: 32768 }) };
    return base(url, opts);
  };
  const { window } = loadApp({ fetchImpl });
  const est = window.document.getElementById("perf-estimate");
  assert.ok(await waitFor(() => /31 layers/.test(est.textContent)));
  assert.match(est.textContent, /experts of 31 layers in system RAM, room for 32768 tokens/);
});
