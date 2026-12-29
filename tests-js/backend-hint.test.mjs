// SPDX-License-Identifier: AGPL-3.0-or-later
// jsdom tests for the Settings "Backend" row + dismissable NVIDIA+vulkan hint
// (refreshBackendInfo / shouldShowBackendHint / setupBackendHintDismiss in
// app/settings-perf.js): reads GET /api/backend, shows the hint only for the
// NVIDIA+vulkan combination, and a dismissal persists across a reload except
// in privacy mode, which writes no localStorage.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, runScript } from "./harness.mjs";

const GIB = 1024 ** 3;
const settle = (ms = 0) => new Promise((r) => setTimeout(r, ms));
async function waitFor(fn, timeout = 15000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) { if (fn()) return true; await settle(15); }
  return false;
}

// Records calls; serves /api/backend (configurable payload) plus the bootstrap
// endpoints every loadApp() init pass hits.
function makeFetch(calls, { installed = null, vendor = null, recommended = null,
                            warning = null } = {}) {
  return async (url, opts = {}) => {
    const u = String(url);
    const method = (opts.method || "GET").toUpperCase();
    calls.push({ u, method, body: opts.body });
    if (u.includes("/api/backend"))
      return { ok: true, status: 200,
               json: async () => ({ installed, vendor, recommended, warning }) };
    if (u.includes("/api/gpus"))
      return { ok: true, status: 200, json: async () => ({ gpus: [], main_gpu_index: null }) };
    if (u.endsWith("/v1/config") && method === "GET")
      return { ok: true, status: 200, json: async () => ({ n_ctx: 8192, n_gpu_layers: 99 }) };
    if (u.endsWith("/v1/config") && method === "PATCH")
      return { ok: true, status: 200, json: async () => ({ ok: true }) };
    if (u.includes("/api/vram-estimate"))
      return { ok: true, status: 200, json: async () => ({
        model: "m", model_bytes: 4 * GIB, weights: 4 * GIB, kv_cache: 0.6 * GIB,
        overhead: 1.5 * GIB, needed: 6.1 * GIB, free: 11 * GIB, total: 16 * GIB,
        fits: true, approximate: true }) };
    if (u.includes("/api/models"))
      return { ok: true, status: 200, json: async () => ({ models: [], active: "" }) };
    if (u.includes("/api/plugins"))
      return { ok: true, status: 200, json: async () => ({ plugins: [] }) };
    return { ok: true, status: 200, json: async () => ({}) };
  };
}

test("shouldShowBackendHint: true only where cuda runs, with vulkan installed and not dismissed", () => {
  const { window } = loadApp({ fetchImpl: makeFetch([]) });
  const cases = [
    [{ vendor: "nvidia", installed: "vulkan", recommended: "cuda" }, false, true],
    [{ vendor: "nvidia", installed: "vulkan", recommended: "vulkan" }, false, false],   // cuda cannot run here
    [{ vendor: "nvidia", installed: "cuda", recommended: "cuda" }, false, false],    // already on cuda
    [{ vendor: "amd", installed: "vulkan" }, false, false],     // not nvidia
    [{ vendor: "intel", installed: "vulkan" }, false, false],   // not nvidia
    [{ vendor: null, installed: "vulkan" }, false, false],      // no vendor detected
    [{ vendor: "nvidia", installed: null, recommended: "cuda" }, false, false],      // nothing installed yet
    [{ vendor: "nvidia", installed: "vulkan", recommended: "cuda" }, true, false],   // dismissed
  ];
  for (const [data, dismissed, expected] of cases) {
    runScript(window, `window.__r = shouldShowBackendHint(${JSON.stringify(data)}, ${dismissed});`);
    assert.equal(window.__r, expected, `data=${JSON.stringify(data)} dismissed=${dismissed}`);
  }
});

test("backend row shows the installed value, and the hint shows for NVIDIA+vulkan", async () => {
  const calls = [];
  const { window } = loadApp({
    fetchImpl: makeFetch(calls, { installed: "vulkan", vendor: "nvidia", recommended: "cuda" }),
  });
  const row = window.document.getElementById("perf-backend-row");
  const value = window.document.getElementById("perf-backend-value");
  const hint = window.document.getElementById("perf-backend-hint");
  assert.ok(await waitFor(() => row.hidden === false), "backend row becomes visible");
  assert.equal(value.textContent, "vulkan");
  assert.ok(await waitFor(() => hint.hidden === false), "hint shows for NVIDIA+vulkan");
});

test("a runtime-resolution warning from the server shows in the Backend section", async () => {
  const calls = [];
  const { window } = loadApp({
    fetchImpl: makeFetch(calls, {
      installed: "vulkan", vendor: "amd", recommended: "vulkan",
      warning: "LLAMA_CPP_LIB=/bad/path does not contain llama.dll; ignoring it",
    }),
  });
  const warn = window.document.getElementById("perf-backend-warning");
  assert.ok(await waitFor(() => warn.hidden === false));
  assert.match(warn.textContent, /LLAMA_CPP_LIB/);
});

test("no runtime-resolution warning from the server hides the notice", async () => {
  const calls = [];
  const { window } = loadApp({
    fetchImpl: makeFetch(calls, { installed: "vulkan", vendor: "amd", recommended: "vulkan" }),
  });
  const row = window.document.getElementById("perf-backend-row");
  const warn = window.document.getElementById("perf-backend-warning");
  assert.ok(await waitFor(() => row.hidden === false));
  assert.equal(warn.hidden, true);
});

test("a runtime-resolution warning shows even with nothing installed yet", async () => {
  const calls = [];
  const { window } = loadApp({
    fetchImpl: makeFetch(calls, {
      installed: null, vendor: null, recommended: null,
      warning: "localm_llama_runtime is installed but broken",
    }),
  });
  const warn = window.document.getElementById("perf-backend-warning");
  assert.ok(await waitFor(() => warn.hidden === false),
    "the warning is independent of whether a backend marker exists yet");
});

test("hint stays hidden for AMD+vulkan - a real combination, just not the hinted one", async () => {
  const calls = [];
  const { window } = loadApp({
    fetchImpl: makeFetch(calls, { installed: "vulkan", vendor: "amd", recommended: "vulkan" }),
  });
  const row = window.document.getElementById("perf-backend-row");
  const hint = window.document.getElementById("perf-backend-hint");
  assert.ok(await waitFor(() => row.hidden === false), "backend row still shows");
  await settle(30);
  assert.equal(hint.hidden, true, "no hint outside the NVIDIA+vulkan combination");
});

test("hint stays hidden once an NVIDIA box is already on cuda", async () => {
  const calls = [];
  const { window } = loadApp({
    fetchImpl: makeFetch(calls, { installed: "cuda", vendor: "nvidia", recommended: "cuda" }),
  });
  const row = window.document.getElementById("perf-backend-row");
  const hint = window.document.getElementById("perf-backend-hint");
  assert.ok(await waitFor(() => row.hidden === false));
  await settle(30);
  assert.equal(hint.hidden, true, "already on the recommended backend - nothing to hint");
});

test("dismissing the hint hides it immediately and persists across a reload", async () => {
  const calls = [];
  const { window } = loadApp({
    fetchImpl: makeFetch(calls, { installed: "vulkan", vendor: "nvidia", recommended: "cuda" }),
  });
  const hint = window.document.getElementById("perf-backend-hint");
  const dismiss = window.document.getElementById("perf-backend-hint-dismiss");
  assert.ok(await waitFor(() => hint.hidden === false), "hint shows before dismissal");

  dismiss.click();
  assert.equal(hint.hidden, true, "dismiss hides it immediately");
  await settle(30);
  assert.equal(window.localStorage.getItem("localm.backendHintDismissed"), "1",
    "dismissal is remembered");

  // A later page load: a fresh window seeded with the same localStorage.
  const { window: reload } = loadApp({
    fetchImpl: makeFetch([], { installed: "vulkan", vendor: "nvidia", recommended: "cuda" }),
    seedLocalStorage: { "localm.backendHintDismissed": "1" },
  });
  const row2 = reload.document.getElementById("perf-backend-row");
  const hint2 = reload.document.getElementById("perf-backend-hint");
  assert.ok(await waitFor(() => row2.hidden === false), "backend row still shows on reload");
  await settle(30);
  assert.equal(hint2.hidden, true, "a dismissal from a prior load suppresses the hint");
});

test("dismissing in privacy mode hides it now but leaves no localStorage trace", async () => {
  const calls = [];
  const { window } = loadApp({
    fetchImpl: makeFetch(calls, { installed: "vulkan", vendor: "nvidia", recommended: "cuda" }),
  });
  const hint = window.document.getElementById("perf-backend-hint");
  const dismiss = window.document.getElementById("perf-backend-hint-dismiss");
  assert.ok(await waitFor(() => hint.hidden === false));

  runScript(window, "chat.privacy = true; chat.serverPrivacy = true;");
  dismiss.click();
  assert.equal(hint.hidden, true, "still hides for the rest of this session");
  assert.equal(window.localStorage.getItem("localm.backendHintDismissed"), null,
    "privacy mode leaves no localStorage trace, mirroring dismissInstallGate");
});

test("backendChoiceNotes: the chosen backend and an override are both named", () => {
  const { window } = loadApp({ fetchImpl: makeFetch([]) });
  const run = (data) => {
    runScript(window, `window.__r = backendChoiceNotes(${JSON.stringify(data)});`);
    return window.__r;
  };
  assert.equal(run({ installed: "vulkan", in_use: "vulkan", in_use_source: "provisioned" }).length, 0);
  const choice = run({ installed: "vulkan", requested: "cuda", requested_reason: "no GPU device.",
                       in_use: "vulkan", in_use_source: "provisioned" });
  assert.equal(choice.length, 1);
  assert.match(choice[0], /You chose cuda, but vulkan is installed: no GPU device/);
  const over = run({ installed: "cuda", in_use: "vulkan", in_use_source: "binary_dir" });
  assert.equal(over.length, 1);
  assert.match(over[0], /LocaLM loads vulkan from the "llama.cpp binary folder" setting/);
  assert.match(run({ installed: "cuda", in_use: "hip", in_use_source: "LLAMA_CPP_LIB" })[0],
    /LLAMA_CPP_LIB/);
});

test("Backend row shows the loaded backend and the recorded choice; no CUDA hint then", async () => {
  const calls = [];
  const fetchImpl = async (url, opts) => {
    if (String(url).includes("/api/backend"))
      return { ok: true, status: 200, json: async () => ({
        installed: "vulkan", vendor: "nvidia", recommended: "cuda", warning: null,
        requested: "cuda", requested_reason: "driver too old.", in_use: "vulkan",
        in_use_source: "provisioned" }) };
    return makeFetch(calls)(url, opts);
  };
  const { window } = loadApp({ fetchImpl });
  const doc = window.document;
  const row = doc.getElementById("perf-backend-row");
  const choice = doc.getElementById("perf-backend-choice");
  assert.ok(await waitFor(() => row.hidden === false));
  assert.ok(await waitFor(() => choice.hidden === false), "the choice note shows");
  assert.match(choice.textContent, /You chose cuda/);
  assert.equal(doc.getElementById("perf-backend-hint").hidden, true,
    "the 'try cuda' hint is redundant when cuda is the recorded choice");
});
