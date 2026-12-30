// SPDX-License-Identifier: AGPL-3.0-or-later
// The Settings "Main GPU" selector (setupMainGpuSelector /
// refreshMainGpuSelector in app/settings-perf.js): populated from GET
// /api/gpus, hidden on a single-GPU box, and PATCHes main_gpu_index on change.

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

// Records calls; serves /api/gpus (configurable gpu list) + the bootstrap
// endpoints every loadApp() init pass hits.
function makeFetch(calls, { gpus = [], mainGpuIndex = null, follows } = {}) {
  return async (url, opts = {}) => {
    const u = String(url);
    const method = (opts.method || "GET").toUpperCase();
    calls.push({ u, method, body: opts.body });
    if (u.includes("/api/gpus"))
      return { ok: true, status: 200, json: async () => ({ gpus, main_gpu_index: mainGpuIndex, gpu_choice_follows: follows }) };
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

test("two detected GPUs: selector shows, populated with name + VRAM, preselects the configured index", async () => {
  const calls = [];
  const gpus = [
    { index: 0, name: "NVIDIA RTX 4090", total: 24 * GIB, free: 20 * GIB },
    { index: 1, name: "NVIDIA RTX 3060", total: 12 * GIB, free: 10 * GIB },
  ];
  const { window } = loadApp({ fetchImpl: makeFetch(calls, { gpus, mainGpuIndex: 1 }) });
  const row = window.document.getElementById("perf-gpu-select-row");
  const sel = window.document.getElementById("perf-main-gpu");
  assert.ok(await waitFor(() => row.hidden === false), "row becomes visible for 2+ GPUs");
  assert.equal(sel.options.length, 3, "Automatic, then one option per detected GPU");
  assert.equal(sel.options[0].textContent, "Automatic (all cards)");
  assert.match(sel.options[1].textContent, /RTX 4090/);
  assert.match(sel.options[1].textContent, /24\.0 GB/);
  assert.match(sel.options[2].textContent, /RTX 3060/);
  assert.equal(sel.value, "1", "preselected on the configured main_gpu_index");
});

test("a single detected GPU keeps the selector hidden", async () => {
  const calls = [];
  const gpus = [{ index: 0, name: "Solo GPU", total: 16 * GIB, free: 12 * GIB }];
  const { window } = loadApp({ fetchImpl: makeFetch(calls, { gpus, mainGpuIndex: null }) });
  const row = window.document.getElementById("perf-gpu-select-row");
  const sel = window.document.getElementById("perf-main-gpu");
  // The row starts `hidden` in the markup; poison it visible so the wait
  // below can only succeed if the refresher actually ran and hid it again.
  row.hidden = false;
  assert.ok(await waitFor(() => row.hidden === true),
    "refresher ran and hid the row on a single-GPU box");
  assert.equal(sel.options.length, 0, "selector left unpopulated for a single GPU");
});

test("no GPUs detected (endpoint reachable but empty) keeps the selector hidden", async () => {
  const calls = [];
  const { window } = loadApp({ fetchImpl: makeFetch(calls, { gpus: [], mainGpuIndex: null }) });
  const row = window.document.getElementById("perf-gpu-select-row");
  const sel = window.document.getElementById("perf-main-gpu");
  row.hidden = false;
  assert.ok(await waitFor(() => row.hidden === true),
    "refresher ran and hid the row on an empty GPU list");
  assert.equal(sel.options.length, 0);
});

test("changing the selection PATCHes main_gpu_index to /v1/config", async () => {
  const calls = [];
  const gpus = [
    { index: 0, name: "GPU A", total: 24 * GIB, free: 20 * GIB },
    { index: 1, name: "GPU B", total: 12 * GIB, free: 10 * GIB },
  ];
  const { window } = loadApp({ fetchImpl: makeFetch(calls, { gpus, mainGpuIndex: 0 }) });
  const sel = window.document.getElementById("perf-main-gpu");
  assert.ok(await waitFor(() => sel.options.length === 3), "selector populated");
  sel.value = "1";
  sel.dispatchEvent(new window.Event("change", { bubbles: true }));
  assert.ok(await waitFor(() => calls.some(
    (c) => c.u.endsWith("/v1/config") && c.method === "PATCH")), "change issues a PATCH");
  const patch = calls.find((c) => c.u.endsWith("/v1/config") && c.method === "PATCH");
  const body = JSON.parse(patch.body);
  assert.equal(body.main_gpu_index, 1, "PATCH carries the newly selected index");
});

test("no main GPU is shown as Automatic, and Automatic takes the choice back", async () => {
  const calls = [], gpus = [{ index: 0, name: "GPU A" }, { index: 1, name: "GPU B" }];
  const { window } = loadApp({ fetchImpl: makeFetch(calls, { gpus, mainGpuIndex: null }) });
  const sel = window.document.getElementById("perf-main-gpu");
  assert.ok(await waitFor(() => sel.options.length === 3));
  assert.equal(sel.value, "");
  const sent = () => calls.filter((c) => c.method === "PATCH").map((c) => JSON.parse(c.body));
  const choose = async (value, count) => {
    sel.value = value;
    sel.dispatchEvent(new window.Event("change", { bubbles: true }));
    assert.ok(await waitFor(() => sent().length === count));
  };
  await choose("0", 1);
  await choose("", 2);
  assert.deepEqual(sent(), [{ main_gpu_index: 0 }, { main_gpu_index: null }]);
});

test("cards chosen in the notice about a missing card are shown here", async () => {
  const calls = [], gpus = [{ index: 0, name: "GPU A" }, { index: 1, name: "GPU B" }];
  const { window } = loadApp({ fetchImpl: makeFetch(calls, { gpus, mainGpuIndex: 1 }) });
  const sel = window.document.getElementById("perf-main-gpu"), asked = () => calls.filter((c) => c.u.includes("/api/gpus")).length;
  assert.ok(await waitFor(() => sel.options.length === 3));
  const before = asked();
  window.document.dispatchEvent(new window.Event("cardschosen"));
  assert.ok(await waitFor(() => asked() >= before + 2), "the list and the ticks");
});

test("a main GPU that is not there has an entry of its own", async () => {
  const gpus = [{ index: 0, name: "GPU A" }, { index: 1, name: "GPU B" }];
  const { window } = loadApp({ fetchImpl: makeFetch([], { gpus, mainGpuIndex: 2 }) });
  const sel = window.document.getElementById("perf-main-gpu");
  assert.ok(await waitFor(() => sel.options.length === 4));
  assert.equal(sel.value, "2");
  assert.equal(sel.selectedOptions[0].textContent, "GPU 2: missing");
  assert.equal(sel.options[0].dataset.i18n, "settings.perf.mainGpuAuto", "said again in another language");
});

test("what stays when cards change places is shown and saved, only with two or more cards", async () => {
  const calls = [];
  const gpus = [{ index: 0, name: "GPU A" }, { index: 1, name: "GPU B" }];
  const { window } = loadApp({ fetchImpl: makeFetch(calls, { gpus, mainGpuIndex: 0, follows: "number" }) });
  const doc = window.document, follows = doc.getElementById("perf-gpu-follows");
  assert.equal(follows.closest("[hidden]")?.id, "perf-gpu-select-row", "hidden until two cards are known");
  assert.ok(await waitFor(() => !follows.closest("[hidden]")));
  assert.equal(follows.value, "number");
  assert.deepEqual([...follows.options].map((o) => o.textContent), ["Keep the chosen card", "Keep the number"]);
  follows.value = "card";
  follows.dispatchEvent(new window.Event("change", { bubbles: true }));
  assert.ok(await waitFor(() => calls.some((c) => c.method === "PATCH")));
  assert.deepEqual(JSON.parse(calls.find((c) => c.method === "PATCH").body), { gpu_choice_follows: "card" });
});
