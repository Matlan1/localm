// SPDX-License-Identifier: AGPL-3.0-or-later
// The one-time, non-persistent network-policy override in the GUI. The server
// decides who may authorize the download (can_download); the client offers the
// action - a greyed mic, the Knowledge panel's download button - and POSTs only
// after an explicit confirm.
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, loadAppWithPages, runScript } from "./harness.mjs";

const tick = () => new Promise((r) => setTimeout(r, 0));
const modalOpen = (w) => w.document.getElementById("modal").style.display !== "none";
const modalButton = (w, cls) => w.document.querySelector(`#modal-body .actions button${cls}`);
const NO_NATIVE = `window.confirm = () => { throw new Error("the browser's own confirm() must not be used"); };`;

/* ---- voice: mic click offers the one-time download when permitted ------- */

function voiceFetch(statusBody, calls) {
  return async (url, opts = {}) => {
    const u = String(url);
    calls.push({ url: u, opts });
    if (u === "/api/voice/status") {
      return { ok: true, status: 200, json: async () => statusBody };
    }
    if (u === "/api/voice/model/download") {
      return { ok: true, status: 200, json: async () => ({ job_id: "j1" }) };
    }
    const body = u === "/api/capabilities" ? { plugins: [{ name: "voice", active: true }] } : {};
    return { ok: true, status: 200, json: async () => body, text: async () => "" };
  };
}

const BLOCKED = {
  available: false,
  reason: "The Whisper 'base' speech model is not downloaded yet, and "
        + "net_mode=ask does not download automatically.",
  model_cached: false, model: "base", can_download: true,
};

test("greyed mic + can_download: click confirms in the in-page dialog then POSTs the download", async () => {
  const calls = [];
  const { window: win } = loadApp({ fetchImpl: voiceFetch(BLOCKED, calls) });
  await tick(); await tick(); await tick();   // boot's auto refreshVoiceStatus
  runScript(win, `
    ${NO_NATIVE}
    streamJob = () => Promise.resolve({ status: "done" });
  `);
  const mic = win.document.getElementById("chat-mic");
  assert.ok(mic.classList.contains("unavailable"), "precondition: mic greyed");
  assert.match(mic.title, /download it now/i, "tooltip advertises the action");

  await win.toggleMic();
  await tick();
  assert.ok(modalOpen(win), "the in-page consent dialog opens");
  assert.match(win.document.getElementById("modal-body").textContent, /changes no settings/i,
    "the consent text states nothing is persisted");
  assert.equal(calls.filter((c) => c.url === "/api/voice/model/download").length, 0,
    "nothing is sent before the answer");
  modalButton(win, ".btn-danger").click();
  await tick(); await tick();
  const posts = calls.filter((c) => c.url === "/api/voice/model/download");
  assert.equal(posts.length, 1, "one POST to the download route");
  assert.equal((posts[0].opts || {}).method, "POST");
});

test("declining the consent dialog sends nothing", async () => {
  const calls = [];
  const { window: win } = loadApp({ fetchImpl: voiceFetch(BLOCKED, calls) });
  await tick(); await tick(); await tick();
  runScript(win, NO_NATIVE);
  await win.toggleMic();
  await tick();
  assert.ok(modalOpen(win), "the in-page consent dialog opens");
  modalButton(win, ":not(.btn-danger)").click();
  await tick(); await tick();
  assert.equal(calls.filter((c) => c.url === "/api/voice/model/download").length, 0,
    "no download without the explicit yes");
});

test("a refused download: tooltip and click both show the refusal", async () => {
  const refusal = "huggingface.co is on the net_deny list";
  const body = { ...BLOCKED, reason: refusal, can_download: false, download_blocked: refusal };
  const calls = [];
  const { window: win } = loadApp({ fetchImpl: voiceFetch(body, calls) });
  await tick(); await tick(); await tick();
  runScript(win, `globalThis.__toasts = []; toast = (m, e) => { globalThis.__toasts.push(m); };`);
  assert.equal(win.document.getElementById("chat-mic").title, refusal);
  await win.toggleMic();
  await tick();
  assert.deepEqual([...win.__toasts], [refusal]);
  assert.equal(calls.filter((c) => c.url === "/api/voice/model/download").length, 0);
});

test("without can_download the click only reports the reason", async () => {
  const calls = [];
  const body = { ...BLOCKED, can_download: false };
  const { window: win } = loadApp({ fetchImpl: voiceFetch(body, calls) });
  await tick(); await tick(); await tick();
  runScript(win, NO_NATIVE);
  await win.toggleMic();
  await tick();
  assert.ok(!modalOpen(win) ||
    !/changes no settings/i.test(win.document.getElementById("modal-body").textContent),
  "no consent dialog opens");
  assert.equal(calls.filter((c) => c.url === "/api/voice/model/download").length, 0,
    "a caller the server did not clear gets no download attempt");
  const mic = win.document.getElementById("chat-mic");
  assert.doesNotMatch(mic.title, /download it now/i,
    "the tooltip does not advertise an action the caller cannot take");
});

/* ---- Knowledge panel: the Download-now button ---------------------------- */

function kbFetch(embeddingBody, calls) {
  return async (url, opts = {}) => {
    const u = String(url);
    calls.push({ url: u, opts });
    if (u === "/api/rag/embedding" && !(opts && opts.method)) {
      return { ok: true, status: 200, json: async () => embeddingBody };
    }
    if (u === "/api/rag/embedding/download") {
      return { ok: true, status: 200, json: async () => ({ job_id: "j2" }) };
    }
    return { ok: true, status: 200, text: async () => "",
             json: async () => ({ models: [], collections: [] }) };
  };
}

const EMB_BLOCKED = {
  model: "bge-small-en-v1.5", default: "bge-small-en-v1.5",
  internal: ["bge-small-en-v1.5", "nomic-embed-text-v1.5"],
  installed: false, dim: null, error: null, gpu_fallback_reason: null,
  status: "not_installed", can_download: true,
};

test("can_download shows the Download-now button, named after the CONFIGURED model", async () => {
  const calls = [];
  const { window: win } = loadAppWithPages({ fetchImpl: kbFetch(EMB_BLOCKED, calls) });
  await win.refreshEmbeddingPanel();
  const btn = win.document.getElementById("kb-embed-download");
  assert.ok(btn, "the button exists in the panel");
  assert.notEqual(btn.style.display, "none", "visible when the server offers it");
  assert.match(btn.textContent, /bge-small-en-v1\.5/,
    "labels the configured model, not the dropdown selection");
});

test("no can_download keeps the button hidden", async () => {
  const calls = [];
  const body = { ...EMB_BLOCKED, can_download: false };
  const { window: win } = loadAppWithPages({ fetchImpl: kbFetch(body, calls) });
  await win.refreshEmbeddingPanel();
  const btn = win.document.getElementById("kb-embed-download");
  assert.equal(btn.style.display, "none");
});

test("clicking Download-now POSTs the download route and streams the job", async () => {
  const calls = [];
  const { window: win } = loadAppWithPages({ fetchImpl: kbFetch(EMB_BLOCKED, calls) });
  runScript(win, `streamJob = () => Promise.resolve({ status: "done" });`);
  await win.refreshEmbeddingPanel();
  win.document.getElementById("kb-embed-download").click();
  await tick(); await tick(); await tick();
  const posts = calls.filter((c) => c.url === "/api/rag/embedding/download");
  assert.equal(posts.length, 1, "one POST to the download route");
  assert.equal((posts[0].opts || {}).method, "POST");
  // nothing goes to the model-switch route
  assert.equal(calls.filter((c) => c.url === "/api/rag/embedding"
                                   && c.opts && c.opts.method === "POST").length, 0,
    "the download action must never touch the model-switch route");
});

/* ---- Memory modal: the same Download-now hint, for a Memory-only user ---- */

function memFetch(memoryBody, calls) {
  return async (url, opts = {}) => {
    const u = String(url);
    calls.push({ url: u, opts });
    if (u === "/api/memory" && !(opts && opts.method)) {
      return { ok: true, status: 200, json: async () => memoryBody };
    }
    if (u === "/api/rag/embedding/download") {
      return { ok: true, status: 200, json: async () => ({ job_id: "j3" }) };
    }
    return { ok: true, status: 200, text: async () => "", json: async () => ({}) };
  };
}

const MEM_BLOCKED = {
  text: "", writable: true, items: [], corrections: [],
  can_download_embedder: true, embedder_model: "bge-small-en-v1.5",
};

test("memory modal offers a Download-now hint when can_download_embedder is true", async () => {
  const calls = [];
  const { window: win } = loadAppWithPages({ fetchImpl: memFetch(MEM_BLOCKED, calls) });
  await win.refreshMemory();
  await win.openMemoryModal();
  const body = win.document.getElementById("modal-body");
  assert.match(body.textContent, /searched by keywords only/,
    "explains why recall is degraded");
  const btn = win.document.getElementById("mem-embed-download");
  assert.ok(btn, "the download button exists");
  assert.match(btn.textContent, /bge-small-en-v1\.5/, "labels the configured model");
});

test("no can_download_embedder renders neither hint nor button", async () => {
  const calls = [];
  const body = { ...MEM_BLOCKED, can_download_embedder: false, embedder_model: null };
  const { window: win } = loadAppWithPages({ fetchImpl: memFetch(body, calls) });
  await win.refreshMemory();
  await win.openMemoryModal();
  assert.equal(win.document.getElementById("mem-embed-download"), null);
  assert.doesNotMatch(
    win.document.getElementById("modal-body").textContent, /searched by keywords only/);
});

test("memory modal names the missing model and the Knowledge plugin when no button can be offered", async () => {
  const calls = [];
  const body = { ...MEM_BLOCKED, can_download_embedder: false, embedder_model: null,
                 embedder_missing: "bge-small-en-v1.5" };
  const { window: win } = loadAppWithPages({ fetchImpl: memFetch(body, calls) });
  await win.refreshMemory();
  await win.openMemoryModal();
  assert.equal(win.document.getElementById("mem-embed-download"), null);
  const hint = win.document.getElementById("mem-embed-setup-hint");
  assert.ok(hint, "the setup hint is shown");
  assert.match(hint.textContent, /bge-small-en-v1\.5/);
  assert.match(hint.textContent, /Install or enable the Knowledge plugin/);
});

test("clicking Download-now POSTs the SAME route the Knowledge page uses, and clears on success",
  async () => {
    const calls = [];
    const { window: win } = loadAppWithPages({ fetchImpl: memFetch(MEM_BLOCKED, calls) });
    runScript(win, `streamJob = () => Promise.resolve({ status: "done" });`);
    await win.refreshMemory();
    await win.openMemoryModal();
    win.document.getElementById("mem-embed-download").click();
    await tick(); await tick(); await tick();
    const posts = calls.filter((c) => c.url === "/api/rag/embedding/download");
    assert.equal(posts.length, 1, "one POST to the SAME download route Knowledge uses");
    assert.equal((posts[0].opts || {}).method, "POST");
    assert.equal(win.document.getElementById("mem-embed-download"), null,
      "the button is removed once the download completes");
    assert.doesNotMatch(
      win.document.getElementById("modal-body").textContent, /searched by keywords only/,
      "the hint text is removed too");
  });
