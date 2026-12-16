// SPDX-License-Identifier: AGPL-3.0-or-later
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

// The Knowledge page's Reranking card: the rag_rerank toggle, the reranker list
// (rag_rerank_model) and one line saying what retrieval will do, from
// GET /api/rag/rerank.

const tick = () => new Promise((r) => setTimeout(r, 0));
const json = (body, ok = true) =>
  ({ ok, status: ok ? 200 : 500, text: async () => "", json: async () => body });

function setup(state, { retrievalNote = null } = {}) {
  const calls = [];
  const fetchImpl = async (url, opts = {}) => {
    const u = String(url);
    calls.push({ url: u, opts });
    if (u.endsWith("/api/rag/rerank")) return json(state.current);
    if (u.endsWith("/v1/config")) {
      const change = JSON.parse(opts.body);
      if ("rag_rerank" in change) state.current = { ...state.current, enabled: change.rag_rerank };
      if ("rag_rerank_model" in change) {
        state.current = { ...state.current, configured: change.rag_rerank_model,
                          model: change.rag_rerank_model, note: null };
      }
      return json({});
    }
    if (u.includes("/query"))
      return json({ hits: [], rerank_note: retrievalNote, reranked: false });
    if (/\/api\/rag\/collections$/.test(u)) return json({ collections: [] });
    if (u.includes("/api/rag/embedding")) return json({ status: "ready", model: "m", internal: [] });
    if (u.includes("/api/models")) return json({ models: state.models || [] });
    return json({});
  };
  const { window } = loadAppWithPages({ fetchImpl });
  return { window, calls };
}

const panel = (window) => ({
  box: window.document.getElementById("kb-rerank"),
  status: window.document.getElementById("kb-rerank-status"),
});

test("a usable reranker: the box is checked and the line names the model and count", async () => {
  const state = { current: { enabled: true, installed: ["qwen"], model: "qwen",
                             candidates: 20, note: null } };
  const { window } = setup(state);
  runScript(window, "refreshRerankPanel();");
  await tick(); await tick();
  const { box, status } = panel(window);
  assert.equal(box.checked, true);
  assert.equal(box.disabled, false);
  assert.match(status.textContent, /Reranking the best 20 matches with qwen/);
});

test("enabled with no reranker installed: the line says so and gives the pull command", async () => {
  const state = { current: { enabled: true, installed: [], model: null,
                             candidates: 20, note: null } };
  const { window } = setup(state);
  runScript(window, "refreshRerankPanel();");
  await tick(); await tick();
  const { box, status } = panel(window);
  assert.equal(box.checked, true);
  assert.match(status.textContent, /No reranker model is installed/);
  assert.match(status.textContent, /localm pull ggml-org\/Qwen3-Reranker/);
});

test("enabled with no reranker installed: a Download button pulls the suggested reranker", async () => {
  const state = { current: { enabled: true, installed: [], model: null, candidates: 20, note: null } };
  const { window, calls } = setup(state);
  runScript(window, `streamJob = async () => ({ status: "done" });`);
  runScript(window, "refreshRerankPanel();");
  await tick(); await tick();
  const btn = [...panel(window).status.querySelectorAll("button")]
    .find((b) => b.textContent === window.t("knowledge.rerank.download"));
  assert.ok(btn, "a Download button next to the status");
  btn.click();
  for (let i = 0; i < 6; i++) await tick();
  const pulls = calls.filter((c) => c.url.endsWith("/api/models/pull"));
  assert.equal(pulls.length, 1);
  assert.match(JSON.parse(pulls[0].opts.body).spec, /^ggml-org\/Qwen3-Reranker-0\.6B-Q8_0-GGUF:/);
});

test("a usable reranker: no Download button", async () => {
  const state = { current: { enabled: true, installed: ["qwen"], model: "qwen", candidates: 20, note: null } };
  const { window } = setup(state);
  runScript(window, "refreshRerankPanel();");
  await tick(); await tick();
  assert.equal(panel(window).status.querySelectorAll("button").length, 0);
});

test("switched off: the line says results are returned as searched", async () => {
  const state = { current: { enabled: false, installed: ["qwen"], model: "qwen",
                             candidates: 20, note: null } };
  const { window } = setup(state);
  runScript(window, "refreshRerankPanel();");
  await tick(); await tick();
  const { box, status } = panel(window);
  assert.equal(box.checked, false);
  assert.match(status.textContent, /Reranking is off/);
});

test("a configured reranker that cannot be used shows the server's reason", async () => {
  const state = { current: { enabled: true, installed: ["a", "b"], model: null,
                             configured: "ghost", candidates: 20,
                             note: "Model 'ghost' is not registered." } };
  const { window } = setup(state);
  runScript(window, "refreshRerankPanel();");
  await tick(); await tick();
  assert.match(panel(window).status.textContent,
    /Reranking cannot run: Model 'ghost' is not registered/);
});

test("a failed status read disables the box and says why", async () => {
  const window = loadAppWithPages({
    fetchImpl: async (url) => String(url).endsWith("/api/rag/rerank")
      ? json({ detail: "boom" }, false) : json({ collections: [], models: [] }),
  }).window;
  runScript(window, "refreshRerankPanel();");
  await tick(); await tick();
  const { box, status } = panel(window);
  assert.equal(box.disabled, true);
  assert.match(status.textContent, /Could not read the reranking state: boom/);
});

test("ticking the box PATCHes rag_rerank and repaints from the server", async () => {
  const state = { current: { enabled: true, installed: ["qwen"], model: "qwen",
                             candidates: 20, note: null } };
  const { window, calls } = setup(state);
  runScript(window, "refreshRerankPanel();");
  await tick(); await tick();
  const { box, status } = panel(window);
  box.checked = false;
  box.dispatchEvent(new window.Event("change"));
  await tick(); await tick(); await tick();
  const patch = calls.find((c) => c.url.endsWith("/v1/config") && c.opts.method === "PATCH");
  assert.ok(patch, "a config PATCH was sent");
  assert.deepEqual(JSON.parse(patch.opts.body), { rag_rerank: false });
  assert.match(status.textContent, /Reranking is off/);
  assert.equal(box.disabled, false, "the box is usable again afterwards");
});

test("a chat retrieval whose rerank was skipped toasts the reason once", async () => {
  const state = { current: { enabled: true, installed: [], model: null,
                             candidates: 20, note: null } };
  const { window, calls } = setup(state, { retrievalNote: "reranking failed (RuntimeError); using the unreranked order" });
  runScript(window, `
    document.getElementById("p-kb").innerHTML = '<option value="kb" selected>kb</option>';
    document.getElementById("p-kb").value = "kb";
    globalThis.__conv = { messages: [] };
    retrieveKnowledge(globalThis.__conv, "how do I do x?");
  `);
  await tick(); await tick(); await tick();
  const toast = window.document.getElementById("toast");
  assert.match(toast.textContent, /Knowledge results were not reranked: reranking failed/);
  toast.textContent = "";
  runScript(window, `
    document.getElementById("p-kb").innerHTML = '<option value="kb" selected>kb</option>';
    document.getElementById("p-kb").value = "kb";
    retrieveKnowledge(globalThis.__conv, "and y?");
  `);
  await tick(); await tick(); await tick();
  assert.equal(calls.filter((c) => c.url.includes("/query")).length, 2, "both questions were retrieved");
  assert.equal(toast.textContent, "", "the same reason is not toasted twice in a row");
});

const list = (window) => window.document.getElementById("kb-rerank-model");
const shown = (sel) => sel.style.display !== "none";
const entries = (sel) => [...sel.options].map((o) => [o.value, o.textContent]);
const several = (over = {}) => ({ enabled: true, installed: ["bge", "qwen"], model: null,
  configured: "", can_change: true, candidates: 20,
  note: "several rerankers are installed (bge, qwen); choose one on the Knowledge page or set rag_rerank_model",
  ...over });

async function paint(state) {
  const made = setup(state);
  runScript(made.window, "refreshRerankPanel();");
  for (let i = 0; i < 6; i++) await tick();
  return made;
}

test("several rerankers and none chosen: the card lists them after a placeholder", async () => {
  const { window } = await paint({ current: several() });
  const sel = list(window);
  assert.equal(shown(sel), true);
  assert.equal(sel.disabled, false);
  assert.deepEqual(entries(sel),
    [["", window.t("knowledge.rerank.choose")], ["bge", "bge"], ["qwen", "qwen"]]);
  assert.equal(sel.value, "");
  assert.equal(sel.getAttribute("aria-label"), "Reranker model");
  assert.equal(panel(window).status.textContent, window.t("knowledge.rerank.status.chooseOne"));
  assert.match(panel(window).status.textContent, /Choose one in the list/);
});

test("choosing a reranker PATCHes rag_rerank_model and repaints the card", async () => {
  const { window, calls } = await paint({ current: several() });
  const sel = list(window);
  sel.value = "qwen";
  sel.dispatchEvent(new window.Event("change"));
  for (let i = 0; i < 8; i++) await tick();
  const patch = calls.find((c) => c.url.endsWith("/v1/config") && c.opts.method === "PATCH");
  assert.ok(patch, "a config PATCH was sent");
  assert.deepEqual(JSON.parse(patch.opts.body), { rag_rerank_model: "qwen" });
  assert.match(panel(window).status.textContent, /Reranking the best 20 matches with qwen/);
  assert.deepEqual(entries(sel), [["bge", "bge"], ["qwen", "qwen"]]);
  assert.equal(sel.value, "qwen");
});

test("one reranker installed and none configured: no list", async () => {
  const { window } = await paint({ current: several({ installed: ["qwen"], model: "qwen", note: null }) });
  assert.equal(shown(list(window)), false);
});

test("a configured name that is not an installed reranker stays visible", async () => {
  const { window } = await paint({ current: several({ installed: ["qwen"], configured: "ghost",
    note: "Model 'ghost' is not registered." }) });
  const sel = list(window);
  assert.equal(shown(sel), true);
  assert.equal(sel.value, "ghost");
  assert.deepEqual(entries(sel),
    [["ghost", window.t("knowledge.rerank.optionNotInstalled", { name: "ghost" })], ["qwen", "qwen"]]);
});

test("without the right to change settings the toggle and the list are disabled", async () => {
  const { window } = await paint({ current: several({ can_change: false }) });
  assert.equal(panel(window).box.disabled, true);
  assert.equal(list(window).disabled, true);
});

test("a model that failed its check is marked in the list and warned about when picked", async () => {
  const { window } = await paint({ current: several(), models: [
    { name: "bge" }, { name: "qwen", scan_problem: "unsafe-file", load_warning: "qwen failed its check" }] });
  const sel = list(window);
  assert.notEqual(sel.options[2].textContent, "qwen");
  assert.ok(sel.options[2].textContent.endsWith("] qwen"), sel.options[2].textContent);
  sel.value = "qwen";
  sel.dispatchEvent(new window.Event("change"));
  for (let i = 0; i < 8; i++) await tick();
  assert.match(sel.nextElementSibling.textContent, /qwen failed its check/);
});
