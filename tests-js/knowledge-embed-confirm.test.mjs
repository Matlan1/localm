// SPDX-License-Identifier: AGPL-3.0-or-later
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

// Switching the embedding model dry-runs first (POST without confirm); if that
// names affected collections the user is asked, then a second POST with
// confirm:true makes the change.

const tick = () => new Promise((r) => setTimeout(r, 0));

// node --test applies no per-test timeout, so an await on a never-settling
// promise hangs the whole suite rather than failing. Bound every wait on a
// dismissal-confirm promise with this instead of a bare await.
const settles = (p, ms = 2000) =>
  Promise.race([p, new Promise((r) => setTimeout(() => r("__PENDING__"), ms))]);

async function waitFor(fn, timeout = 15000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) {
    if (fn()) return true;
    await new Promise((r) => setTimeout(r, 15));
  }
  return false;
}

// collectionsAfterSwitch, when given, is returned by GET /api/rag/collections
// only once the confirm:true POST has gone out - so a caller can distinguish
// the boot-time fetch (and any pre-switch fetch) from one made after the
// switch actually completed, instead of a payload that never changes.
function setup({ dryRun, jobOk = true, collectionsAfterSwitch } = {}) {
  const calls = [];
  let switched = false;
  const fetchImpl = async (url, opts = {}) => {
    const u = String(url);
    calls.push({ url: u, opts });
    if (u.includes("/api/rag/embedding") && opts.method === "POST") {
      const body = JSON.parse(opts.body);
      if (!body.confirm) {
        return { ok: true, status: 200, text: async () => "", json: async () => dryRun };
      }
      switched = true;
      return { ok: true, status: 200, text: async () => "", json: async () => ({ job_id: "j1" }) };
    }
    if (u.includes("/api/rag/embedding"))
      return { ok: true, status: 200, text: async () => "", json: async () => ({
        status: "ready", model: "bge-small-en-v1.5", dim: 384, internal: [], error: null }) };
    if (u.includes("/api/models"))
      return { ok: true, status: 200, text: async () => "", json: async () => ({ models: [] }) };
    if (u.includes("/api/rag/collections") && switched && collectionsAfterSwitch) {
      return { ok: true, status: 200, text: async () => "", json: async () => ({ collections: collectionsAfterSwitch }) };
    }
    return { ok: true, status: 200, text: async () => "", json: async () => ({ collections: [] }) };
  };
  const { window } = loadAppWithPages({ fetchImpl });
  runScript(window, `streamJob = () => Promise.resolve({ status: "${jobOk ? "done" : "failed"}" });`);
  return { window, calls };
}

function confirmBody(calls) {
  const c = calls.find((x) => x.url.includes("/api/rag/embedding") && x.opts.method === "POST"
    && JSON.parse(x.opts.body).confirm);
  return c ? JSON.parse(c.opts.body) : null;
}

test("nothing affected: no modal, dry-run then confirm both fire, job runs", async () => {
  const { window, calls } = setup({
    dryRun: { needs_confirm: true, model: "new-model", collections: [],
              note: "No existing collection currently has embeddings, so switching "
                    + "to 'new-model' has nothing to invalidate." },
  });
  runScript(window, `applyEmbeddingModel("new-model");`);
  await tick(); await tick(); await tick(); await tick(); await tick();

  const modal = window.document.getElementById("modal");
  assert.equal(modal.style.display, "none", "no confirm modal when nothing is affected");
  const dryCalls = calls.filter((c) => c.url.includes("/api/rag/embedding")
    && c.opts.method === "POST" && !JSON.parse(c.opts.body).confirm);
  assert.equal(dryCalls.length, 1, "exactly one dry-run POST");
  const confirmed = confirmBody(calls);
  assert.ok(confirmed, "the confirmed POST was sent");
  assert.equal(confirmed.model, "new-model");
});

test("affected collections: the confirm modal shows them before any confirmed POST", async () => {
  const { window, calls } = setup({
    dryRun: {
      needs_confirm: true, model: "new-model",
      collections: [{ name: "docs", built_with: "old-model", n_chunks: 42 }],
      note: "Switching to 'new-model' may invalidate the semantic search of "
            + "1 existing collection(s) until they are re-embedded.",
    },
  });
  runScript(window, `applyEmbeddingModel("new-model");`);
  await tick(); await tick(); await tick();

  const modal = window.document.getElementById("modal");
  assert.notEqual(modal.style.display, "none", "confirm modal is shown");
  assert.match(modal.textContent, /may invalidate/);
  assert.match(modal.textContent, /docs/);
  assert.match(modal.textContent, /old-model/);
  assert.match(modal.textContent, /42 passages/);
  assert.equal(confirmBody(calls), null, "no confirmed POST before the user answers");
});

test("confirming the modal sends the confirm:true POST and runs the job", async () => {
  const { window, calls } = setup({
    dryRun: {
      needs_confirm: true, model: "new-model",
      collections: [{ name: "docs", built_with: "old-model", n_chunks: 42 }],
      note: "may invalidate",
    },
  });
  runScript(window, `applyEmbeddingModel("new-model");`);
  await tick(); await tick();

  const buttons = [...window.document.getElementById("modal").querySelectorAll("button")];
  const ok = buttons.find((b) => b.textContent.includes("Switch anyway"));
  assert.ok(ok, "the confirm button is present");
  ok.onclick();
  await tick(); await tick(); await tick(); await tick();

  const confirmed = confirmBody(calls);
  assert.ok(confirmed, "the confirmed POST was sent after clicking through");
  assert.equal(confirmed.model, "new-model");
  assert.equal(confirmed.confirm, true);
});

test("cancelling the modal sends no confirmed POST and no job", async () => {
  const { window, calls } = setup({
    dryRun: {
      needs_confirm: true, model: "new-model",
      collections: [{ name: "docs", built_with: "old-model", n_chunks: 42 }],
      note: "may invalidate",
    },
  });
  runScript(window, `applyEmbeddingModel("new-model");`);
  await tick(); await tick();

  const buttons = [...window.document.getElementById("modal").querySelectorAll("button")];
  const cancel = buttons.find((b) => b.textContent.includes("Cancel"));
  assert.ok(cancel, "the cancel button is present");
  cancel.onclick();
  await tick(); await tick(); await tick();

  assert.equal(confirmBody(calls), null, "cancelling never sends the confirmed POST");
  const log = window.document.getElementById("kb-embed-log");
  assert.match(log.textContent, /Cancelled/);
});

// --------------------------------------------------------------------------- //
//  Dismissing via the shared modal chrome (the x, or Escape) must be a   //
//  decline, exactly like Cancel - not a promise that never settles.           //
// --------------------------------------------------------------------------- //

test("dismissing the modal via the x/Escape cancels and re-enables Apply", async () => {
  const { window, calls } = setup({
    dryRun: {
      needs_confirm: true, model: "new-model",
      collections: [{ name: "docs", built_with: "old-model", n_chunks: 42 }],
      note: "may invalidate",
    },
  });
  const apply = window.document.getElementById("kb-embed-apply");
  runScript(window, `applyEmbeddingModel("new-model");`);
  await tick(); await tick();

  assert.notEqual(window.document.getElementById("modal").style.display, "none");
  assert.equal(apply.disabled, true, "Apply is disabled while the switch is in flight");

  // The shared chrome's own dismiss: it ONLY sets display:none.
  window.document.getElementById("modal").style.display = "none";

  const deadline = Date.now() + 15000;
  while (apply.disabled && Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 25));
  }

  assert.equal(apply.disabled, false,
    "dismissing the confirm left Apply disabled for the rest of the page session");
  assert.equal(confirmBody(calls), null, "a dismissal never sends the confirmed POST");
  const log = window.document.getElementById("kb-embed-log");
  assert.match(log.textContent, /Cancelled/);
});

test("kbConfirmAddRoots: an x/Escape dismissal resolves false", async () => {
  const { window } = setup({ dryRun: {} });
  const p = window.kbConfirmAddRoots(["C:/somewhere"]);
  await tick();
  assert.notEqual(window.document.getElementById("modal").style.display, "none",
    "the modal must actually be open, or this test proves nothing");
  window.document.getElementById("modal").style.display = "none";
  assert.equal(await settles(p), false,
    "__PENDING__ means the promise never settled: the caller is stuck forever");
});

test("kbConfirmReembed: an x/Escape dismissal resolves false", async () => {
  const { window } = setup({ dryRun: {} });
  const p = window.kbConfirmReembed("docs");
  await tick();
  assert.notEqual(window.document.getElementById("modal").style.display, "none",
    "the modal must actually be open, or this test proves nothing");
  window.document.getElementById("modal").style.display = "none";
  assert.equal(await settles(p), false,
    "__PENDING__ means the promise never settled: the caller is stuck forever");
});

test("kbConfirmRepair: an x/Escape dismissal resolves false", async () => {
  const { window } = setup({ dryRun: {} });
  const p = window.kbConfirmRepair("docs", "needs a full re-embed");
  await tick();
  assert.notEqual(window.document.getElementById("modal").style.display, "none",
    "the modal must actually be open, or this test proves nothing");
  window.document.getElementById("modal").style.display = "none";
  assert.equal(await settles(p), false,
    "__PENDING__ means the promise never settled: the caller is stuck forever");
});

test("confirmEmbeddingModelSwitch: an x/Escape dismissal resolves false", async () => {
  const { window } = setup({ dryRun: {} });
  const p = window.confirmEmbeddingModelSwitch("new-model",
    { note: "may invalidate", collections: [] });
  await tick();
  assert.notEqual(window.document.getElementById("modal").style.display, "none",
    "the modal must actually be open, or this test proves nothing");
  window.document.getElementById("modal").style.display = "none";
  assert.equal(await settles(p), false,
    "__PENDING__ means the promise never settled: the caller is stuck forever");
});

test("applyEmbeddingModel refreshes collections table after a successful switch", async () => {
  const collectionsGets = (calls) => calls.filter((c) => c.url.includes("/api/rag/collections")
    && (!c.opts.method || c.opts.method === "GET"));
  const AFTER_SWITCH = [{ name: "docs-post-switch", n_docs: 3, n_chunks: 7, has_vectors: true }];
  const { window, calls } = setup({
    dryRun: { needs_confirm: true, model: "new-model", collections: [],
              note: "nothing to invalidate" },
    collectionsAfterSwitch: AFTER_SWITCH,
  });

  // The page's own start is over first, so that none of its requests is mistaken
  // for the switch's own re-fetch below.
  assert.ok(await waitFor(() => window.__localmModelsReady), "the page has started");
  await window.__localmModelsReady;
  const before = calls.length;

  runScript(window, `applyEmbeddingModel("new-model");`);
  const table = window.document.getElementById("kb-table");
  const rendered = await waitFor(() => table.textContent.includes("docs-post-switch"));

  const collectionsCallsAfterSwitch = collectionsGets(calls.slice(before));
  assert.ok(collectionsCallsAfterSwitch.length >= 1,
    "refreshKnowledgePage re-fetched collections after the switch completed, " +
    "not merely at boot");
  assert.ok(rendered,
    "the collections table re-rendered from the post-switch fetch (the fix " +
    "for stale 're-embed needed' badges after an embedding-model switch)");
  assert.match(table.textContent, /docs-post-switch/);
});

