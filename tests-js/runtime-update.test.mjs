// SPDX-License-Identifier: AGPL-3.0-or-later
// The Settings "Inference runtime" block: the GUI's whole form of
// `localm setup-llama`. Check surfaces what is provisioned; the action button
// installs, switches backend, or moves to a named build, and says which of
// those it is about to do before you press it.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { loadAppWithPages, runScript } from "./harness.mjs";

function makeFetch(routes) {
  return async (url, opts = {}) => {
    const u = String(url);
    for (const [frag, resp] of routes) {
      if (u.includes(frag)) {
        const body = typeof resp === "function" ? resp(opts) : resp;
        return { ok: true, status: 200, text: async () => "", json: async () => body };
      }
    }
    return { ok: true, status: 200, text: async () => "",
      json: async () => ({ models: [], active: "", conversations: [], plugins: [] }) };
  };
}

const DE = JSON.parse(readFileSync(
  new URL("../localm/plugins/gui/static/i18n/de.json", import.meta.url), "utf8"));

/** Wait until *ready* returns true, at most 10 s; the assertion after it says what is missing. */
async function until(ready) {
  for (let i = 0; i < 400 && !ready(); i++) await new Promise((r) => setTimeout(r, 25));
}

async function flush() {
  await new Promise((r) => setTimeout(r, 0));
  await new Promise((r) => setTimeout(r, 0));
}

const INSTALLED_VULKAN = { installed: true, backend: "vulkan", current: "b10300",
  target: "b10361", newer: true, pinned: null, previous: null };
const NOTHING_INSTALLED = { installed: false, backend: null, current: null,
  target: null, newer: false, pinned: null, previous: null };

/** Stub the job stream so a provision completes without a real subprocess.
 *  `status` is what the job ends with. */
function stubJobStream(window, status = "done", lines = ["Fetching release b10361 ..."]) {
  runScript(window, `streamJob = (id, onLine) => {
    ${JSON.stringify(lines)}.forEach((line) => onLine(line, line));
    return Promise.resolve({ status: ${JSON.stringify(status)} });
  };`);
}

/** Stub the in-page confirm. Records the call and (by default) accepts, so a
 *  test can assert BOTH that a confirm was demanded and what happened after. */
function stubConfirm(window, { accept = true } = {}) {
  window.__confirmCall = null;
  runScript(window, `confirmDanger = (title, message, label, onConfirm) => {
    window.__confirmCall = { title, message, label };
    if (${accept ? "true" : "false"}) onConfirm();
  };`);
}

function pick(doc, window, backend) {
  const sel = doc.getElementById("runtime-backend");
  sel.value = backend;
  sel.dispatchEvent(new window.Event("change"));
}

function typeTag(doc, window, tag) {
  const el = doc.getElementById("runtime-tag");
  el.value = tag;
  el.dispatchEvent(new window.Event("input"));
}

// --------------------------------------------------------------------------- //
//  Check                                                                       //
// --------------------------------------------------------------------------- //

test("Runtime: check surfaces a different build and reveals 'Update runtime'", async () => {
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", INSTALLED_VULKAN],
  ]) });
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  assert.match(doc.getElementById("runtime-update-status").textContent, /b10361/);
  const btn = doc.getElementById("runtime-update-apply");
  assert.equal(btn.hidden, false);
  assert.equal(btn.textContent, "Update runtime");
});

test("Runtime: the Backend list offers only the backends the check lists", async () => {
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", { ...INSTALLED_VULKAN, backends: ["auto", "vulkan", "cuda", "cpu"] }],
  ]) });
  const doc = window.document;
  pick(doc, window, "metal");
  doc.getElementById("runtime-update-check").click();
  await flush();
  const offered = [...doc.getElementById("runtime-backend").options]
    .filter((o) => !o.hidden && !o.disabled).map((o) => o.value);
  assert.deepEqual(offered, ["", "auto", "vulkan", "cuda", "cpu"]);
  assert.equal(doc.getElementById("runtime-backend").value, "",
    "a pick the check does not list goes back to keeping the installed backend");
  assert.equal(doc.getElementById("runtime-update-apply").textContent, "Update runtime");
});

test("Runtime: a check without a backends list offers every backend", async () => {
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", INSTALLED_VULKAN],
  ]) });
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  const sel = doc.getElementById("runtime-backend");
  assert.equal([...sel.options].filter((o) => o.hidden || o.disabled).length, 0);
  assert.equal(sel.options.length, 9);
});

test("Runtime: up to date hides the button", async () => {
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", { ...INSTALLED_VULKAN, current: "b10361", newer: false }],
  ]) });
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  assert.match(doc.getElementById("runtime-update-status").textContent, /Up to date/);
  assert.equal(doc.getElementById("runtime-update-apply").hidden, true);
});

test("Runtime: a pin is reported on BOTH the up-to-date and the newer reading", async () => {
  // The pin suffix is the one branch of this status line no other test covers,
  // and it is shared by both readings - a user who pinned a build away from a
  // broken release must be able to see that is why they are being offered what
  // they are being offered.
  for (const [payload, want] of [
    [{ ...INSTALLED_VULKAN, pinned: "b10300" }, /Pinned to b10300\./],
    [{ ...INSTALLED_VULKAN, current: "b10361", newer: false, pinned: "b10361" }, /Pinned to b10361\./],
  ]) {
    const { window } = loadAppWithPages({ fetchImpl: makeFetch([
      ["/api/runtime/check", payload],
    ]) });
    const doc = window.document;
    doc.getElementById("runtime-update-check").click();
    await flush();
    assert.match(doc.getElementById("runtime-update-status").textContent, want);
  }
});

test("Runtime: nothing installed INVITES an install rather than sending the user to a terminal", async () => {
  // This is the behaviour the whole unit exists for. It used to read "run setup
  // first" and hide the button, because the route refused to provision anything
  // on a box with no runtime - which is exactly the box that needs it, and the
  // one whose user has no terminal open.
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", NOTHING_INSTALLED],
  ]) });
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  const status = doc.getElementById("runtime-update-status").textContent;
  assert.match(status, /No llama\.cpp runtime is installed yet/);
  assert.doesNotMatch(status, /run setup first/);
  const btn = doc.getElementById("runtime-update-apply");
  assert.equal(btn.hidden, false, "the install action must be offered");
  assert.equal(btn.textContent, "Install runtime");
});

test("Runtime: opening Settings reports the state without pressing 'Check'", async () => {
  // A user with NO runtime should not have to press a button labelled "check
  // for an UPDATE" to find out they can install one. dispatch.js drives this.
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", NOTHING_INSTALLED],
  ]) });
  const doc = window.document;
  assert.equal(doc.getElementById("runtime-update-status").hidden, true,
    "nothing is claimed before the page is opened");
  window.onViewShown("settings");
  await flush();
  assert.match(doc.getElementById("runtime-update-status").textContent,
    /No llama\.cpp runtime is installed yet/);
});

// --------------------------------------------------------------------------- //
//  The button says what it will do                                             //
// --------------------------------------------------------------------------- //

test("Runtime: the label follows the selection, with no round trip", async () => {
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", INSTALLED_VULKAN],
  ]) });
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  const btn = doc.getElementById("runtime-update-apply");

  pick(doc, window, "cuda");
  assert.equal(btn.textContent, "Switch to cuda");
  assert.equal(btn.hidden, false);

  pick(doc, window, "vulkan");   // the one already installed
  assert.equal(btn.textContent, "Reinstall vulkan",
    "re-provisioning the SAME backend is a repair, not a switch");

  pick(doc, window, "auto");
  assert.equal(btn.textContent, "Re-detect and reinstall");

  pick(doc, window, "");         // back to "Keep the installed backend"
  assert.equal(btn.textContent, "Update runtime");

  typeTag(doc, window, "b10355");
  assert.equal(btn.textContent, "Install build b10355");
  assert.equal(btn.hidden, false);
});

test("Runtime: an explicit choice stays actionable even when the CHECK failed", async () => {
  // The recoverability property. A box whose runtime is broken or absent is
  // exactly the one whose check cannot answer - if a failed read hid the
  // button, the only route to a repair would vanish precisely when needed.
  const { window } = loadAppWithPages({ fetchImpl: async (url) => {
    if (String(url).includes("/api/runtime/check")) {
      return { ok: false, status: 500, statusText: "Internal Server Error",
        json: async () => ({ detail: "probe exploded" }) };
    }
    return makeFetch([])(url);
  } });
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  assert.match(doc.getElementById("runtime-update-status").textContent, /probe exploded/);
  const btn = doc.getElementById("runtime-update-apply");
  assert.equal(btn.hidden, true, "with no selection there is nothing to promise");

  pick(doc, window, "vulkan");
  assert.equal(btn.hidden, false, "an explicit pick is still actionable");
  assert.equal(btn.textContent, "Install vulkan",
    "and it must not claim to 'switch', which is not knowable here");
});

// --------------------------------------------------------------------------- //
//  Provisioning                                                                //
// --------------------------------------------------------------------------- //

test("Runtime: an untouched card still POSTs the plain re-provision it always did", async () => {
  const bodies = [];
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", INSTALLED_VULKAN],
    ["/api/runtime/update", (opts) => { bodies.push(opts.body); return { job_id: "j1" }; }],
  ]) });
  stubJobStream(window);
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  doc.getElementById("runtime-update-apply").click();
  await flush();
  assert.deepEqual(JSON.parse(bodies[0]), {},
    "no backend, no tag: the body must not invent a request the user did not make");
  assert.match(doc.getElementById("runtime-update-log").textContent, /Fetching release/);
});

test("Runtime: a first install POSTs the chosen backend and does NOT confirm", async () => {
  const bodies = [];
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", NOTHING_INSTALLED],
    ["/api/runtime/update", (opts) => { bodies.push(opts.body); return { job_id: "j1" }; }],
  ]) });
  stubJobStream(window);
  stubConfirm(window);
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  pick(doc, window, "cuda");
  doc.getElementById("runtime-update-apply").click();
  await flush();
  assert.deepEqual(JSON.parse(bodies[0]), { backend: "cuda" });
  assert.equal(window.__confirmCall, null,
    "there is nothing to lose on a box with no runtime, so nothing to confirm");
});

test("Runtime: switching backend on a PROVISIONED box confirms first", async () => {
  const bodies = [];
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", INSTALLED_VULKAN],
    ["/api/runtime/update", (opts) => { bodies.push(opts.body); return { job_id: "j1" }; }],
  ]) });
  stubJobStream(window);
  stubConfirm(window);
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  pick(doc, window, "cuda");
  doc.getElementById("runtime-update-apply").click();
  await flush();
  assert.ok(window.__confirmCall, "a switch replaces a working runtime - confirm it");
  assert.match(window.__confirmCall.message, /vulkan/);
  assert.match(window.__confirmCall.message, /cuda/);
  assert.deepEqual(JSON.parse(bodies[0]), { backend: "cuda" });
});

test("Runtime: declining the switch confirm sends nothing", async () => {
  const bodies = [];
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", INSTALLED_VULKAN],
    ["/api/runtime/update", (opts) => { bodies.push(opts.body); return { job_id: "j1" }; }],
  ]) });
  stubJobStream(window);
  stubConfirm(window, { accept: false });
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  pick(doc, window, "cuda");
  doc.getElementById("runtime-update-apply").click();
  await flush();
  assert.ok(window.__confirmCall);
  assert.deepEqual(bodies, [], "cancelling must not provision anything");
});

test("Runtime: a same-backend reinstall does not confirm", async () => {
  const bodies = [];
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", INSTALLED_VULKAN],
    ["/api/runtime/update", (opts) => { bodies.push(opts.body); return { job_id: "j1" }; }],
  ]) });
  stubJobStream(window);
  stubConfirm(window);
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  pick(doc, window, "vulkan");
  doc.getElementById("runtime-update-apply").click();
  await flush();
  assert.equal(window.__confirmCall, null,
    "this is what the button has always done - do not start nagging about it");
  assert.deepEqual(JSON.parse(bodies[0]), { backend: "vulkan" });
});

test("Runtime: a build tag is sent, and the selection is cleared once carried out", async () => {
  const bodies = [];
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", INSTALLED_VULKAN],
    ["/api/runtime/update", (opts) => { bodies.push(opts.body); return { job_id: "j1" }; }],
  ]) });
  stubJobStream(window);
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  typeTag(doc, window, " b10355 ");
  doc.getElementById("runtime-update-apply").click();
  await flush();
  assert.deepEqual(JSON.parse(bodies[0]), { tag: "b10355" }, "trimmed, as the route expects");
  assert.equal(doc.getElementById("runtime-tag").value, "",
    "a request that has been carried out must stop being offered");
  assert.equal(doc.getElementById("runtime-backend").value, "");
});

test("Runtime: a failed provision shows the job's own reason and keeps the retry", async () => {
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", INSTALLED_VULKAN],
    ["/api/runtime/update", { job_id: "j2" }],
  ]) });
  stubJobStream(window, "failed",
    ["Cannot replace the installed runtime: it is in use."]);
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  doc.getElementById("runtime-update-apply").click();
  await flush();
  assert.match(doc.getElementById("runtime-update-status").textContent, /The runtime is in use, so it was not replaced/);
  const btn = doc.getElementById("runtime-update-apply");
  assert.equal(btn.hidden, false, "the user has to be able to retry");
  assert.equal(btn.disabled, false);
});

test("Runtime: a 400 from the route is reported, and no job is streamed", async () => {
  // The route validates backend and tag against setup_llama's own definitions,
  // so a refusal arrives BEFORE a job exists. Nothing may claim otherwise.
  let streamed;
  const { window } = loadAppWithPages({ fetchImpl: async (url, opts = {}) => {
    if (String(url).includes("/api/runtime/update")) {
      return { ok: false, status: 400, statusText: "Bad Request",
        json: async () => ({ detail: "Unknown backend 'rocm'. One of: auto, vulkan, ..." }) };
    }
    return makeFetch([["/api/runtime/check", INSTALLED_VULKAN]])(url, opts);
  } });
  runScript(window, "streamJob = () => { window.__streamed = (window.__streamed || 0) + 1; " +
    "return Promise.resolve({ status: 'done' }); };");
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  doc.getElementById("runtime-update-apply").click();
  await flush();
  assert.match(doc.getElementById("runtime-update-status").textContent, /Unknown backend/);
  streamed = window.__streamed || 0;
  assert.equal(streamed, 0, "a 400 means no job was created - do not stream one");
  assert.equal(doc.getElementById("runtime-update-log").style.display, "none");
});

test("Runtime: a 409 (already running) is reported without a job stream", async () => {
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([]) });
  window.fetch = async (url, opts = {}) => {
    if (String(url).includes("/api/runtime/update")) {
      return { ok: false, status: 409, statusText: "Conflict",
        json: async () => ({ detail: "A runtime update is already running." }) };
    }
    return makeFetch([])(url, opts);
  };
  const doc = window.document;
  doc.getElementById("runtime-update-apply").click();
  await flush();
  assert.match(doc.getElementById("runtime-update-status").textContent,
    /A runtime update is already running/);
});

// --------------------------------------------------------------------------- //
//  Roll back (S12: the GUI form of `setup-llama --rollback`)                   //
// --------------------------------------------------------------------------- //

const INSTALLED_WITH_PREVIOUS = { ...INSTALLED_VULKAN, current: "b10361",
  target: "b10361", newer: false, previous: "b10300" };

test("Runtime: a recorded previous build reveals Roll back and names it", async () => {
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", INSTALLED_WITH_PREVIOUS],
  ]) });
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  const btn = doc.getElementById("runtime-rollback");
  assert.equal(btn.hidden, false);
  assert.match(doc.getElementById("runtime-rollback-status").textContent, /b10300/);
});

test("Runtime: no previous build keeps Roll back hidden", async () => {
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", INSTALLED_VULKAN],   // previous: null
  ]) });
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  assert.equal(doc.getElementById("runtime-rollback").hidden, true);
  assert.equal(doc.getElementById("runtime-rollback-status").hidden, true);
});

test("Runtime: nothing installed keeps Roll back hidden even if 'previous' were set", async () => {
  // installed:false must win over any stray previous value - there is no
  // backend to roll back FOR.
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", { ...NOTHING_INSTALLED, previous: "b10300" }],
  ]) });
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  assert.equal(doc.getElementById("runtime-rollback").hidden, true);
});

test("Runtime: Roll back confirms first, names the backend and target build", async () => {
  const bodies = [];
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", INSTALLED_WITH_PREVIOUS],
    ["/api/runtime/update", (opts) => { bodies.push(opts.body); return { job_id: "j1" }; }],
  ]) });
  stubJobStream(window, "done", ["Rolling back the vulkan runtime to llama.cpp b10300 ..."]);
  stubConfirm(window);
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  doc.getElementById("runtime-rollback").click();
  await flush();
  assert.ok(window.__confirmCall, "a rollback replaces a working runtime - confirm it");
  assert.match(window.__confirmCall.message, /vulkan/);
  assert.match(window.__confirmCall.message, /b10300/);
  assert.deepEqual(JSON.parse(bodies[0]), { rollback: true },
    "no backend/tag: the button rolls back whatever is installed");
  assert.match(doc.getElementById("runtime-update-log").textContent, /Rolling back/);
});

test("Runtime: declining the rollback confirm sends nothing", async () => {
  const bodies = [];
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", INSTALLED_WITH_PREVIOUS],
    ["/api/runtime/update", (opts) => { bodies.push(opts.body); return { job_id: "j1" }; }],
  ]) });
  stubJobStream(window);
  stubConfirm(window, { accept: false });
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  doc.getElementById("runtime-rollback").click();
  await flush();
  assert.ok(window.__confirmCall);
  assert.deepEqual(bodies, [], "cancelling must not roll back anything");
});

test("Runtime: a failed rollback shows the job's reason and keeps the button", async () => {
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", INSTALLED_WITH_PREVIOUS],
    ["/api/runtime/update", { job_id: "j2" }],
  ]) });
  stubJobStream(window, "failed", ["Cannot replace the installed runtime: it is in use."]);
  stubConfirm(window);
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  doc.getElementById("runtime-rollback").click();
  await flush();
  assert.match(doc.getElementById("runtime-update-status").textContent, /The runtime is in use, so it was not replaced/);
  const btn = doc.getElementById("runtime-rollback");
  assert.equal(btn.hidden, false, "the user has to be able to retry");
  assert.equal(btn.disabled, false);
});

// --------------------------------------------------------------------------- //
//  A recorded backend choice that is not the installed backend                 //
// --------------------------------------------------------------------------- //

const CUDA_NOT_IN_USE = { ...INSTALLED_VULKAN, newer: false, current: "b10361",
  requested: "cuda", requested_reason: "the cuda build could not be used here: no GPU device" };

test("Runtime: a recorded choice that is not installed is shown with its reason", async () => {
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", CUDA_NOT_IN_USE],
  ]) });
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  const box = doc.getElementById("runtime-choice");
  assert.equal(box.hidden, false);
  const text = doc.getElementById("runtime-choice-text").textContent;
  assert.match(text, /cuda/);
  assert.match(text, /vulkan/);
  assert.match(text, /no GPU device/);
  assert.equal(doc.getElementById("runtime-choice-retry").textContent, "Retry cuda");
  assert.equal(doc.getElementById("runtime-choice-keep").textContent, "Keep vulkan");
});

test("Runtime: no recorded choice keeps the choice row hidden", async () => {
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", { ...INSTALLED_VULKAN, requested: null, requested_reason: null }],
  ]) });
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  assert.equal(doc.getElementById("runtime-choice").hidden, true);
});

test("Runtime: Retry provisions the recorded choice", async () => {
  const bodies = [];
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", CUDA_NOT_IN_USE],
    ["/api/runtime/update", (opts) => { bodies.push(opts.body); return { job_id: "j1" }; }],
  ]) });
  stubJobStream(window);
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  doc.getElementById("runtime-choice-retry").click();
  await flush();
  assert.deepEqual(JSON.parse(bodies[0]), { backend: "cuda" });
});

test("Runtime: Keep POSTs /api/runtime/keep and re-checks", async () => {
  const keeps = [];
  let checks = 0;
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", () => { checks += 1; return CUDA_NOT_IN_USE; }],
    ["/api/runtime/keep", (opts) => { keeps.push(opts.method); return { backend: "vulkan", dropped: "cuda" }; }],
  ]) });
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  const before = checks;
  doc.getElementById("runtime-choice-keep").click();
  await flush();
  await flush();
  assert.deepEqual(keeps, ["POST"]);
  assert.ok(checks > before, "the card re-checks after keeping");
});

test("Runtime: a job that ends on a fallback says the choice was not used", async () => {
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", CUDA_NOT_IN_USE],
    ["/api/runtime/update", () => ({ job_id: "j1" })],
  ]) });
  stubJobStream(window, "done");
  stubConfirm(window);
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  pick(doc, window, "cuda");
  doc.getElementById("runtime-update-apply").click();
  await flush();
  await flush();
  const status = doc.getElementById("runtime-update-status").textContent;
  assert.match(status, /Your choice cuda is not in use/);
  assert.doesNotMatch(status, /Runtime provisioned/);
});

// What /api/backend says about an RX 580 and about an RX 9070 XT.
const RX580 = { installed: null, vendor: "amd", vendors: ["amd"], recommended: "vulkan",
  gpu_state: "found", cards: ["AMD Radeon RX 580"], builds: [
    { key: "vulkan", verdict: "best", reason: "driver-only", card: "RX 580", found: "" },
    { key: "cpu", verdict: "runs", reason: "processor", card: "RX 580", found: "" },
    { key: "amd-rocm", verdict: "other", reason: "amd-no-build", card: "RX 580", found: "" },
    { key: "cuda", verdict: "other", reason: "needs-nvidia", card: "", found: "" }] };
const RX9070 = { installed: "vulkan", vendor: "amd", vendors: ["amd"], recommended: "amd-rocm",
  gpu_state: "found", cards: ["AMD Radeon RX 9070 XT"], builds: [
    { key: "amd-rocm", verdict: "best", reason: "amd-build", card: "RX 9070 XT", found: "" },
    { key: "hip", verdict: "runs", reason: "hip-beside-amd-rocm", card: "RX 9070 XT", found: "" },
    { key: "vulkan", verdict: "runs", reason: "driver-only-beside", card: "RX 9070 XT", found: "" },
    { key: "cpu", verdict: "runs", reason: "processor", card: "RX 9070 XT", found: "" },
    { key: "cuda", verdict: "other", reason: "needs-nvidia", card: "", found: "" },
    { key: "sycl", verdict: "other", reason: "needs-intel", card: "", found: "" }] };

for (const [wanted, sentence] of [["cuda", /cuda: needs an NVIDIA card\./],
  ["amd-rocm", /amd-rocm: has no build for your RX 580\./]]) {
  test(`Runtime: ${wanted} on an RX 580 warns before installing`, async () => {
    const bodies = [];
    const { window } = loadAppWithPages({ fetchImpl: makeFetch([
      ["/api/runtime/check", NOTHING_INSTALLED],
      ["/api/backend", RX580],
      ["/api/runtime/update", (opts) => { bodies.push(opts.body); return { job_id: "j1" }; }],
    ]) });
    stubJobStream(window);
    stubConfirm(window, { accept: false });
    const doc = window.document;
    doc.getElementById("runtime-update-check").click();
    await flush();
    pick(doc, window, wanted);
    doc.getElementById("runtime-update-apply").click();
    await flush();
    await flush();
    assert.ok(window.__confirmCall, "a build for other hardware is confirmed first");
    assert.match(window.__confirmCall.message, sentence);
    assert.equal(bodies.length, 0, "declining sends nothing");
  });
}

for (const [name, payload, wanted] of [["a build that runs here", RX580, "vulkan"],
  ["a card that was not read", { ...RX580, gpu_state: "unknown", cards: [], builds: [
    { key: "cuda", verdict: "unknown", reason: "for-nvidia", card: "", found: "" }] }, "cuda"],
  ["the installed sycl on older Intel graphics", { installed: "sycl", gpu_state: "found",
    cards: ["Intel UHD Graphics 620"], builds: [{ key: "sycl", verdict: "other",
      reason: "intel-older", card: "UHD Graphics 620", found: "" }] }, "sycl"],
  ["a server that says nothing about builds", { installed: null }, "cuda"]]) {
  test(`Runtime: ${name} is installed without a warning`, async () => {
    const bodies = [];
    const { window } = loadAppWithPages({ fetchImpl: makeFetch([
      ["/api/runtime/check", NOTHING_INSTALLED],
      ["/api/backend", payload],
      ["/api/runtime/update", (opts) => { bodies.push(opts.body); return { job_id: "j1" }; }],
    ]) });
    stubJobStream(window);
    stubConfirm(window, { accept: false });
    const doc = window.document;
    pick(doc, window, wanted);
    doc.getElementById("runtime-update-apply").click();
    await flush();
    await flush();
    assert.equal(window.__confirmCall, null);
    assert.equal(bodies.length, 1);
  });
}

/** The Backend list as the page shows it: "group > text" per option. */
function listed(doc) {
  return [...doc.getElementById("runtime-backend").options].filter((o) => !o.hidden)
    .map((o) => (o.parentElement.tagName === "OPTGROUP" ? `${o.parentElement.label} > ` : "")
      + o.textContent);
}

test("Runtime: the Backend list speaks about the card of this machine", () => {
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([]) });
  const doc = window.document;
  pick(doc, window, "hip");
  window.dispatchEvent(new window.CustomEvent("localm:backend-info", { detail: RX9070 }));
  runScript(window, `syncRuntimeBackendOptions(["auto", "vulkan", "cuda", "sycl", "hip", "cpu", "amd-rocm"]);`);
  assert.deepEqual(listed(doc), [
    "Keep the installed backend",
    "auto - detect this machine's GPU",
    "Runs on this PC > amd-rocm - the build for your RX 9070 XT, everything included (recommended)",
    "Runs on this PC > hip - for AMD cards without an amd-rocm build, such as RX 5000; also runs on yours",
    "Runs on this PC > vulkan - also runs on your RX 9070 XT, with just its normal driver; try it if amd-rocm has problems (installed)",
    "Runs on this PC > cpu - runs on the processor only",
    "For other hardware > cuda - needs an NVIDIA card",
    "For other hardware > sycl - needs Intel graphics",
  ]);
  assert.equal(doc.getElementById("runtime-card").textContent, "My graphics card: AMD Radeon RX 9070 XT");
  assert.equal(doc.getElementById("runtime-card").hidden, false);
  assert.equal(doc.getElementById("runtime-backend").value, "hip", "the selection stays");
});

test("Runtime: an earlier choice, a card without a name and an installed older sycl are worded", () => {
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([]) });
  const doc = window.document;
  window.dispatchEvent(new window.CustomEvent("localm:backend-info", { detail: {
    installed: "vulkan", requested: "cuda", gpu_state: "found",
    cards: ["NVIDIA GeForce RTX 4060"], unnamed_cards: ["AMD"], builds: [
      { key: "cuda", verdict: "best", reason: "nvidia-build", card: "RTX 4060", found: "", maker: "" },
      { key: "vulkan", verdict: "runs", reason: "driver-only-beside", card: "RTX 4060", found: "", maker: "" },
      { key: "hip", verdict: "needs", reason: "hip-needs-rocm", card: "", found: "", maker: "AMD" }] } }));
  assert.equal(doc.getElementById("runtime-card").textContent,
    "My graphics cards: NVIDIA GeForce RTX 4060, AMD graphics chip");
  const lines = listed(doc);
  assert.ok(lines.includes("Runs on this PC > cuda - for NVIDIA cards, everything included (my earlier choice, recommended)"), lines);
  assert.ok(lines.includes("Runs on this PC > hip - runs on your AMD graphics chip once AMD's ROCm 7 or newer is installed"), lines);
  window.dispatchEvent(new window.CustomEvent("localm:backend-info", { detail: {
    installed: "sycl", requested: null, gpu_state: "found", cards: ["Intel UHD Graphics 620"], builds: [
      { key: "vulkan", verdict: "best", reason: "driver-only", card: "UHD Graphics 620", found: "", maker: "" },
      { key: "sycl", verdict: "other", reason: "intel-older", card: "UHD Graphics 620", found: "", maker: "" }] } }));
  assert.ok(listed(doc).includes("Runs on this PC > sycl - the build you have now; officially for Intel graphics from the 11th generation on (installed)"), listed(doc));
});

test("Runtime: the server's answer words the list, and a new language words it again", async () => {
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/backend", RX9070], ["/i18n/de.json", DE]]) });
  const doc = window.document;
  const amd = () => listed(doc).find((line) => line.includes("amd-rocm - "));
  await until(() => amd().endsWith("(recommended)"));
  assert.equal(amd(), "Runs on this PC > amd-rocm - the build for your RX 9070 XT, everything included (recommended)");
  pick(doc, window, "hip");
  const button = () => doc.getElementById("runtime-update-apply").textContent;
  assert.equal(button(), "Install hip");
  runScript(window, 'setLanguageReloadOpen(true); applyLanguage("de");');
  await until(() => amd().endsWith("(empfohlen)"));
  assert.equal(button(), "hip installieren");
  assert.equal(amd(), "Laufen auf diesem Computer > amd-rocm - die Version für Ihre RX 9070 XT, alles dabei (empfohlen)");
  assert.equal(doc.getElementById("runtime-card").textContent, "Meine Grafikkarte: AMD Radeon RX 9070 XT");
  assert.equal(doc.getElementById("runtime-backend").value, "hip", "the selection stays");
});

test("Runtime: the button names what is picked after every new answer", () => {
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([]) });
  const doc = window.document, sel = doc.getElementById("runtime-backend");
  const button = doc.getElementById("runtime-update-apply");
  pick(doc, window, "cuda");
  for (const picked of ["cuda", "vulkan", "amd-rocm"]) {
    for (const detail of [RX9070, RX580, { ...RX580, gpu_state: "unknown", cards: [] }]) {
      sel.value = picked;
      window.dispatchEvent(new window.CustomEvent("localm:backend-info", { detail }));
      assert.equal(sel.value, picked);
      assert.equal(button.textContent, `Install ${picked}`);
      assert.equal(button.hidden, false);
    }
  }
});

test("Runtime: a second answer rewords the list instead of doubling it", () => {
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([]) });
  const doc = window.document;
  for (const detail of [RX9070, RX9070, RX580]) {
    window.dispatchEvent(new window.CustomEvent("localm:backend-info", { detail }));
  }
  const sel = doc.getElementById("runtime-backend");
  assert.equal(sel.options.length, 9);
  assert.equal(sel.querySelectorAll("optgroup").length, 2);
  assert.equal([...sel.options].find((o) => o.value === "amd-rocm").textContent,
    "amd-rocm - has no build for your RX 580");
});

test("Runtime: a card that was not read gets no recommendation, an old ROCm is named", () => {
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([]) });
  const doc = window.document;
  window.dispatchEvent(new window.CustomEvent("localm:backend-info", { detail: RX9070 }));
  window.dispatchEvent(new window.CustomEvent("localm:backend-info", { detail: {
    installed: null, gpu_state: "unknown", cards: [], builds: [
      { key: "vulkan", verdict: "best", reason: "any-card", card: "", found: "" },
      { key: "cuda", verdict: "unknown", reason: "for-nvidia", card: "", found: "" }] } }));
  assert.equal(doc.querySelectorAll("#runtime-backend optgroup").length, 0, "no heading, no blank line");
  assert.deepEqual(listed(doc).slice(-2), [
    "vulkan - uses your graphics card if its driver supports Vulkan, otherwise the processor",
    "cuda - for NVIDIA cards"]);
  assert.match(doc.getElementById("runtime-card").textContent, /could not read your graphics card/);
  const text = (key) => [...doc.getElementById("runtime-backend").options]
    .find((o) => o.value === key).textContent;
  assert.doesNotMatch(text("vulkan"), /recommended/);
  window.dispatchEvent(new window.CustomEvent("localm:backend-info", { detail: {
    installed: null, gpu_state: "found", cards: ["AMD"], builds: [
      { key: "hip", verdict: "needs", reason: "hip-needs-rocm", card: "", found: "6.4" }] } }));
  assert.equal(text("hip"),
    "hip - runs on your graphics card once AMD's ROCm 7 or newer is installed; found: 6.4");
  window.dispatchEvent(new window.CustomEvent("localm:backend-info", { detail: {
    installed: "vulkan", gpu_state: "found", cards: ["NVIDIA GeForce RTX 3060"], builds: [
      { key: "vulkan", verdict: "best", reason: "driver-only", card: "RTX 3060", found: "", needs: "" },
      { key: "cuda", verdict: "needs", reason: "nvidia-driver", card: "RTX 3060", found: "11.7", needs: "12.0" }] } }));
  assert.equal(text("cuda"), "cuda - runs on your RTX 3060 with a newer NVIDIA driver, one for CUDA 12.0 or newer; found: 11.7");
});

test("Runtime: the check names a runtime loaded from an override", async () => {
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", { ...INSTALLED_VULKAN, newer: false, current: "b10361",
      in_use: "hip", in_use_source: "binary_dir" }],
  ]) });
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  const status = doc.getElementById("runtime-update-status").textContent;
  assert.match(status, /Up to date/);
  assert.match(status, /LocaLM loads hip from the "llama.cpp binary folder" setting/);
});

test("Runtime: a finished provision keeps 'Runtime provisioned.' in front of the re-check's line", async () => {
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/check", { ...INSTALLED_VULKAN, newer: false, current: "b10361" }],
    ["/api/runtime/update", () => ({ job_id: "j1" })],
  ]) });
  stubJobStream(window, "done");
  stubConfirm(window);
  const doc = window.document;
  doc.getElementById("runtime-update-check").click();
  await flush();
  pick(doc, window, "vulkan");
  doc.getElementById("runtime-update-apply").click();
  await flush();
  await flush();
  const status = doc.getElementById("runtime-update-status").textContent;
  assert.match(status, /^Runtime provisioned\. Up to date/);
});

// --------------------------------------------------------------------------- //
//  While the runtime is replaced                                               //
// --------------------------------------------------------------------------- //

/** A job stream that sends *events* and then ends as *end* says, or stays open. */
function stubRuntimeEvents(window, events, end) {
  window.__events = events;
  window.__end = end;
  runScript(window, `streamJob = (id, onLine, p, f, onEvent) => {
    window.__events.forEach((ev) => onEvent(ev));
    return window.__end ? Promise.resolve(window.__end) : new Promise(() => {});
  };`);
}

test("Runtime: the wait for a reply offers to finish now, from the first second", async () => {
  const posted = [];
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/finish", () => { posted.push(1); return {}; }],
    ["/api/runtime/update", { job_id: "j1" }],
    ["/api/runtime/check", INSTALLED_VULKAN],
  ]) });
  const doc = window.document;
  stubRuntimeEvents(window, [{ type: "runtime", state: "waiting", models: ["qwen"], until: 1e9 }], null);
  doc.getElementById("runtime-update-apply").onclick();
  const action = doc.getElementById("runtime-update-action");
  await until(() => !action.hidden);
  assert.equal(action.textContent, "Stop it and finish now");
  assert.match(doc.getElementById("runtime-update-status").textContent, /reply of qwen/);
  action.onclick();
  await until(() => posted.length);
  assert.equal(posted.length, 1);
});

test("Runtime: a model that does not load afterwards is named, never just 'done'", async () => {
  const checks = [INSTALLED_VULKAN, { ...INSTALLED_VULKAN, backend: "cpu" }];
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/update", { job_id: "j1" }],
    ["/api/runtime/check", () => (checks.length > 1 ? checks.shift() : checks[0])],
  ]) });
  const doc = window.document;
  runScript(window, "runtimeUpdateCheck()");
  await until(() => doc.getElementById("runtime-update-status").textContent);
  stubRuntimeEvents(window, [{ type: "runtime", state: "not_loaded", model: "qwen",
    error: "no kernel" }], { status: "done" });
  runScript(window, 'runtimeProvision("cpu", "")');
  await until(() => !doc.getElementById("runtime-update-action").hidden);
  assert.equal(doc.getElementById("runtime-update-status").textContent,
    "The runtime is installed, but qwen does not load with it: no kernel");
  assert.equal(doc.getElementById("runtime-update-action").textContent, "Go back to vulkan");
});

test("Runtime: a build that does not work here offers Vulkan", async () => {
  const { window } = loadAppWithPages({ fetchImpl: makeFetch([
    ["/api/runtime/update", { job_id: "j1" }],
    ["/api/runtime/check", { ...INSTALLED_VULKAN, backend: "cpu" }],
  ]) });
  const doc = window.document;
  runScript(window, "runtimeUpdateCheck()");
  await until(() => doc.getElementById("runtime-update-status").textContent);
  stubRuntimeEvents(window, [], { status: "failed", returncode: 79 });
  pick(doc, window, "cuda");
  runScript(window, 'runtimeProvision("cuda", "")');
  const action = doc.getElementById("runtime-update-action");
  await until(() => !action.hidden);
  assert.equal(action.hidden, false);
  assert.match(action.textContent, /vulkan/i);
});
