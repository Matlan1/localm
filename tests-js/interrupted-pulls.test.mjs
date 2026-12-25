// SPDX-License-Identifier: AGPL-3.0-or-later
// Covers the interrupted-downloads list (app/interrupted-pulls.js): the
// Activity pill and modal, the Models page card, and Resume when the source
// changed.
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, loadAppWithPages } from "./harness.mjs";

const tick = () => new Promise((r) => setTimeout(r, 0));

const DL = {
  id: "a".repeat(32), spec: "owner/repo:tiny.gguf", name: "tiny", source: "hf-file",
  urls: ["https://huggingface.co/owner/repo/resolve/abc/tiny.gguf"],
  bytes_on_disk: 1500, expected_size: 4000, dismissed: false, resumable: true,
};

function makeFetch(list, onPost = () => ({ ok: true, body: {} })) {
  const posts = [];
  const fetchImpl = async (url, opts = {}) => {
    const u = String(url);
    if (u.startsWith("/api/models/pulls/interrupted?")) {
      return { ok: true, status: 200, json: async () => list() };
    }
    if ((opts.method || "GET") === "POST" && u.startsWith("/api/models/pulls/")) {
      const body = opts.body ? JSON.parse(opts.body) : {};
      posts.push({ url: u, body });
      const r = onPost(u, body);
      return { ok: r.ok, status: r.ok ? 200 : 409, json: async () => r.body };
    }
    if (u === "/api/activity") {
      return { ok: true, status: 200, json: async () => ({ operations: [] }) };
    }
    return { ok: true, status: 200, json: async () => ({}), text: async () => "" };
  };
  return { fetchImpl, posts };
}

test("an interrupted download shows in the Activity pill and modal with its actions", async () => {
  const { fetchImpl } = makeFetch(() => ({ downloads: [DL], orphans: [] }));
  const { window: win } = loadApp({ fetchImpl });
  await win.pollActivity();
  await win.loadInterrupted();
  const pill = win.document.getElementById("activity-pill");
  assert.notEqual(pill.style.display, "none");
  assert.match(pill.textContent, /1 interrupted download/);

  win.showActivityDetails();
  const body = win.document.getElementById("modal-body");
  assert.match(body.textContent, /owner\/repo:tiny\.gguf/);
  assert.match(body.textContent, /huggingface\.co\/owner\/repo/);
  const labels = [...body.querySelectorAll(".interrupted-row button")].map((b) => b.textContent);
  assert.deepEqual(labels, ["Resume", "Delete", "Dismiss"]);
});

test("a dismissed download does not show the pill", async () => {
  const { fetchImpl } = makeFetch(() => ({ downloads: [{ ...DL, dismissed: true }], orphans: [] }));
  const { window: win } = loadApp({ fetchImpl });
  await win.pollActivity();
  await win.loadInterrupted();
  assert.equal(win.document.getElementById("activity-pill").style.display, "none");
});

test("the Models card lists it, and shows only a link once it is dismissed", async () => {
  let dismissed = false;
  const { fetchImpl, posts } = makeFetch(
    () => ({ downloads: [{ ...DL, dismissed }], orphans: [] }),
    (u, body) => { dismissed = body.dismissed; return { ok: true, body: { ...DL, dismissed } }; });
  const { window: win } = loadAppWithPages({ fetchImpl });
  await win.loadInterrupted();
  const card = win.document.getElementById("interrupted-card");
  assert.equal(card.hidden, false);
  const dismiss = [...card.querySelectorAll("button")].find((b) => b.textContent === "Dismiss");
  dismiss.click();
  for (let i = 0; i < 5; i++) await tick();
  assert.deepEqual(posts.map((p) => p.url), [`/api/models/pulls/interrupted/${DL.id}/dismiss`]);
  assert.equal(posts[0].body.dismissed, true);
  assert.equal(card.hidden, false);
  assert.equal(card.querySelectorAll(".interrupted-row").length, 0);
  assert.match(card.textContent, /Show 1 dismissed download/);
});

test("Resume of a changed source asks, and Download again sends fresh", async () => {
  const { fetchImpl, posts } = makeFetch(
    () => ({ downloads: [DL], orphans: [] }),
    (u, body) => (body.fresh
      ? { ok: true, body: { status: "started", job_id: "j1", spec: DL.spec, note: "" } }
      : { ok: true, body: { status: "changed", detail: "changed at the source", spec: DL.spec } }));
  const { window: win } = loadApp({ fetchImpl });
  const started = win.startResume(DL);
  for (let i = 0; i < 5; i++) await tick();
  const modal = win.document.getElementById("modal-body");
  assert.match(modal.textContent, /has changed since this download began/);
  const again = [...modal.querySelectorAll("button")].find((b) => b.textContent === "Download again");
  again.click();
  const data = await started;
  assert.equal(data.job_id, "j1");
  assert.deepEqual(posts.map((p) => p.body.fresh), [false, true]);
});

test("a source that cannot be compared is not called changed", async () => {
  const { fetchImpl } = makeFetch(
    () => ({ downloads: [DL], orphans: [] }),
    () => ({ ok: true, body: { status: "changed", compared: false, detail: "", spec: DL.spec } }));
  const { window: win } = loadApp({ fetchImpl });
  const started = win.startResume(DL);
  for (let i = 0; i < 5; i++) await tick();
  const modal = win.document.getElementById("modal");
  assert.match(modal.textContent, /cannot tell whether the model is still the same/);
  assert.match(modal.textContent, /does not say whether .* has changed/);
  [...modal.querySelectorAll("button")].find((b) => b.textContent === "Cancel").click();
  assert.equal(await started, null);
});

test("Resume of a changed source that is declined starts nothing", async () => {
  const { fetchImpl, posts } = makeFetch(
    () => ({ downloads: [DL], orphans: [] }),
    () => ({ ok: true, body: { status: "changed", detail: "changed at the source" } }));
  const { window: win } = loadApp({ fetchImpl });
  const started = win.startResume(DL);
  for (let i = 0; i < 5; i++) await tick();
  const modal = win.document.getElementById("modal-body");
  [...modal.querySelectorAll("button")].find((b) => b.textContent === "Cancel").click();
  assert.equal(await started, null);
  assert.equal(posts.length, 1);
});

test("a paused resumed download resumes and cancels through its record, not a plain pull", async () => {
  const { fetchImpl, posts } = makeFetch(
    () => ({ downloads: [DL], orphans: [] }),
    (u) => (u.endsWith("/delete")
      ? { ok: true, body: { removed_bytes: 1500 } }
      : { ok: true, body: { status: "started", job_id: "j9", spec: DL.spec, note: "" } }));
  const plain = [];
  const wrapped = async (url, opts = {}) => {
    if (String(url) === "/api/models/pull" || String(url) === "/api/models/pull/discard") {
      plain.push(String(url));
    }
    return fetchImpl(url, opts);
  };
  const { window: win } = loadAppWithPages({ fetchImpl: wrapped });
  const paused = { spec: DL.spec, name: DL.name, fromInterrupted: true };
  win.eval("pausedPull = " + JSON.stringify(paused));
  win.document.getElementById("pull-resume").click();
  for (let i = 0; i < 10; i++) await tick();
  assert.deepEqual(posts.map((p) => p.url), [`/api/models/pulls/interrupted/${DL.id}/resume`]);

  const res = await win.discardPartialPull(paused);
  assert.equal(res.ok, true);
  assert.equal(res.removed, 1500);
  assert.equal(posts.at(-1).url, `/api/models/pulls/interrupted/${DL.id}/delete`);
  assert.deepEqual(plain, []);
});

function captureDelayed(win, ms) {
  const delayed = [];
  const real = win.setTimeout;
  win.setTimeout = (fn, wait, ...rest) => {
    if (wait === ms) { delayed.push(fn); return 0; }
    return real(fn, wait, ...rest);
  };
  return delayed;
}

test("Dismiss re-reads the list again a little later", async () => {
  let gone = false;
  const { fetchImpl } = makeFetch(
    () => ({ downloads: gone ? [] : [DL], orphans: [] }),
    () => ({ ok: true, body: DL }));
  const { window: win } = loadAppWithPages({ fetchImpl });
  await win.loadInterrupted();
  const card = win.document.getElementById("interrupted-card");
  const delayed = captureDelayed(win, 2500);
  [...card.querySelectorAll("button")].find((b) => b.textContent === "Dismiss").click();
  for (let i = 0; i < 5; i++) await tick();
  assert.equal(card.querySelectorAll(".interrupted-row").length, 1);
  assert.equal(delayed.length, 1);
  gone = true;
  delayed[0]();
  for (let i = 0; i < 5; i++) await tick();
  assert.equal(card.querySelectorAll(".interrupted-row").length, 0);
});

test("Resume re-reads the list again a little later", async () => {
  let gone = false;
  const { fetchImpl, posts } = makeFetch(
    () => ({ downloads: gone ? [] : [DL], orphans: [] }),
    () => ({ ok: true, body: { status: "started", job_id: "j1", spec: DL.spec, note: "" } }));
  const { window: win } = loadApp({ fetchImpl });
  await win.pollActivity();
  await win.loadInterrupted();
  win.showActivityDetails();
  const body = win.document.getElementById("modal-body");
  const delayed = captureDelayed(win, 2500);
  [...body.querySelectorAll(".interrupted-row button")].find((b) => b.textContent === "Resume").click();
  for (let i = 0; i < 5; i++) await tick();
  assert.deepEqual(posts.map((p) => p.url), [`/api/models/pulls/interrupted/${DL.id}/resume`]);
  assert.equal(win.interruptedState().downloads.length, 1);
  assert.equal(delayed.length, 1);
  gone = true;
  delayed[0]();
  for (let i = 0; i < 5; i++) await tick();
  assert.equal(win.interruptedState().downloads.length, 0);
});

test("Resume on the Models card says it is resuming and drops the entry while the download runs", async () => {
  let running = false;
  const { fetchImpl: base } = makeFetch(
    () => ({ downloads: running ? [] : [DL], orphans: [] }),
    () => { running = true; return { ok: true, body: { status: "started", job_id: "j1", spec: DL.spec, note: "" } }; });
  const fetchImpl = (url, opts) => (String(url).includes("j1") ? new Promise(() => {}) : base(url, opts));
  const { window: win } = loadAppWithPages({ fetchImpl });
  await win.loadInterrupted();
  const card = win.document.getElementById("interrupted-card");
  assert.equal(card.querySelectorAll(".interrupted-row").length, 1);
  const toasts = [];
  win.toast = (msg) => { toasts.push(String(msg)); };
  [...card.querySelectorAll("button")].find((b) => b.textContent === "Resume").click();
  for (let i = 0; i < 8; i++) await tick();
  assert.ok(toasts.some((m) => /^Resuming owner\/repo:tiny\.gguf/.test(m)), toasts.join(" | "));
  assert.equal(card.querySelectorAll(".interrupted-row").length, 0,
    "the entry leaves the list while its download is still running");
});

test("a download the check kept out shows why and offers to keep it instead of resuming", async () => {
  const held = { ...DL, spec: "civitai:7:70", held: ["old.ckpt runs os.system"] };
  const { fetchImpl, posts } = makeFetch(() => ({ downloads: [held], orphans: [] }),
    () => ({ ok: true, body: { status: "started", job_id: "j", spec: held.spec, note: "" } }));
  const { window: win } = loadApp({ fetchImpl });
  await win.pollActivity();
  await win.loadInterrupted();
  win.showActivityDetails();
  const row = win.document.querySelector("#modal-body .interrupted-row");
  assert.match(row.textContent, /stays outside your models/);
  assert.match(row.textContent, /old\.ckpt runs os\.system/);
  const buttons = [...row.querySelectorAll("button")];
  assert.deepEqual(buttons.map((b) => b.textContent), ["Keep anyway", "Delete", "Dismiss"]);
  buttons[0].click();
  await tick(); await tick(); await tick();
  assert.deepEqual(posts[0].body, { fresh: false, keep_anyway: true });
});
