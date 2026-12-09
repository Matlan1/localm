// SPDX-License-Identifier: AGPL-3.0-or-later
// A job log (createJobLog / streamJobToLog) stays responsive however many lines
// a job sends: a line only buffers, the element is written once per animation
// frame, only the last JOB_LOG_MAX_LINES lines stay on screen, and progress
// events keep one "N of M" line. The Knowledge page streams its add, upload,
// re-embed and repair jobs through it.
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, loadAppWithPages, runScript } from "./harness.mjs";

const tick = () => new Promise((r) => setTimeout(r, 0));
const frame = (win) => new Promise((r) => win.requestAnimationFrame(() => r()));

function pre(win, text = "") {
  const el = win.document.createElement("pre");
  el.textContent = text;
  win.document.body.appendChild(el);
  return el;
}

function countWrites(win, el) {
  const writes = { n: 0 };
  const proto = win.Node.prototype;
  const desc = Object.getOwnPropertyDescriptor(proto, "textContent");
  Object.defineProperty(el, "textContent", {
    get() { return desc.get.call(this); },
    set(v) { writes.n++; desc.set.call(this, v); },
    configurable: true,
  });
  return writes;
}

test("a line only buffers; the element is written once per frame", async () => {
  const { window: win } = loadApp();
  const el = pre(win, "Indexing...\n");
  const writes = countWrites(win, el);
  const log = win.createJobLog(el);
  for (let i = 0; i < 5000; i++) log.line(`indexed f${i}.md (1 chunk)`);
  assert.equal(writes.n, 0, "line() must not touch the element");
  await frame(win);
  await frame(win);
  assert.equal(writes.n, 1);
});

test("only the last lines stay on screen, after a count of the hidden ones", async () => {
  const { window: win } = loadApp();
  const el = pre(win, "Indexing...\n");
  const max = win.eval("JOB_LOG_MAX_LINES");
  const log = win.createJobLog(el);
  for (let i = 0; i < max * 3 + 7; i++) log.line(`line ${i}`);
  log.flush();
  const lines = el.textContent.split("\n").filter(Boolean);
  assert.equal(lines[0], "Indexing...");
  assert.equal(lines[1], `(${max * 2 + 7} earlier lines not shown)`);
  assert.equal(lines.length, max + 2);
  assert.equal(lines[lines.length - 1], `line ${max * 3 + 6}`);
});

test("progress keeps one line above the log, in the unit it counts", () => {
  const { window: win } = loadApp();
  const el = pre(win);
  const log = win.createJobLog(el);
  log.progress({ type: "progress", done: 412, total: 4280, unit: "files" });
  log.progress({ type: "progress", done: 413, total: 4280, unit: "files" });
  log.line("error: collection is locked");
  log.flush();
  assert.equal(el.textContent, "Progress: 413 of 4280 files (9%)\nerror: collection is locked\n");
  log.progress({ type: "progress", done: 3, total: 4 });
  log.flush();
  assert.match(el.textContent, /^Progress: 3 of 4 \(75%\)\n/);
});

test("the Knowledge add streams many lines without writing the log per line",
  async () => {
    const fetchImpl = async (url) => {
      const u = String(url);
      if (u.includes("/add"))
        return { ok: true, status: 200, text: async () => "",
                 json: async () => ({ job_id: "j1" }) };
      return { ok: true, status: 200, text: async () => "",
               json: async () => ({ collections: [] }) };
    };
    const { window: win } = loadAppWithPages({ fetchImpl });
    const el = win.document.getElementById("kb-log");
    const writes = countWrites(win, el);
    runScript(win, `
      streamJob = async (id, onLine, onProgress) => {
        for (let i = 1; i <= 6000; i++) {
          onLine("[" + i + "/6000] reading f" + i + ".md...");
          onLine("indexed f" + i + ".md (1 chunk)");
          if (onProgress) onProgress({ type: "progress", done: i, total: 6000, unit: "files" });
        }
        onLine("done: 6000 added, 0 updated, 0 unchanged, 0 skipped, 0 failed - 6000 chunks total");
        return { status: "done" };
      };
    `);
    win.kbRunAdd("kb", ["/docs"], false, el);
    for (let i = 0; i < 20; i++) await tick();
    assert.ok(writes.n < 10, `the log was written ${writes.n} times`);
    const text = el.textContent;
    assert.match(text, /Progress: 6000 of 6000 files \(100%\)/);
    assert.match(text, /done: 6000 added/);
    assert.ok(text.split("\n").length < win.eval("JOB_LOG_MAX_LINES") + 10);
  });
