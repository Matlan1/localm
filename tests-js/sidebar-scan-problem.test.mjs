// SPDX-License-Identifier: AGPL-3.0-or-later
// The sidebar model dropdown (modelSelect, filled by refreshModels): a model
// whose /api/models row names a scan problem shows it in brackets before the
// name, and picking such a model shows the row's load warning before the load.
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, runScript } from "./harness.mjs";

const PROBLEMS = {
  "unsafe-file": /^\[unsafe file\] m \(0\.0 GB\)$/,
  "check-file": /^\[check file\] m/,
  "incomplete": /^\[scan incomplete\] m/,
  "unreadable": /^\[scan record unreadable\] m/,
  "kept": /^\[kept as is\] m/,
  "not-finished": /^\[scan not finished\] m/,
};

function makeFetch(models, loads, settings) {
  return async (url, opts = {}) => {
    const u = String(url);
    if (u.startsWith("/api/models/load")) {
      loads.push(JSON.parse(opts.body).model);
      return { ok: true, status: 200, json: async () => ({ status: "loaded", model: loads[loads.length - 1] }), text: async () => "" };
    }
    if (u.startsWith("/api/models?type=llm")) {
      return { ok: true, status: 200, json: async () => ({ models, active: "", ...settings }), text: async () => "" };
    }
    return { ok: true, status: 200, json: async () => ({}), text: async () => "" };
  };
}

const settle = async () => { for (let i = 0; i < 12; i++) await new Promise((r) => setTimeout(r, 0)); };

async function open(models, loads = [], settings = { show_scan_marks: true }) {
  const { window } = loadApp({ fetchImpl: makeFetch(models, loads, settings) });
  runScript(window, "refreshModels();");
  await settle();
  return window;
}

const options = (w) => [...w.document.getElementById("model-select").options].map((o) => o.textContent);

for (const [problem, shown] of Object.entries(PROBLEMS)) {
  test(`sidebar dropdown: a model with the scan problem ${problem} shows it before the name`, async () => {
    const w = await open([{ name: "m", size_bytes: 1000, scan_problem: problem }]);
    assert.ok(options(w).some((t) => shown.test(t)), options(w).join(" | "));
  });
}

test("sidebar dropdown: a model with no scan problem is the bare name and size", async () => {
  const w = await open([{ name: "plain", size_bytes: 2 * 1024 ** 3 }, { name: "clean", size_bytes: 1, scan_problem: undefined }]);
  assert.ok(options(w).includes("plain (2.0 GB)"));
  assert.ok(options(w).every((t) => !t.startsWith("[")), options(w).join(" | "));
});

test("sidebar dropdown: an unknown scan problem key adds nothing", async () => {
  const w = await open([{ name: "m", size_bytes: 0, scan_problem: "something-new" }]);
  assert.ok(options(w).includes("m"), options(w).join(" | "));
});

test("sidebar dropdown: picking a flagged model shows its load warning before the load", async () => {
  const loads = [];
  const warning = "loading model bad although its integrity scan found 1 problem(s): x; details: localm scan bad";
  const w = await open([{ name: "bad", size_bytes: 1, scan_problem: "unsafe-file", load_warning: warning },
    { name: "fine", size_bytes: 1 }], loads);
  const select = w.document.getElementById("model-select");
  select.value = "bad";
  runScript(w, "window.__onchange = modelSelect.onchange;");
  const seenAtLoad = [];
  const origFetch = w.fetch;
  const noticeText = () => { const n = w.document.getElementById("model-scan-warn"); return n.hidden ? "" : n.textContent; };
  w.fetch = async (url, o) => { if (String(url).startsWith("/api/models/load")) seenAtLoad.push(noticeText()); return origFetch(url, o); };
  await w.__onchange();
  await settle();
  assert.deepEqual(loads, ["bad"]);
  assert.ok(seenAtLoad[0].startsWith(warning), "the warning was already shown when the load started");
  assert.ok(noticeText().startsWith(warning), "and it stays after the load");
  assert.equal(w.document.getElementById("toast").className.includes("error"), false, "it is not an error toast");
});

test("sidebar dropdown: picking a model without a warning shows no scan notice", async () => {
  const w = await open([{ name: "fine", size_bytes: 1 }]);
  const select = w.document.getElementById("model-select");
  select.value = "fine";
  runScript(w, "window.__onchange = modelSelect.onchange;");
  await w.__onchange();
  await settle();
  assert.ok(w.document.getElementById("model-scan-warn").hidden);
});

const BOTH = [{ name: "bad", size_bytes: 0, scan_problem: "unsafe-file" }, { name: "odd", size_bytes: 0, scan_problem: "check-file" }];

test("sidebar dropdown: with the scan marks off only an unsafe file is named", async () => {
  const w = await open(BOTH, [], { show_scan_marks: false, show_unsafe_flag: true });
  assert.deepEqual(options(w), ["No model loaded", "[unsafe file] bad", "odd"]);
});

test("sidebar dropdown: with both switches off no scan state is named", async () => {
  const w = await open(BOTH, [], { show_scan_marks: false, show_unsafe_flag: false });
  assert.deepEqual(options(w), ["No model loaded", "bad", "odd"]);
});
