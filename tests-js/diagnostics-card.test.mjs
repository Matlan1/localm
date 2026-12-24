// SPDX-License-Identifier: AGPL-3.0-or-later
// Settings > Diagnostics card (pages/settings.js): rendering of the five
// active `localm doctor` self-checks.
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages } from "./harness.mjs";

const COVERS = [
  { key: "llama_lib", label: "llama.cpp library" },
  { key: "native_abi", label: "Native ABI" },
  { key: "worker_spawn", label: "Worker process spawn" },
  { key: "venv", label: "Nested venv creation" },
  { key: "hf_backend", label: "HF (transformers) backend" },
];

function body(over = {}) {
  return {
    running: false, job_id: null, started_at: null, finished_at: null,
    progress: null, report: null, covers: COVERS, ...over,
  };
}

function check(key, status, summary, findings) {
  return {
    key, label: COVERS.find((c) => c.key === key).label, status, summary,
    findings: findings || [{ status, text: summary }],
  };
}

function load() {
  const { window: win } = loadAppWithPages({
    fetchImpl: async () => ({ ok: true, status: 200, json: async () => ({}) }),
  });
  return win;
}

const statusText = (win) => win.document.getElementById("doctor-status").textContent;
const scanStatusText = (win) => win.document.getElementById("model-scan-status").textContent;
const scanRows = (win) =>
  [...win.document.getElementById("model-scan-checks").querySelectorAll(".doctor-check")];
const SCAN_COVERS = [{ key: "model_integrity", label: "Model integrity scan" }];
const scanPart = (over = {}) => ({
  running: false, job_id: null, started_at: null, finished_at: null,
  progress: null, report: null, covers: SCAN_COVERS, ...over,
});
const scanCheck = (status, summary) => ({
  key: "model_integrity", label: "Model integrity scan", status, summary,
  findings: [{ status, text: summary }],
});
const rows = (win) =>
  [...win.document.getElementById("doctor-checks").querySelectorAll(".doctor-check")];
const pillOf = (row) => row.querySelector(".job-state");


// --------------------------------------------------------------------------- //
//  Before a run                                                                //
// --------------------------------------------------------------------------- //

test("before any run the card names the five checks instead of showing a bare button", () => {
  const win = load();
  win.renderDoctorReport(body());
  assert.match(statusText(win), /Not run yet/);
  assert.deepEqual(rows(win).map((r) => r.querySelector(".job-name").textContent),
                   COVERS.map((c) => c.label));
});

test("an unrun check gets the NEUTRAL pill, never a warning colour", () => {
  const win = load();
  win.renderDoctorReport(body());
  for (const row of rows(win)) {
    assert.equal(pillOf(row).className, "job-state ");
    assert.equal(pillOf(row).textContent, "not run");
  }
});


// --------------------------------------------------------------------------- //
//  A completed run                                                             //
// --------------------------------------------------------------------------- //

test("an all-clear verdict says what it checked and does not claim more", () => {
  const win = load();
  win.renderDoctorReport(body({
    finished_at: 2, report: { verdict: "ok", checks: [
      check("llama_lib", "ok", "llama.dll found in /x"),
      check("native_abi", "ok", "native ABI: struct layout matches this build"),
      check("worker_spawn", "ok", "background worker spawn: OK"),
      check("venv", "ok", "venv creation: OK"),
      check("hf_backend", "skipped", "not installed - the HF backend is optional"),
    ] },
  }));
  const text = statusText(win);
  // 4 ran, 1 skipped.
  assert.match(text, /All 4 active checks passed/);
  assert.match(text, /not everything about your system/);
});

test("a failing check is counted and the row carries the failure pill", () => {
  const win = load();
  win.renderDoctorReport(body({
    report: { verdict: "fail", checks: [
      check("llama_lib", "fail", "llama.dll in /x is empty (0 bytes) - corrupt"),
      check("native_abi", "skipped", "not checked - no healthy library"),
      check("worker_spawn", "ok", "background worker spawn: OK"),
      check("venv", "warn", "venv creation was inconclusive"),
      check("hf_backend", "skipped", "not installed"),
    ] },
  }));
  assert.match(statusText(win), /2 of 3 active checks need attention/);
  assert.equal(pillOf(rows(win)[0]).textContent, "failed");
  assert.ok(pillOf(rows(win)[0]).className.includes("st-error"));
  assert.equal(pillOf(rows(win)[3]).textContent, "warning");
  assert.ok(pillOf(rows(win)[3]).className.includes("st-warn"));
});

test("a run that could NOT happen never renders as a clean result", () => {
  const win = load();
  win.renderDoctorReport(body({
    report: { verdict: "error", checks: [],
              error: "the diagnostics run did not finish within 360s" },
  }));
  const text = statusText(win);
  assert.match(text, /could not be run/);
  assert.match(text, /did not finish within 360s/);
  assert.doesNotMatch(text, /passed/);
});

test("the reassuring half of a failure is not what the row leads with", () => {
  // The library check carries an "ok" finding and a "fail" finding; the row
  // headline is the failure and the ok line renders as a hint below it.
  const win = load();
  win.renderDoctorReport(body({
    report: { verdict: "fail", checks: [
      check("llama_lib", "fail",
            "rocblas is installed but its rocblas/ kernel directory is empty",
            [{ status: "ok", text: "llama.dll found in /x" },
             { status: "fail",
               text: "rocblas is installed but its rocblas/ kernel directory is empty" }]),
    ] },
  }));
  const row = rows(win)[0];
  assert.match(row.querySelector(".sub").textContent, /^rocblas is installed/);
  const hints = [...row.querySelectorAll(".doctor-check-hint")].map((n) => n.textContent);
  assert.deepEqual(hints, ["llama.dll found in /x"]);
});

test("a finding's hint lines are shown, so an ABI mismatch names the fields", () => {
  const win = load();
  win.renderDoctorReport(body({
    report: { verdict: "fail", checks: [
      check("native_abi", "fail", "native ABI MISMATCH",
            [{ status: "fail", text: "native ABI MISMATCH",
               hints: ["n_gpu_layers at offset 12, expected 16", "size 96 != 88"] }]),
    ] },
  }));
  const hints = [...rows(win)[0].querySelectorAll(".doctor-check-hint")]
    .map((n) => n.textContent);
  assert.deepEqual(hints,
                   ["n_gpu_layers at offset 12, expected 16", "size 96 != 88"]);
});


// --------------------------------------------------------------------------- //
//  While a run is in flight                                                    //
// --------------------------------------------------------------------------- //

test("a running card names the check in flight and counts only what finished", () => {
  const win = load();
  win.renderDoctorReport(body({
    running: true,
    progress: { phase: "Nested venv creation", done: 3, total: 5 },
  }));
  assert.match(statusText(win), /Running: Nested venv creation \(3 of 5 done\)/);
  assert.equal(win.document.getElementById("doctor-run").disabled, true);
});

test("a run with no progress yet does not invent a number", () => {
  const win = load();
  win.renderDoctorReport(body({ running: true, progress: { phase: "", done: 0, total: 5 } }));
  assert.equal(statusText(win), "Running the checks...");
});

test("the button is re-enabled once the run finishes", () => {
  const win = load();
  win.renderDoctorReport(body({ running: true, progress: { phase: "x", done: 1, total: 5 } }));
  assert.equal(win.document.getElementById("doctor-run").disabled, true);
  win.renderDoctorReport(body({ report: { verdict: "ok", checks: [check("venv", "ok", "ok")] } }));
  assert.equal(win.document.getElementById("doctor-run").disabled, false);
});


// --------------------------------------------------------------------------- //
//  Reattaching                                                                 //
// --------------------------------------------------------------------------- //

test("refreshDiagnosticsCard paints a run that is already in flight elsewhere", async () => {
  const { window: win } = loadAppWithPages({
    fetchImpl: async (url) => {
      if (String(url) === "/api/doctor") {
        return { ok: true, status: 200, json: async () => body({
          running: true, job_id: "abc",
          progress: { phase: "Worker process spawn", done: 2, total: 5 },
        }) };
      }
      return { ok: true, status: 200, json: async () => ({}), text: async () => "" };
    },
  });
  await win.refreshDiagnosticsCard();
  assert.match(statusText(win), /Running: Worker process spawn \(2 of 5 done\)/);
});

test("a refresh that cannot reach the server leaves the card as it was", async () => {
  const { window: win } = loadAppWithPages({
    fetchImpl: async () => { throw new Error("offline"); },
  });
  win.renderDoctorReport(body({ report: { verdict: "ok", checks: [check("venv", "ok", "venv creation: OK")] } }));
  const before = statusText(win);
  await win.refreshDiagnosticsCard();
  assert.equal(statusText(win), before);
});

test("mid-run, each row says where IT is rather than all claiming to be waiting", () => {
  // A finished row says it was checked and that the result is coming; it does
  // not carry a verdict.
  const win = load();
  win.renderDoctorReport(body({
    running: true,
    progress: { phase: "Nested venv creation", done: 3, total: 5 },
  }));
  const said = rows(win).map((r) => r.querySelector(".sub").textContent);
  assert.deepEqual(said, [
    "checked - result when the run finishes",
    "checked - result when the run finishes",
    "checked - result when the run finishes",
    "checking now...",
    "waiting...",
  ]);
  // No verdict pill on any of them.
  for (const row of rows(win)) assert.equal(pillOf(row).textContent, "not run");
});


// --------------------------------------------------------------------------- //
//  Each button runs only its own job                                           //
// --------------------------------------------------------------------------- //

function runWith(clickId) {
  const posts = [];
  const { window: win } = loadAppWithPages({
    fetchImpl: async (url, opts = {}) => {
      if (String(url) === "/api/doctor/run" && opts.method === "POST") {
        posts.push(opts.body === undefined ? null : JSON.parse(opts.body));
        return { ok: true, status: 200, json: async () => ({ job_id: "j1" }) };
      }
      if (String(url) === "/api/doctor") {
        return { ok: true, status: 200, json: async () => body({
          report: { verdict: "ok", checks: [check("venv", "ok", "ok")] } }) };
      }
      return { ok: true, status: 200, json: async () => ({}), text: async () => "" };
    },
  });
  return { win, posts, click: async () => {
    win.document.getElementById(clickId).click();
    await new Promise((res) => setTimeout(res, 20));
  } };
}

test("Run diagnostics asks for no model scan", async () => {
  const { posts, click } = runWith("doctor-run");
  await click();
  assert.deepEqual(posts, [{ scan_models: false }]);
});

test("Run model scan asks for the scan without the self-checks", async () => {
  const { posts, click } = runWith("doctor-run-scan");
  await click();
  assert.deepEqual(posts, [{ scan_models: true, self_checks: false }]);
});

test("both buttons are disabled while a run is in flight and enabled after it", () => {
  const win = load();
  win.renderDoctorReport(body({ running: true, progress: { phase: "x", done: 1, total: 6 } }));
  assert.equal(win.document.getElementById("doctor-run").disabled, true);
  assert.equal(win.document.getElementById("doctor-run-scan").disabled, true);
  win.renderDoctorReport(body({ report: { verdict: "ok", checks: [check("venv", "ok", "ok")] } }));
  assert.equal(win.document.getElementById("doctor-run").disabled, false);
  assert.equal(win.document.getElementById("doctor-run-scan").disabled, false);
});

test("before any run each half says it has not run and names what it will check", () => {
  const win = load();
  assert.equal(win.document.getElementById("doctor-run-scan").textContent, "Run model scan");
  win.renderDoctorReport(body({ model_scan: scanPart() }));
  assert.equal(statusText(win), "Not run yet. These checks take about half a minute.");
  assert.equal(scanStatusText(win), "Not run yet. The scan takes longer with many models.");
  assert.equal(rows(win).length, 5);
  assert.deepEqual(scanRows(win).map((r) => r.querySelector(".job-name").textContent),
                   ["Model integrity scan"]);
});

test("a running model scan leaves the self-check half as it was", () => {
  const win = load();
  win.renderDoctorReport(body({
    report: { verdict: "ok", checks: [check("venv", "ok", "ok")] },
    model_scan: scanPart({ running: true,
      progress: { phase: "Model integrity scan", done: 0, total: 1 } }),
  }));
  assert.match(statusText(win), /All 1 active checks passed/);
  assert.equal(scanStatusText(win), "Scanning the models...");
  win.renderDoctorReport(body({
    model_scan: scanPart({ running: true, progress: {
      phase: "Model integrity scan: qwen (2/7), 40%", done: 0, total: 1 } }),
  }));
  assert.equal(scanStatusText(win), "Scanning the models: qwen (2/7), 40%");
  assert.equal(scanRows(win)[0].querySelector(".sub").textContent, "checking now...");
  assert.equal(win.document.getElementById("doctor-run").disabled, true);
  assert.equal(win.document.getElementById("doctor-run-scan").disabled, true);
});

test("a finished model scan is reported in its own half only", () => {
  const win = load();
  for (const [status, said] of [["ok", "The model scan finished. Nothing needs attention."],
                                ["warn", "The model scan finished. Something needs attention."],
                                ["fail", "The model scan finished. Something needs attention."]]) {
    win.renderDoctorReport(body({ model_scan: scanPart({
      report: { verdict: status, checks: [scanCheck(status, "model a: x")] } }) }));
    assert.equal(scanStatusText(win), said);
    assert.equal(scanRows(win).length, 1);
    assert.match(statusText(win), /Not run yet/);
    assert.equal(rows(win).length, 5);
  }
});

test("a model scan that could NOT happen never renders as a clean result", () => {
  const win = load();
  win.renderDoctorReport(body({ model_scan: scanPart({
    report: { verdict: "error", checks: [], error: "it printed no result" } }) }));
  assert.match(scanStatusText(win), /model scan could not be run: it printed no result/);
});

test("a refused model scan is reported next to its own button", async () => {
  const { window: win } = loadAppWithPages({
    fetchImpl: async (url, opts = {}) => (String(url) === "/api/doctor/run" && opts.method === "POST"
      ? { ok: false, status: 409, statusText: "Conflict", json: async () => ({ detail: "busy" }) }
      : { ok: true, status: 200, json: async () => ({}), text: async () => "" }),
  });
  await win.runModelScan();
  assert.match(scanStatusText(win), /Could not start the model scan: busy/);
  assert.equal(win.document.getElementById("doctor-run").disabled, false);
  assert.equal(win.document.getElementById("doctor-run-scan").disabled, false);
});

test("a run that included the scan shows the scan's own row", () => {
  const win = load();
  const covers = [...COVERS, { key: "model_integrity", label: "Model integrity scan" }];
  win.renderDoctorReport(body({ running: true, covers, scan_models: true,
    progress: { phase: "Model integrity scan", done: 5, total: 6 } }));
  assert.equal(rows(win).length, 6);
  assert.match(statusText(win), /Running: Model integrity scan \(5 of 6 done\)/);
});

test("a finding's note is shown with its text, so a model name or a reason is not lost", () => {
  const win = load();
  win.renderDoctorReport(body({
    report: { verdict: "warn", checks: [
      check("llama_lib", "warn", "model a: the integrity scan could not check everything",
            [{ status: "warn", text: "model a: the integrity scan could not check everything",
               note: "tensor type 142" },
             { status: "warn", text: "model b: the integrity scan could not check everything",
               note: "unreadable header" }]),
    ] },
  }));
  const hints = [...rows(win)[0].querySelectorAll(".doctor-check-hint")].map((n) => n.textContent);
  assert.deepEqual(hints, ["model b: the integrity scan could not check everything (unreadable header)"]);
});

test("each line under the first carries the sign of its own result, a second failure included", () => {
  const win = load();
  const findings = [
    { status: "fail", text: "model a: hidden data" }, { status: "fail", text: "model b: hidden data" },
    { status: "warn", text: "model c: not everything" }, { status: "ok", text: "nothing found in 3 other models." },
    { status: "ok", info: true, text: "checked in part" },
  ];
  win.renderDoctorReport(body({ report: { verdict: "fail", checks: [check("llama_lib", "fail", findings[0].text, findings)] } }));
  const lines = [...rows(win)[0].querySelectorAll(".doctor-check-hint")].map((n) => [n.className, n.textContent]);
  assert.equal(rows(win)[0].querySelector(".sub").className, "sub doctor-line-fail");
  assert.deepEqual(lines, [
    ["doctor-check-hint doctor-line-fail", "model b: hidden data"],
    ["doctor-check-hint doctor-line-warn", "model c: not everything"],
    ["doctor-check-hint doctor-line-ok", "nothing found in 3 other models."],
    ["doctor-check-hint doctor-line-info", "checked in part"],
  ]);
});

test("a check with one line keeps its result in the pill alone", () => {
  const win = load();
  win.renderDoctorReport(body({ report: { verdict: "ok", checks: [check("venv", "ok", "works")] } }));
  assert.equal(rows(win)[0].querySelector(".sub").className, "sub");
});

test("the line on models checked in part names the way on the page, not terminal commands", () => {
  const win = load();
  const findings = [{ status: "ok", text: "nothing found" },
    { status: "ok", info: true, text: "checked in part", hints: ["which ones: localm list"], page_hint: "which-models" }];
  win.renderDoctorReport(body({ report: { verdict: "ok", checks: [check("llama_lib", "ok", "nothing found", findings)] } }));
  const hints = [...rows(win)[0].querySelectorAll(".doctor-check-hint")].map((n) => n.textContent);
  assert.deepEqual(hints, ["checked in part",
    "Which ones: the Models page, with Show model scan marks switched on (Settings > Model). More about one: its info button there."]);
});

test("the hints of the line on top stand under it when another line came first", () => {
  const win = load();
  const findings = [{ status: "ok", text: "spawn works" }, { status: "warn", text: "a switch is set", hints: ["remove it"] }];
  win.renderDoctorReport(body({ report: { verdict: "warn", checks: [check("worker_spawn", "warn", "a switch is set", findings)] } }));
  const lines = [...rows(win)[0].children].slice(1).map((n) => n.textContent);
  assert.deepEqual(lines, ["a switch is set", "remove it", "spawn works"]);
});
