// SPDX-License-Identifier: AGPL-3.0-or-later
// Settings > Diagnostics card (pages/settings.js): rendering of the five
// active `localm doctor` self-checks.
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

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
                   ["Files of the runtime", "Version of the runtime", "Background process", "Python environments",
                    "Models in the Transformers format"]);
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
  assert.deepEqual(hints, ["llama.dll is in /x."]);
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
  assert.match(statusText(win), /Running: Python environments \(3 of 5 done\)/);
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
  assert.match(statusText(win), /Running: Background process \(2 of 5 done\)/);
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
                   ["Model scan"]);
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
  assert.match(statusText(win), /Running: Model scan \(5 of 6 done\)/);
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
  assert.deepEqual(hints, ["model b: The scan could not check everything (unreadable header)"]);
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
    ["doctor-check-hint doctor-line-ok", "Models in which nothing was found: 3."],
    ["doctor-check-hint doctor-line-info", "checked in part"],
  ]);
});

test("a check with one line keeps its result in the pill alone", () => {
  const win = load();
  win.renderDoctorReport(body({ report: { verdict: "ok", checks: [check("venv", "ok", "works")] } }));
  assert.equal(rows(win)[0].querySelector(".sub").className, "sub");
});

test("the hints of the line on top stand under it when another line came first", () => {
  const win = load();
  const findings = [{ status: "ok", text: "spawn works" }, { status: "warn", text: "a switch is set", hints: ["remove it"] }];
  win.renderDoctorReport(body({ report: { verdict: "warn", checks: [check("worker_spawn", "warn", "a switch is set", findings)] } }));
  const lines = [...rows(win)[0].children].slice(1).map((n) => n.textContent);
  assert.deepEqual(lines, ["a switch is set", "remove it", "spawn works"]);
});

// --------------------------------------------------------------------------- //
//  Under a line of the model scan: advice, buttons, box                        //
// --------------------------------------------------------------------------- //

const MAY = { remove: true, keep: true, runtime: true };
const line = (status, text, page, extra = {}) => ({ status, text, hints: ["details: localm scan bad"], page: { text, ...page }, ...extra });
const PROBLEM = line("fail", "model bad: found 2 problems: a program", { kind: "problem", names: ["bad", "alias"],
  box: [{ text: "a program" }, { text: "hidden text" }] });
const scanned = (findings, over = {}) => body({ model_scan: scanPart({ job_id: "j1", may: MAY, report: {
  verdict: "fail", checks: [{ ...scanCheck(findings[0].status, findings[0].text), findings }] }, ...over }) });
const buttons = (win) => [...win.document.querySelectorAll("#model-scan-checks .doctor-scan-actions button")];
const labels = (win) => buttons(win).map((b) => b.textContent);
const boxes = (win) => [...win.document.querySelectorAll("#model-scan-checks details")];
const later = (ms = 20) => new Promise((r) => setTimeout(r, ms));

test("every kind of line has its advice and its buttons, and none names a command", () => {
  const DO_NOT_USE = "Do not use it: remove it and get it again from a publisher you trust.";
  const kinds = {
    problem: [[DO_NOT_USE], ["Remove", "Keep it as it is"]],
    check: [["Remove it and download it again, or keep it as it is."], ["Remove", "Keep it as it is"]],
    incomplete: [["That does not mean anything was found."], ["Remove"]],
    kept: [[], []],
    models: [[], []],
    missing: [[], ["Open Models"]],
    "runtime-missing": [["then run the model scan again"], ["Install the runtime"]],
    "runtime-broken": [["then run the model scan again"], ["Repair the runtime"]],
  };
  for (const [kind, [says, offers]] of Object.entries(kinds)) {
    const win = load();
    win.renderDoctorReport(scanned([line("warn", "the line", { kind, names: ["bad"] }, { note: "localm scan bad shows them" })]));
    const row = scanRows(win)[0];
    assert.deepEqual([...row.querySelectorAll(".doctor-check-hint")].map((n) => n.textContent), says, kind);
    assert.deepEqual(labels(win), offers, kind);
    assert.doesNotMatch(row.outerHTML, /localm/, kind);
  }
});

test("a line without anything for the page keeps its hints", () => {
  const win = load();
  win.renderDoctorReport(body({ report: { verdict: "warn", checks: [check("venv", "warn", "inconclusive",
    [{ status: "warn", text: "inconclusive", hints: ["try again"] }])] } }));
  assert.match(rows(win)[0].textContent, /inconclusivetry again/);
});

test("who may not change models or the runtime gets the sentences without the buttons", () => {
  const runtime = line("warn", "not checked", { kind: "runtime-missing" });
  for (const [may, offers] of [[{ remove: false, keep: false, runtime: false }, []], [undefined, []],
    [{ remove: true, keep: false }, ["Remove"]], [{ remove: true, keep: true }, ["Remove", "Keep it as it is"]],
    [{ runtime: true }, ["Install the runtime"]]]) {
    const win = load();
    win.renderDoctorReport(scanned([PROBLEM, runtime], { may }));
    assert.deepEqual(labels(win), offers);
    assert.match(scanRows(win)[0].textContent, /Do not use it/);
    assert.equal(/then run the model scan again/.test(scanRows(win)[0].textContent), offers.includes("Install the runtime"));
  }
});

test("a box says how many models are in it and names each reason once with its models", () => {
  const win = load();
  const box = [{ text: "a projector", names: ["a", "b"] }, { text: "single file", names: ["c"] }];
  win.renderDoctorReport(scanned([PROBLEM, line("ok", "checked in part", { kind: "models", box }, { info: true }),
    line("warn", "9 models lost", { kind: "missing", text: "9 models not found.", box: [{ names: ["x"] }] })]));
  const [details, which, one] = boxes(win);
  assert.deepEqual(boxes(win).map((d) => d.querySelector("summary").textContent),
    ["Details", "Which models (3)", "Which model (1)"]);
  assert.equal(details.open, false);
  assert.deepEqual([...details.querySelectorAll("p")].map((p) => p.textContent), ["a program", "hidden text"]);
  assert.deepEqual([...which.querySelector("div").children].map((n) => n.textContent), ["a projector", "ab", "single file", "c"]);
  assert.equal(one.previousElementSibling.previousElementSibling.textContent, "9 models not found.");
  assert.equal(details.querySelector("summary").getAttribute("aria-label"), "Details: bad");
  assert.deepEqual(buttons(win).slice(0, 2).map((b) => b.getAttribute("aria-label")), ["Remove: bad", "Keep it as it is: bad"]);
});

test("names and reasons are drawn as text, never as markup", () => {
  const win = load();
  const evil = "<img src=x onerror=alert(1)>";
  win.renderDoctorReport(scanned([line("fail", evil, { kind: "problem", names: [evil], box: [{ text: evil, names: [evil] }] })]));
  assert.equal(scanRows(win)[0].querySelectorAll("img").length, 0);
});

test("an open box and its line stay the same elements while a scan is polled", () => {
  const win = load();
  win.renderDoctorReport(scanned([PROBLEM]));
  const box = boxes(win)[0];
  box.open = true;
  const running = (done) => scanned([PROBLEM], { job_id: "j2", running: true, progress: { phase: `Scan: m (${done}/9)`, done, total: 9 } });
  for (const done of [1, 2]) win.renderDoctorReport(running(done));
  assert.equal(boxes(win)[0], box);
  assert.equal(box.open, true);
  assert.ok(buttons(win).every((b) => b.disabled));
  assert.match(scanStatusText(win), /m \(2\/9\)/);
});

test("the result of the scan before stays, and is called that, while the next runs and when it fails", () => {
  const win = load();
  const earlier = () => {
    const node = win.document.querySelector("#model-scan-checks .doctor-earlier");
    return node.hidden ? null : node.textContent;
  };
  win.renderDoctorReport(scanned([PROBLEM]));
  assert.equal(earlier(), null);
  win.renderDoctorReport(scanned([PROBLEM], { running: true, job_id: "j2" }));
  assert.equal(earlier(), "This is still the result of the scan before:");
  const failed = scanned([PROBLEM], { job_id: "j2" });
  failed.model_scan.report = { ...failed.model_scan.report, verdict: "error", error: "no progress" };
  win.renderDoctorReport(failed);
  assert.match(scanStatusText(win), /could not be run: no progress/);
  assert.equal(earlier(), "This is still the result of the scan before:");
  assert.match(scanRows(win)[0].textContent, /a program/);
  assert.ok(buttons(win).every((b) => !b.disabled));
  win.renderDoctorReport(body({ model_scan: scanPart({ report: { verdict: "error", error: "x", checks: [] } }) }));
  assert.equal(earlier(), null);
});

// The page with a server that answers for the model `bad`.
function withServer({ integrity, keep = { ok: true, status: 200 }, end = "done", done = "" }) {
  const sent = [];
  const reply = (ok, status, data) => ({ ok, status, json: async () => data, text: async () => "" });
  const { window: win } = loadAppWithPages({ fetchImpl: async (url, opts = {}) => {
    const u = String(url), data = opts.body ? JSON.parse(opts.body) : null;
    if (u === "/api/doctor") return reply(true, 200, scanned([{ ...PROBLEM, page: { ...PROBLEM.page, done } }]));
    if (u === "/v1/models/bad") return reply(true, 200, { aliases: [], integrity });
    if (u === "/api/models/remove" && data.preview) {
      return reply(true, 200, { always: false, models: data.models.map((name) => (
        { name, path: "/m/bad.gguf", size_bytes: 1, exists: true, deletes: true, choice: false })) });
    }
    // Every error message of the page is reported to the server as well.
    if (opts.method === "POST" && u !== "/api/gui-error") sent.push([u, data]);
    if (u === "/api/models/integrity/keep") return reply(keep.ok, keep.status, keep.data || {});
    return reply(true, 200, { job_id: "j", models: [] });
  } });
  runScript(win, `streamJob = async () => ({ status: ${JSON.stringify(end)} });`);
  win.renderDoctorReport(scanned([PROBLEM]));
  return { win, sent, modal: win.document.getElementById("modal"), toast: () => win.document.getElementById("toast").textContent,
    async click(name) { buttons(win).find((b) => b.textContent === name).onclick(); await later(); },
    async confirm() { win.document.querySelector("#modal .btn-danger").onclick(); await later(); } };
}
const FOUND = { state: "fresh", verdict: "findings", severity: "high", findings: ["found just now"], incomplete: [], acknowledged: null };

test("Keep asks with what the last scan found, not with the report, and then says it is kept", async () => {
  const s = withServer({ integrity: FOUND, done: "kept" });
  boxes(s.win)[0].open = true;
  await s.click("Keep it as it is");
  assert.match(s.modal.textContent, /found just now/);
  assert.match(s.modal.textContent, /Do not use it: remove it and get it again/);
  assert.doesNotMatch(s.modal.textContent, /localm|--sanitize/);
  assert.deepEqual(s.sent, []);
  await s.confirm();
  assert.deepEqual(s.sent, [["/api/models/integrity/keep", { model: "bad" }]]);
  assert.deepEqual(labels(s.win), []);
  assert.match(scanRows(s.win)[0].textContent, /Kept as it is\./);
  assert.doesNotMatch(scanRows(s.win)[0].textContent, /Do not use it/);
  assert.equal(s.win.document.activeElement.textContent, "Kept as it is.");
  assert.equal(boxes(s.win)[0].open, true);
  // A new scan that finds the same again in the file, by now another one, offers the buttons again.
  s.win.renderDoctorReport(scanned([PROBLEM], { job_id: "j2" }));
  assert.deepEqual(labels(s.win), ["Remove", "Keep it as it is"]);
});

test("Keep asks nothing when the model has no open finding any more", async () => {
  for (const integrity of [null, { state: "stale" }, { ...FOUND, acknowledged: "2026-12-01" }]) {
    const s = withServer({ integrity });
    await s.click("Keep it as it is");
    assert.match(s.toast(), /nothing to keep for bad/);
    assert.deepEqual(s.sent, []);
    assert.deepEqual(labels(s.win), ["Remove", "Keep it as it is"]);
  }
});

test("a Keep the server refuses says why and leaves the buttons", async () => {
  const s = withServer({ integrity: FOUND, keep: { ok: false, status: 409, data: { detail: "run the model scan again." } } });
  await s.click("Keep it as it is");
  await s.confirm();
  assert.match(s.toast(), /run the model scan again/);
  assert.deepEqual(labels(s.win), ["Remove", "Keep it as it is"]);
});

test("Remove takes every name of the file and says it is removed only when it is", async () => {
  for (const [end, offers] of [["done", []], ["failed", ["Remove", "Keep it as it is"]]]) {
    const s = withServer({ integrity: FOUND, end, done: end === "done" ? "removed" : "" });
    await s.click("Remove");
    await s.confirm();
    assert.deepEqual(s.sent, [["/api/models/remove", { models: ["bad", "alias"] }]]);
    assert.deepEqual(labels(s.win), offers, end);
    assert.equal(/Removed\./.test(scanRows(s.win)[0].textContent), end === "done");
  }
});

test("the buttons for the Models page and for the runtime go there", async () => {
  const report = scanned([line("warn", "lost", { kind: "missing" }), line("warn", "no runtime", { kind: "runtime-missing" })]);
  const { window: win } = loadAppWithPages({ fetchImpl: async (url) => (
    { ok: true, status: 200, json: async () => (String(url) === "/api/doctor" ? report : {}) }) });
  const went = [];
  win.installRuntimeFromElsewhere = () => { went.push("runtime"); };
  win.renderDoctorReport(report);
  for (const b of buttons(win)) b.onclick();
  await later();
  assert.deepEqual(went, ["runtime"]);
  assert.ok(win.document.getElementById("view-models").classList.contains("active"));
  assert.deepEqual(labels(win), ["Open Models", "Install the runtime"]);
});

test("a thing to check is kept with the words for it, not with those for a problem", async () => {
  const s = withServer({ integrity: { ...FOUND, severity: "medium" } });
  await s.click("Keep it as it is");
  assert.match(s.modal.textContent, /Remove it and download it again, or keep it as it is\./);
  assert.doesNotMatch(s.modal.textContent, /publisher you trust/);
});

test("a second click while the first is being answered does nothing", async () => {
  const s = withServer({ integrity: FOUND });
  const keep = buttons(s.win)[1];
  let asked = 0;
  s.win.keepModelAsItIs = async () => { asked += 1; await later(30); };
  keep.onclick();
  // Another line changes meanwhile, so all lines are drawn anew.
  s.win.renderDoctorReport(scanned([PROBLEM, line("warn", "new", { kind: "missing" })]));
  assert.notEqual(buttons(s.win)[1], keep);
  assert.deepEqual(buttons(s.win).map((b) => b.disabled), [false, true, false]);
  buttons(s.win)[1].onclick();
  await later(60);
  assert.deepEqual(buttons(s.win).map((b) => b.disabled), [false, false]);
  buttons(s.win)[1].onclick();
  assert.equal(asked, 2);
});

test("the buttons can be used again when the server cannot be reached or answers an error during a scan", async () => {
  for (const fail of [() => { throw new Error("gone"); }, () => ({ ok: false, status: 500, json: async () => ({}) })]) {
    let asked = 0;
    const { window: win } = loadAppWithPages({ fetchImpl: async (url) => {
      if (String(url) !== "/api/doctor") return { ok: true, status: 200, json: async () => ({}) };
      if (++asked > 1) return fail();
      return { ok: true, status: 200, json: async () => scanned([PROBLEM], { running: true }) };
    } });
    await win.refreshDiagnosticsCard();
    assert.ok(buttons(win).length === 2 && buttons(win).every((b) => b.disabled));
    await later(1200);
    assert.match(scanStatusText(win), /Lost contact/);
    assert.ok(buttons(win).every((b) => !b.disabled));
  }
});

test("only the box that was open is open again, also when another one has the same title", () => {
  const win = load();
  const box = [{ names: ["a", "b"] }];
  const report = () => [PROBLEM, line("warn", "no runtime", { kind: "runtime-missing", box }), line("ok", "in part", { kind: "models", box })];
  win.renderDoctorReport(scanned(report()));
  boxes(win)[2].open = true;
  win.renderDoctorReport(scanned([...report(), line("ok", "another line", { kind: "models" })]));
  assert.deepEqual(boxes(win).map((b) => b.open), [false, false, true]);
});


// --------------------------------------------------------------------------- //
//  Scan again                                                                  //
// --------------------------------------------------------------------------- //

const UNFINISHED = line("warn", "model bad: not everything", { kind: "incomplete", names: ["bad"] });

const SCANNED_AGAIN = { ...UNFINISHED, page: { ...UNFINISHED.page, again: true } };

// The page with a server whose scan ends when `end` is set, with the report of `after`.
function withScan({ findings = [UNFINISHED], after = [SCANNED_AGAIN], refuse = null, over = {}, mayScan = true } = {}) {
  const state = { end: false, sent: [], running: false };
  const report = () => scanned(state.running || refuse ? findings : after, { job_id: "j2", running: state.running,
    may: { ...MAY, scan: true }, ...(state.running ? {} : over) });
  const reply = (ok, status, data) => ({ ok, status, json: async () => data, text: async () => "" });
  const { window: win } = loadAppWithPages({ fetchImpl: async (url, opts = {}) => {
    const u = String(url);
    if (u === "/api/doctor/run") {
      state.sent.push(JSON.parse(opts.body));
      if (refuse) return reply(false, 409, { detail: refuse });
      state.running = true;
      return reply(true, 200, { job_id: "j2" });
    }
    if (u === "/api/doctor") {
      if (state.end) state.running = false;
      return reply(true, 200, report());
    }
    if (u === "/api/capabilities") return reply(true, 200, { plugins: [], model_scan: mayScan });
    if (u === "/v1/models/bad") {
      return reply(true, 200, { aliases: [], integrity: { state: "fresh", verdict: "incomplete", incomplete: ["x"] } });
    }
    return reply(true, 200, { models: [] });
  } });
  win.renderDoctorReport(scanned(findings, { may: { ...MAY, scan: true } }));
  return { win, state, toast: () => win.document.getElementById("toast").textContent,
    again: () => buttons(win).find((b) => (b.getAttribute("aria-label") || "").startsWith("Scan")) };
}

test("Scan again is offered for a model, to those who may run a scan", () => {
  const win = load();
  win.renderDoctorReport(scanned([PROBLEM, UNFINISHED], { may: { ...MAY, scan: true } }));
  assert.deepEqual(labels(win), ["Remove", "Scan again", "Keep it as it is", "Scan again", "Remove"]);
  win.renderDoctorReport(scanned([PROBLEM, UNFINISHED], { may: { ...MAY, scan: false } }));
  assert.deepEqual(labels(win), ["Remove", "Keep it as it is", "Remove"]);
});

test("Scan again sends the model, says that it runs, and starts nothing a second time", async () => {
  const s = withScan({ findings: [UNFINISHED, PROBLEM], after: [SCANNED_AGAIN, PROBLEM] });
  s.again().onclick();
  await later();
  assert.deepEqual(s.state.sent, [{ scan_models: true, self_checks: false, scan_again: "bad" }]);
  assert.equal(s.again().textContent, "Scanning the models...");
  assert.equal(s.again().getAttribute("aria-label"), "Scanning the models...: bad");
  assert.ok(buttons(s.win).every((b) => b.disabled));
  assert.equal(s.win.document.getElementById("doctor-run-scan").disabled, true);
  s.again().onclick();
  await later(1100);
  assert.equal(s.again().textContent, "Scanning the models...");
  assert.equal(s.state.sent.length, 1);
  s.state.end = true;
  await later(1200);
  assert.match(scanStatusText(s.win), /^bad was scanned again\. The model scan finished\. Something needs attention\.$/);
  assert.match(scanRows(s.win)[0].textContent, /Scanned again: still not completely checked\. That does not mean anything was found\./);
  assert.equal(s.again().textContent, "Scan again");
  assert.equal(s.again().getAttribute("aria-label"), "Scan again: bad");
  assert.ok(buttons(s.win).every((b) => !b.disabled));
});

test("a model that is all right after Scan again is said to be, whatever the others are", async () => {
  const s = withScan({ after: [line("warn", "model other: not everything", { kind: "incomplete", names: ["other"] }),
    line("ok", "model bad: nothing found", { kind: "clean", names: ["bad"], again: true })] });
  s.state.end = true;
  s.again().onclick();
  await later(1200);
  assert.equal(scanStatusText(s.win), "bad was scanned again: nothing was found.");
  assert.match(scanRows(s.win)[0].textContent, /model bad: Nothing found/);
  assert.doesNotMatch(scanRows(s.win)[0].textContent, /Scanned again/);
});

test("the status says that nothing was found only when the scan did, also for a model with another name now", () => {
  const win = load();
  const says = (...findings) => { win.renderDoctorReport(scanned(findings)); return scanStatusText(win); };
  const attention = "The model scan finished. Something needs attention.";
  assert.equal(says(line("fail", "model now: a program", { kind: "problem", names: ["now"], again: true })), `now was scanned again. ${attention}`);
  assert.equal(says(line("warn", "2 other models have not been checked yet: bad, x", { kind: "models" })), attention);
});

test("a scan again that fails does not say the model was scanned again", async () => {
  const s = withScan({ over: { report: { verdict: "error", error: "no progress", checks: [{ ...scanCheck("warn", UNFINISHED.text), findings: [UNFINISHED] }] } } });
  s.state.end = true;
  s.again().onclick();
  await later(1200);
  assert.match(scanStatusText(s.win), /could not be run: no progress/);
  assert.doesNotMatch(scanRows(s.win)[0].textContent, /Scanned again/);
});

test("a refused Scan again says why, also after the report is read again, and can be used again", async () => {
  const s = withScan({ refuse: "the file of bad is not there." });
  s.again().onclick();
  await later();
  assert.match(s.toast(), /Could not start the model scan: the file of bad is not there\./);
  assert.equal(s.again().textContent, "Scan again");
  assert.equal(s.again().disabled, false);
});

test("the model's window scans it again, says so also when the result is the same, and shows a failure", async () => {
  for (const [over, says] of [[{}, /^bad was scanned again\.$/],
    [{ report: { verdict: "error", error: "no progress", checks: [] } }, /could not be run: no progress/]]) {
    const s = withScan({ over });
    const modal = s.win.document.getElementById("modal");
    const button = () => [...modal.querySelectorAll("button")].find((b) => /^Scan/.test(b.textContent));
    await s.win.refreshPluginCommands();
    await s.win.showModelDetail("bad");
    button().onclick();
    await later();
    assert.deepEqual(s.state.sent, [{ scan_models: true, self_checks: false, scan_again: "bad" }]);
    assert.equal(button().textContent, "Scanning the models...");
    assert.equal(button().disabled, true);
    s.state.end = true;
    await later(1300);
    assert.match(s.toast(), says);
    assert.equal(button().textContent, "Scan again");
    assert.equal(button().disabled, false);
  }
});

test("the model's window has no Scan again for who may not run a scan", async () => {
  const s = withScan({ mayScan: false });
  await s.win.refreshPluginCommands();
  await s.win.showModelDetail("bad");
  const modal = s.win.document.getElementById("modal");
  assert.match(modal.textContent, /scan incomplete/);
  assert.equal([...modal.querySelectorAll("button")].filter((b) => b.textContent === "Scan again").length, 0);
});

test("a model's window opened while a scan runs says so, starts none, and shows the result after it", async () => {
  const s = withScan();
  await s.win.refreshPluginCommands();
  s.again().onclick();
  await later();
  await s.win.showModelDetail("bad");
  const modal = s.win.document.getElementById("modal");
  const button = () => [...modal.querySelectorAll("button")].find((b) => /^Scan/.test(b.textContent));
  const before = button();
  assert.equal(before.textContent, "Scanning the models...");
  assert.equal(before.disabled, true);
  s.state.end = true;
  await later(1300);
  assert.notEqual(button(), before);
  assert.equal(button().textContent, "Scan again");
  assert.equal(button().disabled, false);
  assert.equal(s.state.sent.length, 1);
});

test("Scan again cannot be used while the self-checks run, the other buttons can", () => {
  const win = load();
  win.renderDoctorReport({ ...scanned([PROBLEM], { may: { ...MAY, scan: true } }), running: true });
  assert.deepEqual(buttons(win).map((b) => [b.textContent, b.disabled]),
    [["Remove", false], ["Scan again", true], ["Keep it as it is", false]]);
});

test("Scan again can be used again when the server is lost while it runs", async () => {
  const s = withScan();
  const real = s.win.fetch;
  s.again().onclick();
  await later();
  s.win.fetch = async (url, opts) => { if (String(url) === "/api/doctor") throw new Error("gone"); return real(url, opts); };
  await later(1200);
  assert.match(scanStatusText(s.win), /Lost contact/);
  assert.equal(s.again().textContent, "Scan again");
  assert.equal(s.again().disabled, false);
});

test("the keyboard focus is back on Scan again when its result is there", async () => {
  const s = withScan();
  s.state.end = true;
  s.again().focus();
  s.again().onclick();
  await later(1300);
  assert.equal(s.win.document.activeElement, s.again());
});

test("a model's window shows a scan that was started elsewhere", async () => {
  const s = withScan();
  await s.win.refreshPluginCommands();
  s.state.running = true;
  await s.win.showModelDetail("bad");
  await later();
  const button = () => s.win.document.querySelector("#modal .scan-again");
  assert.equal(button().textContent, "Scanning the models...");
  assert.equal(button().disabled, true);
  s.state.end = true;
  await later(1300);
  assert.equal(button().textContent, "Scan again");
  assert.equal(button().disabled, false);
  assert.equal(s.state.sent.length, 0);
});

test("after a scan the model's window has the keyboard focus back, and stays closed when it was closed", async () => {
  const s = withScan();
  const button = () => s.win.document.querySelector("#modal .scan-again");
  await s.win.refreshPluginCommands();
  await s.win.showModelDetail("bad");
  await later();
  s.state.end = true;
  button().focus();
  button().onclick();
  await later(1300);
  assert.equal(s.win.document.activeElement, button());
  // Closed while its details are read once more.
  const real = s.win.fetch;
  s.win.fetch = async (url, opts) => {
    if (String(url) === "/v1/models/bad") s.win.document.getElementById("modal").style.display = "none";
    return real(url, opts);
  };
  button().onclick();
  await later(1300);
  assert.equal(s.win.document.getElementById("modal").style.display, "none");
});
