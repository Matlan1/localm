// SPDX-License-Identifier: AGPL-3.0-or-later
// jsdom tests for the jobs plugin client_entry (localm/plugins/builtin/jobs/
// static/jobs.js).
//
// jobs.js is an ES MODULE exporting register(ctx); loadClientPlugins() in app.js
// imports it and calls register(ctx) with
// { registerTTS, toast, authHeaders, voicesChanged }. Each test mirrors that:
// build a jsdom document with a <main id="main">, install it as the global
// document/window, stub fetch with canned /api/jobs data, import the module,
// call register(ctx), then trigger the jobs view.

import { test } from "node:test";
import assert from "node:assert/strict";
import { JSDOM } from "jsdom";
import { fileURLToPath, pathToFileURL } from "node:url";
import { dirname, join } from "node:path";
import { giveCatalog } from "./catalog.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const JOBS_JS = join(HERE, "..", "localm", "plugins", "builtin", "jobs", "static", "jobs.js");

// A canned job (matches the backend Job dict: asdict(Job)).
const JOB = {
  id: "abc123",
  name: "Nightly digest",
  schedule_kind: "interval",
  schedule: 3600,
  when: { kind: "minutes", minutes: 60 },
  task_kind: "chat",
  prompt: "summarise my notes",
  model: null,
  cwd: null,
  scope: null,
  enabled: true,
  created: 1700000000,
  last_run: 1700003600,
  last_status: "ok",
  last_result_id: "2026-06-17T00-00-00",
};

// Installed models as /api/models returns them: {models:[{name,active,...}],active}.
const MODELS = [
  { name: "chat-model", active: true },
  { name: "coder-model", active: false },
];

// Build a fresh jsdom env per test, install it as the module's globals, and
// return { window, calls } where calls records every fetch (method + url).
const RESULTS = [{ result_id: "r1", status: "ok", output: "the result text",
                   error: null, finished: 1700003600 }];

function makeEnv({ jobs = [JOB], models = MODELS, active = "chat-model",
                   schedulerWarning = null, results = RESULTS } = {}) {
  const dom = new JSDOM(
    `<!DOCTYPE html><html><body><main id="main"></main></body></html>`,
    { url: "http://localhost:8642/" });
  const win = dom.window;
  giveCatalog(win);
  const calls = [];

  win.scheduleText = (when) => `at ${JSON.stringify(when)}`;
  win.otherClock = (job) => job.utc_offset === 60;
  win.confirm = () => { throw new Error("the browser's own confirm() must not be used"); };
  win.fetch = async (url, opts = {}) => {
    const method = (opts.method || "GET").toUpperCase();
    calls.push({ url: String(url), method, body: opts.body });
    if (method === "GET" && /\/api\/jobs$/.test(url)) {
      return { ok: true, status: 200,
               json: async () => ({ jobs, scheduler_warning: schedulerWarning }) };
    }
    if (method === "GET" && /\/api\/models(\?|$)/.test(url)) {
      return { ok: true, status: 200, json: async () => ({ models, active }) };
    }
    if (method === "POST" && /\/api\/jobs\/[^/]+\/run$/.test(url)) {
      return { ok: true, status: 200,
               json: async () => ({ result_id: "r1", status: "ok", output: "done" }) };
    }
    if (method === "GET" && /\/api\/jobs\/[^/]+\/results$/.test(url)) {
      return { ok: true, status: 200,
               json: async () => ({ id: JOB.id, results }) };
    }
    if (method === "PUT" || method === "DELETE" || method === "POST") {
      return { ok: true, status: 200, json: async () => ({}) };
    }
    return { ok: true, status: 200, json: async () => ({}) };
  };

  // Expose the jsdom realm as the module's ambient globals. jobs.js only touches
  // document / window / fetch / setTimeout, all sourced from here.
  global.window = win;
  global.document = win.document;
  global.fetch = win.fetch;
  global.confirm = win.confirm;
  return { win, calls };
}

// Import the module fresh (cache-busted) so each test starts with no shared
// module-level state and the just-installed globals.
async function importJobs() {
  const url = pathToFileURL(JOBS_JS).href + `?t=${Date.now()}_${Math.random()}`;
  return import(url);
}

// A small async settle so awaited fetch microtasks in refresh() resolve before
// we assert against the DOM.
const settle = () => new Promise((r) => setTimeout(r, 0));

test("register builds a #view-jobs container in #main", async () => {
  const { win } = makeEnv();
  const mod = await importJobs();
  assert.equal(typeof mod.register, "function", "jobs.js must export register()");
  await mod.register({ toast: () => {}, authHeaders: () => ({}) });
  const view = win.document.getElementById("view-jobs");
  assert.ok(view, "register() must create #view-jobs");
  assert.ok(win.document.getElementById("main").contains(view),
    "#view-jobs lives inside #main");
});

test("the jobs view renders canned job names via textContent", async () => {
  const { win } = makeEnv();
  const mod = await importJobs();
  await mod.register({ toast: () => {}, authHeaders: () => ({}) });

  // Trigger the view exactly as app.js does: the chained window.onViewShown.
  assert.equal(typeof win.onViewShown, "function",
    "register() must install a chained window.onViewShown");
  win.onViewShown("jobs");
  await settle();

  const view = win.document.getElementById("view-jobs");
  assert.match(view.textContent, /Nightly digest/, "job name is rendered");
});

test("a job the coder set up waits for the user and names its folder", async () => {
  const { win } = makeEnv({ jobs: [
    { ...JOB, id: "a", enabled: false, waiting: "new", by_coder: true, cwd: "D:\\shop", prompt: "\n\n  Tidy\n\nup" },
    { ...JOB, id: "b", enabled: false }] });
  const mod = await importJobs();
  await mod.register({ toast: () => {}, authHeaders: () => ({}) });
  win.onViewShown("jobs");
  await settle();
  const [coders, own] = win.document.querySelectorAll("#view-jobs tbody tr");
  assert.match(coders.textContent, /waits for you.*Set up by the coder in D:\\shop/);
  assert.equal(coders.querySelector(".sched-task").textContent, "Tidy up", "what will run is there before it is enabled");
  assert.match(own.textContent, /disabled/);
  assert.doesNotMatch(own.textContent, /waits for you|Set up by the coder/);
});

test("every job shows its own text, and a coder job what it may do", async () => {
  const long = "Look at <b>all</b> the tests\n\nand say what fails";
  const { win } = makeEnv({ jobs: [
    { ...JOB, id: "a", task_kind: "coder", prompt: long, may: { programs: true, asks: ["run_tests"] } },
    { ...JOB, id: "b", task_kind: "coder", prompt: "p", by_coder: true, cwd: "D:\\shop", may: { programs: false, asks: [] } },
    { ...JOB, id: "c", task_kind: "chat", prompt: "The news" },
    { ...JOB, id: "d", task_kind: "rag", collection: "papers", prompt: "" }] });
  win.jobRightsText = (may) => `may ${JSON.stringify(may)}`;
  const mod = await importJobs();
  await mod.register({ toast: () => {}, authHeaders: () => ({}) });
  win.onViewShown("jobs");
  await settle();
  const cells = [...win.document.querySelectorAll("#view-jobs tbody td.grow-cell")];
  const task = cells[0].querySelector(".sched-task");
  assert.equal(task.textContent, "Look at <b>all</b> the tests and say what fails");
  assert.equal(task.title, long);
  assert.match(cells[0].textContent, /may \{"programs":true,"asks":\["run_tests"\]\}/);
  assert.match(cells[1].textContent, /Set up by the coder in D:\\shoppmay \{"programs":false/);
  assert.equal(cells[2].textContent, "chatThe news");
  assert.equal(cells[3].querySelector(".sched-task"), null);
});

test("a job that may use the web says so", async () => {
  const { win } = makeEnv({ jobs: [{ ...JOB, id: "a", allow_web: true }, { ...JOB, id: "b", allow_web: false }] });
  const mod = await importJobs();
  await mod.register({ toast: () => {}, authHeaders: () => ({}) });
  win.onViewShown("jobs");
  await settle();
  const [web, other] = win.document.querySelectorAll("#view-jobs tbody tr");
  assert.match(web.textContent, /Uses the web without asking/);
  assert.doesNotMatch(other.textContent, /Uses the web/);
});

test("a result of a job that was answered without the web says so", async () => {
  const results = [
    { result_id: "r2", status: "ok", output: "without", error: null, finished: 1700003700, no_web: true },
    { result_id: "r1", status: "ok", output: "with", error: null, finished: 1700003600 },
  ];
  const { win } = makeEnv({ results });
  const mod = await importJobs();
  await mod.register({ toast: () => {}, authHeaders: () => ({}) });
  win.onViewShown("jobs");
  await settle();
  win.document.querySelector('#view-jobs button[data-action="results"]').click();
  await settle();
  const [without, withWeb] = win.document.querySelectorAll("#view-jobs .job-result");
  assert.match(without.textContent, /Answered without the web: the key of this job may not use it/);
  assert.doesNotMatch(withWeb.textContent, /without the web/);
});

test("a result whose first answer only repeated itself says what came of it", async () => {
  const results = ["quiet", "again", "ended", "unknown"].map((repeated, n) => (
    { result_id: `r${n}`, status: "ok", output: "145 minutes.", error: null, finished: 1700003600 + n, repeated }));
  const { win } = makeEnv({ results });
  const mod = await importJobs();
  await mod.register({ toast: () => {}, authHeaders: () => ({}) });
  win.onViewShown("jobs");
  await settle();
  win.document.querySelector('#view-jobs button[data-action="results"]').click();
  await settle();
  const said = [...win.document.querySelectorAll("#view-jobs .job-result")].map((r) => r.textContent);
  assert.match(said[0], /only repeated itself and was stopped; this one was made without thinking/);
  assert.match(said[1], /only repeated itself and was stopped; this is the second/);
  assert.match(said[2], /Stopped - the same text came again and again/);
  assert.doesNotMatch(said[3], /repeated/);
});

test("a scheduler_warning from the server shows above the jobs list", async () => {
  const { win } = makeEnv({ schedulerWarning: "RuntimeError: jobs.json unreadable" });
  const mod = await importJobs();
  await mod.register({ toast: () => {}, authHeaders: () => ({}) });
  win.onViewShown("jobs");
  await settle();

  const view = win.document.getElementById("view-jobs");
  assert.match(view.textContent, /jobs\.json unreadable/,
    "the scheduler warning text reaches the view");
});

test("no scheduler_warning from the server shows nothing extra", async () => {
  const { win } = makeEnv();   // schedulerWarning defaults to null
  const mod = await importJobs();
  await mod.register({ toast: () => {}, authHeaders: () => ({}) });
  win.onViewShown("jobs");
  await settle();

  const warn = win.document.querySelector("#view-jobs .key-warn");
  assert.ok(warn, "the warning element exists");
  assert.equal(warn.hidden, true, "and stays hidden with no warning");
});

test("a scheduler_warning clears if a later refresh fails", async () => {
  const { win } = makeEnv({ schedulerWarning: "RuntimeError: jobs.json unreadable" });
  const mod = await importJobs();
  await mod.register({ toast: () => {}, authHeaders: () => ({}) });
  win.onViewShown("jobs");
  await settle();
  const warn = win.document.querySelector("#view-jobs .key-warn");
  assert.equal(warn.hidden, false, "the warning shows on the first refresh");

  win.fetch = global.fetch = async () => { throw new Error("network down"); };
  win.onViewShown("jobs");
  await settle();

  assert.equal(warn.hidden, true,
    "a stale scheduler warning must not linger next to a load error");
});

test("Run now issues a POST to /api/jobs/<id>/run", async () => {
  const { win, calls } = makeEnv();
  const mod = await importJobs();
  await mod.register({ toast: () => {}, authHeaders: () => ({}) });
  win.onViewShown("jobs");
  await settle();

  // Find the Run-now button for the rendered job (data-action marks intent).
  const btn = win.document.querySelector(
    `#view-jobs [data-action="run"][data-id="${JOB.id}"]`);
  assert.ok(btn, "a Run-now button is rendered for the job");
  btn.click();
  await settle();

  const ran = calls.find(
    (c) => c.method === "POST" && c.url.endsWith(`/api/jobs/${JOB.id}/run`));
  assert.ok(ran, "clicking Run now POSTs to /api/jobs/<id>/run");
});

test("the Model field is a dropdown populated from /api/models", async () => {
  const { win, calls } = makeEnv();
  const mod = await importJobs();
  await mod.register({ toast: () => {}, authHeaders: () => ({}) });
  await settle();   // let the async populateModels() fetch resolve

  const sel = win.document.getElementById("jobs-model");
  assert.ok(sel, "the Model field exists");
  assert.equal(sel.tagName, "SELECT",
    "the Model field is a <select>, not a free-text input");
  const values = [...sel.options].map((o) => o.value);
  assert.ok(values.includes(""), "keeps a blank = active/default option");
  assert.ok(values.includes("chat-model") && values.includes("coder-model"),
    "installed model names are added as options");
  assert.ok(calls.some((c) => c.method === "GET" && /\/api\/models\?(.*&)?type=llm(&|$)/.test(c.url)),
    "the dropdown is sourced from GET /api/models, asking for chat models only (type=llm)");
});

test("the Model dropdown marks a model with a scan problem and warns when it is picked", async () => {
  const flagged = { name: "bad-model", active: false, scan_problem: "unsafe-file", load_warning: "warn text" };
  const { win } = makeEnv({ models: [{ name: "chat-model", active: true }, flagged] });
  const mod = await importJobs();
  const warned = [];
  await mod.register({
    toast: () => {}, authHeaders: () => ({}),
    modelOptionText: (m, tail) => (m.scan_problem ? "[flagged] " : "") + m.name + (tail || ""),
    warnOnModelPick: (name, row, anchor) => warned.push([name, row && row.load_warning, anchor && anchor.id]),
  });
  await settle();
  const sel = win.document.getElementById("jobs-model");
  const texts = [...sel.options].map((o) => o.textContent);
  assert.ok(texts.includes("[flagged] bad-model"), texts.join(" | "));
  assert.ok(texts.includes("chat-model (active)"), "the active tag is kept");
  sel.value = "bad-model";
  sel.dispatchEvent(new win.Event("change"));
  assert.deepEqual(warned, [["bad-model", "warn text", "jobs-model"]], "the warning is placed beside the model field");
});

// --- the rag (knowledge re-sync) task kind ---------------------------------
// A rag job re-syncs a named collection: the form requires a collection for that
// kind and no prompt.

async function openForm() {
  const env = makeEnv();
  const mod = await importJobs();
  const toasts = [];
  await mod.register({ toast: (m, bad) => toasts.push({ m, bad }),
                       authHeaders: () => ({}) });
  env.win.onViewShown("jobs");
  await settle();
  return { ...env, toasts };
}

function setField(win, id, value) {
  const node = win.document.getElementById(id);
  assert.ok(node, `the form has a #${id} field`);
  node.value = value;
  return node;
}

test("a rag job posts task_kind + collection and needs no prompt", async () => {
  const { win, calls } = await openForm();

  const task = win.document.getElementById("jobs-task");
  assert.ok([...task.options].some((o) => o.value === "rag"),
    "the Task dropdown offers the rag kind");
  setField(win, "jobs-name", "sync manuals");
  task.value = "rag";
  setField(win, "jobs-collection", "manuals");
  // Prompt left empty.
  win.document.getElementById("jobs-add").click();
  await settle();

  const post = calls.find((c) => c.method === "POST" && /\/api\/jobs$/.test(c.url));
  assert.ok(post, "adding a rag job POSTs to /api/jobs");
  const body = JSON.parse(post.body);
  assert.equal(body.task_kind, "rag");
  assert.equal(body.collection, "manuals");
});

test("a rag job without a collection is refused before any POST", async () => {
  const { win, calls, toasts } = await openForm();

  setField(win, "jobs-name", "sync nothing");
  win.document.getElementById("jobs-task").value = "rag";
  win.document.getElementById("jobs-add").click();
  await settle();

  assert.ok(!calls.some((c) => c.method === "POST" && /\/api\/jobs$/.test(c.url)),
    "no job is created without a collection");
  assert.ok(toasts.some((t) => t.bad && /collection/i.test(t.m)),
    "the user is told a collection is required");
});

test("a chat job still requires a prompt", async () => {
  const { win, calls, toasts } = await openForm();

  setField(win, "jobs-name", "no prompt");
  win.document.getElementById("jobs-task").value = "chat";
  win.document.getElementById("jobs-add").click();
  await settle();

  assert.ok(!calls.some((c) => c.method === "POST" && /\/api\/jobs$/.test(c.url)),
    "no chat job is created without a prompt");
  assert.ok(toasts.some((t) => t.bad && /prompt/i.test(t.m)),
    "the user is told a prompt is required");
});

test("a rag job row shows which collection it re-syncs", async () => {
  const { win } = makeEnv({ jobs: [{ ...JOB, task_kind: "rag",
                                     collection: "manuals", prompt: "" }] });
  const mod = await importJobs();
  await mod.register({ toast: () => {}, authHeaders: () => ({}) });
  win.onViewShown("jobs");
  await settle();

  const view = win.document.getElementById("view-jobs");
  assert.match(view.textContent, /collection: manuals/,
    "the job row names the collection");
});

test("authHeaders() is applied to the list fetch", async () => {
  const { win, calls } = makeEnv();
  const mod = await importJobs();
  let used = false;
  await mod.register({ toast: () => {}, authHeaders: () => { used = true; return {}; } });
  win.onViewShown("jobs");
  await settle();
  assert.ok(used, "register/refresh calls ctx.authHeaders()");
  assert.ok(calls.some((c) => c.method === "GET" && /\/api\/jobs$/.test(c.url)),
    "the list is fetched from GET /api/jobs");
});

// --- the .data-table list pattern -------------------------------------------
// The shared `.data-table` rules in style.css hang off this structure. CSS is not
// applied in jsdom, so these assert the structure, not the rendered look.

async function renderedJobs(jobs) {
  const env = makeEnv(jobs ? { jobs } : undefined);
  const mod = await importJobs();
  await mod.register({ toast: () => {}, authHeaders: () => ({}) });
  env.win.onViewShown("jobs");
  await settle();
  return env;
}

test("the jobs list renders as a .data-table, one tbody row per job", async () => {
  const second = { ...JOB, id: "def456", name: "Weekly sync", enabled: false };
  const { win } = await renderedJobs([JOB, second]);

  const table = win.document.querySelector("#view-jobs table.data-table");
  assert.ok(table, "the list is a <table class=data-table>, not a div card list");
  assert.equal(table.querySelectorAll("tbody tr").length, 2,
    "one tbody row per job");
  assert.deepEqual(
    [...table.querySelectorAll("thead th")].map((th) => th.textContent),
    ["Name", "State", "Schedule", "Task", "Last run", ""],
    "the header names every column, with a trailing actions column");

  assert.equal(win.document.querySelectorAll("#view-jobs .job-row").length, 0,
    "no .job-row cards remain in the list");
  assert.equal(win.document.querySelectorAll("#view-jobs .job-actions").length, 0,
    "no .job-actions button rows remain in the list");
});

test("each row's cells carry the job's own fields", async () => {
  const { win } = await renderedJobs();
  const tds = [...win.document.querySelectorAll("#view-jobs tbody tr td")];
  assert.equal(tds.length, 6, "six cells, matching the six columns");
  assert.match(tds[0].textContent, /Nightly digest/, "name cell");
  assert.match(tds[1].textContent, /enabled/, "state cell says the schedule is armed");
  assert.match(tds[1].textContent, /ok/, "state cell carries the last-run status pill");
  assert.ok(tds[1].querySelector(".job-state.st-ok"),
    "the last-run status is a pill (gui-design.md rule 6), not bare text");
  assert.equal(tds[2].textContent, 'at {"kind":"minutes","minutes":60}', "the card's words for the time");
  assert.match(tds[3].textContent, /chat/, "task cell");
  assert.notEqual(tds[4].textContent, "never", "last-run cell is a formatted time");
});

test("a cron line stays readable as a tip on the time", async () => {
  const { win } = makeEnv({ jobs: [{ ...JOB, schedule_kind: "cron", schedule: "0 9 * * *",
    when: { kind: "daily", time: "09:00" } }] });
  const mod = await importJobs();
  await mod.register({ toast: () => {}, authHeaders: () => ({}) });
  win.onViewShown("jobs");
  await settle();
  const cell = win.document.querySelector('#view-jobs td[title="cron: 0 9 * * *"]');
  assert.equal(cell.textContent, 'at {"kind":"daily","time":"09:00"}');
});

test("whose clock the schedule is on is said once, and only when it is another", async () => {
  for (const [offsets, times] of [[[60, 60], 1], [[0, 60], 1], [[0, 0], 0]]) {
    const { win } = makeEnv({ jobs: offsets.map((utc_offset, i) => ({ ...JOB, id: `j${i}`, utc_offset })) });
    const mod = await importJobs();
    await mod.register({ toast: () => {}, authHeaders: () => ({}) });
    win.onViewShown("jobs");
    await settle();
    const text = win.document.querySelector("#view-jobs .jobs-list").textContent;
    assert.equal(text.split("The schedule shows the time of day on the computer").length - 1, times, String(offsets));
  }
});

test("the name cell leads with the shared icon helper", async () => {
  // window.iconEl is the GUI's icon renderer (app/icons.js), reachable from a
  // client plugin via app/main.js's window-export loop.
  const env = makeEnv();
  const seen = [];
  env.win.iconEl = (name, cls) => {
    seen.push({ name, cls });
    const n = env.win.document.createElement("span");
    n.className = cls;
    n.dataset.iconName = name;
    return n;
  };
  const mod = await importJobs();
  await mod.register({ toast: () => {}, authHeaders: () => ({}) });
  env.win.onViewShown("jobs");
  await settle();

  const nameTd = env.win.document.querySelector("#view-jobs tbody tr td.name-cell");
  assert.ok(nameTd, "the first cell is a .name-cell");
  // The card heads call window.iconEl too, so filter to the row icon's own calls.
  assert.deepEqual(seen.filter((c) => c.cls === "ic ic-job"),
    [{ name: "clock", cls: "ic ic-job" }],
    "the row icon comes from window.iconEl, using the jobs surface's own clock icon,"
    + " exactly once for the one job");
  // The icon/name line sits on an inner .cell-line span, not on the <td>.
  const line = nameTd.querySelector(":scope > .cell-line");
  assert.ok(line, "the name cell wraps its contents in a .cell-line");
  assert.equal(nameTd.children.length, 1,
    "the .cell-line is the name cell's only child, so the flex row is never on the td");
  assert.equal(line.firstElementChild.dataset.iconName, "clock",
    "the icon LEADS the name cell");
  assert.equal(nameTd.querySelector(".name").textContent, JOB.name,
    "the name follows it in a .name span");
});

test("row action buttons use the in-table tiers, not the page .btn-* classes", async () => {
  // A row action states its tier with .primary / .secondary / .danger, not a
  // page-level .btn-* class.
  const { win } = await renderedJobs();
  const cells = win.document.querySelectorAll("#view-jobs tbody tr td");
  assert.ok(cells.length, "the row renders table cells to look in");
  const actions = cells[cells.length - 1];
  const tiers = [...actions.querySelectorAll("button")].map(
    (b) => [b.dataset.action, b.className]);
  assert.deepEqual(tiers, [
    ["run", "primary"],
    ["toggle", "secondary"],
    ["results", "secondary"],
    ["delete", "danger"],
  ], "Run now is the primary row action, Delete is the danger one");
  assert.equal(win.document.querySelectorAll('#view-jobs tbody [class*="btn-"]').length, 0,
    "no page-level .btn-* button survives inside the table");
});

// --- delete confirmation ----------------------------------------------------
// Delete confirms through window.confirmDanger, the app's in-page modal; without
// the GUI shell it asks in a minimal in-page dialog of its own.

// Installs a controllable window.confirmDanger and a confirm() that records being
// called, so the tests can tell which one ran.
function withConfirmSpy(win, { autoConfirm = true } = {}) {
  const seen = { danger: [], native: 0 };
  win.confirmDanger = (title, message, label, onConfirm) => {
    seen.danger.push({ title, message, label });
    if (autoConfirm) onConfirm();
  };
  const native = () => { seen.native += 1; return true; };
  win.confirm = native;
  global.confirm = native;
  return seen;
}

test("Delete confirms with the app's confirmDanger modal, never native confirm()", async () => {
  const env = makeEnv();
  const seen = withConfirmSpy(env.win);
  const mod = await importJobs();
  await mod.register({ toast: () => {}, authHeaders: () => ({}) });
  env.win.onViewShown("jobs");
  await settle();

  env.win.document.querySelector(
    `#view-jobs [data-action="delete"][data-id="${JOB.id}"]`).click();
  await settle();

  assert.equal(seen.native, 0, "the native confirm() dialog is never used");
  assert.equal(seen.danger.length, 1, "confirmDanger() is called exactly once");
  assert.match(seen.danger[0].title, /Nightly digest/,
    "the modal names the job being deleted");
  assert.match(seen.danger[0].message, /results/i,
    "and says the results go with it");
  assert.equal(seen.danger[0].label, "Delete", "the confirm button says what it does");
  assert.ok(
    env.calls.some((c) => c.method === "DELETE" && c.url.endsWith(`/api/jobs/${JOB.id}`)),
    "confirming issues the DELETE");
});

test("without the GUI shell, Delete asks in an in-page dialog, never native confirm()", async () => {
  const env = makeEnv();
  const mod = await importJobs();
  await mod.register({ toast: () => {}, authHeaders: () => ({}) });
  env.win.onViewShown("jobs");
  await settle();

  env.win.document.querySelector(
    `#view-jobs [data-action="delete"][data-id="${JOB.id}"]`).click();
  await settle();
  const box = env.win.document.querySelector('.jobs-confirm[role="dialog"]');
  assert.ok(box, "an in-page dialog asks first");
  assert.match(box.textContent, /Nightly digest/, "it names the job being deleted");
  assert.ok(!env.calls.some((c) => c.method === "DELETE"), "nothing is deleted before the answer");

  [...box.querySelectorAll("button")].find((b) => b.textContent === "Cancel").click();
  await settle();
  assert.equal(env.win.document.querySelector(".jobs-confirm"), null, "Cancel closes the dialog");
  assert.ok(!env.calls.some((c) => c.method === "DELETE"), "Cancel deletes nothing");

  env.win.document.querySelector(
    `#view-jobs [data-action="delete"][data-id="${JOB.id}"]`).click();
  await settle();
  [...env.win.document.querySelectorAll(".jobs-confirm button")]
    .find((b) => b.textContent === "Delete").click();
  await settle();
  assert.ok(
    env.calls.some((c) => c.method === "DELETE" && c.url.endsWith(`/api/jobs/${JOB.id}`)),
    "the dialog's Delete issues the DELETE");
});

test("declining the confirm deletes nothing", async () => {
  const env = makeEnv();
  const seen = withConfirmSpy(env.win, { autoConfirm: false });
  const mod = await importJobs();
  await mod.register({ toast: () => {}, authHeaders: () => ({}) });
  env.win.onViewShown("jobs");
  await settle();

  env.win.document.querySelector(
    `#view-jobs [data-action="delete"][data-id="${JOB.id}"]`).click();
  await settle();

  assert.equal(seen.danger.length, 1, "the confirm was asked for");
  assert.equal(seen.native, 0, "and not via the native dialog");
  assert.ok(!env.calls.some((c) => c.method === "DELETE"),
    "no DELETE is issued while the confirm is unanswered");
  assert.ok(env.win.document.querySelector(
    `#view-jobs [data-action="delete"][data-id="${JOB.id}"]`),
    "the job row is still listed");
});

// --- the schedule builder's dynamic fields (updateSchedDetails) -------------
// The Add-job form swaps its detail fields whenever the Schedule preset changes,
// and each preset builds its own schedule_kind/schedule pair.

async function pickPreset(win, value) {
  const sel = win.document.getElementById("jobs-sched-preset");
  assert.ok(sel, "the form has a Schedule preset dropdown");
  sel.value = value;
  sel.onchange();          // the real handler updateSchedDetails() is bound here
  await settle();
  return sel;
}

test("the schedule preset swaps the detail fields, leaving none of the old ones", async () => {
  const { win } = await openForm();
  const has = (id) => !!win.document.getElementById(id);

  // Default preset is "hours".
  assert.ok(has("jobs-sched-hours"), "hours preset renders the hours input");

  await pickPreset(win, "cron");
  assert.ok(has("jobs-sched-cron"), "cron preset renders the cron expression input");
  assert.ok(!has("jobs-sched-hours"),
    "and the previous preset's input is REMOVED, not left behind hidden");

  await pickPreset(win, "week");
  assert.ok(has("jobs-sched-day") && has("jobs-sched-time"),
    "week preset renders both a weekday and a time field");
  assert.ok(!has("jobs-sched-cron"), "the cron input is gone again");

  await pickPreset(win, "interval");
  assert.ok(has("jobs-sched-interval"), "interval preset renders the seconds input");
  assert.ok(!has("jobs-sched-day") && !has("jobs-sched-time"),
    "the week fields are gone");

  await pickPreset(win, "day");
  assert.ok(has("jobs-sched-time"), "day preset renders just a time field");
  assert.ok(!has("jobs-sched-day"), "with no weekday field");
});

test("each schedule preset posts its own schedule_kind and schedule", async () => {
  // 'day'/'week' build cron expressions; 'hours'/'interval' build second counts.
  const cases = [
    { preset: "hours", set: ["jobs-sched-hours", "6"], kind: "interval", schedule: 21600 },
    { preset: "interval", set: ["jobs-sched-interval", "90"], kind: "interval", schedule: 90 },
    { preset: "day", set: ["jobs-sched-time", "07:30"], kind: "cron", schedule: "30 7 * * *" },
    { preset: "cron", set: ["jobs-sched-cron", "*/5 * * * *"], kind: "cron", schedule: "*/5 * * * *" },
  ];
  for (const c of cases) {
    const { win, calls } = await openForm();
    setField(win, "jobs-name", "sched " + c.preset);
    setField(win, "jobs-prompt", "do the thing");
    await pickPreset(win, c.preset);
    setField(win, c.set[0], c.set[1]);
    win.document.getElementById("jobs-add").click();
    await settle();

    const post = calls.find((x) => x.method === "POST" && /\/api\/jobs$/.test(x.url));
    assert.ok(post, `the ${c.preset} preset POSTs a job`);
    const body = JSON.parse(post.body);
    assert.equal(body.schedule_kind, c.kind, `${c.preset} -> schedule_kind`);
    assert.equal(body.schedule, c.schedule, `${c.preset} -> schedule`);
  }
});

test("the week preset builds a cron with the chosen weekday", async () => {
  const { win, calls } = await openForm();
  setField(win, "jobs-name", "weekly");
  setField(win, "jobs-prompt", "do the thing");
  await pickPreset(win, "week");
  setField(win, "jobs-sched-day", "5");        // Friday
  setField(win, "jobs-sched-time", "23:05");
  win.document.getElementById("jobs-add").click();
  await settle();

  const post = calls.find((x) => x.method === "POST" && /\/api\/jobs$/.test(x.url));
  const body = JSON.parse(post.body);
  assert.equal(body.schedule_kind, "cron");
  assert.equal(body.schedule, "5 23 * * 5",
    "minute hour * * weekday - the weekday must reach the last cron field");
});

test("a non-numeric custom interval is refused before any POST", async () => {
  const { win, calls, toasts } = await openForm();
  setField(win, "jobs-name", "bad interval");
  setField(win, "jobs-prompt", "do the thing");
  await pickPreset(win, "interval");
  setField(win, "jobs-sched-interval", "every hour please");
  win.document.getElementById("jobs-add").click();
  await settle();

  assert.ok(!calls.some((c) => c.method === "POST" && /\/api\/jobs$/.test(c.url)),
    "no job is created from an unparseable interval");
  assert.ok(toasts.some((t) => t.bad && /whole number/i.test(t.m)),
    "and the user is told what a valid interval looks like");
});


test("a result names the model routing did not load, with the reason", async () => {
  const note = "vl8 could answer this job (plain lacks vision); it was not loaded: " +
    "loading it unloads plain";
  const { win } = makeEnv({ results: [{ ...RESULTS[0], routing: note }] });
  const mod = await importJobs();
  await mod.register({ toast: () => {}, authHeaders: () => ({}) });
  win.onViewShown("jobs");
  await settle();
  const btn = win.document.querySelector('[data-action="results"]') ||
    [...win.document.querySelectorAll("button")].find((b) => /Results/.test(b.textContent));
  btn.click();
  await settle();
  const line = win.document.querySelector(".job-routing");
  assert.ok(line, "the routing note is shown under the result");
  assert.equal(line.textContent, note);
});

test("a result without a routing note shows no routing line", async () => {
  const { win } = makeEnv();
  const mod = await importJobs();
  await mod.register({ toast: () => {}, authHeaders: () => ({}) });
  win.onViewShown("jobs");
  await settle();
  [...win.document.querySelectorAll("button")].find((b) => /Results/.test(b.textContent))
    .click();
  await settle();
  assert.match(win.document.getElementById("view-jobs").textContent, /the result text/);
  assert.equal(win.document.querySelector(".job-routing"), null);
});

const RUNNING = { ...JOB, running: { seconds: 125, stopping: false } };

async function openJobs(env) {
  const toasts = [];
  const mod = await importJobs();
  await mod.register({ toast: (m, e) => toasts.push([m, !!e]), authHeaders: () => ({}) });
  env.win.onViewShown("jobs");
  await settle();
  const button = (action) => env.win.document.querySelector(`button[data-action="${action}"]`);
  return { toasts, button, view: env.win.document.getElementById("view-jobs") };
}

test("a running job shows how long it runs and offers Stop instead of Run now", async () => {
  const env = makeEnv({ jobs: [{ ...RUNNING }] });
  const { button, view } = await openJobs(env);
  assert.match(view.textContent, /running, 2 min/);
  assert.equal(button("run"), null);
  assert.equal(button("stop").textContent, "Stop");
  assert.equal(button("stop").title, "Ends this run. The job and its schedule stay.");
});

test("Stop says stopping until the run is gone, then stopped, once", async () => {
  const jobs = [{ ...RUNNING }];
  const env = makeEnv({ jobs });
  const { toasts, button } = await openJobs(env);
  button("stop").click();
  await settle();
  await settle();
  assert.ok(env.calls.some((c) => c.method === "POST" && c.url === "/api/jobs/abc123/stop"));
  assert.equal(button("stop").textContent, "Stopping...");
  assert.equal(button("stop").disabled, true);
  assert.deepEqual(toasts, [], "nothing is called stopped while the run is still there");

  jobs[0] = { ...JOB, last_status: "stopped" };
  env.win.onViewShown("jobs");
  await settle();
  env.win.onViewShown("jobs");
  await settle();
  assert.deepEqual(toasts, [['Job "Nightly digest" stopped', false]]);
  assert.equal(button("stop"), null);
  assert.equal(button("run").textContent, "Run now");
});

test("a stopped run in the history says so and keeps its text", async () => {
  const env = makeEnv({ results: [{ result_id: "r2", status: "stopped", output: "so far",
                                    error: null, started: 1700000000, finished: 1700000180 }] });
  const { button, view } = await openJobs(env);
  button("results").click();
  await settle();
  await settle();
  assert.match(view.textContent, /Stopped by hand after 3 min\. Anything it had already saved stays\./);
  assert.match(view.textContent, /so far/);
  assert.ok(view.querySelector(".job-state.st-stopped"));
});

test("the words on the turn limit of a coder job are the page's, the answer stays as it is", async () => {
  const said = "This task used all 50 turns of its turn limit, so localm ended it. Split it into smaller jobs.";
  const env = makeEnv({ results: [{ result_id: "r4", status: "ok", output: `[turn limit: ${said}]\n\nlocalm pull is what I ran`,
                                    error: null, started: 1700000000, finished: 1700000180 }] });
  env.win.pageText = (text) => `<<${text}>>`;
  const { button, view } = await openJobs(env);
  button("results").click();
  await settle();
  await settle();
  assert.equal(view.querySelector("pre.job-log").textContent, `[turn limit: <<${said}>>]\n\nlocalm pull is what I ran`);
});

test("a run whose tests fail is shown red, with its answer", async () => {
  const red = { result_id: "r3", status: "tests fail", output: "[tests fail: test_add]", error: null,
                started: 1700000000, finished: 1700000180 };
  const env = makeEnv({ jobs: [{ ...JOB, last_status: "tests fail" }], results: [red] });
  const plain = env.win.fetch;
  global.fetch = env.win.fetch = async (url, opts = {}) =>
    /\/abc123\/run$/.test(url) ? { ok: true, status: 200, json: async () => red } : plain(url, opts);
  const { toasts, button, view } = await openJobs(env);
  assert.equal(view.querySelector(".job-state.st-failed").textContent, "tests fail");
  button("run").click();
  await settle();
  await settle();
  assert.deepEqual(toasts, [['Job "Nightly digest" ran, and tests fail', true]]);
  button("results").click();
  await settle();
  await settle();
  assert.equal(view.querySelector(".job-result .job-state.st-failed").textContent, "tests fail");
  assert.match(view.querySelector(".job-log").textContent, /tests fail: test_add/);
});

test("Run now while another run is shown names the running job", async () => {
  const other = { ...RUNNING, id: "other", name: "Weekly report" };
  const env = makeEnv({ jobs: [{ ...JOB }, other] });
  const plain = env.win.fetch;
  global.fetch = env.win.fetch = async (url, opts = {}) =>
    /\/abc123\/run$/.test(url)
      ? { ok: false, status: 409, json: async () => ({ detail: "A job run is already in progress." }) }
      : plain(url, opts);
  const { toasts, button } = await openJobs(env);
  button("run").click();
  await settle();
  await settle();
  assert.deepEqual(toasts, [['"Weekly report" is running. Stop it or wait.', true]]);
});

const tick = () => new Promise((r) => setImmediate(r));

test("an open page shows a run that starts, and a hidden tab is read again", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const jobs = [{ ...JOB }];
  const env = makeEnv({ jobs });
  let hidden = false;
  Object.defineProperty(env.win.document, "hidden", { get: () => hidden, configurable: true });
  const mod = await importJobs();
  await mod.register({ toast: () => {}, authHeaders: () => ({}) });
  env.win.document.getElementById("view-jobs").classList.add("active");
  env.win.onViewShown("jobs");
  await tick();
  const stop = () => env.win.document.querySelector('button[data-action="stop"]');
  const reads = () => env.calls.filter((c) => c.url === "/api/jobs").length;
  assert.equal(stop(), null);

  jobs[0] = { ...RUNNING };
  t.mock.timers.tick(10000);
  await tick();
  assert.ok(stop(), "a run that started is shown without any click");

  hidden = true;
  const before = reads();
  t.mock.timers.tick(3000);
  await tick();
  assert.equal(reads(), before, "a hidden tab is not read");
  hidden = false;
  jobs[0] = { ...JOB, last_status: "ok" };
  t.mock.timers.tick(3000);
  await tick();
  assert.equal(stop(), null);

  env.win.document.getElementById("view-jobs").classList.remove("active");
  const left = reads();
  t.mock.timers.tick(60000);
  await tick();
  assert.equal(reads(), left, "a page that is not shown is not read");
});
