// SPDX-License-Identifier: AGPL-3.0-or-later
// Covers the status-bar activity affordance: pollActivity(),
// renderActivityPill(), reattachActivity() and showActivityDetails().
// streamJob() is stubbed in most tests here.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { loadApp, loadAppWithPages, runScript } from "./harness.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const serverSources = () => readdirSync(join(HERE, "..", "localm"), { recursive: true })
  .filter((f) => f.endsWith(".py")).map((f) => readFileSync(join(HERE, "..", "localm", f), "utf8"));
const DE = JSON.parse(readFileSync(join(HERE, "..", "localm/plugins/gui/static/i18n/de.json"), "utf8"));
const tick = () => new Promise((r) => setTimeout(r, 0));

function makeActivityFetch(responses) {
  // responses: entries of "fail", a bare operations array (no "now" field),
  // or {ops, now}. The last entry repeats for any call beyond its length.
  let call = 0;
  const calls = [];
  const fetchImpl = async (url) => {
    const u = String(url);
    if (u === "/api/activity") {
      calls.push(u);
      const r = responses[Math.min(call, responses.length - 1)];
      call++;
      if (r === "fail") return { ok: false, status: 500, json: async () => ({}) };
      const body = Array.isArray(r) ? { operations: r } : { operations: r.ops, now: r.now };
      return { ok: true, status: 200, json: async () => body };
    }
    return { ok: true, status: 200, json: async () => ({}), text: async () => "" };
  };
  return { fetchImpl, calls };
}

// --------------------------------------------------------------------------- //
//  pollActivity() / renderActivityPill()                                     //
// --------------------------------------------------------------------------- //

test("pollActivity: a single running operation shows its label and pct in the pill", async () => {
  const { fetchImpl } = makeActivityFetch([
    [{ id: "j1", kind: "pull", label: "Model pull qwen2.5", status: "running", pct: 42 }],
  ]);
  const { window: win } = loadApp({ fetchImpl });
  await win.pollActivity();

  const pill = win.document.getElementById("activity-pill");
  assert.notEqual(pill.style.display, "none");
  assert.match(pill.textContent, /^Download qwen2\.5 42%$/);
  assert.match(pill.textContent, /42%/);
});

test("pollActivity: multiple running operations collapse to 'N running'", async () => {
  const { fetchImpl } = makeActivityFetch([
    [{ id: "j1", kind: "pull", status: "running" },
     { id: "j2", kind: "imagine", status: "running" }],
  ]);
  const { window: win } = loadApp({ fetchImpl });
  await win.pollActivity();

  const pill = win.document.getElementById("activity-pill");
  assert.match(pill.textContent, /2 running/);
});

test("pollActivity: no running operations hides the pill (done/failed/cancelled do not count)", async () => {
  const { fetchImpl } = makeActivityFetch([
    [{ id: "j1", kind: "pull", status: "done" }, { id: "j2", kind: "imagine", status: "failed" }],
  ]);
  const { window: win } = loadApp({ fetchImpl });
  await win.pollActivity();

  const pill = win.document.getElementById("activity-pill");
  assert.equal(pill.style.display, "none");
});

test("pollActivity: an unreadable state (R1) keeps the pill's last known rendering, never fabricates 'nothing running'", async () => {
  // Boot's own startHwStats() -> pollActivity() consumes responses[0]; the
  // explicit call below is the next poll tick.
  const { fetchImpl } = makeActivityFetch([
    [{ id: "j1", kind: "pull", label: "Model pull org/m", status: "running", pct: 10 }],
    "fail",
  ]);
  const { window: win } = loadApp({ fetchImpl });
  await tick(); await tick(); await tick();
  const pill = win.document.getElementById("activity-pill");
  assert.notEqual(pill.style.display, "none", "precondition: pill visible after boot's own read");
  const textBefore = pill.textContent;

  await win.pollActivity();   // the next poll tick, which fails
  assert.notEqual(pill.style.display, "none",
    "a failed read must not hide the pill - that would falsely claim nothing is running");
  assert.equal(pill.textContent, textBefore, "the stale-but-known reading is kept verbatim");
});

// --------------------------------------------------------------------------- //
//  refreshModels() and the status pill                                       //
// --------------------------------------------------------------------------- //

function makeModelsFetch() {
  return async (url) => {
    if (String(url) === "/api/models?type=llm") {
      return { ok: true, status: 200, json: async () => ({ models: [], active: "some-model" }) };
    }
    return { ok: true, status: 200, json: async () => ({}), text: async () => "" };
  };
}

test("refreshModels: does not clobber a deliberately-set busy status pill", async () => {
  const { window: win } = loadApp({ fetchImpl: makeModelsFetch() });
  win.setStatus("busy", "loading something…");
  await win.refreshModels();

  assert.equal(win.document.getElementById("status-text").className, "job-state st-running",
    "the 30s poll must not overwrite an in-flight busy state");
  assert.equal(win.document.getElementById("status-text").textContent, "loading something…");
});

test("refreshModels: still sets 'ok' normally when nothing is busy (unchanged behavior)", async () => {
  const { window: win } = loadApp({ fetchImpl: makeModelsFetch() });
  await win.refreshModels();

  assert.equal(win.document.getElementById("status-text").className, "job-state st-ok");
  assert.equal(win.document.getElementById("status-text").textContent, "some-model");
});

// --------------------------------------------------------------------------- //
//  reattachActivity() - boot-time                                             //
// --------------------------------------------------------------------------- //

// None of these tests call reattachActivity() explicitly: init.js's boot
// sequence calls it once. streamJob must be stubbed via runScript before that
// pending call reaches its await point.

test("reattachActivity: a running operation is reattached via streamJob and toasted once", async () => {
  const { fetchImpl } = makeActivityFetch([
    [{ id: "j1", kind: "pull", label: "Model pull qwen2.5", status: "running" }],
  ]);
  const { window: win } = loadAppWithPages({ fetchImpl });
  runScript(win, `
    window.__streamJobCalls = [];
    streamJob = async (id, onLine, onProgress) => {
      window.__streamJobCalls.push(id);
      return new Promise(() => {});   // stay "running" - do not resolve in this test
    };
  `);
  await tick(); await tick(); await tick();

  assert.deepEqual(Array.from(win.__streamJobCalls), ["j1"], "streamJob was called once, for the running job's id");
  const toastEl = win.document.getElementById("toast");
  assert.match(toastEl.textContent, /Still running: Download qwen2\.5/);
});

test("reattachActivity: no running operations reattaches nothing and does not toast", async () => {
  const { fetchImpl } = makeActivityFetch([
    [{ id: "j1", kind: "pull", status: "done" }],
  ]);
  const { window: win } = loadAppWithPages({ fetchImpl });
  runScript(win, `
    window.__streamJobCalls = [];
    streamJob = async (id) => { window.__streamJobCalls.push(id); return { status: "done" }; };
  `);
  await tick(); await tick(); await tick();

  assert.deepEqual(Array.from(win.__streamJobCalls), []);
  const toastEl = win.document.getElementById("toast");
  assert.equal(toastEl.textContent, "", "no toast when nothing needed reattaching");
});

test("reattachActivity: multiple running operations reattach each and toast a summary count", async () => {
  const { fetchImpl } = makeActivityFetch([
    [{ id: "j1", kind: "pull", status: "running" }, { id: "j2", kind: "imagine", status: "running" }],
  ]);
  const { window: win } = loadAppWithPages({ fetchImpl });
  runScript(win, `
    window.__streamJobCalls = [];
    streamJob = async (id) => { window.__streamJobCalls.push(id); return new Promise(() => {}); };
  `);
  await tick(); await tick(); await tick();

  assert.deepEqual(Array.from(win.__streamJobCalls).sort(), ["j1", "j2"]);
  const toastEl = win.document.getElementById("toast");
  assert.match(toastEl.textContent, /2 tasks are still running/);
});

test("reattachActivity: a streamJob line is collected into the details modal's log", async () => {
  const { fetchImpl } = makeActivityFetch([
    [{ id: "j1", kind: "pull", label: "Model pull org/m", status: "running" }],
  ]);
  const { window: win } = loadAppWithPages({ fetchImpl });
  runScript(win, `
    streamJob = async (id, onLine) => {
      onLine("downloading 10%");
      onLine("downloading 50%");
      return new Promise(() => {});
    };
  `);
  await tick(); await tick(); await tick();

  win.showActivityDetails();
  const modalBody = win.document.getElementById("modal-body");
  assert.match(modalBody.textContent, /downloading 10%/);
  assert.match(modalBody.textContent, /downloading 50%/);
});

test("reattachActivity: a reattach that ends 'disconnected' does not overwrite the last known status", async () => {
  const { fetchImpl } = makeActivityFetch([
    [{ id: "j1", kind: "pull", label: "Model pull org/m", status: "running" }],
  ]);
  const { window: win } = loadAppWithPages({ fetchImpl });
  runScript(win, `
    streamJob = async () => ({ status: "disconnected" });
  `);
  await tick(); await tick(); await tick();

  win.showActivityDetails();
  const modalBody = win.document.getElementById("modal-body");
  assert.match(modalBody.textContent, /running/,
    "a client-only 'disconnected' outcome must not overwrite the server's last known 'running' status");
  assert.doesNotMatch(modalBody.textContent, /disconnected/);
});

// --------------------------------------------------------------------------- //
//  /api/activity contract: the "now" field and the tri-state read            //
//  (never asked / confirmed empty / read failed)                             //
// --------------------------------------------------------------------------- //

test("showActivityDetails: before any read has succeeded, shows 'Checking…' - never 'Nothing running.' (R1)", async () => {
  // Every read fails, so _activityKnown stays false.
  const { fetchImpl } = makeActivityFetch(["fail"]);
  const { window: win } = loadAppWithPages({ fetchImpl });
  await tick(); await tick(); await tick();

  win.showActivityDetails();
  const modalBody = win.document.getElementById("modal-body");
  assert.match(modalBody.textContent, /Checking/);
  assert.doesNotMatch(modalBody.textContent, /Nothing running/,
    "a question that was never successfully asked must not be rendered as a confirmed 'no'");
});

test("showActivityDetails: a confirmed empty read shows 'Nothing running.' (a real, not a fabricated, answer)", async () => {
  const { fetchImpl } = makeActivityFetch([{ ops: [], now: 1000 }]);
  const { window: win } = loadAppWithPages({ fetchImpl });
  await tick(); await tick(); await tick();

  win.showActivityDetails();
  const modalBody = win.document.getElementById("modal-body");
  assert.match(modalBody.textContent, /Nothing running/);
});

test("showActivityDetails: renders a running operation's age from the SERVER's clock (now - created_at), not the browser's own", async () => {
  // now=1000, created_at=880 -> 120s ago -> fmtDuration(120) == "2m 00s".
  const { fetchImpl } = makeActivityFetch([
    { ops: [{ id: "j1", kind: "pull", label: "Model pull org/m", status: "running", created_at: 880 }], now: 1000 },
  ]);
  const { window: win } = loadAppWithPages({ fetchImpl });
  await tick(); await tick(); await tick();

  win.showActivityDetails();
  const modalBody = win.document.getElementById("modal-body");
  assert.match(modalBody.textContent, /2m 00s/);
  assert.doesNotMatch(modalBody.textContent, /runningrunning/,
    "the age must not repeat the word the adjacent status pill already shows");
});

test("showActivityDetails: how long ago work ended is said in seconds, minutes or hours", async () => {
  const ages = [20, 59, 60, 300, 800, 3599, 3600, 7300];
  const { fetchImpl } = makeActivityFetch([{ now: 10000, ops: ages.map((age, i) => (
    { id: `j${i}`, kind: "pull", status: "done", created_at: 100, finished_at: 10000 - age })) }]);
  const { window: win } = loadApp({ fetchImpl });
  await win.pollActivity();
  win.showActivityDetails();
  const shown = [...win.document.querySelectorAll("#modal-body .job-head > .sub")].map((n) => n.textContent);
  assert.deepEqual(shown, ["20 s ago", "59 s ago", "1 min ago", "5 min ago", "13 min ago", "59 min ago",
    "1 h ago", "2 h ago"]);
});

test("showActivityDetails: a finished operation's age reads '<duration> ago', not 'running <duration>'", async () => {
  const { fetchImpl } = makeActivityFetch([
    { ops: [{ id: "j1", kind: "pull", label: "Model pull org/m", status: "done", created_at: 940 }], now: 1000 },
  ]);
  const { window: win } = loadAppWithPages({ fetchImpl });
  await tick(); await tick(); await tick();

  win.showActivityDetails();
  const modalBody = win.document.getElementById("modal-body");
  assert.match(modalBody.textContent, /1 min ago/);
  assert.doesNotMatch(modalBody.textContent, /running 1m 00s/);
});

test("showActivityDetails: a finished operation's age is computed from finished_at, not created_at (#1078 post-merge review)", async () => {
  // now=1000, created_at=940, finished_at=990 -> "10 s ago".
  const { fetchImpl } = makeActivityFetch([
    { ops: [{ id: "j1", kind: "pull", label: "Model pull org/m", status: "done",
              created_at: 940, finished_at: 990 }], now: 1000 },
  ]);
  const { window: win } = loadAppWithPages({ fetchImpl });
  await tick(); await tick(); await tick();

  win.showActivityDetails();
  const modalBody = win.document.getElementById("modal-body");
  assert.match(modalBody.textContent, /10 s ago/);
  assert.doesNotMatch(modalBody.textContent, /1 min ago/,
    "must use finished_at's age, not created_at's, once finished_at is present");
});

test("showActivityDetails: a finished operation with no finished_at falls back to created_at's age", async () => {
  // The fixture omits finished_at entirely.
  const { fetchImpl } = makeActivityFetch([
    { ops: [{ id: "j1", kind: "pull", label: "Model pull org/m", status: "done", created_at: 940 }], now: 1000 },
  ]);
  const { window: win } = loadAppWithPages({ fetchImpl });
  await tick(); await tick(); await tick();

  win.showActivityDetails();
  const modalBody = win.document.getElementById("modal-body");
  assert.match(modalBody.textContent, /1 min ago/);
});

// --------------------------------------------------------------------------- //
//  The details modal re-renders on each poll                                  //
// --------------------------------------------------------------------------- //

test("showActivityDetails: an open modal re-renders on the next poll, not a frozen snapshot", async () => {
  // State-driven rather than call-indexed: boot fires two independent
  // /api/activity reads of its own. Every call succeeds; pct is 10 until
  // `advanced` flips to true.
  let advanced = false;
  const fetchImpl = async (url) => {
    if (String(url) !== "/api/activity")
      return { ok: true, status: 200, json: async () => ({}), text: async () => "" };
    return {
      ok: true, status: 200,
      json: async () => ({ operations: [
        { id: "j1", kind: "pull", label: "Model pull org/m", status: "running", pct: advanced ? 55 : 10 },
      ] }),
    };
  };
  const { window: win } = loadApp({ fetchImpl });
  await tick(); await tick(); await tick();   // let boot's own automatic reads resolve
  win.showActivityDetails();
  const modalBody = win.document.getElementById("modal-body");
  // pct renders as a bar width in the modal, not as "N%" text.
  const barWidth = () => modalBody.querySelector(".dl-fill").style.width;
  assert.equal(barWidth(), "10%", "precondition: modal shows the current (pre-advance) read");

  advanced = true;
  await win.pollActivity();   // the next poll tick, modal still open
  assert.equal(barWidth(), "55%",
    "the open modal must reflect the latest poll, not what was open at open time");
});

test("showActivityDetails: a DIFFERENT open modal is never overwritten by an activity poll", async () => {
  const { fetchImpl } = makeActivityFetch([
    [{ id: "j1", kind: "pull", label: "Model pull org/m", status: "running", pct: 10 }],
    [{ id: "j1", kind: "pull", label: "Model pull org/m", status: "running", pct: 90 }],
  ]);
  const { window: win } = loadApp({ fetchImpl });
  await win.pollActivity();
  win.openModal("Something else", (body) => { body.textContent = "unrelated content"; });

  await win.pollActivity();
  const modalBody = win.document.getElementById("modal-body");
  assert.equal(modalBody.textContent, "unrelated content",
    "a modal the activity feature does not own must never be rewritten out from under it");
});

test("showActivityDetails: a CLOSED activity modal is not silently reopened by a later poll", async () => {
  const { fetchImpl } = makeActivityFetch([
    [{ id: "j1", kind: "pull", label: "Model pull org/m", status: "running", pct: 10 }],
    [{ id: "j1", kind: "pull", label: "Model pull org/m", status: "running", pct: 90 }],
  ]);
  const { window: win } = loadApp({ fetchImpl });
  await win.pollActivity();
  win.showActivityDetails();
  win.document.getElementById("modal").style.display = "none";   // user closed it

  await win.pollActivity();
  assert.equal(win.document.getElementById("modal").style.display, "none",
    "a background poll must never reopen a modal the user closed");
});

// --------------------------------------------------------------------------- //
//  Repeated failed reads                                                      //
// --------------------------------------------------------------------------- //

test("renderActivityPill: a single failed poll does not flap the pill (routine at a 2.5s tick)", async () => {
  const { fetchImpl } = makeActivityFetch([
    [{ id: "j1", kind: "pull", label: "Model pull org/m", status: "running", pct: 10 }],
    "fail",
  ]);
  const { window: win } = loadApp({ fetchImpl });
  await tick(); await tick(); await tick();   // boot's own auto pollActivity() consumes index0
  await win.pollActivity();   // index1 (the array's last entry repeats): one failure

  const pill = win.document.getElementById("activity-pill");
  assert.match(pill.textContent, /Download org\/m/);
  assert.doesNotMatch(pill.textContent, /unknown/i, "one dropped poll must not yet claim the state is unknown");
});

test("renderActivityPill: reads failing 3 times in a row marks a running op's pill as unknown", async () => {
  const { fetchImpl } = makeActivityFetch([
    [{ id: "j1", kind: "pull", label: "Model pull org/m", status: "running", pct: 10 }],
    "fail", "fail", "fail",
  ]);
  const { window: win } = loadApp({ fetchImpl });
  await tick(); await tick(); await tick();   // boot's own auto pollActivity() consumes index0
  await win.pollActivity();   // index1 (fail 1)
  await win.pollActivity();   // index2 (fail 2)
  await win.pollActivity();   // index3 (fail 3 -> stale)

  const pill = win.document.getElementById("activity-pill");
  assert.notEqual(pill.style.display, "none", "must not hide - that would falsely claim nothing running");
  assert.match(pill.textContent, /status unknown/i);
  assert.match(pill.className, /st-unknown/);
});

test("renderActivityPill: reads failing 3 times in a row surfaces 'status unknown' even with nothing previously running", async () => {
  const { fetchImpl } = makeActivityFetch([
    { ops: [], now: 1000 },
    "fail", "fail", "fail",
  ]);
  const { window: win } = loadApp({ fetchImpl });
  await tick(); await tick(); await tick();   // boot's own auto pollActivity() consumes index0
  const pill = win.document.getElementById("activity-pill");
  assert.equal(pill.style.display, "none", "precondition: a confirmed-empty read hides the pill as usual");

  await win.pollActivity();   // index1 (fail 1)
  await win.pollActivity();   // index2 (fail 2)
  await win.pollActivity();   // index3 (fail 3 -> stale)
  assert.notEqual(pill.style.display, "none",
    "once a known 'nothing running' has gone stale, hiding it silently repeats the fabrication R1 forbids");
  assert.match(pill.textContent, /status unknown/i);
});

test("renderActivityPill: a successful read after failures immediately clears the unknown state", async () => {
  // State-driven: only the first call succeeds, establishing known state.
  // Every call after that fails until `recovered` flips.
  let firstCallDone = false;
  let recovered = false;
  const fetchImpl = async (url) => {
    if (String(url) !== "/api/activity")
      return { ok: true, status: 200, json: async () => ({}), text: async () => "" };
    if (!firstCallDone || recovered) {
      firstCallDone = true;
      return {
        ok: true, status: 200,
        json: async () => ({ operations: [
          { id: "j1", kind: "pull", label: "Model pull org/m", status: "running", pct: recovered ? 77 : 10 },
        ] }),
      };
    }
    return { ok: false, status: 500, json: async () => ({}) };
  };
  const { window: win } = loadApp({ fetchImpl });
  await tick(); await tick(); await tick();   // boot's first read succeeds, its second (and on) fail
  const pill = win.document.getElementById("activity-pill");

  await win.pollActivity();
  await win.pollActivity();
  await win.pollActivity();   // several more failed polls - well past the 3-in-a-row threshold
  assert.match(pill.className, /st-unknown/, "marked unknown after enough consecutive failures");

  recovered = true;
  await win.pollActivity();
  assert.doesNotMatch(pill.className, /st-unknown/);
  assert.match(pill.textContent, /77%/);
  assert.doesNotMatch(pill.textContent, /unknown/i);
});

test("showActivityDetails: the modal notes staleness once reads have failed 3 times in a row", async () => {
  const { fetchImpl } = makeActivityFetch([
    [{ id: "j1", kind: "pull", label: "Model pull org/m", status: "running", pct: 10 }],
    "fail", "fail", "fail",
  ]);
  const { window: win } = loadApp({ fetchImpl });
  await tick(); await tick(); await tick();   // boot's own auto pollActivity() consumes index0
  win.showActivityDetails();
  await win.pollActivity();   // index1 (fail 1)
  await win.pollActivity();   // index2 (fail 2)
  await win.pollActivity();   // index3 (fail 3 -> stale)

  const modalBody = win.document.getElementById("modal-body");
  assert.match(modalBody.textContent, /[Cc]ould not reach the server/);
  assert.match(modalBody.textContent, /Download org\/m/, "the last known op list is still shown below the notice");
});

const shownNames = async (ops, language = "en") => {
  const { fetchImpl } = makeActivityFetch([ops.map((op, i) => ({ id: `j${i}`, status: "done", ...op }))]);
  const { window: win } = loadAppWithPages({ fetchImpl: async (url, opts) => String(url).includes("/i18n/de.json")
    ? { ok: true, status: 200, json: async () => DE } : fetchImpl(url, opts) });
  if (language !== "en") {
    runScript(win, `window.__p = applyLanguage(${JSON.stringify(language)});`);
    await win.__p;
  }
  await tick(); await tick(); await tick();
  win.showActivityDetails();
  return [...win.document.querySelectorAll("#modal-body .job-name")].map((n) => n.textContent);
};

test("every kind and label of work the server starts has a name on the page", async () => {
  const starts = serverSources().flatMap((py) => [...py.matchAll(
    /\b(?:start_fn|start_cli|_start_view_job)\(((?:[^()]|\((?:[^()]|\([^()]*\))*\))*)\)/g)].map(([, args]) => args));
  const kinds = [...new Set(starts.filter((args) => !/label/.test(args))
    .flatMap((args) => /^\s*"([a-z][a-z-]+)"/.exec(args)?.[1] ?? []))];
  const labels = [...new Set(starts.flatMap((args) =>
    [...args.replace(/^\s*"[^"]*"/, "").replace(/f"[^"]*"/g, "").replace(/\[[^\]]*\]|result_path=[^,]*/g, "")
      .matchAll(/"([A-Za-z][\w.]* [^"]+)"/g)].map(([, label]) => label)))]
    .filter((label) => !/^(?:watching |browser ready)/.test(label));
  assert.ok(kinds.length > 10 && labels.length > 8, JSON.stringify([kinds, labels]));
  const names = await shownNames([...kinds.map((kind) => ({ kind })), ...labels.map((label) => ({ kind: "x", label }))],
    "de");
  assert.deepEqual([...kinds, ...labels].filter((server, i) => names[i] === server), [],
    "add them to _WORK or _WORK_LABELS in models-sidebar.js");
});

test("each thing the activity window lists has the name of what it is", async () => {
  const cases = [
    [{ kind: "pull", label: "Model pull org/some model" }, "Download org/some model"],
    [{ kind: "pull", label: "Register D:/models/a.gguf" }, "Add D:/models/a.gguf"],
    [{ kind: "model-convert", label: "Convert a" }, "Convert a"],
    [{ kind: "speak", label: "Speak with Kokoro" }, "Read aloud with Kokoro"],
    [{ kind: "comfy-update", label: "ComfyUI update" }, "Update ComfyUI"],
    [{ kind: "runtime-update", label: "llama.cpp runtime update" }, "Update llama.cpp"],
    [{ kind: "runtime-update", label: "llama.cpp runtime setup" }, "Install llama.cpp"],
    [{ kind: "model-scan" }, "Look for ComfyUI models"],
    [{ kind: "model-scan", label: "Model scan" }, "Check the models"],
    [{ kind: "browser", label: "Agent browser view" }, "View of the coder's browser"],
    [{ kind: "scheduled-job", label: "Register the letters" }, "Register the letters"],
    [{ kind: "scheduled-job", label: "Model scan" }, "Model scan"],
    [{ kind: "something-new", label: "Something new" }, "Something new"],
    [{ kind: "imagine", label: "A private ComfyUI job was cut off (id 7)" }, "A private ComfyUI job was cut off (id 7)"],
    [{}, "Task"],
  ];
  assert.deepEqual(await shownNames(cases.map(([op]) => op)), cases.map(([, name]) => name));
});

test("a running operation in the phase 'queued' is shown as queued, in the pill and the list", async () => {
  const { fetchImpl } = makeActivityFetch([
    [{ id: "j1", kind: "imagine", status: "running", phase: "queued" }],
  ]);
  const { window: win } = loadAppWithPages({ fetchImpl });
  await tick(); await tick(); await tick();

  assert.match(win.document.getElementById("activity-pill").textContent, /Generate an image - queued/);
  win.showActivityDetails();
  const state = win.document.querySelector("#modal-body .job-state");
  assert.equal(state.textContent, "queued");
});

test("a running operation past the queue is shown as running", async () => {
  const { fetchImpl } = makeActivityFetch([
    [{ id: "j1", kind: "imagine", status: "running", phase: "running", pct: 30 }],
  ]);
  const { window: win } = loadAppWithPages({ fetchImpl });
  await tick(); await tick(); await tick();

  assert.match(win.document.getElementById("activity-pill").textContent, /Generate an image 30%/);
  win.showActivityDetails();
  assert.equal(win.document.querySelector("#modal-body .job-state").textContent, "running");
});

test("pollActivity: a queued operation beside a running one is counted as queued, not running", async () => {
  const { fetchImpl } = makeActivityFetch([
    [{ id: "j1", kind: "pull", status: "running" },
     { id: "j2", kind: "imagine", status: "running", phase: "queued" }],
  ]);
  const { window: win } = loadApp({ fetchImpl });
  await win.pollActivity();

  const text = win.document.getElementById("activity-pill").textContent;
  assert.equal(text, "1 running, 1 queued");
});

test("pollActivity: only queued operations read as queued, never as running", async () => {
  const { fetchImpl } = makeActivityFetch([
    [{ id: "j1", kind: "imagine", status: "running", phase: "queued" },
     { id: "j2", kind: "imagine", status: "running", phase: "queued" }],
  ]);
  const { window: win } = loadApp({ fetchImpl });
  await win.pollActivity();

  const text = win.document.getElementById("activity-pill").textContent;
  assert.equal(text, "2 queued");
});

// --------------------------------------------------------------------------- //
//  server stall records (the "stalls" list of /api/activity)                 //
// --------------------------------------------------------------------------- //

function makeStallFetch(first) {
  const state = { body: first };
  const fetchImpl = async (url) => {
    if (String(url) === "/api/activity") {
      const b = state.body;
      return { ok: true, status: 200, json: async () => b };
    }
    return { ok: true, status: 200, json: async () => ({}), text: async () => "" };
  };
  return { fetchImpl, state };
}

const STALL = { id: "1-2-7", at: 1000, seconds: 74, kind: "gil", ongoing: false,
  where: "json/encoder.py:258 in iterencode, called from localm/rag/_store/files.py:320 in _write_files",
  frames: ["json/encoder.py:258 in iterencode", "localm/rag/_store/files.py:320 in _write_files"] };

test("stalls: a new stall is toasted once, shows the pill, and is listed in the details", async () => {
  const { fetchImpl, state } = makeStallFetch({ operations: [], now: 1050, stalls: [] });
  const { window: win } = loadApp({ fetchImpl });
  await tick(); await tick(); await tick();
  await win.pollActivity();
  const toastEl = win.document.getElementById("toast");
  const pill = win.document.getElementById("activity-pill");
  assert.doesNotMatch(toastEl.textContent, /frozen/);
  assert.equal(pill.style.display, "none");

  state.body = { operations: [], now: 1080, stalls: [STALL] };
  await win.pollActivity();
  assert.match(toastEl.textContent, /^Server frozen for 74 s: json\/encoder\.py:258 .* was busy calculating, so nothing else could run$/);
  assert.notEqual(pill.style.display, "none");
  assert.match(pill.textContent, /Server was frozen/);

  toastEl.textContent = "";
  await win.pollActivity();
  assert.equal(toastEl.textContent, "");

  win.showActivityDetails();
  const body = win.document.getElementById("modal-body").textContent;
  assert.match(body, /Recent server stalls/);
  assert.match(body, /localm\/rag\/_store\/files\.py:320 in _write_files/);
  assert.equal(pill.style.display, "none");
});

test("stalls: a stall from a restarted server with a different id is toasted again", async () => {
  const { fetchImpl, state } = makeStallFetch({ operations: [], now: 1080, stalls: [STALL] });
  const { window: win } = loadApp({ fetchImpl });
  await tick(); await tick(); await tick();
  await win.pollActivity();
  const toastEl = win.document.getElementById("toast");
  toastEl.textContent = "";
  state.body = { operations: [], now: 5000,
    stalls: [{ ...STALL, id: "9-9-7", at: 4900, seconds: 12 }] };
  await win.pollActivity();
  assert.match(toastEl.textContent, /Server frozen for 12 s:/);
});

test("stalls: a stall that ended long before the first read is listed but not toasted", async () => {
  const { fetchImpl } = makeStallFetch({ operations: [], now: 1000 + 74 + 3600, stalls: [STALL] });
  const { window: win } = loadApp({ fetchImpl });
  await tick(); await tick(); await tick();
  await win.pollActivity();
  assert.doesNotMatch(win.document.getElementById("toast").textContent, /frozen/);
  assert.equal(win.document.getElementById("activity-pill").style.display, "none");
  win.showActivityDetails();
  assert.match(win.document.getElementById("modal-body").textContent, /Server frozen for 74 s:/);
});

for (const [kind, cause, text] of [
  ["gil", "thread-cpu", "Server frozen for 12 s: BRIEF was busy calculating, so nothing else could run"],
  ["gil", "blocked-native", "Server frozen for 12 s: BRIEF held up everything else, inside a code library"],
  ["gil", "unproven-thread", "Server frozen for 12 s: most likely BRIEF held up everything else"],
  ["gil", "unseen", "Server frozen for 12 s: what held it up could not be seen"],
  ["system", "not-scheduled", "Server frozen for 12 s: the computer did not let LocaLM run (WHERE)"],
  ["system", "python-idle", "Server frozen for 12 s: none of LocaLM's own code ran during that time (WHERE)"],
]) {
  test(`stalls: the notice of a ${cause} stall says what was read and no more`, async () => {
    const { fetchImpl, state } = makeStallFetch({ operations: [], now: 1000, stalls: [] });
    const { window: win } = loadApp({ fetchImpl });
    await tick(); await tick(); await tick();
    await win.pollActivity();
    state.body = { operations: [], now: 1030, stalls: [
      { ...STALL, seconds: 12, kind, cause, where: "WHERE", brief: "BRIEF" }] };
    await win.pollActivity();
    assert.equal(win.document.getElementById("toast").textContent, text);
  });
}

test("stalls: an ongoing stall is not toasted until it has ended", async () => {
  const { fetchImpl, state } = makeStallFetch({ operations: [], now: 1000, stalls: [] });
  const { window: win } = loadApp({ fetchImpl });
  await tick(); await tick(); await tick();
  await win.pollActivity();
  const toastEl = win.document.getElementById("toast");
  state.body = { operations: [], now: 1050, stalls: [{ ...STALL, kind: "loop", ongoing: true }] };
  await win.pollActivity();
  assert.doesNotMatch(toastEl.textContent, /frozen/);
  state.body = { operations: [], now: 1090, stalls: [{ ...STALL, kind: "loop", ongoing: false }] };
  await win.pollActivity();
  assert.match(toastEl.textContent, /json\/encoder\.py:258 .* kept it from answering requests/);
});

test("notes: a row that is a note to its reader is toasted once, said to be shown, and listed", async () => {
  const { fetchImpl, state } = makeStallFetch({ operations: [], now: 1000, stalls: [] });
  const posted = [];
  const { window: win } = loadApp({ fetchImpl: (url, init) => {
    if (init?.method === "POST" && String(url).includes("/api/jobs/")) posted.push(String(url));
    return fetchImpl(url, init);
  } });
  await tick(); await tick(); await tick();
  const toastEl = win.document.getElementById("toast");
  state.body = { now: 1001, stalls: [], operations: [
    { id: "n1", kind: "imagine", status: "interrupted", label: "A private job was cut off.", note: true },
    { id: "n2", kind: "imagine", status: "interrupted", label: "An ordinary row." }] };
  await win.pollActivity();
  assert.match(toastEl.textContent, /A private job was cut off\./);
  assert.doesNotMatch(toastEl.textContent, /ordinary/);
  toastEl.textContent = "";
  await win.pollActivity();
  assert.equal(toastEl.textContent, "");
  assert.deepEqual(posted, ["/api/jobs/n1/cancel"]);
  win.showActivityDetails();
  assert.match(win.document.getElementById("modal-body").textContent, /A private job was cut off\./);
});
