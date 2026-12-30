// SPDX-License-Identifier: AGPL-3.0-or-later
// streamJob (app/helpers.js) used to report a job as FAILED whenever its SSE
// connection ended without an "end" frame - a transport-level disconnect
// rendered as an application-level outcome. Verified live 2026-08-05:
// aborting a real GET /api/jobs/{id}/events connection ~5ms after opening it
// (a real model-pull job, a real server) produced exactly this - the reader
// either threw (AbortError) or resolved {done:true} with no "end" event -
// while the job went on to finish successfully several seconds later.
// models.js's pull handler then painted a red "failed" bar and toasted
// "Pull failed", though the pull was running fine.
//
// The fix reconnects (matching coder.js's streamSession: 1500ms backoff,
// retry until the operation is confirmed over) and only ever returns
// {status:"disconnected"} - never "failed" - when it genuinely gives up or
// the job is confirmed gone (404). "failed" stays reserved for the job's own
// end event saying so.
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, runScript } from "./harness.mjs";

// Builds a fetchImpl that, on each successive call to GET
// /api/jobs/<id>/events, plays back the next scenario in `attempts`:
//   { events: [...] }              - deliver these frames, then a clean EOF
//                                     (done:true) with no "end" frame - the
//                                     "resolved without an exception" drop shape.
//   { events: [...], thenThrow: true } - deliver these frames, then throw -
//                                     the "AbortError / network TypeError" drop
//                                     shape (the one reproduced live).
//   { notFound: true }             - a 404: the job is confirmed gone.
//   { renumbered: true, ... }       - a job rebuilt after a restart: ?after= is
//                                     ignored, as the server ignores it for one.
// Like the server, a call with ?after=N sends only events numbered above N.
// The LAST scenario in the array repeats for any call beyond its length.
function makeReconnectableFetch(attempts) {
  let call = 0;
  const calls = [];
  const fetchImpl = async (url) => {
    const u = String(url);
    if (!/\/api\/jobs\/[^/]+\/events(\?|$)/.test(u)) {
      return { ok: true, status: 200, json: async () => ({}) };
    }
    calls.push(u);   // only job-events calls - the harness's own app-init
                      // fetches (models, config, coder sessions, ...) must
                      // not count toward "did streamJob reconnect".
    const scenario = attempts[Math.min(call, attempts.length - 1)];
    call++;
    if (scenario.notFound) {
      return { ok: false, status: 404, statusText: "Not Found" };
    }
    const after = Number((/[?&]after=(\d+)/.exec(u) || [])[1] || 0);
    const frames = (scenario.events || [])
      .filter((ev) => scenario.renumbered || !Number.isInteger(ev.seq) || ev.seq > after)
      .map((ev) => `data: ${JSON.stringify(ev)}\n\n`);
    let idx = 0;
    const enc = new TextEncoder();
    return {
      ok: true,
      status: 200,
      body: {
        getReader() {
          return {
            async read() {
              if (idx < frames.length) {
                const chunk = enc.encode(frames[idx]);
                idx++;
                return { done: false, value: chunk };
              }
              if (scenario.thenThrow) {
                const e = new Error("simulated network drop");
                e.name = "TypeError";
                throw e;
              }
              return { done: true, value: undefined };
            },
            async cancel() {},
          };
        },
      },
    };
  };
  return { fetchImpl, calls };
}

// Speed up the reconnect loop for tests: real production tuning (1500ms x 20
// attempts) would make every test here take tens of seconds for no reason.
function speedUpReconnect(win, { delayMs = 2, maxAttempts } = {}) {
  runScript(win, `JOB_RECONNECT_DELAY_MS = ${delayMs};`);
  if (maxAttempts != null) runScript(win, `JOB_RECONNECT_MAX_ATTEMPTS = ${maxAttempts};`);
}

test("a stream that drops (thrown exception) before 'end' reconnects and returns the job's real outcome, not a false failure", async () => {
  const { fetchImpl, calls } = makeReconnectableFetch([
    { events: [{ type: "line", text: "starting", seq: 1 }], thenThrow: true },
    { events: [{ type: "line", text: "starting", seq: 1 },
               { type: "line", text: "still going", seq: 2 },
               { type: "end", status: "done", returncode: 0, seq: 3 }] },
  ]);
  const { window: win } = loadApp({ fetchImpl, shellToken: "tok" });
  speedUpReconnect(win);

  const lines = [];
  runScript(win, "window.__result = null;");
  win.streamJob("job1", (line) => lines.push(line)).then((r) => { win.__result = r; });

  const deadline = Date.now() + 15000;
  while (win.__result === null && Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 5));
  }

  assert.ok(win.__result, "streamJob must eventually resolve");
  assert.equal(win.__result.status, "done", "resolves with the job's REAL end status, not a false failure");
  assert.notEqual(win.__result.status, "failed", "a transient disconnect must never be reported as a job failure");
  assert.ok(calls.length >= 2, "a reconnect attempt must have happened (fetch called more than once)");
  assert.deepEqual(lines, ["starting", "still going"],
    "each real line is delivered exactly once - the replayed 'starting' line on reconnect must not be double-printed");
});

test("a stream that drops (clean EOF, no exception) before 'end' also reconnects rather than reporting {status:'failed'}", async () => {
  // The OTHER shape of the same defect: readSSE's loop just breaks when
  // reader.read() resolves {done:true} with nothing pending - the exact
  // helpers.js:461 fallback this unit fixes.
  const { fetchImpl, calls } = makeReconnectableFetch([
    { events: [{ type: "progress", phase: "download", downloaded: 0, total: 100, pct: 0 }] },
    { events: [{ type: "progress", phase: "download", downloaded: 0, total: 100, pct: 0 },
               { type: "end", status: "done", returncode: 0 }] },
  ]);
  const { window: win } = loadApp({ fetchImpl, shellToken: "tok" });
  speedUpReconnect(win);

  runScript(win, "window.__result = null;");
  win.streamJob("job2", null, null).then((r) => { win.__result = r; });

  const deadline = Date.now() + 15000;
  while (win.__result === null && Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 5));
  }

  assert.ok(win.__result);
  assert.equal(win.__result.status, "done");
  assert.ok(calls.length >= 2, "a reconnect attempt must have happened");
});

test("a genuinely failed job still reports status 'failed' - the fix must not mask a real failure", async () => {
  const { fetchImpl } = makeReconnectableFetch([
    { events: [{ type: "line", text: "trying" },
               { type: "end", status: "failed", returncode: 1 }] },
  ]);
  const { window: win } = loadApp({ fetchImpl, shellToken: "tok" });
  speedUpReconnect(win);

  runScript(win, "window.__result = null;");
  win.streamJob("job3", null, null).then((r) => { win.__result = r; });

  const deadline = Date.now() + 15000;
  while (win.__result === null && Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 5));
  }

  assert.ok(win.__result);
  assert.equal(win.__result.status, "failed", "a real job failure must still surface as failed");
  assert.equal(win.__result.returncode, 1);
});

test("a job confirmed gone (404) returns 'disconnected' immediately, without exhausting the retry budget", async () => {
  const { fetchImpl, calls } = makeReconnectableFetch([{ notFound: true }]);
  const { window: win } = loadApp({ fetchImpl, shellToken: "tok" });
  // Deliberately do NOT speed up the delay/attempts here - a 404 must return
  // on the FIRST call, not after burning through the retry budget.

  runScript(win, "window.__result = null;");
  win.streamJob("job4", null, null).then((r) => { win.__result = r; });

  const deadline = Date.now() + 15000;
  while (win.__result === null && Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 5));
  }

  assert.ok(win.__result, "a 404 must resolve promptly, not hang through the full retry budget");
  assert.equal(win.__result.status, "disconnected");
  assert.equal(calls.length, 1, "no retry after a confirmed 404 - reconnecting cannot help");
});

test("a permanently dropped connection eventually gives up and reports 'disconnected', never 'failed'", async () => {
  // Every attempt drops before any "end" frame - simulates a server that is
  // genuinely, persistently unreachable (not just a transient blip).
  const { fetchImpl, calls } = makeReconnectableFetch([{ events: [], thenThrow: true }]);
  const { window: win } = loadApp({ fetchImpl, shellToken: "tok" });
  speedUpReconnect(win, { delayMs: 2, maxAttempts: 3 });

  runScript(win, "window.__result = null;");
  win.streamJob("job5", null, null).then((r) => { win.__result = r; });

  const deadline = Date.now() + 15000;
  while (win.__result === null && Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 5));
  }

  assert.ok(win.__result, "must eventually give up and resolve, not hang forever");
  assert.equal(win.__result.status, "disconnected");
  assert.notEqual(win.__result.status, "failed",
    "giving up after exhausting retries is still not the same fact as the job failing");
  assert.equal(calls.length, 3, "retried exactly JOB_RECONNECT_MAX_ATTEMPTS times before giving up");
});

async function runStreamJob(win, jobId) {
  const lines = [];
  runScript(win, "window.__result = null;");
  win.streamJob(jobId, (line) => lines.push(line)).then((r) => { win.__result = r; });
  const deadline = Date.now() + 15000;
  while (win.__result === null && Date.now() < deadline) {
    await new Promise((r) => setTimeout(r, 5));
  }
  return lines;
}

test("a reconnect asks the server for the events after the last seq received", async () => {
  const { fetchImpl, calls } = makeReconnectableFetch([
    { events: [{ type: "line", text: "a", seq: 1 }, { type: "line", text: "b", seq: 2 }],
      thenThrow: true },
    { events: [{ type: "line", text: "c", seq: 3 },
               { type: "end", status: "done", returncode: 0, seq: 4 }] },
  ]);
  const { window: win } = loadApp({ fetchImpl, shellToken: "tok" });
  speedUpReconnect(win);
  const lines = await runStreamJob(win, "job6");
  assert.equal(win.__result.status, "done");
  assert.match(calls[0], /\/events$/);
  assert.match(calls[1], /\/events\?after=2$/);
  assert.deepEqual(lines, ["a", "b", "c"]);
});

test("a replay that starts past the events already shown loses no new line", async () => {
  // The server keeps a bounded history: after the drop it replays from seq 11,
  // past the 3 events this reader saw, so nothing in the replay was shown yet.
  const replay = [];
  for (let i = 11; i <= 20; i++) replay.push({ type: "line", text: `line ${i}`, seq: i });
  replay.push({ type: "end", status: "done", returncode: 0, seq: 21 });
  const { fetchImpl } = makeReconnectableFetch([
    { events: [1, 2, 3].map((i) => ({ type: "line", text: `line ${i}`, seq: i })),
      thenThrow: true },
    { events: replay },
  ]);
  const { window: win } = loadApp({ fetchImpl, shellToken: "tok" });
  speedUpReconnect(win);
  const lines = await runStreamJob(win, "job7");
  assert.equal(win.__result.status, "done");
  const expected = ["line 1", "line 2", "line 3",
                    "(7 log entries were not kept by the server and are missing here)"];
  for (let i = 11; i <= 20; i++) expected.push(`line ${i}`);
  assert.deepEqual(lines, expected);
});

test("a job renumbered after a server restart is read from its first event", async () => {
  // A job rebuilt after a server restart numbers its events from 1 again.
  const { fetchImpl } = makeReconnectableFetch([
    { events: [1, 2].map((i) => ({ type: "line", text: `line ${i}`, seq: i })),
      thenThrow: true },
    { renumbered: true,
      events: [{ type: "line", text: "Recovered after a server restart.", seq: 1 },
               { type: "end", status: "interrupted", seq: 2 }] },
  ]);
  const { window: win } = loadApp({ fetchImpl, shellToken: "tok" });
  speedUpReconnect(win, { delayMs: 2, maxAttempts: 4 });
  const lines = await runStreamJob(win, "job8");
  assert.equal(win.__result.status, "interrupted");
  assert.deepEqual(lines, ["line 1", "line 2", "Recovered after a server restart."]);
});

test("a reconnect after more events than the replay holds still receives the end event", async () => {
  // 12 events seen, then a drop; the server answers ?after=12 with only what
  // came later: one line and "end".
  const seen = [];
  for (let i = 1; i <= 12; i++) seen.push({ type: "line", text: `line ${i}`, seq: i });
  const { fetchImpl, calls } = makeReconnectableFetch([
    { events: seen, thenThrow: true },
    { events: [{ type: "line", text: "line 13", seq: 13 },
               { type: "end", status: "done", returncode: 0, seq: 14 }] },
  ]);
  const { window: win } = loadApp({ fetchImpl, shellToken: "tok" });
  speedUpReconnect(win, { delayMs: 2, maxAttempts: 4 });
  const lines = await runStreamJob(win, "job9");
  assert.equal(win.__result.status, "done", "the finished job must not read as disconnected");
  assert.match(calls[1], /\/events\?after=12$/);
  assert.equal(lines.length, 13);
  assert.equal(lines[12], "line 13");
});
