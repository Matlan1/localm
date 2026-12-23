// SPDX-License-Identifier: AGPL-3.0-or-later
// The coder's background jobs in the GUI: the approval card for stopping a kept
// job (its banner, no always-allow), a job row (state, address, keep / let go /
// stop through /api/coder/jobs), the kept-jobs list and its banner for a key
// that may not use background jobs, and the card a job that opened a port
// shows in the session.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp } from "./harness.mjs";

const session = () => ({ info: { id: "sid1" }, confirmCards: new Map() });

function recorder(answers = {}) {
  const calls = [];
  const fetchImpl = async (url, opts = {}) => {
    calls.push({ url: String(url), method: opts.method || "GET", body: opts.body });
    const hit = Object.keys(answers).find((k) => String(url).includes(k));
    const { status = 200, body = {} } = hit ? answers[hit] : {};
    return { ok: status >= 200 && status < 300, status, statusText: String(status),
             json: async () => body, text: async () => JSON.stringify(body) };
  };
  return { calls, fetchImpl };
}

const tick = () => new Promise((r) => setTimeout(r, 20));

test("stopping a kept job is asked with a banner and no always-allow box", () => {
  const { window } = loadApp();
  const card = window.buildConfirmCard(session(), {
    type: "confirm_request", confirm_id: "c1", tool: "kill_shell_job",
    args: { job_id: "job_ab" }, diff: null, exact: true,
    exact_reason: "This stops the background job job_ab (npm run dev), which the user kept running.",
  });
  const banner = card.querySelector(".exact-banner");
  assert.ok(banner, "no banner on the exact approval");
  assert.match(banner.textContent, /job_ab \(npm run dev\), which the user kept running/);
  assert.equal(card.querySelector(".always-allow"), null);
});

test("FIRES-CONTROL: an ordinary approval has no banner and keeps always-allow", () => {
  const { window } = loadApp();
  const card = window.buildConfirmCard(session(), {
    type: "confirm_request", confirm_id: "c2", tool: "run_shell",
    args: { command: "ls" }, diff: null,
  });
  assert.equal(card.querySelector(".exact-banner"), null);
  assert.ok(card.querySelector(".always-allow input[type=checkbox]"));
});

test("a note stands on an ordinary approval, which keeps always-allow", () => {
  const { window } = loadApp();
  const card = window.buildConfirmCard(session(), {
    type: "confirm_request", confirm_id: "c3", tool: "git_commit",
    args: { message: "m" }, diff: null, exact: false,
    note: "This repository's git settings start programs here: nbstripout.",
  });
  const banner = card.querySelector(".exact-banner");
  assert.equal(banner.textContent, "This repository's git settings start programs here: nbstripout.");
  assert.ok(card.querySelector(".always-allow input[type=checkbox]"));
});

test("a running job row shows its state and address, and its buttons reach the routes", async () => {
  const { calls, fetchImpl } = recorder({
    "/stop": { body: { id: "job_k", outcome: "killed" } },
    "/disposition": { body: { id: "job_k", disposition: "with_run" } },
  });
  const { window } = loadApp({ fetchImpl });
  const done = [];
  const row = window.buildCoderJobRow({
    id: "job_k", label: "python -m http.server 8765", state: "running",
    disposition: "keep", ports: [{ url: "http://127.0.0.1:8765" }],
  }, (action) => done.push(action));
  assert.equal(row.querySelector(".job-state").textContent, "kept");
  const link = row.querySelector(".job-addresses a");
  assert.equal(link.getAttribute("href"), "http://127.0.0.1:8765");
  assert.equal(link.rel, "noopener noreferrer");
  const unkeep = row.querySelector("button[data-action=unkeep]");
  assert.ok(unkeep, "a kept job offers to let it stop with its run");
  assert.equal(row.querySelector("button[data-action=keep]"), null);
  unkeep.click();
  await tick();
  const disp = calls.find((c) => c.url.endsWith("/api/coder/jobs/job_k/disposition"));
  assert.ok(disp, calls.map((c) => c.url).join(","));
  assert.equal(disp.method, "POST");
  assert.deepEqual(JSON.parse(disp.body), { disposition: "with_run" });
  // After an action the row's buttons stay disabled until the caller redraws.
  assert.ok(row.querySelector("button[data-action=stop]").disabled);
  const again = window.buildCoderJobRow({ id: "job_k", label: "x", state: "running",
                                          disposition: "keep", ports: [] },
                                        (action) => done.push(action));
  again.querySelector("button[data-action=stop]").click();
  await tick();
  const stop = calls.find((c) => c.url.endsWith("/api/coder/jobs/job_k/stop"));
  assert.ok(stop && stop.method === "POST");
  assert.deepEqual(done, ["unkeep", "stop"]);
});

test("a job that is not kept offers Keep running", async () => {
  const { calls, fetchImpl } = recorder({ "/disposition": { body: {} } });
  const { window } = loadApp({ fetchImpl });
  const row = window.buildCoderJobRow(
    { id: "job_p", label: "x", state: "running", disposition: "with_run", ports: [] });
  assert.equal(row.querySelector(".job-state").textContent, "running");
  row.querySelector("button[data-action=keep]").click();
  await tick();
  const disp = calls.find((c) => c.url.endsWith("/job_p/disposition"));
  assert.deepEqual(JSON.parse(disp.body), { disposition: "keep" });
});

test("an ended job has no buttons and a label is text, never markup", () => {
  const { window } = loadApp();
  const row = window.buildCoderJobRow({ id: "job_e", label: "<img src=x onerror=alert(1)>",
                                        state: "done", ports: [] });
  assert.equal(row.querySelector("button"), null);
  assert.equal(row.querySelector("img"), null);
  assert.equal(row.querySelector(".row").textContent, "<img src=x onerror=alert(1)>");
});

test("a non-http address is shown as text, not a link", () => {
  const { window } = loadApp();
  const row = window.buildCoderJobRow({ id: "job_j", label: "x", state: "running",
    ports: [{ url: "javascript:alert(1)" }] });
  assert.equal(row.querySelector(".job-addresses a"), null);
  assert.match(row.querySelector(".job-addresses").textContent, /javascript:alert/);
});

test("the kept list shows kept jobs not already listed, and a banner on 403", async () => {
  const { fetchImpl } = recorder({ "/api/coder/jobs": { body: { jobs: [
    { id: "job_a", label: "a", state: "running", disposition: "keep", ports: [] },
    { id: "job_b", label: "b", state: "running", disposition: "with_run", ports: [] },
    { id: "job_c", label: "c", state: "running", disposition: "keep", ports: [] },
    { id: "job_d", label: "d", state: "done", disposition: "keep", ports: [] },
  ] } } });
  const { window } = loadApp({ fetchImpl });
  const box = window.document.createElement("div");
  await window.renderKeptJobs(box, new Set(["job_c"]));
  const ids = [...box.querySelectorAll(".coder-job")].map((r) => r.dataset.jobId);
  assert.deepEqual(ids, ["job_a"]);

  const denied = recorder({ "/api/coder/jobs": { status: 403, body: { detail: "no" } } });
  const second = loadApp({ fetchImpl: denied.fetchImpl });
  const box2 = second.window.document.createElement("div");
  await second.window.renderKeptJobs(box2, new Set());
  assert.ok(box2.querySelector(".coder-jobs-banner"), "no banner for a key without coder:full");
  assert.match(box2.textContent, /owner key or a key with coder:full/);
  assert.equal(box2.querySelector("button"), null);
});

test("a job that opened a port gets one card in the session with Keep and Stop", async () => {
  const { fetchImpl } = recorder({ "/api/coder/jobs/job_p": { body: {
    id: "job_p", label: "npm run dev", state: "running", disposition: "with_run",
    ports: [{ url: "http://127.0.0.1:5173" }] } } });
  const { window } = loadApp({ fetchImpl });
  const s = session();
  s.feedEl = window.document.createElement("div");
  s.pendingCards = [];
  s.eventLog = [];
  const ev = { type: "job_port", job_id: "job_p", open: true, port: 5173,
               url: "http://127.0.0.1:5173", proven: true };
  window.handleCoderEvent(s, ev);
  window.handleCoderEvent(s, ev);
  await tick();
  const cards = s.feedEl.querySelectorAll(".job-port-card");
  assert.equal(cards.length, 1, "a second event for the same job added a card");
  const card = cards[0];
  assert.ok(card.querySelector("button[data-action=keep]"));
  assert.ok(card.querySelector("button[data-action=stop]"));
  assert.equal(card.querySelector(".always-allow"), null);
  assert.match(card.textContent, /npm run dev/);
  assert.match(card.textContent, /http:\/\/127\.0\.0\.1:5173/);
  window.handleCoderEvent(s, { ...ev, job_id: "job_q", open: false });
  assert.equal(s.feedEl.querySelectorAll(".job-port-card").length, 1);
});

function portCard(window, s, extra = {}) {
  s.feedEl = window.document.createElement("div");
  s.pendingCards = [];
  s.eventLog = [];
  window.handleCoderEvent(s, { type: "job_port", job_id: "job_p", open: true, port: 5173,
                               url: "http://127.0.0.1:5173", proven: true, ...extra });
  return s.feedEl.querySelector(".job-port-card");
}

const running = { "/api/coder/jobs/job_p": { body: {
  id: "job_p", label: "npm run dev", state: "running", disposition: "with_run",
  ports: [{ url: "http://127.0.0.1:5173" }] } } };

test("the port card offers this job, this session and always in this project", async () => {
  const { fetchImpl } = recorder(running);
  const { window } = loadApp({ fetchImpl });
  const card = portCard(window, session());
  await tick();
  const select = card.querySelector("select.job-scope-select");
  assert.ok(select, "no scope choice on the card");
  assert.deepEqual([...select.options].map((o) => o.value), ["job", "session", "project"]);
  assert.equal(select.value, "job", "the narrowest scope is the default");
  assert.deepEqual([...select.options].map((o) => o.textContent),
                   ["This job", "This session", "Always in this project"]);
});

test("Keep running with the session scope and Stop with the project scope send their scope", async () => {
  const kept = recorder({ "/disposition": { body: {
    id: "job_p", answer: { scope: "session", remembered: true, note: "" } } } });
  const a = loadApp({ fetchImpl: kept.fetchImpl });
  const cardA = portCard(a.window, session());
  await tick();
  const selA = cardA.querySelector("select.job-scope-select");
  selA.value = "session";
  cardA.querySelector("button[data-action=keep]").click();
  await tick();
  const disp = kept.calls.find((c) => c.url.endsWith("/job_p/disposition"));
  assert.deepEqual(JSON.parse(disp.body), { disposition: "keep", scope: "session" });
  assert.ok(cardA.classList.contains("answered"));
  assert.match(cardA.querySelector(".job-remembered").textContent, /later jobs of this session/);
  assert.equal(cardA.querySelector("select"), null, "the scope choice stayed after the answer");

  const stopped = recorder({ "/stop": { body: {
    id: "job_p", outcome: "killed", answer: { scope: "project", remembered: true, note: "" } } } });
  const b = loadApp({ fetchImpl: stopped.fetchImpl });
  const cardB = portCard(b.window, session());
  await tick();
  cardB.querySelector("select.job-scope-select").value = "project";
  cardB.querySelector("button[data-action=stop]").click();
  await tick();
  const stop = stopped.calls.find((c) => c.url.endsWith("/job_p/stop"));
  assert.deepEqual(JSON.parse(stop.body), { scope: "project" });
  assert.match(cardB.querySelector(".job-remembered").textContent, /every later job in this project/);
});

test("FIRES-CONTROL: the default scope sends no scope at all", async () => {
  const { calls, fetchImpl } = recorder({ ...running, "/disposition": { body: {} } });
  const { window } = loadApp({ fetchImpl });
  const card = portCard(window, session());
  await tick();
  card.querySelector("button[data-action=keep]").click();
  await tick();
  const disp = calls.find((c) => c.url.endsWith("/job_p/disposition"));
  assert.deepEqual(JSON.parse(disp.body), { disposition: "keep" });
  assert.equal(card.querySelector(".job-remembered"), null);
});

test("a job the session's or project's choice already decided says so and asks no scope", async () => {
  const { fetchImpl } = recorder({ "/api/coder/jobs/job_p": { body: {
    id: "job_p", label: "x", state: "running", disposition: "keep",
    ports: [{ url: "http://127.0.0.1:5173" }] } } });
  const { window } = loadApp({ fetchImpl });
  const card = portCard(window, session(), { decided: "keep", level: "project" });
  await tick();
  assert.equal(card.querySelector("select"), null);
  assert.match(card.querySelector(".job-decided").textContent, /Kept by your project choice/);
  assert.ok(card.querySelector("button[data-action=unkeep]"), "the choice cannot be overridden");
});

test("a key without coder:full gets the banner on the port card, no buttons and no scope", async () => {
  const { fetchImpl } = recorder({ "/api/coder/jobs/job_p": { status: 403, body: { detail: "no" } } });
  const { window } = loadApp({ fetchImpl });
  const card = portCard(window, session());
  await tick();
  assert.ok(card.querySelector(".coder-jobs-banner"), "no banner");
  assert.match(card.textContent, /owner key or a key with coder:full/);
  assert.equal(card.querySelector("button"), null);
  assert.equal(card.querySelector("select"), null, "an always-answer was offered to a key that cannot");
});
