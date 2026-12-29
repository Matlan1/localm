// SPDX-License-Identifier: AGPL-3.0-or-later
// The coder's background jobs in the GUI: the approval card for stopping a kept
// job (its banner, no always-allow), a job's line in the window "Background"
// (address, how long it runs, keep / let go / stop through /api/coder/jobs), the
// kept-jobs list and its banner for a key that may not use background jobs, and
// the line of a server in the session: every state it can have, live and replayed.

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

test("stopping a kept job names it, says why it is asked and what always covers", () => {
  const { window } = loadApp();
  const card = window.buildConfirmCard(session(), {
    type: "confirm_request", confirm_id: "c1", tool: "kill_shell_job",
    args: { job_id: "job_ab" }, diff: null, exact: true,
    reasons: [{ code: "job_kept", args: { job: "npm run dev" } }],
    box: { code: "job", args: { job: "npm run dev" }, also: [] },
  });
  assert.equal(card.querySelector(".title").textContent, 'Stop "npm run dev"?');
  assert.equal(card.querySelector(".exact-banner").textContent, "You keep this job running.");
  const listed = window.buildConfirmCard(session(), {
    type: "confirm_request", confirm_id: "c9", tool: "kill_shell_job", args: { job_id: "job_ab" }, diff: null, exact: true,
    reasons: [{ code: "job_other", args: { job: "npm run dev" } }], box: null,
  });
  assert.equal(listed.querySelector(".title").textContent, 'Stop "npm run dev"?');
  assert.equal(listed.querySelector(".always-allow"), null);
  assert.equal(card.querySelector(".always-allow").textContent.trim(), 'Always allow stopping "npm run dev" in this session');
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

test("a note of a session kept by an older version still stands", () => {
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
  assert.equal(row.querySelector("b").textContent, "python -m http.server 8765");
  assert.match(row.textContent, /until LocaLM stops/);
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
  assert.ok(row.querySelector("button[data-action=keep]"), "the row shows what the answer changed");
  assert.match(row.textContent, /stops with this session/);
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
  assert.match(row.textContent, /stops with this session/);
  row.querySelector("button[data-action=keep]").click();
  await tick();
  const disp = calls.find((c) => c.url.endsWith("/job_p/disposition"));
  assert.deepEqual(JSON.parse(disp.body), { disposition: "keep" });
});

test("an ended job has no buttons and a label is text, never markup", () => {
  const { window } = loadApp();
  const row = window.buildCoderJobRow({ id: "job_e", label: "<img src=x onerror=alert(1)>",
                                        state: "done", elapsed: 3, left: 0, ports: [] });
  assert.equal(row.querySelector("button"), null);
  assert.equal(row.querySelector("img"), null);
  assert.equal(row.querySelector("b").textContent, "<img src=x onerror=alert(1)>");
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
    { id: "job_d", label: "d", state: "done", disposition: "keep", left: 0, ports: [] },
    { id: "job_e", label: "e", state: "killed", disposition: "keep", elapsed: 1, left: 2, ports: [] },
  ] } } });
  const { window } = loadApp({ fetchImpl });
  const box = window.document.createElement("div");
  await window.renderKeptJobs(box, new Set(["job_c"]));
  const ids = [...box.querySelectorAll(".coder-job")].map((r) => r.dataset.jobId);
  assert.deepEqual(ids, ["job_a", "job_e"], "a stop that left programs behind stays in the list");

  const denied = recorder({ "/api/coder/jobs": { status: 403, body: { detail: "no" } } });
  const second = loadApp({ fetchImpl: denied.fetchImpl });
  const box2 = second.window.document.createElement("div");
  await second.window.renderKeptJobs(box2, new Set());
  assert.ok(box2.querySelector(".coder-jobs-banner"), "no banner for a key without coder:full");
  assert.match(box2.textContent, /owner key or a key with coder:full/);
  assert.equal(box2.querySelector("button"), null);
});

const URL_P = "http://127.0.0.1:5173";
const AT = "127.0.0.1:5173";
const RECORD = { id: "job_p", label: "npm run dev", state: "running", disposition: "with_run",
                 left: 0, result: null, elapsed: 4, ports: [{ url: URL_P }] };
const PORT = { type: "job_port", job_id: "job_p", open: true, port: 5173, url: URL_P, proven: true };

/** A session whose server answers `server.job` (a record, or a number for a refusal)
 *  and, to an answer, `server.reply(action, body)`. `server.hold()` keeps the next
 *  read of the job waiting until the function it returns is called. */
async function serverLine({ job = RECORD, event = {}, reply } = {}) {
  const server = { job, reads: 0, sent: [], reply: reply || ((action) => ({
    ...server.job, ...(action === "stop" ? { state: "killed" } : { disposition: action }),
    answer: { scope: "job", remembered: false, note: "" } })) };
  let gate = null;
  server.hold = () => { let open; gate = new Promise((r) => { open = r; }); return open; };
  const fetchImpl = async (url, opts = {}) => {
    const say = (body, status = 200) => ({ ok: status < 300, status, statusText: String(status),
                                           json: async () => body, text: async () => "" });
    if (!String(url).includes("/api/coder/jobs/job_p")) return say({});
    if (opts.method === "POST") {
      const body = opts.body ? JSON.parse(opts.body) : {};
      const action = String(url).endsWith("/stop") ? "stop" : body.disposition;
      server.sent.push([action, body.scope || "job"]);
      const got = await server.reply(action, body);
      return typeof got === "number" ? say({ detail: "no" }, got) : say((({ answer, ...now }) => {
        server.job = { ...server.job, ...now };
        return got;
      })(got));
    }
    server.reads += 1;
    const now = server.job;
    if (gate) { const wait = gate; gate = null; await wait; }
    return typeof now === "number" ? say({ detail: "no" }, now) : say(now);
  };
  const { window } = loadApp({ fetchImpl });
  const s = { ...session(), feedEl: window.document.createElement("div"), pendingCards: [], eventLog: [] };
  window.document.body.appendChild(s.feedEl);
  const tell = async (ev) => { window.handleCoderEvent(s, ev); await tick(); };
  await tell({ ...PORT, ...event });
  const line = s.feedEl.querySelector(".job-port-card");
  return { window, s, line, server, tell,
    title: () => line.querySelector("b").textContent,
    facts: () => [...line.querySelectorAll(".notice-facts > *")].map((f) => (f.tagName === "SELECT" ? "?" : f.textContent)),
    buttons: () => [...line.querySelectorAll("button")].map((b) => b.dataset.action),
    icon: () => line.querySelector("[data-icon-name]").dataset.iconName,
    click: async (action) => { line.querySelector(`button[data-action=${action}]`).click(); await tick(); } };
}

const CMD = "npm run dev";
const STATES = [
  ["runs", {}, {}, "web", "Server running", [AT, CMD, "stops with this session", "?"], ["keep", "stop"]],
  ["is kept", { disposition: "keep" }, {}, "web", "Server kept running", [AT, CMD, "until LocaLM stops", "?"], ["unkeep", "stop"]],
  ["is kept by the project's choice", { disposition: "keep" }, { decided: "keep", level: "project" }, "web",
    "Server kept running", [AT, CMD, "by your choice for this project"], ["unkeep", "stop"]],
  ["is kept by the session's choice", { disposition: "keep" }, { decided: "keep", level: "session" }, "web",
    "Server kept running", [AT, CMD, "by your choice for this session"], ["unkeep", "stop"]],
  ["stops with its run by the setting", {}, { decided: "stop", level: "setting" }, "web",
    "Server running", [AT, CMD, "stops with this session", "by your choice in the settings"], ["keep", "stop"]],
  ["was let go after an earlier choice kept it", {}, { decided: "keep", level: "project" }, "web",
    "Server running", [AT, CMD, "stops with this session", "?"], ["keep", "stop"]],
  ["was stopped", { state: "killed", result: { exit_code: 1 } }, {}, "stop", "Server stopped", [CMD], []],
  ["ended by itself", { state: "done", result: { exit_code: 0 } }, {}, "stop", "The server has ended", [CMD], []],
  ["ended with an error", { state: "done", result: { exit_code: 3 } }, {}, "stop", "The server has ended", [CMD, "exit 3"], []],
  ["outlived its start command", { state: "done", left: 2, result: { exit_code: 0 } }, {}, "web",
    "Server running", [AT, CMD, "stops with this session", "?"], ["keep", "stop"]],
  ["outlived its start command and is kept", { state: "done", left: 1, disposition: "keep", result: { exit_code: 0 } }, {}, "web",
    "Server kept running", [AT, CMD, "until LocaLM stops", "?"], ["unkeep", "stop"]],
  ["ended, and what it left could not be checked", { state: "done", left: null, result: { exit_code: 0 } }, {}, "stop",
    "The server has ended", [CMD, "It could not be checked whether all its programs have ended."], []],
  ["was not fully stopped", { state: "killed", left: 1 }, {}, "warning", "The server was not fully stopped",
    [CMD, "1 program still runs"], ["stop"]],
  ["could not be stopped", { state: "failed", left: 2 }, {}, "warning", "The server was not fully stopped",
    [CMD, "2 programs still run"], ["stop"]],
  ["could not be checked after its stop", { state: "killed", left: null }, {}, "warning", "The server was not fully stopped",
    [CMD, "It could not be checked whether all its programs have ended."], []],
];
for (const [name, change, event, icon, title, facts, buttons] of STATES) {
  test(`the line of a server that ${name}`, async () => {
    const v = await serverLine({ job: { ...RECORD, ...change }, event });
    assert.equal(v.title(), title);
    assert.deepEqual(v.facts(), facts);
    assert.deepEqual(v.buttons(), buttons);
    assert.equal(v.icon(), icon);
    assert.equal(v.line.querySelector("button.btn-primary"), null, "no loud button in a line");
  });
}

test("a key without the right sees the address and why it has no buttons, and that the server ended", async () => {
  const v = await serverLine({ job: 403 });
  assert.deepEqual([v.title(), v.icon()], ["A server is running", "warning"]);
  assert.deepEqual(v.facts(), [AT, "This key cannot keep or stop it."]);
  assert.deepEqual(v.buttons(), []);
  await v.tell({ type: "job_changed", job_id: "job_p", state: "running" });
  assert.equal(v.title(), "A server is running");
  await v.tell({ type: "job_changed", job_id: "job_p", state: "done" });
  assert.equal(v.title(), "The server has ended");
  assert.deepEqual([v.facts(), v.buttons()], [[], []]);
});

test("a key without the right is told of programs a stop left running", async () => {
  const v = await serverLine({ job: 403 });
  await v.tell({ type: "job_changed", job_id: "job_p", state: "killed", left: 1 });
  assert.deepEqual([v.title(), v.facts(), v.buttons()],
    ["The server was not fully stopped", ["1 program still runs"], []]);
});

test("a stopped server whose record is gone stays stopped, and nothing is promised about its programs", async () => {
  for (const [left, title, facts] of [[0, "Server stopped", [CMD]],
    [1, "The server was not fully stopped", [CMD, "It could not be checked whether all its programs have ended."]]]) {
    const v = await serverLine({ job: { ...RECORD, state: "killed", left } });
    v.server.job = 404;
    await v.tell({ type: "job_changed", job_id: "job_p", state: "killed", left });
    assert.deepEqual([v.title(), v.facts(), v.buttons()], [title, facts, []]);
  }
});

test("a sub-agent in the window says what it is and that it failed or was stopped", () => {
  const { window } = loadApp();
  const facts = (job) => [...window.buildCoderJobRow({ id: "job_a", kind: "agent", label: "look", elapsed: 2,
    left: 0, ports: [], ...job }).querySelectorAll(".notice-facts > *")].map((f) => f.textContent);
  assert.deepEqual(facts({ state: "running" }), ["sub-agent", "job_a", "stops with this session"]);
  assert.deepEqual(facts({ state: "failed", result: { turns: 5 } }), ["sub-agent", "job_a", "2 s", "failed", "5 turns"]);
  assert.deepEqual(facts({ state: "killed" }), ["sub-agent", "job_a", "2 s", "stopped"]);
  assert.deepEqual(facts({ state: "done", result: { turns: 1, branch: "b1" } }), ["sub-agent", "job_a", "2 s", "1 turn", "branch b1"]);
});

test("a server that outlived its start command stands under Running, and has ended when it is gone", async () => {
  const left = { ...RECORD, state: "done", left: 1, result: { exit_code: 0 } };
  const v = await serverLine({ job: left });
  v.server.job = { ...left, left: 0 };
  await v.tell({ type: "job_changed", job_id: "job_p", state: "done", left: 0 });
  assert.deepEqual([v.title(), v.buttons()], ["The server has ended", []]);
  const gone = await serverLine({ job: left });
  gone.server.job = 404;
  await gone.tell({ type: "job_port", job_id: "job_p", open: false });
  assert.deepEqual([gone.title(), gone.facts(), gone.buttons()], ["The server has ended", [CMD], []]);
  const { window } = loadApp({ fetchImpl: async (url) => ({ ok: true, status: 200, statusText: "", text: async () => "",
    json: async () => (String(url).endsWith("/background") ? { jobs: [left, { ...left, id: "job_q", left: 0 }], supported: true } : { jobs: [] }) }) });
  await window.openBackgroundModal({ info: { id: "sid1", cwd: "/p" }, closed: false });
  await tick();
  const seen = [...window.document.querySelectorAll("#modal .media-sub-head, #modal .coder-job")]
    .map((n) => n.dataset.jobId || n.textContent);
  assert.deepEqual(seen.slice(0, 4), ["Running", "job_p", "Finished", "job_q"]);
});

test("a server whose record is gone has ended", async () => {
  const v = await serverLine({ job: 404 });
  assert.deepEqual([v.title(), v.facts(), v.buttons()], ["The server has ended", [], []]);
});

test("a record that cannot be read leaves what the event said, and the buttons work", async () => {
  const v = await serverLine({ job: 500 });
  assert.deepEqual([v.title(), v.facts(), v.buttons()],
    ["Server running", [AT, "stops with this session", "?"], ["keep", "stop"]]);
  v.server.job = RECORD;
  await v.click("keep");
  assert.equal(v.title(), "Server kept running");
});

test("one server has one line, which follows its ports and never another job's", async () => {
  const v = await serverLine();
  assert.ok(v.line.classList.contains("held"), "a stray click must not answer it");
  v.server.job = { ...RECORD, ports: [{ url: URL_P }, { url: "http://127.0.0.1:9" }] };
  await v.tell({ ...PORT, port: 9, url: "http://127.0.0.1:9" });
  assert.equal(v.facts()[0], `${AT}, 127.0.0.1:9`);
  v.server.job = { ...RECORD, ports: [] };
  await v.tell({ ...PORT, open: false });
  assert.deepEqual(v.facts(), [CMD, "stops with this session", "?"], "a dead address stayed");
  const reads = v.server.reads;
  await v.tell({ ...PORT, job_id: "job_q", open: false });
  await v.tell({ type: "job_changed", job_id: "job_q", state: "done" });
  assert.equal(v.server.reads, reads);
  assert.equal(v.s.feedEl.querySelectorAll(".job-port-card").length, 1);
});

test("the line says by itself that its server ended or was kept elsewhere", async () => {
  const v = await serverLine();
  v.server.job = { ...RECORD, disposition: "keep" };
  await v.tell({ type: "job_changed", job_id: "job_p", state: "running" });
  assert.equal(v.title(), "Server kept running");
  v.server.job = { ...RECORD, state: "done", result: { exit_code: 0 } };
  await v.tell({ type: "job_changed", job_id: "job_p", state: "done" });
  assert.deepEqual([v.title(), v.buttons()], ["The server has ended", []]);
});

test("an answer goes to this server, this session or this project, for Keep and for Stop", async () => {
  const answer = (scope) => (action) => ({ ...RECORD,
    ...(action === "stop" ? { state: "killed" } : { disposition: action }), answer: { scope, remembered: scope !== "job", note: "" } });
  for (const [action, scope, title, said] of [
    ["keep", "job", "Server kept running", null],
    ["keep", "session", "Server kept running", /later jobs of this session/],
    ["stop", "project", "Server stopped", /every later job in this project/]]) {
    const v = await serverLine({ reply: answer(scope) });
    const select = v.line.querySelector("select");
    assert.deepEqual([...select.options].map((o) => [o.value, o.textContent]),
      [["job", "only this one"], ["session", "always in this session"], ["project", "always in this project"]]);
    assert.equal(select.value, "job", "the narrowest is the default");
    assert.equal(select.getAttribute("aria-label"), "Applies to");
    select.value = scope;
    await v.click(action);
    assert.deepEqual(v.server.sent, [[action, scope]]);
    assert.equal(v.title(), title);
    const last = v.facts().at(-1);
    if (said) assert.match(last, said);
    assert.equal(!!v.line.querySelector("select"), !said, "what is remembered is said in place of the choice");
  }
});

test("Remembered stays when the server tells of the change before and after the answer", async () => {
  for (const when of ["before", "after"]) {
    let v;
    const change = { type: "job_changed", job_id: "job_p", state: "running" };
    v = await serverLine({ reply: async () => {
      if (when === "before") { v.server.job = { ...RECORD, disposition: "keep" }; await v.tell(change); }
      return { ...RECORD, disposition: "keep", answer: { scope: "session", remembered: true, note: "" } };
    } });
    v.line.querySelector("select").value = "session";
    v.line.querySelector("button[data-action=keep]").click();
    await new Promise((r) => setTimeout(r, 80));
    if (when === "after") await v.tell(change);
    assert.equal(v.title(), "Server kept running", when);
    assert.match(v.facts().at(-1), /^Remembered/, when);
    assert.deepEqual(v.buttons(), ["unkeep", "stop"], when);
  }
});

test("an old reading never takes the place of an answer", async () => {
  const v = await serverLine();
  const open = v.server.hold();
  await v.tell({ type: "job_changed", job_id: "job_p", state: "running" });
  await v.click("stop");
  assert.equal(v.title(), "Server stopped");
  open();
  const shown = [];
  for (let i = 0; i < 4; i++) { await new Promise((r) => setTimeout(r, 0)); shown.push(v.title()); }
  await tick();
  assert.deepEqual([...new Set(shown)], ["Server stopped"]);
});

test("a change told while an answer is on its way does not switch the buttons on again", async () => {
  let reply;
  const v = await serverLine({ reply: () => new Promise((r) => { reply = r; }) });
  await v.click("stop");
  const reads = v.server.reads;
  await v.tell({ type: "job_changed", job_id: "job_p", state: "running" });
  assert.deepEqual([...v.line.querySelectorAll("button")].map((b) => b.disabled), [true, true]);
  assert.equal(v.server.reads, reads);
  reply({ ...RECORD, state: "killed", answer: { scope: "job", remembered: false, note: "" } });
  await tick();
  assert.deepEqual([v.title(), v.buttons(), v.server.reads], ["Server stopped", [], reads + 1]);
});

test("after an answer of its own a server no longer names the earlier choice", async () => {
  const v = await serverLine({ job: { ...RECORD, disposition: "keep" }, event: { decided: "keep", level: "project" } });
  await v.click("unkeep");
  assert.deepEqual(v.facts(), [AT, CMD, "stops with this session", "?"]);
  await v.click("keep");
  assert.deepEqual(v.facts(), [AT, CMD, "until LocaLM stops", "?"]);
});

test("one reading at a time, and what came meanwhile is read after it", async () => {
  const v = await serverLine();
  const before = v.server.reads;
  const open = v.server.hold();
  for (let i = 0; i < 3; i++) await v.tell({ type: "job_changed", job_id: "job_p", state: "running" });
  assert.equal(v.server.reads, before + 1);
  v.server.job = { ...RECORD, state: "killed" };
  open();
  await tick();
  assert.equal(v.server.reads, before + 2);
  assert.equal(v.title(), "Server stopped");
});

test("an answer that fails is said and the line reads what is so", async () => {
  const v = await serverLine({ reply: () => 409 });
  v.server.job = { ...RECORD, state: "done", result: { exit_code: 0 } };
  await v.click("keep");
  assert.match(v.window.document.getElementById("toast").textContent, /Could not change job_p: no/);
  assert.equal(v.title(), "The server has ended");
});

test("an answer that could not be remembered says why", async () => {
  const v = await serverLine({ reply: () => ({ ...RECORD, disposition: "keep",
    answer: { scope: "project", remembered: false, note: "The file is read-only." } }) });
  await v.click("keep");
  assert.match(v.window.document.getElementById("toast").textContent, /this job only: The file is read-only\./);
  assert.ok(v.line.querySelector("select"));
});

test("what a stop left running can be stopped again", async () => {
  const v = await serverLine({ job: { ...RECORD, state: "killed", left: 1 },
    reply: () => ({ ...RECORD, state: "killed", left: 0, answer: { scope: "job", remembered: false, note: "" } }) });
  await v.click("stop");
  assert.deepEqual([v.server.sent, v.title(), v.buttons()], [[["stop", "job"]], "Server stopped", []]);
});

test("a program that ended before the second stop gives no error, and a second page follows", async () => {
  const LEFT = { ...RECORD, state: "killed", left: 1 };
  const gone = { ...LEFT, left: 0, outcome: "already killed", answer: { scope: "job", remembered: false, note: "" } };
  const v = await serverLine({ job: LEFT, reply: () => gone });
  await v.click("stop");
  assert.equal(v.title(), "Server stopped");
  assert.equal(v.window.document.getElementById("toast").textContent, "");
  const other = await serverLine({ job: LEFT });
  assert.equal(other.title(), "The server was not fully stopped");
  other.server.job = { ...LEFT, left: 0 };
  await other.tell({ type: "job_changed", job_id: "job_p", state: "killed" });
  assert.deepEqual([other.title(), other.buttons()], ["Server stopped", []]);
});

test("buttons that take the place of others are held, the same ones are not", async () => {
  const v = await serverLine();
  v.line.classList.remove("held");
  await v.tell({ type: "job_changed", job_id: "job_p", state: "running" });
  assert.ok(!v.line.classList.contains("held"));
  await v.click("keep");
  assert.ok(v.line.classList.contains("held"), "a second click would press what is there now");
});

test("the keyboard stays on its button, and goes to the line when that is gone", async () => {
  const v = await serverLine();
  const at = () => v.window.document.activeElement;
  v.line.querySelector("[data-action=stop]").focus();
  await v.tell({ type: "job_changed", job_id: "job_p", state: "running" });
  assert.equal(at().dataset.action, "stop");
  v.line.querySelector("[data-action=keep]").focus();
  await v.click("keep");
  assert.equal(at(), v.line, "Enter once more must not let it go");
  v.line.querySelector("select").focus();
  await v.tell({ type: "job_changed", job_id: "job_p", state: "running" });
  assert.equal(at(), v.line.querySelector("select"));
  v.line.querySelector("a").focus();
  await v.tell({ type: "job_changed", job_id: "job_p", state: "running" });
  assert.equal(at(), v.line.querySelector("a"), "the address keeps it");
  at().blur();
  await v.tell({ type: "job_changed", job_id: "job_p", state: "running" });
  assert.equal(at(), v.window.document.body, "a line that is read again takes no keyboard");
});

test("a feed that is read again draws its server lines again", async () => {
  let send;
  const { window } = loadApp({ fetchImpl: async (url) => (/\/events/.test(String(url))
    ? { ok: true, status: 200, body: { getReader: () => ({ read: () => new Promise((r) => {
      send = (ev) => r({ done: false, value: new TextEncoder().encode(`data: ${JSON.stringify(ev)}\n\n`) });
    }), cancel() {} }) } }
    : { ok: true, status: 200, statusText: "", json: async () => RECORD, text: async () => "" }) });
  window.registerSession({ id: "a", cwd: "Z:/a", busy: false }, { replay: false });
  window.activateSession("a");
  await tick();
  const lines = () => window.eval("coder").sessions.get("a").feedEl.querySelectorAll(".job-port-card").length;
  send(PORT);
  await tick();
  assert.equal(lines(), 1);
  send({ type: "reset" });
  await tick();
  assert.equal(lines(), 0);
  send(PORT);
  await tick();
  assert.equal(lines(), 1);
});
