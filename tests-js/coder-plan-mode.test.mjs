// SPDX-License-Identifier: AGPL-3.0-or-later
// Plan mode on the Coder page: the composer switch posts plan_mode through the
// session settings route and follows the plan_mode event, and the agent's
// exit_plan_mode approval is a plan card (rendered plan, approve, approve and
// auto-run, send back with a note) that answers through the shared /confirm
// route.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, runScript } from "./harness.mjs";

const ticks = async (n = 4) => { for (let i = 0; i < n; i++) await new Promise((r) => setTimeout(r, 0)); };
const reply = (body, ok = true) => ({ ok, status: ok ? 200 : 409, statusText: "x",
                                      json: async () => body, text: async () => "" });

function makeFetch(calls, { planMode = false, confirmOk = true } = {}) {
  let plan = planMode;
  return async (url, opts = {}) => {
    const u = String(url);
    const method = opts.method || "GET";
    if (/^\/api\/coder\/sessions\/[^/]+\/settings$/.test(u) && method === "POST") {
      const body = JSON.parse(opts.body);
      calls.push({ url: u, body });
      if ("plan_mode" in body) plan = body.plan_mode;
      return reply({ id: "s1", cwd: "/root", plan_mode: plan });
    }
    if (/^\/api\/coder\/sessions\/[^/]+\/confirm$/.test(u) && method === "POST") {
      calls.push({ url: u, body: JSON.parse(opts.body) });
      return confirmOk ? reply({ status: "answered" }) : reply({ detail: "none" }, false);
    }
    return reply({});
  };
}

function seed(win, info = {}) {
  runScript(win, `
    coder.sessions.set("s1", { info: Object.assign({ id: "s1", cwd: "/root", model: "m",
        total_tokens: 0, turns: 0, patch_mode: false, backend_info: { backend: "local" } },
        ${JSON.stringify(info)}),
      busy: false, feedEl: document.createElement("div"), confirmCards: new Map(),
      pendingCards: [], eventLog: [] });
    window.__s = coder.sessions.get("s1");
    activateSession("s1");
  `);
  return win.__s;
}

const PLAN = "## Plan\n1. edit **app.py**\n2. run the tests";
const planRequest = (extra = {}) => ({
  type: "confirm_request", confirm_id: "p1", tool: "exit_plan_mode",
  args: { plan: PLAN }, diff: null, exact: false, ...extra,
});

const planBtn = (win) => win.document.getElementById("coder-plan");

test("the plan switch posts plan_mode and shows the state the server reports", async () => {
  const calls = [];
  const { window: win } = loadApp({ fetchImpl: makeFetch(calls) });
  seed(win);
  assert.equal(planBtn(win).getAttribute("aria-pressed"), "false");
  planBtn(win).click();
  await ticks();
  assert.deepEqual(calls.map((c) => c.body), [{ plan_mode: true }]);
  assert.equal(planBtn(win).getAttribute("aria-pressed"), "true");
  assert.ok(planBtn(win).classList.contains("active"));
  planBtn(win).click();
  await ticks();
  assert.deepEqual(calls[1].body, { plan_mode: false });
  assert.equal(planBtn(win).getAttribute("aria-pressed"), "false");
});

test("a session that is already in plan mode shows the switch on", () => {
  const { window: win } = loadApp({ fetchImpl: makeFetch([]) });
  seed(win, { plan_mode: true });
  assert.equal(planBtn(win).getAttribute("aria-pressed"), "true");
});

test("a plan_mode event moves the switch (the agent entered or left plan mode)", () => {
  const { window: win } = loadApp({ fetchImpl: makeFetch([]) });
  const s = seed(win);
  win.handleCoderEvent(s, { type: "plan_mode", on: true });
  assert.equal(planBtn(win).getAttribute("aria-pressed"), "true");
  win.handleCoderEvent(s, { type: "plan_mode", on: false });
  assert.equal(planBtn(win).getAttribute("aria-pressed"), "false");
});

test("a plan_mode event of a session that is not on screen leaves the switch alone", () => {
  const { window: win } = loadApp({ fetchImpl: makeFetch([]) });
  seed(win);
  runScript(win, `coder.sessions.set("s2", { info: { id: "s2" }, feedEl: document.createElement("div"),
    confirmCards: new Map(), pendingCards: [], eventLog: [] }); window.__s2 = coder.sessions.get("s2");`);
  win.handleCoderEvent(win.__s2, { type: "plan_mode", on: true });
  assert.equal(planBtn(win).getAttribute("aria-pressed"), "false");
});

test("an exit_plan_mode request renders the plan as a card, not as JSON args", () => {
  const { window: win } = loadApp({ fetchImpl: makeFetch([]) });
  const s = seed(win);
  win.handleCoderEvent(s, planRequest());
  const card = s.feedEl.querySelector(".plan-card");
  assert.ok(card, "no plan card in the feed");
  assert.equal(card.querySelector("pre.diff"), null, "the plan is shown as raw JSON");
  assert.match(card.querySelector(".plan-body").textContent, /run the tests/);
  assert.equal(card.querySelector(".always-allow"), null, "a plan approval is never made automatic");
  const labels = [...card.querySelectorAll("button")].filter((b) => !b.hidden).map((b) => b.textContent);
  assert.deepEqual(labels, ["Approve plan", "Approve and auto-run", "Send back"]);
});

test("FIRES-CONTROL: any other tool still gets the ordinary approval card", () => {
  const { window: win } = loadApp({ fetchImpl: makeFetch([]) });
  const s = seed(win);
  win.handleCoderEvent(s, { type: "confirm_request", confirm_id: "c9", tool: "run_shell",
                            args: { cmd: "ls" }, diff: null });
  assert.equal(s.feedEl.querySelector(".plan-card"), null);
  assert.ok(s.feedEl.querySelector(".confirm-card .always-allow"));
});

test("Approve plan answers approved with the approve verdict and leaves a line that holds the plan", async () => {
  const calls = [];
  const { window: win } = loadApp({ fetchImpl: makeFetch(calls) });
  const s = seed(win);
  win.handleCoderEvent(s, planRequest());
  s.feedEl.querySelector(".plan-card .btn-primary").click();
  await ticks();
  assert.deepEqual(calls[0].body, { confirm_id: "p1", approved: true, verdict: "approve", feedback: "" });
  assert.equal(s.feedEl.querySelector(".plan-card"), null);
  assert.equal(s.feedEl.querySelector(".answer > summary").textContent, "Plan approved");
  assert.match(s.feedEl.querySelector(".answer .plan-body").textContent, /run the tests/);
});

test("the note on a plan that was sent back is a line of the person, and the step gets its result", () => {
  const { window: win } = loadApp({ fetchImpl: makeFetch([]) });
  const s = seed(win);
  win.handleCoderEvent(s, { type: "tool_call", tool: "exit_plan_mode", args: { plan: PLAN }, call_id: "k1" });
  win.handleCoderEvent(s, planRequest({ call_id: "k1" }));
  win.handleCoderEvent(s, { type: "confirm_resolved", confirm_id: "p1", tool: "exit_plan_mode", approved: false, timed_out: false, verdict: "revise" });
  win.handleCoderEvent(s, { type: "user", text: "keep <b>the</b> name", answer: true });
  win.handleCoderEvent(s, { type: "tool_result", tool: "exit_plan_mode", call_id: "k1", ok: true, outcome: "declined", summary: "plan not approved", output: "sent back" });
  const rows = [...s.feedEl.querySelectorAll(".msg.user, .message.user, .user")];
  assert.equal(rows.length, 1);
  assert.ok(rows[0].textContent.includes("keep <b>the</b> name") && !rows[0].textContent.includes("Queued"));
  assert.match(s.feedEl.querySelector(".step .tool-output").textContent, /sent back/);
});

test("Approve and auto-run answers with the autorun verdict", async () => {
  const calls = [];
  const { window: win } = loadApp({ fetchImpl: makeFetch(calls) });
  const s = seed(win);
  win.handleCoderEvent(s, planRequest());
  const autorun = [...s.feedEl.querySelectorAll(".plan-card button")]
    .find((b) => b.textContent === "Approve and auto-run");
  autorun.click();
  await ticks();
  assert.equal(calls[0].body.verdict, "autorun");
  assert.equal(calls[0].body.approved, true);
  assert.match(s.feedEl.querySelector(".answer > summary").textContent, /auto-run/);
});

test("Send back rejects the plan and carries the typed note", async () => {
  const calls = [];
  const { window: win } = loadApp({ fetchImpl: makeFetch(calls) });
  const s = seed(win);
  win.handleCoderEvent(s, planRequest());
  s.feedEl.querySelector(".plan-feedback").value = "  also add a test  ";
  s.feedEl.querySelector(".plan-card .plan-actions button:last-of-type").click();
  await ticks();
  assert.deepEqual(calls[0].body,
    { confirm_id: "p1", approved: false, verdict: "revise", feedback: "also add a test" });
  assert.equal(s.feedEl.querySelector(".answer > summary").textContent, "Plan sent back for revision");
});

test("a plan answered elsewhere keeps its buttons usable and settles from confirm_resolved", async () => {
  const calls = [];
  const { window: win } = loadApp({ fetchImpl: makeFetch(calls, { confirmOk: false }) });
  const s = seed(win);
  win.handleCoderEvent(s, planRequest());
  const card = s.feedEl.querySelector(".plan-card");
  card.querySelector(".btn-primary").click();
  await ticks();
  assert.ok(!card.classList.contains("answered"));
  assert.equal(card.querySelector(".btn-primary").disabled, false);
  win.handleCoderEvent(s, { type: "confirm_resolved", confirm_id: "p1", tool: "exit_plan_mode",
                            approved: true, timed_out: false, verdict: "autorun" });
  assert.ok(card.classList.contains("answered"));
  assert.match(s.feedEl.querySelector(".answer > summary").textContent, /auto-run/);
});

test("a replayed resolved plan and a timed-out plan say what happened", () => {
  const { window: win } = loadApp({ fetchImpl: makeFetch([]) });
  const s = seed(win);
  win.handleCoderEvent(s, planRequest({ confirm_id: "a" }));
  win.handleCoderEvent(s, { type: "confirm_resolved", confirm_id: "a", approved: false,
                            timed_out: true, verdict: null });
  win.handleCoderEvent(s, planRequest({ confirm_id: "b" }));
  win.handleCoderEvent(s, { type: "confirm_resolved", confirm_id: "b", approved: false,
                            timed_out: false, verdict: "revise" });
  const titles = [...s.feedEl.querySelectorAll(".answer > summary")].map((n) => n.textContent);
  assert.deepEqual(titles, ["Plan approval timed out; plan mode stays on",
                            "Plan sent back for revision"]);
});


test("the plan card renders its markdown in the session's own image consent scope", () => {
  const { window: win } = loadApp({ fetchImpl: makeFetch([]) });
  const s = seed(win);
  const seen = [];
  const real = win.renderMarkdown;
  win.renderMarkdown = (target, text, opts) => { seen.push(opts); return real(target, text, opts); };
  win.handleCoderEvent(s, planRequest());
  assert.equal(seen.length, 1);
  assert.equal(seen[0].imageScope, "coder:s1");
  assert.equal(seen[0].document, true);
});
