// SPDX-License-Identifier: AGPL-3.0-or-later
// A question of the coder is the only box of its conversation: it says in words
// what is asked, shows everything the call carries, and when it is answered the
// line of its step takes its place.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { loadApp, runScript } from "./harness.mjs";

const DE = JSON.parse(readFileSync(new URL("../localm/plugins/gui/static/i18n/de.json", import.meta.url), "utf-8"));

function app(reply = { status: 200 }) {
  const posts = [], signals = [];
  const { window: w } = loadApp({ fetchImpl: async (url, opts = {}) => {
    if (!String(url).endsWith("/confirm")) {
      return { ok: true, status: 200, json: async () => (String(url).includes("/i18n/de.json") ? DE : {}) };
    }
    posts.push(JSON.parse(opts.body));
    signals.push(opts.signal);
    if (reply.hangs) return new Promise((_, no) => { opts.signal.onabort = () => no(new Error("ended")); });
    if (reply.throws) throw new Error("offline");
    return { ok: reply.status === 200, status: reply.status, statusText: "No", json: async () => ({ detail: reply.detail }) };
  } });
  const feedEl = w.document.createElement("div");
  w.document.body.appendChild(feedEl);
  const s = { info: { id: "s1", cwd: "/p" }, feedEl, busy: true, liveBody: null, liveText: "", liveReasoning: "",
    pendingCards: [], confirmCards: new Map(), closed: false, follows: true, inlineBrowserAttempted: true };
  runScript(w, "window.coder = coder;");
  w.coder.sessions.set("s1", s);
  w.coder.activeId = "s1";
  let id = 0;
  const a = {
    w, s, feedEl, posts, signals,
    tell: (...events) => { for (const ev of events) w.handleCoderEvent(s, ev); },
    /** A call whose question waits; returns its box. */
    ask(tool, args, extra = {}) {
      id++;
      a.tell({ type: "tool_call", tool, args, call_id: `k${id}` },
        { type: "confirm_request", confirm_id: `q${id}`, tool, args, call_id: `k${id}`, ...extra });
      return s.confirmCards.get(`q${id}`).card;
    },
    answer: (approved, more = {}) => a.tell({ type: "confirm_resolved", confirm_id: `q${id}`, approved, ...more }),
    result: (tool, end) => a.tell({ type: "tool_result", tool, call_id: `k${id}`, ok: true, outcome: "done", ...end }),
    line: () => feedEl.querySelector(".step > summary, .answer > summary").textContent,
    toast: () => w.document.getElementById("toast").textContent,
  };
  return a;
}

test("a change that takes tools off always_confirm names them", () => {
  const a = app();
  const args = { path: ".localcoder/config.toml", content: "x" };
  const card = a.ask("write_file", args, { diff: diff(args.path), names_off: ["edit_file", "git\u202e_push"] });
  assert.deepEqual([...card.querySelectorAll(".exact-banner")].map((n) => n.textContent),
    ["With this the coder no longer asks each time before: edit_file, git\\u202e_push."]);
  assert.equal(app().ask("write_file", args, { diff: diff(args.path), names_off: null }).querySelector(".exact-banner"), null);
});

const settle = () => new Promise((r) => setTimeout(r, 5));
const title = (card) => card.querySelector(".title").textContent;
const labels = (card) => [...card.querySelectorAll(".buttons button")].map((b) => b.firstChild.textContent);
const diff = (...paths) => paths.map((p) => `--- a/${p}\n+++ b/${p}\n@@ -1,1 +1,1 @@\n--- old\n+++ new\n`).join("");

const QUESTIONS = [
  ["run_shell", { command: "npm i", timeout: 5 }, {}, "Run this command?", ["Run", "Don't run"], ["npm i", "At most", "5 seconds"]],
  ["run_shell_background", { command: "npm start" }, {}, "Run this command in the background?", ["Run", "Don't run"], ["npm start"]],
  ["write_file", { path: "a.py", content: "x", allow_shrink: true }, { diff: diff("a.py") }, "Change a.py?", ["Apply change", "Reject"], ["--- old", "+++ new", "allow_shrink", "true"]],
  ["edit_file", { path: "a.py", old: "OLD", new: "NEW" }, {}, "Change a.py?", ["Apply change", "Reject"], ["OLD", "NEW"]],
  ["patch_file", { path: "a.py", diff: "x" }, { diff: diff("a.py") }, "Change a.py?", ["Apply change", "Reject"], ["+++ new"]],
  ["edit_notebook_cell", { path: "n.ipynb", index: 2, source: "x" }, {}, "Change n.ipynb?", ["Apply change", "Reject"], ["index", "2"]],
  ["edit_files", { edits: [] }, { diff: diff("a.py", "b.py") }, "Change 2 files?", ["Apply change", "Reject"], ["a.py", "b.py"]],
  ["search_replace", { pattern: "x", replacement: "y", glob: "*.py" }, { diff: diff("a.py") }, "Change a.py?", ["Apply change", "Reject"], ["Pattern", "*.py"]],
  ["web_search", { query: "ports" }, {}, "Search the web?", ["Allow", "Deny"], ["ports"]],
  ["tickets_create", { board: "x", tags: ["one"] }, {}, "Approve tickets_create?", ["Approve", "Reject"], ["board", "x", "tags", "one"]],
  ["git_push", { remote: "origin" }, {}, "Approve git_push?", ["Approve", "Reject"], ["remote", "origin"]],
];

test("every question says what is asked, shows everything, waits visibly and goes when it is answered", () => {
  for (const [tool, args, extra, asks, buttons, parts] of QUESTIONS) {
    const a = app();
    const card = a.ask(tool, args, extra);
    assert.equal(title(card), asks);
    assert.deepEqual(labels(card), buttons, tool);
    assert.equal(card.querySelector(".job-state").textContent, "waiting for you");
    assert.equal(a.w.document.getElementById(card.getAttribute("aria-labelledby")).textContent, asks);
    for (const part of parts) assert.ok(card.textContent.includes(part), `${tool}: ${part}`);
    const step = a.feedEl.querySelector(".step");
    assert.ok(step.hidden, "the question stands in for the line of its step");
    a.answer(false);
    a.result(tool, { ok: false, outcome: "declined", why: { code: "declined" } });
    assert.equal(a.feedEl.querySelector(".confirm-card, .answer"), null);
    assert.ok(!step.hidden);
    assert.match(a.line(), /you said no$/);
    for (const part of parts) assert.ok(step.querySelector(".step-body").textContent.includes(part), `${tool} opened: ${part}`);
  }
});

test("what only the question said is kept in the opened step, also after its result", () => {
  const a = app();
  const card = a.ask("run_shell", { command: "kill 1" }, { exact: true, exact_reason: "Stops a kept job." });
  assert.equal(card.querySelector(".always-allow"), null);
  a.answer(true);
  a.result("run_shell", { output: "gone" });
  const body = a.feedEl.querySelector(".step-body").textContent;
  assert.ok(body.includes("Stops a kept job.") && body.includes("gone"));
  assert.equal(a.line(), "Ran kill 1");
});

test("the box for later calls says what it allows", () => {
  const says = (tool, args) => app().ask(tool, args).querySelector(".always-allow").textContent.trim();
  assert.equal(says("run_shell", { command: "ls" }), "Allow all commands in this session");
  assert.equal(says("run_shell_background", { command: "ls" }), "Allow all background commands in this session");
  assert.equal(says("edit_file", { path: "a" }), "Always allow edit_file in this session");
});

test("a question with reasons of its own says each and what its box covers", async () => {
  const a = app();
  const card = a.ask("git_commit", { message: "m" }, { exact: true,
    reasons: [{ code: "git_programs", args: { programs: '"ca\u202et"' } }, { code: "outside", args: {} }],
    box: { code: "tool", args: { tool: "git_commit" }, also: ["git_programs", "outside"] } });
  assert.deepEqual([...card.querySelectorAll(".exact-banner > div")].map((n) => n.textContent), [
    'With this, the git settings of this project start: "ca\\u202et".',
    "In this task the coder has read text from outside, for example a web page."]);
  const box = card.querySelector(".always-allow");
  assert.equal(box.textContent.trim(),
    "Always allow git_commit in this session, also with these programs, also after text from outside");
  box.querySelector("input").checked = true;
  card.querySelector(".btn-primary").click();
  await settle();
  assert.equal(a.posts[0].always_allow, true);
  assert.equal(a.toast(), "", "the toast of the ordinary box names the whole tool");
});

test("the box of a command, a call, a hook and a check says exactly this one", () => {
  const made = (tool, code) => app().ask(tool, { command: "x", hook: "h" }, { exact: true, reasons: [{ code: "code", args: {} }],
    box: { code, args: {}, also: [] } });
  const says = (tool, code) => made(tool, code).querySelector(".always-allow").textContent.trim();
  assert.equal(title(made("run_hook", "check")), "Run this check of the project?");
  assert.equal(title(made("run_hook", "hook")), "Run this project's hook?");
  for (const [tool, code] of [["run_shell", "command"], ["write_file", "call"], ["run_hook", "hook"], ["run_hook", "check"]]) {
    assert.equal(says(tool, code), `Always allow exactly this ${code} in this session`);
  }
});

test("a plan approved with auto-run says so in its line, and the opened line holds the plan once", () => {
  const a = app();
  a.ask("exit_plan_mode", { plan: "FIRST the port" });
  a.answer(true, { verdict: "autorun" });
  a.result("exit_plan_mode", {});
  assert.match(a.line(), /^Showed you the plan.*auto-run on for this task$/);
  assert.equal(a.feedEl.querySelector(".step-body").textContent.split("FIRST the port").length, 2);
});

test("a question without a step leaves a line of its own, and a no to it stays in the folded line", () => {
  const a = app();
  a.tell({ type: "tool_call", tool: "write_file", args: { path: "a" }, call_id: "k" });
  a.tell({ type: "confirm_request", confirm_id: "h", tool: "run_hook", args: { hook: "format", command: "make fmt", note: "Runs once." }, exact: true });
  const card = a.feedEl.querySelector(".confirm-card");
  assert.equal(title(card), "Run this project's hook?");
  for (const part of ["make fmt", "format", "Runs once."]) assert.ok(card.textContent.includes(part), part);
  assert.ok(!a.feedEl.querySelector(".step").hidden, "the step it is asked in keeps its line");
  a.tell({ type: "confirm_resolved", confirm_id: "h", approved: false });
  assert.equal(a.feedEl.querySelector(".answer > summary").textContent, "Hook formatyou said no");
  a.tell({ type: "tool_result", tool: "write_file", call_id: "k", ok: true, outcome: "done", files: ["a"] });
  a.tell({ type: "tool_call", tool: "read_file", args: { path: "a" }, call_id: "r" },
    { type: "tool_result", tool: "read_file", call_id: "r", ok: true, outcome: "done" },
    { type: "final", ok: true, text: "Done.", turns: 1, total_tokens: 1 });
  assert.equal(a.feedEl.querySelector(".steps > summary").textContent, "Read 1 file, changed 1 fileHook format: you said no");
});

test("the line of a sub-agent's question names the sub-agent and what it wanted", () => {
  for (const [approved, timed_out, line] of [[true, false, "kid: Run lsallowed"], [false, false, "kid: Run lsyou said no"], [false, true, "kid: Run lsno answer"]]) {
    const a = app();
    a.tell({ type: "confirm_request", confirm_id: "q", tool: "run_shell", args: { command: "ls" }, agent: "kid" },
      { type: "confirm_resolved", confirm_id: "q", approved, timed_out });
    assert.equal(a.line(), line);
  }
});

test("characters that cannot be seen are written out, in the question and in the step", () => {
  const a = app();
  const card = a.ask("run_shell", { command: "echo a\u202eb\u200b", "na\u2066me": "v\u0007" });
  for (const part of ["a\\u202eb\\u200b", "na\\u2066me", "v\\u0007"]) assert.ok(card.textContent.includes(part), part);
  a.answer(true);
  a.result("run_shell", {});
  assert.equal(a.line(), "Ran echo a\\u202eb\\u200b");
  const b = app();
  b.ask("write_file", { path: "a" }, { diff: diff("a").replace("new", "n\u202eew"), agent: undefined });
  b.answer(true);
  assert.ok(b.feedEl.querySelector(".step-body").textContent.includes("n\\u202eew"), "the opened step as the question");
  const c = app();
  c.tell({ type: "confirm_request", confirm_id: "q", tool: "run_shell", args: { command: "ls" }, agent: "k\u202eid", exact: true, exact_reason: "why\u200b" });
  for (const part of ["k\\u202eid", "why\\u200b"]) assert.ok(c.feedEl.textContent.includes(part), part);
  c.tell({ type: "confirm_resolved", confirm_id: "q", approved: true });
  assert.equal(c.line(), "k\\u202eid: Run lsallowed");
  const gaps = app().ask("run_shell", { command: "a\u3164\u2800\u115f\ufe00b \u2764\ufe0f" });
  assert.ok(gaps.textContent.includes("a\\u3164\\u2800\\u115f\\ufe00b \u2764\ufe0f"), gaps.textContent);
});

test("whatever is cut off at the size it is drawn in can be shown whole, by one button that answers nothing", () => {
  for (const [args, cut] of [[{ command: "a long line" }, "pre.diff"], [{ command: "ls", env: "many values" }, ".ask-args dd"]]) {
    const a = app();
    const card = a.ask("run_shell", args);
    const all = card.querySelector(".ask-all");
    assert.ok(all.hidden, "nothing is cut off");
    const box = card.querySelector(cut);
    Object.defineProperty(box, "clientHeight", { value: 320 });
    Object.defineProperty(box, "scrollHeight", { value: 700 });
    a.w.fitAsk(card);
    assert.ok(!all.hidden && box.tabIndex === 0, "it scrolls with the keyboard and offers the rest");
    assert.equal(all.textContent, "Show all (22 more lines)");
    a.w.document.querySelector(".coder-feed, body").append(a.feedEl);
    all.focus();
    all.click();
    assert.ok(card.classList.contains("whole") && !card.querySelector(".ask-all"));
    assert.equal(a.w.document.activeElement, box, "the keyboard goes to what was opened");
    assert.equal(a.posts.length, 0);
  }
  const a = app();
  assert.ok(!a.ask("run_shell", { command: "x".repeat(900) }).querySelector(".ask-all").hidden, "not drawn yet: by its length");
  assert.ok(!a.ask("run_shell", { command: "x\n".repeat(30) }).querySelector(".ask-all").hidden);
});

test("the name of an argument never takes the room of its value", () => {
  const css = readFileSync(new URL("../localm/plugins/gui/static/style.css", import.meta.url), "utf-8");
  for (const rule of [/^\.ask-args \{[^}]*\}/m, /^\.step-body dl \{[^}]*\}/m]) assert.match(css.match(rule)[0], /columns: fit-content\(40%\) minmax\(0, 1fr\)/);
  assert.match(css, /\.step-body dt, \.ask-args dt \{ overflow-wrap: anywhere; \}/);
});

test("a plan writes out what cannot be seen and leaves a joined emoji whole", () => {
  const a = app();
  const family = "\u{1f469}\u200d\u{1f467}", worker = "\u{1f469}\u{1f3fd}\u200d\u{1f527}", heart = "\u2764\ufe0f\u200d\u{1f525}";
  a.ask("exit_plan_mode", { plan: `Read a\u202eb and c\u200dd ${family} ${worker} ${heart}` });
  const text = a.feedEl.querySelector(".plan-body").textContent;
  assert.ok(text.includes("a\\u202eb and c\\u200dd"), text);
  for (const emoji of [family, worker, heart]) assert.ok(text.includes(emoji), emoji);
});

test("the line an answer left the keyboard on still rests after another window had it", async () => {
  const a = app();
  const card = a.ask("run_shell", { command: "ls" });
  card.focus();
  a.answer(true);
  const line = a.feedEl.querySelector(".step > summary");
  assert.equal(a.w.document.activeElement, line);
  line.dispatchEvent(new a.w.FocusEvent("blur"));
  assert.ok(line.rests, "the window lost the keyboard, not the line");
  a.ask("run_shell", { command: "pwd" });
  await settle();
  assert.ok(a.w.document.activeElement.classList.contains("ask"), "the next question gets it");
  assert.ok(!line.rests);
});

test("a change without a preview keeps the name of its file, also in a sub-agent's line", () => {
  const a = app();
  a.tell({ type: "confirm_request", confirm_id: "q", tool: "edit_notebook_cell", args: { path: "n.ipynb", index: 1 }, agent: "kid" },
    { type: "confirm_resolved", confirm_id: "q", approved: true });
  assert.equal(a.line(), "kid: Change n.ipynballowed");
});

test("the box above says it is moved when a second question hides a line over it", () => {
  const a = app();
  for (const k of ["a", "b"]) a.tell({ type: "tool_call", tool: "run_shell", args: { command: k }, call_id: k });
  a.tell({ type: "confirm_request", confirm_id: "a", tool: "run_shell", args: {}, call_id: "a" });
  const first = a.s.confirmCards.get("a").card;
  first.classList.remove("held");
  a.tell({ type: "confirm_request", confirm_id: "b", tool: "run_shell", args: {}, call_id: "b" });
  assert.ok(first.classList.contains("held"));
});

test("the state above names a waiting plan and waiting checks as what they are", () => {
  for (const [tool, args, said] of [["exit_plan_mode", { plan: "x" }, /plan/], ["project_checks", { checks: ["x"] }, /project's checks/]]) {
    const a = app();
    a.s.phaseStartedAt = Date.now();
    const node = a.w.document.getElementById("coder-state");
    node.className = "job-state st-running";
    a.tell({ type: "confirm_request", confirm_id: "q", tool, args });
    const state = node.textContent;
    assert.match(state, said);
    assert.ok(!state.includes(tool));
  }
});

test("a question names the frequent arguments in the language of the page, as the opened step does", async () => {
  const a = app();
  await a.w.applyLanguage("de");
  const card = a.ask("tickets_create", { path: "x", query: "x", board: "x" });
  const names = (box) => [...box.querySelectorAll("dt")].map((n) => n.textContent);
  assert.deepEqual(names(card), ["Pfad", "Suchwörter", "board"]);
  a.answer(true);
  assert.deepEqual(names(a.feedEl.querySelector(".step")), ["Werkzeug", "Pfad", "Suchwörter", "board"]);
});

test("a changed line that starts with -- or ++ has its colour", () => {
  const a = app();
  const spans = [...a.ask("write_file", { path: "a" }, { diff: diff("a") }).querySelectorAll("pre.diff span")]
    .map((n) => [n.textContent.trim(), n.className]);
  assert.deepEqual(spans.slice(0, 5), [["--- a/a", ""], ["+++ b/a", ""], ["@@ -1,1 +1,1 @@", "hunk"], ["--- old", "del"], ["+++ new", "add"]]);
});

test("an answer the server did not take leaves the question open and says why", async () => {
  for (const [reply, said] of [[{ status: 409 }, "This question is no longer open."],
    [{ status: 403, detail: "Not yours." }, "Not yours."], [{ status: 500, detail: "Broken." }, "Could not send the answer: Broken."],
    [{ throws: true }, "Could not send the answer: offline"], [{ status: 401 }, ""]]) {
    const a = app(reply);
    const card = a.ask("run_shell", { command: "ls" });
    card.querySelector(".btn-primary").click();
    await settle();
    assert.equal(a.toast(), said);
    assert.ok(a.feedEl.contains(card) && !card.querySelector(".btn-primary").disabled, String(reply.status));
  }
});

test("an answer that gets no reply is ended before the buttons come back, and the page says so", async () => {
  const a = app({ hangs: true });
  runScript(a.w, `const real = window.setTimeout; window.__late = [];
    window.setTimeout = (fn, ms, ...x) => (ms === 8000 ? (window.__late.push(fn), 0) : real(fn, ms, ...x));`);
  const card = a.ask("run_shell", { command: "ls" });
  const yes = card.querySelector(".btn-primary");
  yes.click();
  await settle();
  assert.ok(yes.disabled && !a.signals[0].aborted, "it waits");
  a.w.__late[0]();
  await settle();
  assert.ok(a.signals[0].aborted && !yes.disabled && a.feedEl.contains(card));
  assert.match(a.toast(), /did not get your answer yet/);
  yes.click();
  await settle();
  assert.equal(a.posts.length, 2);
  assert.deepEqual(a.posts[0], a.posts[1], "the same question");
});

test("an answer without a reply says nothing about a question that is gone meanwhile", async () => {
  for (const gone of [(a) => a.answer(true), (a) => { a.s.closed = true; }]) {
    const a = app({ hangs: true });
    runScript(a.w, `const real = window.setTimeout; window.__late = [];
      window.setTimeout = (fn, ms, ...x) => (ms === 8000 ? (window.__late.push(fn), 0) : real(fn, ms, ...x));`);
    a.ask("run_shell", { command: "ls" }).querySelector(".btn-primary").click();
    gone(a);
    a.w.__late[0]();
    await settle();
    assert.equal(a.toast(), "");
  }
});

test("the lists of sessions show which one asks, whatever it asks, until it is answered", () => {
  for (const [tool, args] of [["run_shell", { command: "ls" }], ["exit_plan_mode", { plan: "x" }], ["turn_limit", { turns: 4, max_turns: 4, extend_by: 4 }]]) {
    const a = app();
    const other = { ...a.s, info: { id: "s2", cwd: "/other" }, feedEl: a.w.document.createElement("div"), confirmCards: new Map(), pendingCards: [] };
    a.w.coder.sessions.set("s2", other);
    const page = a.w.document;
    const rows = () => [...page.querySelectorAll("#coder-session-list .coder-session-item")].map((n) => /waiting for you/.test(n.textContent));
    const choices = () => [...page.querySelectorAll("#session-select option")].map((n) => /waiting for you/.test(n.textContent));
    const lead = page.getElementById("coder-elsewhere");
    a.w.handleCoderEvent(other, { type: "confirm_request", confirm_id: "o", tool, args });
    assert.deepEqual([rows(), choices()], [[false, true], [false, true]], tool);
    assert.ok(!lead.hidden && /other.*waiting for you/.test(lead.textContent));
    lead.click();
    assert.equal(a.w.coder.activeId, "s2");
    assert.ok(lead.hidden, "it is on screen now");
    a.w.handleCoderEvent(other, { type: "confirm_resolved", confirm_id: "o", approved: true });
    assert.deepEqual([rows(), choices()], [[false, false], [false, false]], tool);
  }
});

test("an answer to a session that is gone closes it", async () => {
  const a = app({ status: 404 });
  a.ask("run_shell", { command: "ls" }).querySelector(".btn-primary").click();
  await settle();
  assert.ok(!a.w.coder.sessions.has("s1"));
});

test("of two questions the answered one goes and the other keeps its box", () => {
  const a = app();
  const first = a.ask("run_shell", { command: "one" });
  const second = a.ask("run_shell", { command: "two" });
  a.tell({ type: "confirm_resolved", confirm_id: "q1", approved: true });
  assert.ok(!a.feedEl.contains(first) && a.feedEl.contains(second));
  assert.deepEqual([...a.feedEl.querySelectorAll(".step")].map((n) => n.hidden), [false, true]);
});

test("model text in a question is text, never markup", () => {
  const a = app();
  const evil = "<img src=x>";
  const card = a.ask(evil, { [evil]: evil }, { note: evil });
  a.ask("write_file", { path: evil }, { diff: diff(evil) });
  assert.equal(a.feedEl.querySelector("img"), null);
  assert.ok(title(card).includes(evil));
});
