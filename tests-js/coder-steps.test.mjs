// SPDX-License-Identifier: AGPL-3.0-or-later
// The coder's steps are lines of text: each says what was done and what became of
// it, a run of them folds into one line that hides nothing that failed, and
// nothing folds away what somebody reads or has to answer.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { loadApp, runScript } from "./harness.mjs";

const STATIC = join(dirname(fileURLToPath(import.meta.url)), "..", "localm", "plugins", "gui", "static");
const DE = JSON.parse(readFileSync(join(STATIC, "i18n", "de.json"), "utf-8"));

function app() {
  const { window: w } = loadApp({ fetchImpl: async (url) => ({ ok: true, status: 200,
    json: async () => (String(url).includes("/i18n/de.json") ? DE : {}) }) });
  runScript(w, "Object.assign(window, { coder, TOOLS, I18N_EN });");
  const feedEl = w.document.createElement("div");
  w.document.body.appendChild(feedEl);
  const s = { info: { id: "s1", cwd: "/p" }, feedEl, busy: true, liveBody: null, liveText: "",
    liveReasoning: "", pendingCards: [], confirmCards: new Map(), closed: false, follows: true,
    inlineBrowserAttempted: true };
  w.coder.sessions.set("s1", s);
  w.coder.activeId = "s1";
  let id = 0;
  const a = {
    w, s, feedEl,
    tell: (...events) => { for (const ev of events) w.handleCoderEvent(s, ev); },
    call(tool, args = {}, more = {}) {
      a.tell({ type: "tool_call", tool, args, call_id: `c${++id}`, ...more });
      return (end) => a.tell({ type: "tool_result", tool, call_id: `c${id}`, ok: true, outcome: "done", ...end });
    },
    say: (text) => a.tell({ type: "token", text }, { type: "assistant_text", text }),
    end: () => a.tell({ type: "final", ok: true, text: "Done.", turns: 3, total_tokens: 10 }),
    lines: () => [...feedEl.querySelectorAll(".steps")].map((run) => words(run.firstElementChild)),
    steps: () => [...feedEl.querySelectorAll(".step > summary")].map(words),
    runs: () => [...feedEl.querySelectorAll(".steps")],
  };
  return a;
}

/** A line as it is read: its text and, two spaces apart, each note. */
const words = (summary) => [...summary.children].filter((n) => !n.classList.contains("step-open"))
  .map((n) => n.textContent).join("  ");

const diff = (path, removed, added) =>
  `--- a/${path}\n+++ b/${path}\n@@ -1,${removed} +1,${added} @@\n${"-x\n".repeat(removed)}${"+y\n".repeat(added)}`;

/** A task of thirteen steps in three runs, two of which fail; *asks* tells the
 *  events of a question for a step before its result. */
function longTask(a, asks = () => {}) {
  const step = (tool, args, end, more) => { const done = a.call(tool, args, more); asks(tool); done(end); };
  a.tell({ type: "user", text: "Repair add and sub." }, { type: "turn", turn: 1 });
  a.say("I look at the project first.");
  step("tree", { path: "." });
  step("read_file", { path: "calc.py" });
  step("read_file", { path: "test_calc.py" });
  step("read_file", { path: "src\\config.py" });
  step("read_file", { path: "src/config.py" });
  step("grep", { pattern: "PORT" });
  a.say("add and sub are swapped.");
  step("edit_file", { path: "calc.py", old: "a", new: "b" }, { files: ["calc.py"] }, { diff: diff("calc.py", 2, 2) });
  step("run_tests");
  step("run_shell", { command: "git log -3" }, { ok: false, outcome: "failed", why: { code: "exit", n: 128 } });
  a.say("The tests pass. Now the port.");
  step("write_file", { path: "src/config.py", content: "x" }, { files: ["src\\config.py"] }, { diff: diff("src/config.py", 1, 3) });
  step("read_file", { path: "docs/usage.md" }, { ok: false, outcome: "failed", why: { code: "not_found" }, summary: "ERROR: File not found: /p/docs/usage.md" });
  step("edit_file", { path: "README.md", old: "a", new: "b" }, { files: ["README.md"] }, { diff: diff("README.md", 1, 1) });
  step("set_todos", { items: ["[x] a", "[>] b"] });
  step("run_shell", { command: "python app.py" });
  a.say("The port is an option now.");
  a.end();
}

const LONG = [
  "Read 3 files, searched the project",
  "Changed 1 file, ran 1 command, ran the tests  git log -3: exit 128",
  "Changed 2 files, ran 1 command  docs/usage.md: file not found",
];

test("a task folds into one line for each run of steps, also when every step was asked about", () => {
  const plain = app();
  longTask(plain);
  assert.deepEqual(plain.lines(), LONG);
  assert.ok(plain.runs().every((run) => !run.open));

  const asked = app();
  let n = 0;
  longTask(asked, (tool) => asked.tell(
    { type: "confirm_request", confirm_id: `q${++n}`, tool, args: {} },
    { type: "confirm_resolved", confirm_id: `q${n}`, tool, approved: true }));
  assert.deepEqual(asked.lines(), LONG);
  assert.ok(asked.runs().every((run) => !run.open));
});

test("a run folds as soon as the next one begins, and the current one stays open", () => {
  const a = app();
  a.say("First.");
  a.call("read_file", { path: "a" })();
  a.call("read_file", { path: "b" })();
  assert.ok(a.runs()[0].open);
  a.say("Then.");
  assert.ok(a.runs()[0].open, "a text alone folds nothing");
  a.call("run_tests");
  assert.deepEqual(a.runs().map((run) => run.open), [false, true]);
  assert.match(a.steps()[2], /^Run the tests …$/);
});

const LINES = [
  ["read_file", { path: "a.py" }, {}, "Read a.py"],
  ["read_file", { path: "a.py" }, null, "Read a.py …"],
  ["run_shell", { command: "cd app\nnpm test" }, {}, "Ran cd app …"],
  ["tree", { path: "." }, {}, "Looked through the project"],
  ["edit_file", { path: "a.py", old: "x", new: "y" }, { files: ["a.py"] }, "Changed a.py"],
  ["edit_files", { edits: [{ path: "a" }, { path: "b" }] }, { files: ["a", "b"], diff: diff("a", 1, 2) + diff("b", 1, 1) }, "Changed a, b  +3  -2"],
  ["edit_file", { path: "a.py" }, { files: ["a.py"], warnings: [{ code: "syntax_error" }] }, "Changed a.py  syntax error"],
  ["write_file", { path: "a.py", content: "x" }, { outcome: "captured" }, "Change a.py  kept as a patch, not written"],
  ["write_file", { path: "a.py", content: "x" }, { outcome: "not_run", why: { code: "dry_run" } }, "Change a.py  not run: dry run"],
  ["write_file", { path: "../a.py" }, { ok: false, outcome: "not_run", why: { code: "outside_folder" } }, "Change ../a.py  not run: outside the working folder"],
  ["read_file", { path: "a" }, { ok: false, outcome: "not_run", why: { code: "outside_scope", scope: "src/**" } }, "Read a  not run: outside src/**"],
  ["search_replace", { pattern: "x", replacement: "y" }, { outcome: "nothing", files: [] }, "Change **/*  nothing changed"],
  ["search_replace", { pattern: "x", replacement: "y", dry_run: true }, { files: [], why: { code: "would_change", n: 4, files: 2 } }, "Change **/*  trial only, matches: 4, files: 2"],
  ["search_replace", { pattern: "x", replacement: "y" }, { files: ["a", "b", "c", "d"], files_total: 900, diff: diff("a", 1, 1), diff_left_out: 899 }, "Changed a, b, c +897"],
  ["grep", { pattern: "x" }, { outcome: "nothing" }, "Searched for x  nothing found"],
  ["run_shell", { command: "npm i" }, { ok: false, outcome: "declined", why: { code: "declined" } }, "Run npm i  you said no"],
  ["run_shell", { command: "sleep 9" }, { ok: false, outcome: "failed", why: { code: "time_limit" } }, "Ran sleep 9  time limit reached"],
  ["run_tests", {}, { ok: false, outcome: "failed", why: { code: "tests_failed", n: 2 } }, "Ran the tests  2 failed"],
  ["run_tests", {}, { outcome: "nothing", why: { code: "no_tests" } }, "Ran the tests  no tests found"],
  ["run_tests", {}, { why: { code: "tests_unclear" } }, "Ran the tests  result unclear"],
  ["exit_plan_mode", { plan: "p" }, { outcome: "declined", why: { code: "declined" } }, "Show you the plan  you said no"],
  ["exit_plan_mode", { plan: "p" }, {}, "Showed you the plan"],
  ["spawn_agent", { task: "write tests" }, { why: { code: "agent_finished", n: 6 } }, "Gave a sub-agent write tests  finished after 6 turns"],
  ["spawn_agent", { task: "docs" }, { outcome: "incomplete", why: { code: "agent_not_finished", n: 40 } }, "Gave a sub-agent docs  not finished, ended after 40 turns"],
  ["spawn_agent", { task: "docs" }, { why: { code: "agent_finished", n: 1 } }, "Gave a sub-agent docs  finished after 1 turn"],
  ["edit_file", { path: "t.py" }, { files: ["t.py"], warnings: [{ code: "tests_removed", n: 1 }] }, "Changed t.py  removed 1 test"],
  ["run_tests", {}, { ok: false, outcome: "failed", why: { code: "build_failed" } }, "Run the tests  the build failed, no test ran"],
  ["run_tests", {}, { ok: false, outcome: "failed", why: { code: "time_limit", building: true } }, "Run the tests  time limit reached"],
  ["check_shell_job", { job_id: "job_1" }, { ok: false, outcome: "done", why: { code: "exit", n: 1 }, summary: "job_1 $ x [exit 1]" }, "Looked up job_1  exit 1"],
  ["run_shell_background", { command: "npm start" }, { outcome: "nothing", why: { code: "already_running" } }, "Start npm start in the background  it runs already"],
  ["check_shell_job", { job_id: "job_1" }, { why: { code: "job_running" }, summary: "job_1 $ x [running 3s]" }, "Looked up job_1  still running"],
  ["dispatch_parallel", { tasks: ["a", "b"] }, { why: { code: "agents_tests_fail", n: 2, of: 2, red: 1 } }, "Gave a sub-agent a, b  2 of 2 finished, tests fail in 1"],
  ["git_commit", { message: "x" }, { outcome: "nothing", why: { code: "nothing_to_commit" } }, "Ran git commit  nothing to commit"],
  ["write_file", { file_path: "a.py" }, { ok: false, outcome: "not_run", why: { code: "plan_mode" } }, "write_file  not run: plan mode is on"],
  ["read_file", { path: "/p/src/a.py" }, {}, "Read src/a.py"],
  ["read_file", { path: "/pp/a.py" }, {}, "Read /pp/a.py"],
  ["browser_navigate", { url: "x.org" }, { ok: false, outcome: "not_run", summary: "not run: Network access is off. Turn it on in Settings > Server & network > Network access, or run: localm config net_mode ask." },
    "Open x.org  not run: Network access is off. Turn it on in Settings > Server & network > Network access."],
  ["tickets_create", { path: "x" }, {}, "tickets_create x"],
  ["tickets_create", {}, { ok: false, outcome: "failed", summary: "ERROR: no such board" }, "tickets_create  no such board"],
  ["read_file", { path: "a" }, { ok: false, outcome: "not_run", why: { code: "brand_new" }, summary: "not run: the moon is full" }, "Read a  not run: the moon is full"],
];

test("the line of a step says what was done only when it was done", () => {
  for (const [tool, args, end, line] of LINES) {
    const a = app();
    const done = a.call(tool, args);
    if (end) done(end);
    assert.deepEqual(a.steps(), [line]);
  }
});

test("a new file is created, one that was empty is changed, and a changed line that starts with -- is counted", () => {
  const a = app();
  const all = { diff: "--- a/n\n+++ b/n\n@@ -0,0 +1,2 @@\n+a\n+b\n" };
  a.call("write_file", { path: "n" }, all)({ files: ["n"], created: ["n"] });
  a.call("write_file", { path: "n" }, all)({ files: ["n"] });
  a.call("edit_files", {})({ files: ["n", "m"], created: ["n"] });
  assert.deepEqual(a.steps(), ["Created n  +2  -0", "Changed n  +2  -0", "Changed n, m"]);
  assert.deepEqual({ ...a.w.diffCounts("--- a/x\n+++ b/x\n@@ -1,2 +1 @@\n--- old\n-b\n+++ new\n\\ No newline at end of file\n") },
    { added: 1, removed: 2 });
});

test("the folded line never counts what did not happen and keeps what stayed unchecked", () => {
  const fold = (...steps) => {
    const a = app();
    for (const [tool, args, end] of steps) a.call(tool, args)(end);
    a.end();
    return a.lines()[0];
  };
  const bad = (code, outcome = "not_run", more = {}) => ({ ok: false, outcome, why: { code }, ...more });
  assert.equal(fold(["run_shell", { command: "npm i" }, bad("declined", "declined")], ["read_file", { path: "a" }, {}]),
    "Read 1 file  npm i: you said no");
  assert.equal(fold(["run_tests", {}, { outcome: "not_run", why: { code: "dry_run" } }], ["edit_file", { path: "a" }, { outcome: "captured" }]),
    "  not run: dry run  a: kept as a patch, not written");
  assert.equal(fold(["edit_file", { path: "a" }, { files: ["a"], warnings: [{ code: "syntax_error" }] }], ["run_tests", {}, { outcome: "nothing", why: { code: "no_tests" } }]),
    "Changed 1 file, ran the tests  a: syntax error  no tests found");
  assert.equal(fold(["read_file", { path: "a" }, bad("not_found", "failed")], ["read_file", { path: "b" }, bad("not_found", "failed")], ["read_file", { path: "c" }, bad("disabled")]),
    "  3 steps failed or did not run");
  assert.equal(fold(["spawn_agent", { task: "docs" }, { outcome: "incomplete", why: { code: "agent_not_finished", n: 4 } }], ["read_file", { path: "a" }, {}]),
    "Read 1 file, 1 other step  docs: not finished, ended after 4 turns");
  assert.equal(fold(["edit_file", { path: "a" }, { outcome: "nothing", files: [] }], ["read_file", { path: "a" }, {}]),
    "Read 1 file");
  const kept = (path, more = {}) => ["edit_file", { path }, { outcome: "captured", ...more }];
  assert.equal(fold(kept("a"), kept("b", { warnings: [{ code: "syntax_error" }] }), kept("c")),
    "  3 changes kept as a patch, not written  b: syntax error");
  assert.equal(fold(["run_tests", {}, bad("build_failed", "failed")], ["read_file", { path: "a" }, {}]),
    "Read 1 file  the build failed, no test ran");
  assert.equal(fold(["check_shell_job", { job_id: "job_1" }, bad("exit", "done", { why: { code: "exit", n: 1 } })], ["read_file", { path: "a" }, {}]),
    "Read 1 file, 1 other step  job_1: exit 1");
  assert.equal(fold(["edit_files", {}, { ok: false, outcome: "failed", files: ["a"], summary: "ERROR: disk full" }], ["read_file", { path: "b" }, {}]),
    "Read 1 file, changed 1 file  a: disk full", "a file that did change is counted although the step failed");
  assert.equal(fold(["read_file", { path: "a.py" }, {}], ["read_file", { path: "./a.py" }, {}], ["read_file", { path: "/p/a.py" }, {}]),
    "Read 1 file", "one file under three names is one file");
  assert.equal(fold(["dispatch_parallel", { tasks: ["a"] }, { why: { code: "agents_tests_fail", n: 1, of: 1, red: 1 } }], ["read_file", { path: "a" }, {}]),
    "Read 1 file, 1 other step  a: 1 of 1 finished, tests fail in 1");
  assert.equal(fold(["git_commit", {}, { outcome: "nothing", why: { code: "nothing_to_commit" } }], ["read_file", { path: "a" }, {}]),
    "Read 1 file, ran 1 command");
  assert.equal(fold(["run_shell", { command: "make test" }, { why: { code: "tests_unclear" } }], ["read_file", { path: "a" }, {}]),
    "Read 1 file, ran 1 command  make test: result unclear");
  assert.equal(fold(["set_todos", { items: ["[ ] a"] }, {}], ["set_todos", { items: ["[x] a"] }, {}]),
    "To-do list  1/1 done", "a run of nothing but lists still has a line");
});

test("tests that failed first and passed later say earlier, other tests do not mend them", () => {
  const red = { ok: false, outcome: "failed", why: { code: "tests_failed", n: 2 } };
  for (const [again, line] of [[{}, "Changed 1 file, ran the tests  earlier: 2 failed"],
    [{ path: "tests/one.py" }, "Changed 1 file, ran the tests  2 failed"]]) {
    const a = app();
    a.call("run_tests", {})(red);
    a.call("edit_file", { path: "a" })({ files: ["a"] });
    a.call("run_tests", again)();
    a.end();
    assert.deepEqual(a.lines(), [line]);
  }
});

test("several failures that were mended later are all counted", () => {
  const a = app();
  const red = { ok: false, outcome: "failed", why: { code: "exit", n: 1 } };
  for (const command of ["ruff check", "pytest"]) a.call("run_shell", { command })(red);
  for (const command of ["ruff check", "pytest"]) a.call("run_shell", { command })();
  a.end();
  assert.deepEqual(a.lines(), ["Ran 4 commands  earlier: 2 steps failed or did not run"]);
});

test("every end of a task folds its steps, and one that never ended says so", () => {
  for (const end of [
    { type: "final", ok: false, text: "[stopped by user]", turns: 1, total_tokens: 1 },
    { type: "error", text: "boom" }, { type: "closed" }]) {
    const a = app();
    a.call("read_file", { path: "a" })();
    a.call("run_shell", { command: "ls" });
    a.tell(end);
    assert.equal(a.runs()[0].open, false, end.type);
    assert.deepEqual(a.lines(), ["Read 1 file  ls: no result"]);
    assert.equal(a.feedEl.querySelector(".feed-error")?.textContent.includes("boom") ?? false, end.type === "error");
  }
});

test("the error line of a task says the server's words as the page says them", () => {
  const a = app();
  a.tell({ type: "error", text: "The model server stopped. Start the server again, then run `localm coder --resume` to continue this session." });
  assert.match(a.feedEl.querySelector(".feed-error").textContent, /The model server stopped\. Start the server again, then press "Continue last session"\.$/);
});

test("one step alone does not fold", () => {
  const a = app();
  a.call("read_file", { path: "a" })();
  a.end();
  assert.ok(a.runs()[0].open);
  assert.deepEqual(a.steps(), ["Read a"]);
});

test("a run that is being read stays open, with its line to close it by hand", () => {
  for (const read of [
    (run) => { run.querySelector(".step").open = true; },
    (run) => { run.querySelector(".step > summary").tabIndex = 0; run.querySelector(".step > summary").focus(); },
    (run, a) => { a.w.document.getSelection().selectAllChildren(run.querySelector(".step")); }]) {
    const a = app();
    a.call("read_file", { path: "a" })();
    a.call("read_file", { path: "b" })();
    read(a.runs()[0], a);
    a.end();
    assert.ok(a.runs()[0].open);
    assert.deepEqual(a.lines(), ["Read 2 files"]);
    assert.ok(!a.runs()[0].classList.contains("running"), "the folded line is shown");
  }
});

test("a waiting question is never folded away and does not end its run", () => {
  const a = app();
  a.call("read_file", { path: "a" })();
  const done = a.call("run_shell", { command: "ls" });
  a.tell({ type: "confirm_request", confirm_id: "q", tool: "run_shell", args: {} });
  a.w.foldRuns(a.s, true);
  assert.ok(a.runs()[0].open);
  a.tell({ type: "confirm_resolved", confirm_id: "q", approved: true });
  done();
  a.end();
  assert.deepEqual(a.lines(), ["Read 1 file, ran 1 command"]);
});

test("a run with a question that waits after its steps does not fold", () => {
  const a = app();
  a.call("read_file", { path: "a" })();
  a.call("read_file", { path: "b" })();
  a.tell({ type: "confirm_request", confirm_id: "q", tool: "continue", args: {} });
  const [run] = a.runs();
  assert.ok(run.contains(a.feedEl.querySelector(".confirm-card")));
  a.w.foldSteps(run);
  assert.ok(run.open && run.classList.contains("running"));
});

test("a run folds after its question was answered with the keyboard on it", () => {
  const a = app();
  const done = a.call("run_shell", { command: "ls" });
  a.tell({ type: "confirm_request", confirm_id: "q", tool: "run_shell", args: {}, call_id: "c1" });
  a.feedEl.querySelector(".confirm-card").focus();
  a.tell({ type: "confirm_resolved", confirm_id: "q", approved: true });
  assert.equal(a.w.document.activeElement, a.feedEl.querySelector(".step > summary"));
  done();
  a.call("read_file", { path: "a" })();
  a.end();
  assert.equal(a.runs()[0].open, false);
  assert.equal(a.w.document.activeElement, a.runs()[0].firstElementChild, "the keyboard goes on from the folded line");
});

test("a session played back folds like the live one, also after an answered question", () => {
  const a = app();
  const at = sized(a, 0);
  a.s.replaying = true;
  let n = 0;
  longTask(a, (tool) => a.tell(
    { type: "confirm_request", confirm_id: `q${++n}`, tool, args: {} },
    { type: "confirm_resolved", confirm_id: `q${n}`, tool, approved: true }));
  a.tell({ type: "replay_done" });
  assert.ok(a.runs().every((run) => !run.open));
  assert.equal(at.top, a.feedEl.scrollHeight - 300);
});

/** Give the feed a size: 300 px in sight, scrolled to *top*. A line is 100 px
 *  high, an open run as high as its steps. */
function sized(a, top) {
  const at = { top, shown: 300 };
  const height = (nodes) => 100 * nodes.reduce((sum, n) =>
    sum + (n.classList.contains("steps") && n.open ? n.lastChild.children.length : 1), 0);
  const all = () => (at.shown ? height([...a.feedEl.children]) : 0);
  Object.defineProperty(a.feedEl, "clientHeight", { get: () => at.shown });
  Object.defineProperty(a.feedEl, "scrollHeight", { get: all });
  Object.defineProperty(a.feedEl, "scrollTop", { get: () => at.top, set: (v) => { at.top = Math.max(0, Math.min(v, all() - at.shown)); } });
  a.w.HTMLElement.prototype.getBoundingClientRect = function rect() {
    if (this === a.feedEl) return { top: 0, bottom: at.shown };
    const nodes = [...a.feedEl.children];
    const before = height(nodes.slice(0, nodes.indexOf(this))) - at.top;
    return { top: before, bottom: before + height([this]) };
  };
  return at;
}

function threeRuns(a) {
  for (let run = 0; run < 3; run++) {
    a.say("text");
    for (let n = 0; n < 4; n++) a.call("read_file", { path: `f${run}${n}` })();
  }
}

test("whoever has scrolled up keeps the lines in sight and the place", () => {
  const a = app();
  const at = sized(a, 0);
  a.tell({ type: "user", text: "go" });
  at.top = 0;
  threeRuns(a);
  const runs = a.runs();
  at.shown = 0;
  for (const run of runs) { run.classList.add("running"); run.open = true; }
  at.shown = 300;
  a.s.runs = [...runs];
  a.s.steps = runs[2];
  at.top = 700;                       // go, text, 4 steps, text | 4 steps
  const seen = runs[1].getBoundingClientRect().top;
  a.w.foldRuns(a.s);
  assert.deepEqual([runs[0].open, runs[1].open], [false, true], "only what lies above folds");
  assert.equal(runs[1].getBoundingClientRect().top, seen, "what is in sight stands still");
  a.feedEl.scrollTop = 1e6;
  a.w.foldRuns(a.s);
  assert.equal(runs[1].open, false, "at the end of the feed the rest folds");
});

test("a run with a step still at work stays open until its result is there", () => {
  const a = app();
  a.call("read_file", { path: "a" })();
  const done = a.call("run_shell", { command: "make" });
  a.tell({ type: "user", text: "and hurry", queued: true });
  a.w.foldShownRuns();
  assert.ok(a.runs()[0].open);
  done({ ok: false, outcome: "failed", why: { code: "exit", n: 2 } });
  a.end();
  assert.deepEqual(a.lines(), ["Read 1 file, ran 1 command  make: exit 2"]);
});

test("a step without a result is still told when its run folds later", () => {
  const a = app();
  const at = sized(a, 0);
  a.call("read_file", { path: "a" })();
  a.call("run_shell", { command: "ls" });
  for (const text of ["a", "b", "c", "d", "e", "f"]) a.tell({ type: "user", text, queued: true });
  at.top = 0;
  a.end();
  assert.ok(a.runs()[0].open, "it is in sight");
  a.feedEl.scrollTop = 1e6;
  a.w.foldRuns(a.s);
  assert.deepEqual(a.lines(), ["Read 1 file  ls: no result"]);
});

test("a task sent from another device is followed, unless somebody has scrolled up", () => {
  for (const [top, end] of [[1e6, true], [0, false]]) {
    const a = app();
    const at = sized(a, 0);
    for (let n = 0; n < 6; n++) a.tell({ type: "info", text: `line ${n}` });
    a.feedEl.scrollTop = top;
    a.tell({ type: "user", text: "go on" });
    assert.equal(at.top === a.feedEl.scrollHeight - 300, end);
  }
});

test("a conversation that is not on screen folds by where it was left", () => {
  for (const follows of [true, false]) {
    const a = app();
    sized(a, 0).shown = 0;
    a.s.follows = follows;
    threeRuns(a);
    assert.equal(a.runs()[0].open, !follows);
  }
});

test("a session played back while it is hidden follows its end again", () => {
  const a = app();
  sized(a, 0).shown = 0;
  a.s.follows = false;
  a.w._resetSessionView(a.s);
  threeRuns(a);
  assert.equal(a.runs()[0].open, false);
});

test("a question right after a text folds the steps before it", () => {
  const a = app();
  a.call("read_file", { path: "a" })();
  a.call("read_file", { path: "b" })();
  a.say("May I go on?");
  a.tell({ type: "confirm_request", confirm_id: "q", tool: "continue", args: {} });
  assert.deepEqual(a.lines(), ["Read 2 files"]);
});

test("the end of a task is read out once, and not when it is played back", () => {
  const a = app();
  const said = () => a.w.document.getElementById("coder-announce").textContent;
  a.s.replaying = true;
  a.end();
  assert.equal(said(), "");
  a.tell({ type: "replay_done" });
  a.end();
  assert.equal(said(), a.feedEl.lastElementChild.textContent);
});

test("thoughts without a text stand among the steps and split no run", () => {
  const a = app();
  for (const path of ["a", "b"]) {
    a.tell({ type: "reasoning", text: "hm" }, { type: "token", text: "\n\n" });
    a.call("read_file", { path })();
  }
  a.end();
  assert.deepEqual(a.lines(), ["Read 2 files"]);
  assert.equal(a.runs()[0].querySelectorAll(".think-block").length, 2);
  assert.equal(a.feedEl.querySelectorAll(".msg-row.assistant").length, 0);
});

test("an opened step holds the tool, every argument, the change and the output", () => {
  const a = app();
  a.call("write_file", { path: "a.py", content: "TEXT", allow_shrink: true }, { diff: diff("a.py", 1, 1) })(
    { files: ["a.py"], output: "wrote it", duration_s: 1.26 });
  a.call("tickets_create", { board: "x", tags: ["one", "two"] })({ output: "made" });
  const [first, second] = [...a.feedEl.querySelectorAll(".step-body")].map((n) => n.textContent);
  for (const part of ["write_file", "1.3", "a.py", "allow_shrink", "true", "-x", "+y", "wrote it"]) assert.ok(first.includes(part), part);
  for (const part of ["tickets_create", "board", "x", "tags", "one", "two", "made"]) assert.ok(second.includes(part), part);
  a.call("write_file", { path: "b.py", content: "NO DIFF" })({ ok: false, outcome: "not_run", why: { code: "disabled" } });
  assert.ok(a.feedEl.querySelectorAll(".step-body")[2].textContent.includes("NO DIFF"));
});

test("only a reason somebody should look at has a colour", () => {
  const tone = (tool, end) => {
    const a = app();
    a.call(tool, { command: "x" })(end);
    return a.feedEl.querySelector(".note").className;
  };
  assert.equal(tone("run_shell_background", { outcome: "nothing", why: { code: "already_running" } }), "note");
  assert.equal(tone("git_commit", { outcome: "nothing", why: { code: "nothing_to_commit" } }), "note");
  assert.equal(tone("run_tests", { outcome: "nothing", why: { code: "no_tests" } }), "note warn");
  assert.equal(tone("check_shell_job", { ok: false, outcome: "done", why: { code: "exit", n: 1 } }), "note bad");
  assert.equal(tone("check_shell_job", { outcome: "done", why: { code: "job_running" } }), "note");
});

test("the frequent arguments have names in the language of the page, the others keep theirs", async () => {
  const a = app();
  await a.w.applyLanguage("de");
  const names = () => [...a.feedEl.querySelectorAll(".step:last-child dt")].map((n) => n.textContent);
  a.call("tickets_create", { command: "x", path: "x", pattern: "x", query: "x", url: "x", glob: "x", constructor: "x" })({});
  assert.deepEqual(names(), ["Werkzeug", "Befehl", "Pfad", "Muster", "Suchwörter", "Adresse", "glob", "constructor"]);
});

test("the time limit of a command is told in seconds, another tool's timeout as it is called", async () => {
  const a = app();
  await a.w.applyLanguage("de");
  a.call("run_shell", { command: "x", timeout: 600, cwd: "../other" })({});
  a.call("mcp_wait", { timeout: 600 })({});
  const rows = [...a.feedEl.querySelectorAll(".step")].map((n) => [...n.querySelectorAll("dt,dd")].slice(2).map((x) => x.textContent));
  assert.deepEqual(rows, [["Befehl", "x", "Höchstens", "600 Sekunden", "Ordner", "../other"], ["timeout", "600"]]);
});

test("a change too large to show says how many files are left out, and the folded line counts all", () => {
  const a = app();
  a.call("search_replace", { pattern: "x", replacement: "y" })(
    { files: ["a", "b"], files_total: 900, diff: diff("a", 1, 1), diff_left_out: 899 });
  a.call("search_replace", { pattern: "x", replacement: "y", dry_run: true })({ files: [], why: { code: "would_change", n: 4, files: 2 } });
  a.end();
  assert.match(a.feedEl.querySelector(".step-body").textContent, /Too large to show here: the changes in 899 files$/);
  assert.deepEqual(a.lines(), ["Searched the project, changed 900 files"]);
});

test("help for a search that had trouble stands outside the steps", () => {
  const a = app();
  a.call("read_file", { path: "a" })();
  a.call("web_search", { query: "q" })({ ok: false, outcome: "failed", summary: "ERROR: x",
    notice: { asked: [{ service: "s", label: "S", reason: "bad_key" }] } });
  a.end();
  const offer = a.feedEl.querySelector(".feed-offer");
  assert.ok(offer && !offer.closest(".steps"));
});

test("help for a search splits no run, and a search that never ran offers none", () => {
  const a = app();
  a.call("web_search", { query: "q" })({ ok: false, outcome: "failed", summary: "ERROR: x" });
  a.call("read_file", { path: "a" })();
  assert.equal(a.runs().length, 1);
  const b = app();
  b.call("web_search", { query: "q" })({ ok: false, outcome: "declined", why: { code: "declined" } });
  b.call("read_file", { path: "a" })();
  assert.equal(b.runs().length, 1);
  assert.equal(b.feedEl.querySelector(".feed-offer"), null);
});

test("a session that is played back looks the same and is exported once, with its texts", () => {
  const a = app();
  longTask(a);
  const live = a.lines();
  const log = a.s.eventLog.length;
  a.w._resetSessionView(a.s);
  assert.equal(a.feedEl.children.length, 0);
  longTask(a);
  assert.deepEqual(a.lines(), live);
  assert.equal(a.s.eventLog.length, log);
  const text = a.w.coderLogToMarkdown(a.s.eventLog, "# h");
  assert.equal(text.split("add and sub are swapped.").length, 2);
});

test("every verb, reason and part of the folded line has a text in every language", () => {
  const { w } = app();
  const catalogs = Object.fromEntries(["de", "es", "fr"].map((id) =>
    [id, JSON.parse(readFileSync(join(STATIC, "i18n", `${id}.json`), "utf-8"))]));
  const verbs = new Set(Object.values(w.TOOLS).map(([verb]) => verb).filter((v) => v !== "todos"));
  for (const verb of [...verbs, "create", "lookAll"]) {
    for (const form of ["do", "done"]) {
      const key = `coder.step.${verb}.${form}`;
      assert.ok(w.I18N_EN[key], key);
      for (const [id, catalog] of Object.entries(catalogs)) assert.ok(catalog[key], `${id} ${key}`);
    }
  }
});

/** The events of *log* as a resumed conversation sends them. */
const asKept = (log) => [...log.filter((ev) => !["token", "turn"].includes(ev.type)).map((ev) => ({ ...ev, kept: true })), { type: "kept_end" }];

test("a resumed conversation reads word for word as it did live, and its last run is folded", () => {
  const live = app();
  const log = [];
  const tell = live.tell;
  live.tell = (...events) => { log.push(...events); tell(...events); };
  longTask(live);
  live.call("read_file", { path: "a" })({ output: "TEXT" });
  live.call("run_shell", { command: "ls" });
  live.s.phaseKey = "";
  const again = app();
  again.tell(...asKept(log));
  tell({ type: "kept_end" });
  assert.deepEqual(again.lines(), live.lines());
  assert.deepEqual(again.steps(), live.steps());
  assert.match(again.steps().at(-1), /no result$/);
  assert.deepEqual(again.runs().map((run) => run.open), live.runs().map(() => false));
  assert.equal(again.feedEl.querySelector(".feed-final").textContent, live.feedEl.querySelector(".feed-final").textContent);
  assert.ok(again.feedEl.textContent.includes("TEXT"));
});

test("a resumed conversation starts nothing: no picture, no help for a search, no notice, no state", async () => {
  const calls = [];
  const a = app();
  a.w.fetch = async (url) => { calls.push(String(url)); return { ok: true, status: 200, json: async () => ({}) }; };
  a.s.busy = false;
  a.s.inlineBrowserAttempted = false;
  a.s.info.turns = 1;
  a.tell(...asKept([
    { type: "tool_call", tool: "browser_navigate", args: { url: "x.org" }, call_id: "kept0" },
    { type: "tool_result", tool: "browser_navigate", ok: true, outcome: "done", call_id: "kept0" },
    { type: "tool_call", tool: "web_search", args: { query: "q" }, call_id: "kept1" },
    { type: "tool_result", tool: "web_search", ok: false, outcome: "failed", call_id: "kept1" },
    { type: "final", ok: true, text: "Done.", turns: 9, total_tokens: 90 },
    { type: "error", text: "broke off" },
  ]));
  await new Promise((r) => setTimeout(r, 5));
  assert.deepEqual(calls.filter((url) => /browser|coder/.test(url)), []);
  assert.equal(a.s.inlineBrowserAttempted, false, "the next real browser step still shows its picture");
  assert.equal(a.feedEl.querySelector(".feed-offer"), null);
  assert.equal(a.w.document.getElementById("toast").textContent, "");
  assert.equal(a.w.document.getElementById("coder-announce").textContent, "");
  assert.deepEqual([a.s.busy, a.s.info.turns], [false, 1]);
  assert.match(a.feedEl.textContent, /broke off/);
});

test("an answered question of a resumed conversation is a line, with its step or alone", () => {
  const a = app();
  a.tell(
    { type: "tool_call", tool: "run_shell", args: { command: "npm i" }, call_id: "kept0", kept: true },
    { type: "asked", tool: "run_shell", args: { command: "npm i" }, call_id: "kept0", exact: true, exact_reason: "WHY", approved: false, kept: true },
    { type: "tool_result", tool: "run_shell", ok: false, outcome: "declined", why: { code: "declined" }, call_id: "kept0", kept: true },
    { type: "asked", tool: "run_shell", args: { command: "ls" }, agent: "kid", approved: true, kept: true },
    { type: "kept_end" });
  assert.equal(a.feedEl.querySelector(".confirm-card"), null);
  assert.deepEqual(a.steps(), ["Run npm i  you said no"]);
  assert.ok(a.feedEl.querySelector(".step-body").textContent.includes("WHY"));
  assert.equal(a.feedEl.querySelector(".answer > summary").textContent, "kid: Run lsallowed");
  assert.equal(a.w.document.title.includes("Answer needed"), false);
});

test("an undone change says so at its step and in the folded line, live and resumed", () => {
  const log = [
    { type: "tool_call", tool: "edit_file", args: { path: "a" }, call_id: "c1" }, { type: "tool_result", tool: "edit_file", ok: true, outcome: "done", files: ["a"], call_id: "c1" },
    { type: "tool_call", tool: "read_file", args: { path: "b" }, call_id: "c2" }, { type: "tool_result", tool: "read_file", ok: true, outcome: "done", call_id: "c2" },
    { type: "final", ok: true, text: "", turns: 1, total_tokens: 1 },
    { type: "undone", call_id: "c1", why: { code: "undone" }, text: "Undid edit_file: a" }];
  for (const events of [log, asKept(log)]) {
    const a = app();
    a.tell(...events);
    assert.deepEqual(a.steps(), ["Changed a  undone", "Read b"]);
    assert.deepEqual(a.lines(), ["Read 1 file, changed 1 file  a: undone"]);
    assert.match(a.feedEl.lastElementChild.textContent, /Undid edit_file: a/);
  }
});

test("the change of a refused question is in its step or its line", () => {
  const a = app();
  const q = { tool: "edit_files", args: { edits: [] }, diff: diff("a.py", 1, 1), approved: false, kept: true };
  a.tell({ type: "tool_call", tool: "edit_files", args: { edits: [] }, call_id: "kept0", kept: true }, { type: "asked", ...q, call_id: "kept0" },
    { type: "tool_result", tool: "edit_files", ok: false, outcome: "declined", why: { code: "declined" }, call_id: "kept0", kept: true },
    { type: "asked", ...q, agent: "kid", note: "WHY" }, { type: "kept_end" });
  assert.equal(a.feedEl.querySelectorAll(".step .diff").length, 1);
  assert.equal(a.feedEl.querySelectorAll(".answer .diff").length, 1);
  assert.match(a.feedEl.querySelector(".answer").textContent, /WHY/);
});

test("a kept click on keep fixing is in the language of the page and offers nothing", async () => {
  const a = app();
  await a.w.applyLanguage("de");
  a.tell({ type: "final", ok: false, end: "tests fail", tests: { red: [{ tests: ["test_a"] }] }, turns: 1, total_tokens: 1, kept: true },
    { type: "user", text: "Keep fixing", keep_fixing: true, kept: true }, { type: "kept_end" });
  assert.equal(a.feedEl.querySelector(".msg-row.user .msg-body").textContent, a.w.t("coder.final.keepFixing"));
  assert.notEqual(a.w.t("coder.final.keepFixing"), "Keep fixing");
  assert.equal(a.feedEl.querySelector(".feed-final button"), null);
});

test("two kept texts in a row are both shown", () => {
  const a = app();
  a.tell({ type: "assistant_text", text: "I changed it.", kept: true }, { type: "assistant_text", text: "Done.", kept: true }, { type: "kept_end" });
  assert.match(a.feedEl.textContent, /I changed it\.[^]*Done\./);
});

test("the page says where the kept steps begin", () => {
  const a = app();
  a.tell({ type: "history", role: "user", text: "Old", kept: true }, { type: "earlier", kept: true }, { type: "kept_end" });
  assert.equal(a.feedEl.lastElementChild.textContent, "The steps are kept from here on.");
});

for (const [why, says] of [["session", "Sie haben das für diese Sitzung zugelassen."],
  ["read_only", "Der Befehl liest nur innerhalb des Projekts."],
  ["auto_approve", "Sie haben Änderungen, Löschen und Befehle ohne Rückfrage zugelassen."],
  ["trusted", "Dieser MCP-Server ist in der Konfiguration des Projekts als vertrauenswürdig eingetragen (trusted = true)."]]) {
  test(`an opened step says why it ran without a question: ${why}`, async () => {
    const a = app();
    await a.w.applyLanguage("de");
    a.call("run_shell", { command: "echo eins" })({ unasked: why });
    a.end();
    const rows = [...a.feedEl.querySelectorAll(".step-body dl dt")].map((n) => [n.textContent, n.nextElementSibling.textContent]);
    assert.deepEqual(rows.find(([name]) => name === "Ohne Rückfrage"), ["Ohne Rückfrage", says]);
    assert.deepEqual([...a.feedEl.querySelectorAll(".step-body dd.said")].map((n) => n.textContent), [says], "a sentence, not in the font of a command");
    assert.equal(a.feedEl.querySelectorAll(".feed-info").length, 0, "no line of its own in the conversation");
  });
}

test("a step that was asked about, and one with a reason this page does not know, have no such row", () => {
  const a = app();
  a.call("run_shell", { command: "make" })();
  a.call("run_shell", { command: "make b" })({ unasked: "later" });
  assert.ok(![...a.feedEl.querySelectorAll(".step-body dt")].some((n) => n.textContent === "Without asking"));
});

test("a sub-agent's command that ran without a question is said in the person's language", async () => {
  const a = app();
  await a.w.applyLanguage("de");
  a.tell({ type: "info", code: "child_unasked", name: "tester", command: "echo eins", text: "sub-agent 'tester': echo eins ran without asking" });
  assert.deepEqual([...a.feedEl.querySelectorAll(".feed-info")].map((n) => n.textContent),
    ["Unteragent „tester“: echo eins ohne Rückfrage ausgeführt"]);
});

test("what a sub-agent did besides commands is said with the words of a step, also in the export", async () => {
  const a = app();
  await a.w.applyLanguage("de");
  const told = (tool, args) => ({ type: "info", code: "child_unasked_step", name: "tester", tool, args, text: "x" + tool });
  const events = [told("write_file", { path: "a.txt" }), told("edit_files", { edits: [{ path: "b.py" }] }), told("mcp_s_look", {})];
  a.tell(...events);
  const says = ["Unteragent „tester“: a.txt geändert, ohne Rückfrage", "Unteragent „tester“: b.py geändert, ohne Rückfrage",
    "Unteragent „tester“: mcp_s_look, ohne Rückfrage"];
  assert.deepEqual([...a.feedEl.querySelectorAll(".feed-info")].map((n) => n.textContent), says);
  assert.deepEqual(a.w.coderLogToMarkdown(events, "# x").split("\n").filter((l) => l.startsWith("> ")), says.map((l) => "> " + l));
});

test("the export says which command ran without a question", () => {
  const { w } = app();
  const text = w.coderLogToMarkdown([
    { type: "tool_call", tool: "run_shell", args: { command: "make" }, call_id: "1" },
    { type: "tool_result", tool: "run_shell", call_id: "1", ok: true, summary: "$ make", unasked: "session" },
    { type: "tool_call", tool: "run_shell", args: { command: "make b" }, call_id: "2" },
    { type: "tool_result", tool: "run_shell", call_id: "2", ok: true, summary: "$ make b" }], "# x");
  assert.deepEqual(text.split("\n").filter((l) => l.includes("$ make")).map((l) => l.endsWith("(Without asking)")), [true, false]);
});
