// SPDX-License-Identifier: AGPL-3.0-or-later
/* localm GUI - the coder's steps as lines of text.
 *
 * A step is one tool call: the tool_call event and, once it came, its
 * tool_result. What became of it is the result's `outcome` and `why`, never
 * read out of its summary. The line and the folded line of a run of steps take
 * their words from the table TOOLS. A tool that is not in it (an MCP or plugin
 * tool) is shown by its own name.
 */
"use strict";

import { el } from "./helpers.js";
import { hasKey, t, tn } from "./i18n.js";
import { iconEl } from "./icons.js";
import { pageText } from "./remedies.js";

const slashes = (path) => String(path ?? "").replace(/\\/g, "/").replace(/^(\.\/)+(?=.)/, "");
/** *path* as seen from the project folder *cwd*, unchanged outside of it. */
function inProject(path, cwd) {
  const root = cwd ? slashes(cwd).replace(/\/$/, "") + "/" : "";
  return root && path.toLowerCase().startsWith(root.toLowerCase()) ? path.slice(root.length) || "." : path;
}
const someNames = (list, total = list.length) => list.slice(0, 3).join(", ") + (total > 3 ? ` +${total - 3}` : "");
const editedPaths = (a) => someNames([...new Set((Array.isArray(a.edits) ? a.edits : []).map((e) => slashes(e?.path)))]);
const parallelTasks = (a) => someNames((Array.isArray(a.tasks) ? a.tasks : []).map((x) => String(x?.task ?? x?.name ?? x)));
const git = (words) => () => `git ${words}`;

/** Tool name -> [verb, what the call is about (from its arguments), what it
 *  counts as in the folded line]. The texts are coder.step.<verb>.do / .done. */
export const TOOLS = {
  read_file: ["read", (a) => slashes(a.path), "read"],
  read_env: ["read", (a) => slashes(a.path || ".env"), "read"],
  fetch_url: ["read", (a) => a.url, "web"],
  list_dir: ["look", (a) => slashes(a.path), "search"],
  tree: ["look", (a) => slashes(a.path), "search"],
  outline_file: ["look", (a) => slashes(a.path), "read"],
  grep: ["search", (a) => a.pattern, "search"],
  search_files: ["search", (a) => a.pattern, "search"],
  find_references: ["search", (a) => a.symbol, "search"],
  rag_search: ["search", (a) => a.query, "search"],
  write_file: ["change", (a) => slashes(a.path), "change"],
  edit_file: ["change", (a) => slashes(a.path), "change"],
  edit_files: ["change", editedPaths, "change"],
  patch_file: ["change", (a) => slashes(a.path), "change"],
  search_replace: ["change", (a) => slashes(a.glob || "**/*"), "change"],
  edit_notebook_cell: ["change", (a) => slashes(a.path), "change"],
  generate_image: ["create", (a) => slashes(a.output_path || a.prompt), "other"],
  browser_screenshot: ["create", (a) => slashes(a.output_path || "screenshot"), "web"],
  run_shell: ["run", (a) => a.command, "run"],
  run_shell_background: ["start", (a) => a.command, "run"],
  kill_shell_job: ["stop", (a) => a.job_id, "other"],
  run_tests: ["tests", () => "", "tests"],
  git_status: ["run", git("status"), "run"],
  git_diff: ["run", git("diff"), "run"],
  git_log: ["run", git("log"), "run"],
  git_commit: ["run", git("commit"), "run"],
  git_push: ["run", git("push"), "run"],
  git_create_branch: ["run", (a) => `git branch ${a.name || ""}`.trim(), "run"],
  web_search: ["web", (a) => a.query, "web"],
  browser_navigate: ["open", (a) => a.url, "web"],
  browser_read: ["browser", () => "read", "web"],
  browser_click: ["browser", (a) => `click ${a.selector || ""}`.trim(), "web"],
  browser_fill: ["browser", (a) => `fill ${a.selector || ""}`.trim(), "web"],
  browser_console: ["browser", () => "console", "web"],
  browser_network: ["browser", () => "network", "web"],
  browser_close: ["browser", () => "close", "web"],
  spawn_agent: ["agent", (a) => a.task, "other"],
  spawn_agent_background: ["agent", (a) => a.task, "other"],
  dispatch_parallel: ["agent", parallelTasks, "other"],
  schedule_job: ["job", (a) => a.name, "other"],
  check_shell_job: ["lookup", (a) => a.job_id, "other"],
  check_agent_job: ["lookup", (a) => a.job_id, "other"],
  read_output: ["lookup", (a) => a.id, "other"],
  search_tools: ["lookup", (a) => a.query, "other"],
  list_skills: ["lookup", () => "skills", "other"],
  use_skill: ["lookup", (a) => a.name, "other"],
  rag_list_collections: ["lookup", () => "collections", "other"],
  set_todos: ["todos", () => "", ""],
  read_todos: ["todos", () => "", ""],
  enter_plan_mode: ["planOn", () => "", ""],
  exit_plan_mode: ["plan", () => "", ""],
  ask_user: ["ask", (a) => a.question, "other"],
};

/** The state of a to-do list: progress plus the item being worked on,
 *  so the user sees the model's plan move without opening the card. Mirrors
 *  todos_summary() in coder/tools/tasks.py; "" for anything that is not a todo
 *  list. Markers: [x] done, [>] in progress, anything else pending. */
export function todoHint(items) {
  if (!Array.isArray(items) || !items.length) return "";
  const lines = items.map((t) =>
    String(t && typeof t === "object" ? (t.text ?? "") : (t ?? "")).trim());
  const done = lines.filter((l) => /^\[[xXvV✓✔]\]/.test(l)).length;
  const active = lines.find((l) => /^\[[>*~@]\]/.test(l)) || "";
  const label = t("coder.todo.progress", { done, total: lines.length });
  return active ? `${label} · ${active.replace(/^\[.\]\s*/, "")}` : label;
}

/** Reasons with which a command or a test run did run. */
const RAN = new Set(["exit", "tests_failed", "tests_red", "time_limit", "stopped"]);
/** Reasons of a call that worked and reports something that did not. */
const BAD_NEWS = new Set(["agent_failed", "agent_not_finished", "agent_stopped",
  "job_failed", "exit", "tests_failed", "tests_red"]);
/** Reasons why there was nothing to do that need nobody's attention. */
const NO_MATTER = new Set(["nothing_to_commit", "no_browser", "already_running"]);
const UNSURE_NEWS = new Set(["agent_tests_fail", "agents_tests_fail", "tests_unclear"]);

// A character that cannot be seen, that shows as a gap or that turns the direction of
// writing, but not the joiner inside an emoji of several parts.
const UNSEEN = /(?!(?<=[\p{Extended_Pictographic}\p{Emoji_Modifier}\u{fe0f}])\u{200d}\p{Extended_Pictographic})[\p{Cc}\p{Cf}\p{Zl}\p{Zp}\u{34f}\u{115f}\u{1160}\u{17b4}\u{17b5}\u{180b}-\u{180f}\u{2800}\u{3164}\u{fe00}-\u{fe0e}\u{ffa0}\u{e0100}-\u{e01ef}]/gu;

/** *text* with every character that cannot be seen written out as its number. */
export const seen = (text) => String(text ?? "").replace(/\r\n/g, "\n").replace(UNSEEN, (c) => (c === "\n" || c === "\t" ? c
  : `\\u${c.codePointAt(0) > 0xffff ? `{${c.codePointAt(0).toString(16)}}` : c.codePointAt(0).toString(16).padStart(4, "0")}`));

const LINE_MAX = 160;
const oneLine = (text) => {
  const [line, ...more] = seen(text).trim().split("\n").map((l) => l.trim());
  if (line.length > LINE_MAX) return line.slice(0, LINE_MAX - 1) + "\u2026";
  return more.length ? line + " \u2026" : line;
};

/** The lines of a unified diff, each as [line, kind]: "add", "del", "hunk",
 *  "head" between two hunks, "" for a line that stays. */
function diffLines(diff) {
  let oldLeft = 0, newLeft = 0;
  return String(diff || "").split("\n").map((line) => {
    if (oldLeft <= 0 && newLeft <= 0) {
      const hunk = /^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@/.exec(line);
      if (hunk) { oldLeft = Number(hunk[1] ?? 1); newLeft = Number(hunk[2] ?? 1); }
      return [line, line.startsWith("@@") ? "hunk" : "head"];
    }
    if (line.startsWith("+")) { newLeft--; return [line, "add"]; }
    if (line.startsWith("-")) { oldLeft--; return [line, "del"]; }
    if (!line.startsWith("\\")) { oldLeft--; newLeft--; }
    return [line, ""];
  });
}

/** Lines a unified diff adds and removes, over all its files. */
export function diffCounts(diff) {
  const kinds = diffLines(diff).map(([, kind]) => kind);
  return { added: kinds.filter((k) => k === "add").length, removed: kinds.filter((k) => k === "del").length };
}

/** The files a unified diff changes. */
export const diffFiles = (diff) => diffLines(diff)
  .filter(([line, kind]) => kind === "head" && line.startsWith("+++ "))
  .map(([line]) => line.slice(4).replace(/^b\//, ""));

/** The server's reason in the language of the page, "" without one. */
function whyText(why) {
  const key = `coder.stepWhy.${why?.code}`;
  if (hasKey(key)) return t(key, why);
  return hasKey(`${key}.other`) ? tn(key, why.n, why) : "";
}

const serverWords = (end) => oneLine(pageText(String(end.summary || "").replace(/^ERROR: /, "")));

const filesOf = (call, end) => (end?.files || []).map((f) => inProject(slashes(f), call.cwd));

/** What the line of a step ({call, end, over}) says: the text `key` with `what` in it (without a
 *  key the bare tool name), and beside it `notes`, each {text, tone} with the
 *  tone "bad", "warn", "add", "del" or "". `ran` is false for a call that did
 *  not happen; `over` tells that the task ended without the result. */
export function stepWords({ call, end, over }) {
  const args = call.args && typeof call.args === "object" ? call.args : {};
  const [verb, about] = TOOLS[call.tool] || [];
  const outcome = end ? end.outcome || (end.ok ? "done" : "failed") : "";
  const code = end?.why?.code;
  const ran = (["done", "incomplete"].includes(outcome) && code !== "would_change")
    || (outcome === "nothing" && !["change", "start"].includes(verb))
    || (outcome === "failed" && RAN.has(code) && !end.why.building
      && ["run", "start", "tests"].includes(verb));
  const notes = [];
  const note = (text, tone = "") => { if (text) notes.push({ text, tone }); };
  let what = oneLine(about ? about(args)
    : args.path || args.command || args.pattern || args.url || args.query || "");
  if (["read", "look", "change"].includes(verb)) what = inProject(what, call.cwd);
  if (verb === "change" && end?.files?.length) what = someNames(filesOf(call, end), end.files_total);

  const diff = end?.diff || call.diff || "";
  if (verb === "change" && (outcome === "done" || outcome === "captured") && !end.diff_left_out) {
    const { added, removed } = diffCounts(diff);
    if (added || removed) { note(`+${added}`, "add"); note(`-${removed}`, "del"); }
  }
  if (verb === "todos") note(todoHint(args.items));
  const reason = whyText(end?.why);
  if (!end) note(over ? t("coder.step.noResult") : "", "warn");
  else if (outcome === "declined") note(reason, "bad");
  else if (outcome === "not_run") {
    const why = reason || serverWords(end).replace(/^not run: /, "");
    note(why ? t("coder.step.notRun", { why }) : t("coder.step.notRunPlain"), "bad");
  } else if (outcome === "captured") note(t("coder.step.captured"), "warn");
  else if (outcome === "failed" || outcome === "incomplete") note(reason || serverWords(end), "bad");
  else if (outcome === "nothing") {
    if (reason) note(reason, NO_MATTER.has(code) ? "" : "warn");
    else note(t(verb === "change" ? "coder.step.nothingChanged" : "coder.step.nothingFound"));
  } else if (reason) note(reason, BAD_NEWS.has(code) ? "bad" : UNSURE_NEWS.has(code) ? "warn" : "");
  else if (verb === "lookup" || verb === "stop") note(serverWords(end));
  for (const w of end?.warnings || []) note(whyText(w), "warn");

  let key = "";
  if (verb === "todos") key = "coder.step.todos";
  else if (verb) {
    let word = verb;
    if (verb === "look" && (!what || what === ".")) word = "lookAll";
    if (end?.created?.length && end.created.length === end.files?.length) word = "create";
    key = `coder.step.${word}.${ran ? "done" : "do"}`;
    if (!what && t(key).includes("{what}")) key = "";
  }
  return { key, what, notes, ran, running: !end && !over };
}

/** The folded line of *steps* ({call, end, over}): `text`, what was done, and
 *  `notes`, what failed, did not run or stays unchecked, with what came of the
 *  questions among them that belong to no step (*answers*, {text, tone}). */
export function foldWords(steps, answers = []) {
  const read = new Set(), changed = new Set();
  const patches = steps.filter((s) => s.end?.outcome === "captured").length;
  let unnamed = 0, ran = 0, other = 0, searched = false, tests = false, web = false;
  const bad = [], warn = [], earlier = [];
  const troubled = (notes) => notes.some((n) => n.tone === "bad" || n.tone === "warn");
  const same = (a, b) => a.call.tool === b.call.tool
    && JSON.stringify(a.call.args) === JSON.stringify(b.call.args);
  steps.forEach((step, at) => {
    const words = stepWords(step);
    const kind = (TOOLS[step.call.tool] || [])[2] ?? "other";
    if (words.ran) {
      if (kind === "read") read.add(words.what);
      else if (kind === "run") ran++;
      else if (kind === "search") searched = true;
      else if (kind === "tests") tests = true;
      else if (kind === "web") web = true;
      else if (kind && kind !== "change") other++;
    } else if (step.end?.why?.code === "would_change") searched = true;
    if (kind === "change") {
      const files = filesOf(step.call, step.end);
      for (const f of files) changed.add(f);
      unnamed += Math.max(0, (step.end?.files_total || 0) - files.length);
    }
    for (const { text, tone } of words.notes) {
      if (tone !== "bad" && tone !== "warn") continue;
      if (patches > 1 && text === t("coder.step.captured")) continue;
      const said = kind === "tests" || !words.what ? text : `${words.what}: ${text}`;
      const mended = steps.slice(at + 1).some((later) => same(later, step)
        && !troubled(stepWords(later).notes));
      (mended ? earlier : tone === "bad" ? bad : warn).push(said);
    }
  });
  for (const { text, tone } of answers) if (tone) (tone === "bad" ? bad : warn).push(text);
  const parts = [];
  if (read.size) parts.push(tn("coder.fold.read", read.size));
  if (searched) parts.push(t("coder.fold.search"));
  if (changed.size) parts.push(tn("coder.fold.change", changed.size + unnamed));
  if (ran) parts.push(tn("coder.fold.run", ran));
  if (tests) parts.push(t("coder.fold.tests"));
  if (web) parts.push(t("coder.fold.web"));
  if (other) parts.push(tn("coder.fold.other", other));
  const joined = parts.join(", ");
  const notes = [];
  if (bad.length === 1) notes.push({ text: bad[0], tone: "bad" });
  else if (bad.length) notes.push({ text: t("coder.fold.bad", { count: bad.length }), tone: "bad" });
  if (earlier.length) {
    const what = earlier.length > 1 ? t("coder.fold.bad", { count: earlier.length }) : earlier[0];
    notes.push({ text: t("coder.fold.earlier", { what }), tone: "bad" });
  }
  if (patches > 1) notes.push({ text: t("coder.fold.captured", { count: patches }), tone: "warn" });
  for (const text of new Set(warn)) notes.push({ text, tone: "warn" });
  if (!joined && !notes.length) {
    const { key, what, notes: own } = stepWords(steps[steps.length - 1]);
    return { text: t(key, { what }), notes: own };
  }
  return { text: joined.charAt(0).toUpperCase() + joined.slice(1), notes };
}

const noteEls = (notes) => notes.map((n) => el("span", `note${n.tone ? " " + n.tone : ""}`, n.text));
const chevron = () => iconEl("chevron-right", "step-open");

/** A unified diff, its added and removed lines coloured and what cannot be seen
 *  in it written out. */
export function renderDiff(text) {
  const pre = el("pre", "diff");
  for (const [line, kind] of diffLines(seen(text))) {
    // A diff without hunks, such as a patch the model wrote, by its first character.
    const loose = kind === "head" && !/^(\+\+\+|---) /.test(line)
      ? { "+": "add", "-": "del" }[line[0]] || "" : kind;
    pre.appendChild(el("span", loose === "head" ? "" : loose, line + "\n"));
  }
  return pre;
}

/** The arguments of a call that its diff does not show already. */
export function slimArgs(args) {
  const slim = {};
  for (const [k, v] of Object.entries(args || {})) {
    if (["content", "old", "new", "diff", "edits"].includes(k)) continue;
    slim[k] = v;
  }
  return slim;
}

/** The row of the argument *name* with *value* in a call of *tool*: its name in the
 *  language of the page, for the frequent ones, and its value, both to be seen. */
export function argRow(tool, name, value) {
  if (tool === "run_shell" && name === "timeout" && typeof value === "number") {
    return [t("coder.arg.atMost"), tn("coder.arg.seconds", value)];
  }
  const key = `coder.arg.${name}`;
  return [seen(hasKey(key) ? t(key) : name), seen(typeof value === "string" ? value : JSON.stringify(value, null, 1))];
}

/** What an opened step shows: what was said in its question (*asked*), the
 *  tool, every argument, the change, the output. */
function stepBody(call, end, asked = []) {
  const body = el("div", "step-body");
  const list = el("dl");
  const row = (name, value, cls = "") => list.append(el("dt", "", name), el("dd", cls, value));
  const took = typeof end?.duration_s === "number"
    ? t("coder.tool.duration", { duration: end.duration_s.toFixed(1) }) : "";
  row(t("coder.step.tool"), seen(call.tool) + took);
  const unasked = `coder.unasked.${end?.unasked}`;
  if (hasKey(unasked)) row(t("coder.step.unasked"), t(unasked), "said");
  const diff = end?.diff || call.diff;
  const plan = asked.some((n) => n.classList.contains("plan-body"));
  for (const [name, value] of Object.entries((diff ? slimArgs(call.args) : call.args) || {})) {
    if (plan && name === "plan") continue;
    row(...argRow(call.tool, name, value));
  }
  body.append(...asked, list);
  if (diff) body.appendChild(renderDiff(diff));
  if (end?.diff_left_out) body.append(el("div", "step-label", tn("coder.step.leftOut", end.diff_left_out)));
  if (end?.output) body.append(el("div", "step-label", t("coder.step.output")), el("pre", "tool-output", end.output));
  return body;
}

/** The closed line of the step that the tool_call event *call* begins. */
export function newStep(call) {
  const node = el("details", "step");
  node.append(el("summary"), el("div"));
  node.step = { call, end: null, over: false };
  drawStep(node);
  return node;
}

/** Draw the line again after its result *end* came, or, with *over*, after the
 *  run ended without one. */
export function drawStep(node, end = node.step.end, over = false) {
  const { call } = node.step;
  node.step = { call, end, over };
  const { key, what, notes, running } = stepWords(node.step);
  const line = el("span", "step-line");
  if (key) {
    const [before, after] = t(key).split("{what}");
    line.append(before);
    if (after !== undefined) line.append(el("code", "", what), after);
  } else {
    line.append(el("code", "", call.tool));
    if (what) line.append(" ", el("code", "", what));
  }
  if (running) line.append(" \u2026");
  node.firstChild.replaceChildren(line, ...noteEls(node.told ? [...notes, node.told] : notes), chevron());
  node.lastChild.replaceWith(stepBody(call, end, node.asked));
}

/** Draw the folded line of *group*. */
function drawFold(group) {
  const answers = [...group.lastChild.children].filter((n) => n.said).map((n) => n.said);
  const { text, notes } = foldWords(stepsOf(group).map((n) => n.step), answers);
  group.firstChild.replaceChildren(el("span", "step-line", text), ...noteEls(notes), chevron());
}

/** Let the line of the step *node*, and the folded line of its run, warn of *why*. */
export function warnStep(node, why) {
  const { end, over } = node.step;
  drawStep(node, { ...end, warnings: [...(end?.warnings || []), why] }, over);
  const group = node.closest(".steps");
  if (group && !group.classList.contains("running")) drawFold(group);
}

/** An open run of steps. Its folded line is hidden until foldSteps(). */
export function newSteps() {
  const node = el("details", "steps running");
  node.open = true;
  node.append(el("summary"), el("div", "steps-in"));
  return node;
}

/** The line of a question that belongs to no step: *text*, what came of it
 *  (*said*: {text, tone}), and when opened *content*, what the question showed.
 *  Without *text*, what came of it is the whole line. */
export function newAnswer(text, said, content) {
  const node = el("details", "answer");
  const body = el("div", "step-body");
  body.append(...content);
  const summary = el("summary");
  summary.append(...(text ? [el("span", "step-line", text)] : []), ...noteEls([said]), chevron());
  node.append(summary, body);
  node.said = { ...said, text: text ? `${text}: ${said.text}` : said.text };
  return node;
}

export const stepsOf = (group) => [...group.lastChild.children].filter((n) => n.classList.contains("step"));

/** Whether *group* holds a question that waits for an answer. */
export const asksInside = (group) => !!group.querySelector(".confirm-card:not(.answered)");

/** Give the keyboard that an answered question had to the line *summary*. Until
 *  it goes on from there, `rests` tells that nobody chose this place. */
export function restOn(summary) {
  summary.focus({ preventScroll: true });
  summary.rests = true;
  const left = () => {
    // The browser's window lost the keyboard, the line did not.
    if (document.activeElement === summary) return;
    summary.rests = false;
    summary.removeEventListener("blur", left);
  };
  summary.addEventListener("blur", left);
}

/** Whether somebody is reading in *group*: something in it is open, the
 *  keyboard stands in it (not where an answered question left it), or text of
 *  it is marked. */
export function beingRead(group) {
  const at = document.activeElement;
  if (group.lastChild.querySelector("details[open]")
    || (group.contains(at) && !at.rests)) return true;
  const marked = document.getSelection?.();
  return !!marked && !marked.isCollapsed
    && (group.contains(marked.anchorNode) || group.contains(marked.focusNode));
}

/** Give *group* its folded line and close it. One step alone keeps its own
 *  line, a waiting question or a step still at work keeps its run as it is, and
 *  a group that is being read stays open under its folded line. */
export function foldSteps(group) {
  const steps = stepsOf(group).map((n) => n.step);
  if (!group.classList.contains("running") || steps.length < 2 || asksInside(group)
    || steps.some((step) => !step.end && !step.over)) return;
  const read = beingRead(group);
  drawFold(group);
  group.classList.remove("running");
  if (!read && group.contains(document.activeElement)) restOn(group.firstChild);
  group.open = read;
}
