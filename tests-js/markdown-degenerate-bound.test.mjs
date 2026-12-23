// SPDX-License-Identifier: AGPL-3.0-or-later
// A reply of degenerate emphasis marks (one kind or mixed, in runs or spread
// over a block) reaches the real vendored marked with a bounded number of marks
// per block and renders in time proportional to its length with its text shown;
// ordinary emphasis, thematic breaks, lists and code keep rendering as before; a
// renderer that throws leaves the reply as plain text, never an empty bubble.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { loadApp } from "./harness.mjs";

const VENDOR = new URL("../localm/plugins/gui/static/vendor/", import.meta.url);

function realPipeline() {
  const { window: win } = loadApp();
  for (const f of ["marked.min.js", "purify.min.js"]) {
    const tag = win.document.createElement("script");
    tag.textContent = fs.readFileSync(new URL(f, VENDOR), "utf8");
    win.document.head.appendChild(tag);
  }
  win.marked.setOptions({ breaks: true });
  return win;
}

function render(win, text) {
  const target = win.document.createElement("div");
  win.document.body.appendChild(target);
  win.renderMarkdown(target, text, { final: true });
  return target;
}

const PIECES = 64;

// Fails when *run* takes out of proportion longer on *whole* than on PIECES
// copies of *piece*, a text of 1/PIECES of its length. Both are timed in turn on
// this machine and the best time of each counts. Proportional work gives a ratio
// of about 1 or less, quadratic work one near PIECES. Goes on for up to 10
// rounds or 10 seconds while the ratio is above 4.
function assertProportional(name, run, whole, piece) {
  const time = (fn) => {
    const t0 = performance.now();
    fn();
    return performance.now() - t0;
  };
  const end = performance.now() + 10000;
  let all = Infinity, parts = Infinity;
  for (let round = 0; round < 10; round += 1) {
    parts = Math.min(parts, time(() => { for (let i = 0; i < PIECES; i += 1) run(piece); }));
    all = Math.min(all, time(() => run(whole)));
    if (all <= 4 * parts || performance.now() > end) break;
  }
  assert.ok(all <= 4 * parts, `${name}: ${all.toFixed(0)} ms for the whole text, `
    + `${parts.toFixed(0)} ms for the same text in ${PIECES} pieces`);
}

// Fails unless every text that marked's inline scan gets for the reply *text*
// holds at most 200 `*`/`_` outside code and escapes, in runs shorter than 8.
function assertMarksBounded(win, name, text) {
  const marked = win.marked;
  let handed = null;
  win.marked = { parse: (source) => { handed = source; return ""; } };
  render(win, text);
  win.marked = marked;
  assert.ok(handed, `${name}: the reply reaches marked`);
  const lexer = new marked.Lexer({ breaks: true });
  lexer.blockTokens(handed, []);
  assert.ok(lexer.inlineQueue.length > 0, `${name}: marked finds text to scan`);
  for (const { src } of lexer.inlineQueue) {
    const runs = src.replace(/(`+)[^`][\s\S]*?\1/g, "").replace(/\\[\s\S]/g, " ").match(/[*_]+/g) || [];
    const marks = runs.reduce((n, run) => n + run.length, 0);
    assert.ok(marks <= 200, `${name}: ${marks} marks in one block reach marked`);
    assert.ok(runs.every((run) => run.length < 8), `${name}: a run of eight or more marks reaches marked`);
  }
}

// *s* without whitespace and backticks.
const bare = (s) => s.replace(/[\s`]+/g, "");

// Each makes *part* (1, or 1 / PIECES) of a long degenerate reply.
const times = (unit, n) => unit.repeat(Math.round(n));
const CASES = {
  "marks between two letters": (part) => "x" + times("**", 20000 * part) + "x",
  "marks after a lead-in": (part) => "Here is the answer: " + times("**", 20000 * part),
  "marks between spaced words": (part) => "x " + times("**", 20000 * part) + " x",
  "underscores between letters": (part) => "x" + times("_", 40000 * part) + "x",
  "single stars between letters": (part) => "x" + times("*", 40000 * part) + "x",
  "alternating star and underscore on a line of their own": (part) => times("*_", 20480 * part),
  "alternating underscore and star between letters": (part) => "x" + times("_*", 20000 * part) + "x",
  "spaced single stars, then alternating marks": (part) => times("x *", 10000 * part) + times("_*", 15500 * part),
  "unmatched star openers between words": (part) => times("a *b ", 10000 * part),
  "unmatched underscore openers between words": (part) => times("a _b ", 10000 * part),
  "unmatched double-star openers between words": (part) => times("a **b ", 8000 * part),
  "unmatched closers between words": (part) => times("a* b ", 10000 * part),
  "short mixed runs between words": (part) => times("a *_*_*_* b ", 4000 * part),
  "marks split by inline triple-backtick spans": (part) => times("a *b ```c``` ", 4000 * part),
};

for (const [name, make] of Object.entries(CASES)) {
  const text = make(1);
  test(`${(text.length / 1024).toFixed(0)} KB of ${name} renders in proportion to its length with its text shown`, () => {
    const win = realPipeline();
    render(win, "warm up *a*");
    assertMarksBounded(win, name, text);
    const target = render(win, text);
    assert.equal(target.querySelector(".md-plain"), null, `${name}: marked formats the reply`);
    const shown = bare(target.textContent);
    assert.ok(shown.length >= bare(text).length - 2, `${name}: the text is shown, not dropped (${shown.length} chars)`);
    assert.doesNotMatch(target.textContent, /\\[*_]/, "no escape backslash is shown");
    assertProportional(name, (t) => render(win, t).remove(), text, make(1 / PIECES));
  });
}

test("a 1 MB line of mixed marks is escaped in linear time", () => {
  const { window: win } = loadApp();
  const inputs = {
    mixed: (n) => "*_".repeat(n / 2),
    "short runs": (n) => "*_*_*_* ".repeat(n / 8),
    backslashes: (n) => "\\".repeat(n) + "*",
    "unmatched openers": (n) => "a *b ".repeat(n / 5),
    "spaced lines": (n) => ("\n" + " ".repeat(1000)).repeat(n / 1000) + "*",
  };
  const strip = (s) => s.replace(/\\(?=[*_])/g, "");
  for (const [name, make] of Object.entries(inputs)) {
    const full = make(1024000);
    assert.equal(strip(win.escapeDelimiterRuns(full)), strip(full), `${name}: only escapes were added`);
    assertProportional(name, win.escapeDelimiterRuns, full, make(1024000 / PIECES));
  }
});

test("a run of eight or more marks in any mix is escaped; a shorter one is not", () => {
  const { window: win } = loadApp();
  assert.equal(win.escapeDelimiterRuns("a *_*_*_*_ b"), "a \\*\\_\\*\\_\\*\\_\\*\\_ b");
  assert.equal(win.escapeDelimiterRuns("a *_*_*_* b"), "a *_*_*_* b");
  assert.equal(win.escapeDelimiterRuns("\\*_*_*_*_*"), "\\*\\_\\*\\_\\*\\_\\*\\_\\*");
  assert.equal(win.escapeDelimiterRuns("`*_*_*_*_` and\n```\n*_*_*_*_\n```"), "`*_*_*_*_` and\n```\n*_*_*_*_\n```");
});

test("ordinary emphasis, thematic breaks and code render as before", () => {
  const win = realPipeline();
  const target = render(win,
    "**bold** and *it* and _under_ and ****nested****\n\n***\n\n___\n\n* * *\n\n"
    + "`a ******** b` and `*_*_*_*_*_`\n\n```\nx ************ y\n_*_*_*_*_*_*\n```");
  assert.equal(target.querySelector("strong").textContent, "bold");
  const ems = [...target.querySelectorAll("em")].map((e) => e.textContent);
  assert.ok(ems.includes("it") && ems.includes("under"), `emphasis kept: ${ems}`);
  assert.equal(target.querySelectorAll("hr").length, 3, "lines of one kind of mark are still thematic breaks");
  const codes = [...target.querySelectorAll("code")].map((c) => c.textContent);
  assert.ok(codes.includes("a ******** b"), "marks inside inline code are untouched");
  assert.ok(codes.includes("*_*_*_*_*_"), "mixed marks inside inline code are untouched");
  assert.ok(codes.some((c) => c.includes("x ************ y") && c.includes("_*_*_*_*_*_*")),
    "marks inside a fence are untouched");
  assert.doesNotMatch(target.textContent, /\\[*_]/, "no escape backslash is shown");
});

test("a block keeps its emphasis up to the per-block mark limit and shows marks as text above it", () => {
  const win = realPipeline();
  const cap = win.eval("EMPHASIS_MARKS_PER_BLOCK");
  const bolds = (n) => "**b** ".repeat(n).trim();
  const at = render(win, bolds(cap / 4));
  assert.equal(at.querySelectorAll("strong").length, cap / 4, "a block at the limit keeps its emphasis");
  const over = render(win, bolds(cap / 4 + 1));
  assert.equal(over.querySelectorAll("strong").length, 0, "a block over the limit has no emphasis");
  assert.ok(over.textContent.includes("**b**"), "its marks are shown as text");
  const split = render(win, bolds(cap / 4) + "\n\n" + bolds(cap / 4));
  assert.equal(split.querySelectorAll("strong").length, cap / 2, "the limit counts each block on its own");
  const fenced = render(win, bolds(cap / 4) + "\n```\ncode\n```\n" + bolds(cap / 4));
  assert.equal(fenced.querySelectorAll("strong").length, cap / 2, "a fenced code block ends a block");
  const ruled = render(win, bolds(cap / 4) + "\n***\n" + bolds(cap / 4));
  assert.equal(ruled.querySelectorAll("strong").length, cap / 2, "a thematic break ends a block");
});

test("a bullet list keeps its emphasis past the limit, one item at a time", () => {
  const win = realPipeline();
  const cap = win.eval("EMPHASIS_MARKS_PER_BLOCK");
  const n = cap / 4 + 10;
  for (const marker of ["*", "-", "+"]) {
    const target = render(win, `${marker} item **b**\n`.repeat(n));
    assert.equal(target.querySelectorAll("li").length, n, `${marker}: every item is kept`);
    assert.equal(target.querySelectorAll("li strong").length, n, `${marker}: every item keeps its emphasis`);
  }
});

test("lines that do not end a paragraph in marked do not end a block", () => {
  const { window: win } = loadApp();
  const cap = win.eval("EMPHASIS_MARKS_PER_BLOCK");
  const n = cap / 4 + 1;
  const escaped = (s) => /\\\*/.test(win.escapeDelimiterRuns(s));
  assert.ok(!escaped("a *b ".repeat(cap)), "a block at the limit is left alone");
  assert.ok(escaped("a *b\n`c`".repeat(cap + 1)), "a line holding only inline code is not a blank line");
  assert.ok(escaped("intro\n" + "2. a *b\n".repeat(cap + 1)), "a list item numbered other than 1 does not interrupt a paragraph");
  assert.ok(escaped("a *b\n    ***\n".repeat(n)), "a thematic break indented four spaces is paragraph text");
  assert.ok(escaped("a *b\n+ \n".repeat(cap + 1)), "an empty bullet does not interrupt a paragraph");
});

test("many blocks at the per-block limit render in proportion to their number", () => {
  const win = realPipeline();
  const cap = win.eval("EMPHASIS_MARKS_PER_BLOCK");
  const block = "x_*".repeat(cap / 2);
  render(win, "warm up *a*");
  for (const [name, one] of [["paragraphs", block + "\n\n"], ["bullet items", "- " + block + "\n"]]) {
    const text = one.repeat(PIECES);
    assertMarksBounded(win, name, text);
    const target = render(win, text);
    assert.equal(target.querySelector(".md-plain"), null, `${name}: marked formats the reply`);
    assert.ok(target.textContent.length > 10000, `${name}: the text is shown`);
    assertProportional(name, (t) => render(win, t).remove(), text, one);
  }
});

test("a renderer that throws leaves the reply as plain text and records why", () => {
  const win = realPipeline();
  win.marked = { parse() { throw new RangeError("Maximum call stack size exceeded"); } };
  const warned = [];
  win.console.warn = (...a) => warned.push(a.map(String).join(" "));
  const text = "Some *reply* <img src=x onerror=alert(1)> with $x$ and more";
  const target = render(win, "<think>thinking *hard*</think>" + text);
  const plain = target.querySelector(".md-main .md-plain");
  assert.ok(plain, "the reply body is a plain text box");
  assert.equal(plain.textContent, text);
  assert.equal(target.querySelector("img"), null, "the text is not parsed as HTML");
  assert.equal(target.querySelector(".md-empty"), null, "the reply is not shown as empty");
  assert.equal(target.querySelector(".think-block .md-plain").textContent, "thinking *hard*");
  assert.ok(warned.some((w) => w.includes("Markdown rendering failed")), `console note: ${warned}`);
  const recorded = win.eval("recentGuiErrors()").map((e) => e.text);
  assert.ok(recorded.some((r) => r.includes("Maximum call stack size exceeded")), `recorded: ${recorded}`);
});
