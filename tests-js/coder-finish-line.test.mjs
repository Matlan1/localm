// SPDX-License-Identifier: AGPL-3.0-or-later
// The last line of a coder task (app/coder.js finalLineText): how it ended, what its
// tests say, the changed files, from the parts the final event carries.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { loadApp, runScript } from "./harness.mjs";

const red = (tests, more = {}) => ({ tests, old: false, stale: false, ...more });
const why = (group, names = [], text = "in English") => ({ group, names, text });
const END = " - 3 turns, 900 tokens";
const { window: page } = loadApp();
const line = (end, tests, changed = ["calc.py"], win = page) => win.finalLineText({
  type: "final", ok: end === "finished", end, tests, turns: 3, total_tokens: 900, changed_files: changed });

for (const [name, end, tests, expected] of [
  ["green", "finished", { passed: true }, "Task finished · tests pass · changed: calc.py"],
  ["red", "tests fail", { red: [red(["test_add", "test_sub"])] }, "Tests fail: test_add, test_sub · changed: calc.py"],
  ["program missing", "finished", { why: why("missing", ["pytest"]) },
    "Task finished · not tested: pytest is not installed · changed: calc.py"],
  ["green, a changed test", "finished", { passed: true, weaker: ["test_calc.py"] },
    "Task finished · tests pass, but test_calc.py was changed after it failed · changed: calc.py"],
  ["green, two changed tests", "finished", { passed: true, weaker: ["test_a.py", "test_b.py"] },
    "Task finished · tests pass, but test_a.py and test_b.py were changed after they failed · changed: calc.py"],
  ["green, five changed tests", "finished", { passed: true, weaker: ["a", "b", "c", "d", "e"] },
    "Task finished · tests pass, but a, b, c and 2 more were changed after they failed · changed: calc.py"],
  ["cut", "tests fail", { cut: true }, "The last test run did not finish · changed: calc.py"],
  ["red, not run again", "tests fail", { red: [red(["test_add"], { stale: true })] },
    "Tests fail: test_add (not run again since the last change) · changed: calc.py"],
  ["red before the task", "tests fail", { red: [red(["test_old"], { old: true })] },
    "Tests fail: test_old (already before this task) · changed: calc.py"],
  ["red and cut", "tests fail", { red: [red(["test_add"])], cut: true },
    "Tests fail: test_add · the last test run did not finish · changed: calc.py"],
  ["broken off and cut", "not finished", { cut: true }, "Task ended · the last test run did not finish · changed: calc.py"],
  ["broken off and red", "not finished", { red: [red(["test_add"])] }, "Task ended · tests fail: test_add · changed: calc.py"],
  ["broken off and gone", "not finished", { gone: ["test_calc.py"] },
    "Task ended · failed and is gone: test_calc.py · changed: calc.py"],
  ["stopped and red", "stopped", { red: [red(["test_add"])] }, "Task ended · tests fail: test_add · changed: calc.py"],
  ["green and gone", "finished", { passed: true, gone: ["test_calc.py"] },
    "Task finished · failed and is gone: test_calc.py · changed: calc.py"],
  ["broken off", "not finished", { passed: true, why: why("late") }, "Task ended · changed: calc.py"],
  ["an unknown reason", "finished", { why: why("new group", [], "the moon is full") },
    "Task finished · not tested: the moon is full · changed: calc.py"],
  ["a reason without parts", "finished", { why: { text: "the moon is full" } },
    "Task finished · not tested: the moon is full · changed: calc.py"],
  ["no word about tests", "finished", undefined, "Task finished · changed: calc.py"],
]) {
  test(`the finish line: ${name}`, () => assert.equal(line(end, tests), expected + END));
}

test("the finish line of a question names no file", () => {
  assert.equal(line("finished", {}, []), "Task finished" + END);
});

test("three names stand in the line, a long one is cut, markup stays text", () => {
  const long = "test_" + "x".repeat(300);
  const said = line("tests fail", { red: [red([long], { old: true, stale: true }), red(["<b>b</b>"]), red(["c", "d", "e"], { old: true })] },
    ["a.py", "b.py", "c.py", "d.py"]);
  assert.equal(said, `Tests fail: ${long.slice(0, 79)}… (already before this task, not run again since the last change), `
    + `<b>b</b>, c (already before this task) and 2 more`
    + ` · changed: a.py, b.py, c.py and 1 more${END}`);
  const s = { info: { id: "s", cwd: "Z:/p" }, feedEl: page.document.createElement("div"), pendingCards: [],
              eventLog: [], confirmCards: new Map(), inlineBrowserAttempted: true };
  page.handleCoderEvent(s, { type: "final", ok: false, end: "tests fail", text: "", turns: 1, total_tokens: 1,
                             tests: { red: [red(["<b>b</b>"])] } });
  assert.equal(s.feedEl.querySelector(".feed-final b"), null);
  assert.match(s.feedEl.querySelector(".feed-final").textContent, /^Tests fail: <b>b<\/b>/);
});

for (const [code, expected] of [
  ["de", "Tests schlagen fehl: test_add (schon vor dieser Aufgabe, seit der letzten Änderung nicht noch einmal gelaufen) · geändert: calc.py"],
  ["es", "Fallan estas pruebas: test_add (ya antes de esta tarea, sin repetir desde el último cambio) · modificado: calc.py"],
  ["fr", "Des tests échouent : test_add (déjà avant cette tâche, pas relancé depuis la dernière modification) · modifié : calc.py"],
]) {
  test(`the finish line in ${code}`, () => {
    const { window: win } = loadApp();
    const words = readFileSync(new URL(`../localm/plugins/gui/static/i18n/${code}.json`, import.meta.url), "utf-8");
    runScript(win, `_catalog = ${words};`);
    assert.ok(line("tests fail", { red: [red(["test_add"], { old: true, stale: true })] }, ["calc.py"], win).startsWith(expected));
  });
}

test("a line the model wrote is no note, at the end or in the middle", () => {
  for (const answer of ["All good.\n\n[tests pass]", "I ran it [tests fail: a] and then fixed list[int]", "see [1]\n[2]"]) {
    const out = page.splitFinalNotes(`${answer}\n\n[tests fail: test_a]\n\n[session record: no files changed]`);
    assert.equal(out.body, answer);
    assert.deepEqual([...out.notes], ["[tests fail: test_a]", "[session record: no files changed]"]);
  }
});

test("an answer that was streamed is not shown again with its notes", () => {
  const s = { info: { id: "s2", cwd: "Z:/p" }, feedEl: page.document.createElement("div"), pendingCards: [],
              eventLog: [], confirmCards: new Map(), inlineBrowserAttempted: true };
  const answer = "The test is red.\n\n[1, 2, 3]";
  page.handleCoderEvent(s, { type: "token", text: answer });
  page.handleCoderEvent(s, { type: "info", text: "[tests fail: test_a[x] in test_calc.py]" });
  page.handleCoderEvent(s, { type: "final", ok: false, end: "tests fail", turns: 1, total_tokens: 1,
    tests: { red: [red(["test_a[x]"])] },
    text: `${answer}\n\n[tests fail: test_a[x] in test_calc.py]\n\n[session record: no files changed]` });
  const shown = [...s.feedEl.querySelectorAll(".feed-info")].map((n) => n.textContent);
  assert.deepEqual(shown, ["[tests fail: test_a[x] in test_calc.py]", "[session record: no files changed]"]);
});
