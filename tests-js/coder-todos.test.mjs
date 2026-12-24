// SPDX-License-Identifier: AGPL-3.0-or-later
// jsdom tests for the to-do list in the coder's steps: a set_todos step shows the
// progress of the list in its line (todoHint) and the whole list when opened.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp } from "./harness.mjs";

const PLAN = ["[x] read the failing test", "[>] fix the parser", "[ ] run the suite"];

test("todoHint: progress count plus the in-progress task", () => {
  const { window } = loadApp();
  assert.equal(window.todoHint(PLAN), "1/3 done · fix the parser");
});

test("todoHint: no in-progress item leaves just the count", () => {
  const { window } = loadApp();
  assert.equal(window.todoHint(["[x] a", "[x] b"]), "2/2 done");
  assert.equal(window.todoHint(["[ ] a", "[ ] b", "[ ] c"]), "0/3 done");
});

test("todoHint: tolerates the marker variants the parser accepts", () => {
  const { window } = loadApp();
  // [X]/[v] count as done and [*]/[~] as in progress, matching tasks.py.
  assert.equal(window.todoHint(["[X] a", "[*] b"]), "1/2 done · b");
  assert.equal(window.todoHint([{ text: "[~] dict form" }]), "0/1 done · dict form");
});

test("todoHint: a task whose own text is bracketed keeps it", () => {
  const { window } = loadApp();
  // Only the leading status marker is stripped, matching tasks.py.
  assert.equal(window.todoHint(["[>] [api] fix the handler", "[ ] test it"]),
               "0/2 done · [api] fix the handler");
  assert.equal(window.todoHint(["[api] fix the handler"]), "0/1 done");
});

test("todoHint: returns nothing for a non-todo tool's args", () => {
  const { window } = loadApp();
  for (const v of [undefined, null, [], "not an array", 42, {}]) {
    assert.equal(window.todoHint(v), "", `expected "" for ${JSON.stringify(v)}`);
  }
});

test("a set_todos step shows the progress in its line", () => {
  const { window } = loadApp();
  const step = window.newStep({ tool: "set_todos", args: { items: PLAN } });
  assert.equal(step.querySelector(".note").textContent, "1/3 done · fix the parser");
  assert.ok(step.querySelector(".step-body").textContent.includes("[>] fix the parser"));
});

test("other tools show their file or command and no progress", () => {
  const { window } = loadApp();
  const write = window.newStep({
    tool: "write_file", args: { path: "src/main.py", content: "x" } });
  assert.equal(write.querySelector("summary code").textContent, "src/main.py");
  const shell = window.newStep({
    tool: "run_shell", args: { command: "pytest -q" } });
  assert.equal(shell.querySelector("summary code").textContent, "pytest -q");
});
