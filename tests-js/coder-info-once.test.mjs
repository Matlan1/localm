// SPDX-License-Identifier: AGPL-3.0-or-later
// Coder page: an info text is shown once per task (the breaker line, the
// sensitive-files notice), a warn-coded status leaves a persistent line, and
// the Start button names the model while it loads.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { loadApp, loadAppWithPages, runScript } from "./harness.mjs";

function session(window, id = "s1") {
  const feedEl = window.document.createElement("div");
  return { info: { id, cwd: "Z:/proj", mode: "log" }, feedEl, pendingCards: [], busy: true,
           eventLog: [], confirmCards: new Map(), inlineBrowserAttempted: true };
}

function infoLines(s) {
  return [...s.feedEl.querySelectorAll(".feed-info")].map((n) => n.textContent);
}

test("a line about work in progress is no warning, whatever a file is called", () => {
  const { window } = loadApp();
  const s = session(window);
  const status = (text, phase) => window.handleCoderEvent(s, { type: "status", text, code: null, phase });
  for (const text of ["Preparing write_file - test_failed.py", "worker: read_file(path='retrying.py')"]) {
    status(text, text);
    assert.equal(s.statusText, text);
    assert.equal(s.statusWarn, false);
  }
  assert.deepEqual(infoLines(s), []);
  status("worker: Loading failed, retrying on the CPU");
  assert.deepEqual(infoLines(s), ["worker: Loading failed, retrying on the CPU"]);
});

const NOTICE = "This session changed files a passing check cannot vouch for - " +
  "review these by hand before trusting the result:\n  Test files (x):\n    - tests/test_a.py";
const BREAKER = "[circuit breaker: run_shell failed 3 times in a row - stopping so you can take a look.]";

function final(window, s, text) {
  window.handleCoderEvent(s, { type: "final", ok: false, text, turns: 3,
    total_tokens: 10, changed_files: [] });
}

test("a breaker info line followed by the final shows the line once", () => {
  const { window } = loadApp();
  const s = session(window);
  window.handleCoderEvent(s, { type: "user", text: "go" });
  window.handleCoderEvent(s, { type: "info", text: BREAKER });
  final(window, s, BREAKER);
  assert.equal(infoLines(s).filter((l) => l === BREAKER).length, 1, JSON.stringify(infoLines(s)));
});

test("an info text that differs from the final reason shows both", () => {
  const { window } = loadApp();
  const s = session(window);
  window.handleCoderEvent(s, { type: "user", text: "go" });
  window.handleCoderEvent(s, { type: "info", text: "the model did not call any tool" });
  final(window, s, "Stopped for another reason.");
  const lines = infoLines(s);
  assert.ok(lines.includes("the model did not call any tool"), JSON.stringify(lines));
  assert.ok(lines.includes("Stopped for another reason."), JSON.stringify(lines));
});

test("a turn-limit end shows the record and the notice once", () => {
  const { window } = loadApp();
  const s = session(window);
  window.handleCoderEvent(s, { type: "user", text: "go" });
  window.handleCoderEvent(s, { type: "info", text: NOTICE });
  final(window, s, "Summary of work.\n\n[max_turns=5 reached]\n\n[session record: 1 file(s) changed: a.py]\n\n" + NOTICE);
  const lines = infoLines(s);
  assert.equal(lines.filter((l) => l.includes("cannot vouch for")).length, 1, JSON.stringify(lines));
  assert.equal(lines.filter((l) => l.includes("session record")).length, 1, JSON.stringify(lines));
});

test("the shown set resets on the next user message", () => {
  const { window } = loadApp();
  const s = session(window);
  window.handleCoderEvent(s, { type: "user", text: "one" });
  window.handleCoderEvent(s, { type: "info", text: BREAKER });
  window.handleCoderEvent(s, { type: "user", text: "two" });
  window.handleCoderEvent(s, { type: "info", text: BREAKER });
  assert.equal(infoLines(s).filter((l) => l === BREAKER).length, 2);
});

test("a warn-coded status leaves one persistent line per text; other statuses do not", () => {
  const { window } = loadApp();
  const s = session(window);
  window.handleCoderEvent(s, { type: "user", text: "go" });
  const warn = { type: "status", text: "runs partly from disk", code: "load_degraded",
                 args: { model: "m", offloaded: 1, total: 2 } };
  window.handleCoderEvent(s, warn);
  window.handleCoderEvent(s, { type: "status", text: "Loading model...", code: "loading_model" });
  window.handleCoderEvent(s, warn);
  window.handleCoderEvent(s, { type: "status", text: "window short", code: "window_short",
                               args: { have: 1, wanted: 2 } });
  const lines = infoLines(s);
  assert.equal(lines.length, 2, JSON.stringify(lines));
  assert.ok(!lines.some((l) => /Loading model/.test(l)));
});

test("Start names the model while the session POST is pending", async () => {
  let release;
  const gate = new Promise((r) => { release = r; });
  const fetchImpl = async (url, opts = {}) => {
    if (String(url) === "/api/coder/sessions" && (opts.method || "GET") === "POST") {
      await gate;
      return { ok: false, status: 500, json: async () => ({ detail: "x" }), text: async () => "x" };
    }
    return { ok: true, status: 200, json: async () => ({}), text: async () => "" };
  };
  const { window: win } = loadAppWithPages({ fetchImpl });
  win.document.getElementById("setup-cwd").value = "/tmp/project";
  const sel = win.document.getElementById("setup-model");
  const opt = win.document.createElement("option");
  opt.value = "tiny-model"; opt.textContent = "tiny-model";
  sel.appendChild(opt);
  sel.value = "tiny-model";
  const pending = win.startCoderSession();
  await new Promise((r) => setTimeout(r, 0));
  assert.match(win.document.getElementById("setup-start").textContent, /Loading tiny-model/);
  release();
  await pending.catch(() => {});
});

// The lines about the project's linters: a code and its values, and the page's own sentence for them.
const LINT_EVENTS = [
  { code: "lint_run", files: "a.c, b.c" },
  { code: "lint_skipped", name: "mypy", files: "a.py", why: "mypy: cannot start" },
  { code: "lint_silent", name: "clang-tidy", files: "a.c, b.c" },
  { code: "lint_off", name: "ruff" },
  { code: "lint_fix", name: "ruff", count: 1, round: 1 },
  { code: "lint_fix", name: "flake8, mypy", count: 3, round: 2 },
  { code: "lint_once", name: "flake8, mypy", count: 0, round: 0 },
  { code: "lint_left", name: "clang-tidy", count: 1, problems: "a.c: warning: old [x]" },
  { code: "lint_left", name: "clang-tidy", count: 2, problems: "a.c: warning: old [x]; b.c: warning: older [y]" },
  { code: "lint_still", name: "ruff", count: 1, attempts: 2, problems: "a.c: warning: old [x]" },
  { code: "lint_still", name: "flake8, mypy", count: 2, attempts: 3, problems: "a.c: warning: old [x]; b.c: warning: older [y]" },
  { code: "lint_broken", name: "go vet", count: 1, round: 1 }];
const LINT_LINES = {
  en: [
    "The project's linters run over: a.c, b.c",
    "mypy did not check a.py: mypy: cannot start",
    "clang-tidy reported nothing for a.c, b.c; it does not say which files it looks at",
    "ruff was not started: \"run nothing\" is on",
    "Problems in files the coder changed: 1 (ruff). It is asked to fix them (round 1)",
    "Problems in files the coder changed: 3 (flake8, mypy). It is asked to fix them (round 2)",
    "Problems in lines this task did not change (flake8, mypy); the coder is told once",
    "clang-tidy names 1 problem in lines this task did not change: a.c: warning: old [x]",
    "clang-tidy names 2 problems in lines this task did not change: a.c: warning: old [x]; b.c: warning: older [y]",
    "Problems left after the attempts to fix them (2): 1 (ruff): a.c: warning: old [x]",
    "Problems left after the attempts to fix them (3): 2 (flake8, mypy): a.c: warning: old [x]; b.c: warning: older [y]",
    "The code does not compile (go vet). The coder is asked to fix it (round 1)"],
  de: [
    "Die Linter des Projekts laufen über: a.c, b.c",
    "mypy hat a.py nicht geprüft: mypy: cannot start",
    "clang-tidy hat zu a.c, b.c nichts gemeldet; es sagt nicht, welche Dateien es ansieht",
    "ruff wurde nicht gestartet: „Nichts ausführen“ ist an",
    "Probleme in Dateien, die der Coder geändert hat: 1 (ruff). Er soll sie beheben (Runde 1)",
    "Probleme in Dateien, die der Coder geändert hat: 3 (flake8, mypy). Er soll sie beheben (Runde 2)",
    "Probleme in Zeilen, die diese Aufgabe nicht geändert hat (flake8, mypy); der Coder erfährt es einmal",
    "clang-tidy nennt 1 Problem in Zeilen, die diese Aufgabe nicht geändert hat: a.c: warning: old [x]",
    "clang-tidy nennt 2 Probleme in Zeilen, die diese Aufgabe nicht geändert hat: a.c: warning: old [x]; b.c: warning: older [y]",
    "Nach den Reparaturversuchen (2) bleiben Probleme: 1 (ruff): a.c: warning: old [x]",
    "Nach den Reparaturversuchen (3) bleiben Probleme: 2 (flake8, mypy): a.c: warning: old [x]; b.c: warning: older [y]",
    "Der Code lässt sich nicht kompilieren (go vet). Der Coder soll es beheben (Runde 1)"],
  es: [
    "Los linters del proyecto revisan: a.c, b.c",
    "mypy no comprobó a.py: mypy: cannot start",
    "clang-tidy no señaló nada en a.c, b.c; no dice qué archivos examina",
    "ruff no se inició: «no ejecutar nada» está activado",
    "Problemas en archivos que cambió el coder: 1 (ruff). Se le pide que los corrija (intento 1)",
    "Problemas en archivos que cambió el coder: 3 (flake8, mypy). Se le pide que los corrija (intento 2)",
    "Problemas en líneas que esta tarea no cambió (flake8, mypy); se le avisa al coder una sola vez",
    "clang-tidy señala 1 problema en líneas que esta tarea no cambió: a.c: warning: old [x]",
    "clang-tidy señala 2 problemas en líneas que esta tarea no cambió: a.c: warning: old [x]; b.c: warning: older [y]",
    "Problemas que quedan tras los intentos de corregirlos (2): 1 (ruff): a.c: warning: old [x]",
    "Problemas que quedan tras los intentos de corregirlos (3): 2 (flake8, mypy): a.c: warning: old [x]; b.c: warning: older [y]",
    "El código no compila (go vet). Se le pide al coder que lo corrija (intento 1)"],
  fr: [
    "Les linters du projet vérifient : a.c, b.c",
    "mypy n'a pas vérifié a.py : mypy: cannot start",
    "clang-tidy n'a rien signalé pour a.c, b.c ; il ne dit pas quels fichiers il examine",
    "ruff n'a pas été lancé : « ne rien lancer » est activé",
    "Problèmes dans des fichiers modifiés par le coder : 1 (ruff). Il doit les corriger (tentative 1)",
    "Problèmes dans des fichiers modifiés par le coder : 3 (flake8, mypy). Il doit les corriger (tentative 2)",
    "Problèmes dans des lignes que cette tâche n'a pas modifiées (flake8, mypy) ; le coder en est informé une seule fois",
    "clang-tidy signale 1 problème dans des lignes que cette tâche n'a pas modifiées : a.c: warning: old [x]",
    "clang-tidy signale 2 problèmes dans des lignes que cette tâche n'a pas modifiées : a.c: warning: old [x]; b.c: warning: older [y]",
    "Problèmes restants après les tentatives de correction (2) : 1 (ruff) : a.c: warning: old [x]",
    "Problèmes restants après les tentatives de correction (3) : 2 (flake8, mypy) : a.c: warning: old [x]; b.c: warning: older [y]",
    "Le code ne compile pas (go vet). Le coder doit le corriger (tentative 1)"]};
const LEFT = 7, STILL = 9;      // where the two lines of the final answer about one problem stand

function pageIn(code) {
  const { window } = loadApp();
  if (code !== "en") {
    const words = readFileSync(new URL(`../localm/plugins/gui/static/i18n/${code}.json`, import.meta.url), "utf-8");
    runScript(window, `_catalog = ${words};`);
  }
  return window;
}

for (const [code, lines] of Object.entries(LINT_LINES)) {
  test(`each line about linters is said in ${code}, about one problem and about several`, () => {
    const window = pageIn(code);
    for (const [i, ev] of LINT_EVENTS.entries()) {
      const s = session(window);
      window.handleCoderEvent(s, { type: "info", text: "in English", ...ev });
      assert.deepEqual(infoLines(s), [lines[i]]);
    }
  });

  test(`the export says the lines about linters in ${code}`, () => {
    const out = pageIn(code).coderLogToMarkdown(LINT_EVENTS.map((ev) => ({ type: "info", text: "in English", ...ev })), "# t");
    assert.deepEqual(out.split("\n").filter((line) => line.startsWith("> ")), lines.map((line) => `> ${line}`));
  });
}

test("the end of a task does not say in English again what was told about linters", () => {
  const window = pageIn("de"), s = session(window);
  const left = "[lint] clang-tidy names 1 problem in lines this task did not change: a.c: warning: old [x]";
  const still = "[lint] ruff still reports 1 problem(s) after 2 fix attempt(s): a.c: warning: old [x]";
  window.handleCoderEvent(s, { type: "user", text: "go" });
  window.handleCoderEvent(s, { type: "info", text: still, ...LINT_EVENTS[STILL] });
  window.handleCoderEvent(s, { type: "info", text: left, ...LINT_EVENTS[LEFT] });
  final(window, s, `Done.\n\n${left}\n\n${still}`);
  const lines = infoLines(s);
  assert.ok(!lines.some((line) => line.includes("[lint]")), JSON.stringify(lines));
  assert.deepEqual(lines.filter((line) => line.includes("a.c")), [LINT_LINES.de[STILL], LINT_LINES.de[LEFT]]);
});

test("a line with an unknown code and one of an older run are shown as they are", () => {
  const window = pageIn("de"), s = session(window);
  window.handleCoderEvent(s, { type: "info", text: "lint: something newer", code: "lint_newer", name: "ruff" });
  window.handleCoderEvent(s, { type: "info", text: "lint: mypy did not check a.py: no answer" });
  assert.deepEqual(infoLines(s), ["lint: something newer", "lint: mypy did not check a.py: no answer"]);
});

test("a session that took over another model says so and shows its name", async () => {
  const { window } = loadApp();
  const de = JSON.parse(readFileSync(new URL("../localm/plugins/gui/static/i18n/de.json", import.meta.url), "utf-8"));
  window.fetch = async () => ({ ok: true, status: 200, json: async () => de, text: async () => "" });
  await runScript(window, `window.__c = { coder, applyLanguage };`);
  await window.__c.applyLanguage("de");
  const s = session(window);
  s.info.model = "a";
  window.__c.coder.activeId = "s1";
  const badge = window.document.getElementById("coder-model");
  const changed = (model) => window.handleCoderEvent(s, { type: "info", code: "model_changed", model, text: `Model switched to ${model}` });
  changed("b");
  assert.equal(s.info.model, "b");
  assert.equal(badge.textContent, "b");
  changed("a");
  changed("b");
  const line = (model) => de["coder.controls.modelSwitched"].replace("{model}", model);
  assert.deepEqual(infoLines(s), [line("b"), line("a"), line("b")]);
  s.replaying = true;
  changed("c");
  assert.equal(s.info.model, "b", "a line of an earlier time does not change the model shown");
});

// Lines a session sends without a code, as the server writes them, and the page's sentence for each.
const START_LINES = [
  ["MCP servers 'wetter' in Z:/proj/.localcoder/mcp.json are not trusted, so none were started. Review them and trust them with /hooks trust or --trust-hooks (or the coder's hooks button in the GUI), or remove them from the file.", "said.notTrusted"],
  ["The project settings and files in Z:/proj are not trusted, so they are not used: auto_approve. Review them and trust them with /hooks trust or --trust-hooks.", "said.notTrusted"],
  ["User instructions Z:/proj/AGENTS.md are not used: the project is not trusted (/hooks to review and trust it)", "said.notTrusted"],
  ["Resumed your last finished session here (saved 2027-01-01 03:10, 4 turns). Your next message continues this conversation.", "said.resumed"],
];

for (const code of ["en", "de", "es", "fr"]) {
  test(`a line of a session that the page has a sentence for is said with it in ${code}, also in the export`, () => {
    const window = pageIn(code);
    for (const [text, key] of START_LINES) {
      const s = session(window), said = window.t(key);
      assert.notEqual(said, key);
      window.handleCoderEvent(s, { type: "info", text });
      assert.deepEqual(infoLines(s), [said]);
      assert.ok(window.coderLogToMarkdown([{ type: "info", text }], "# t").includes(`> ${said}`));
    }
  });
}

test("several lines with the same sentence stand there once", () => {
  const window = pageIn("de"), s = session(window);
  for (const [text] of START_LINES) window.handleCoderEvent(s, { type: "info", text });
  assert.deepEqual(infoLines(s), [window.t("said.notTrusted"), window.t("said.resumed")]);
});
