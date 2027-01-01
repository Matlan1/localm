// SPDX-License-Identifier: AGPL-3.0-or-later
// The last line of a coder task (app/coder.js finalLine): its icon, how it ended, what its
// tests say, the changed files, from the parts the final event carries, and the button
// that goes on until the tests pass.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { loadApp, runScript } from "./harness.mjs";

const red = (tests, more = {}) => ({ tests, old: false, stale: false, ...more });
const why = (group, names = [], text = "in English") => ({ group, names, text });
const END = "3 turns, 900 tokens";
const { window: page } = loadApp();
const line = (end, tests, changed = ["calc.py"], win = page) => {
  const { icon, title, details } = win.finalLine({
    type: "final", ok: end === "finished", end, tests, turns: 3, total_tokens: 900, changed_files: changed });
  return `${icon} | ${title} | ${details}`;
};

test("how many test files did not run stands in front of the changed files", () => {
  const passed = { passed: true, of_change: ["tests/test_calc.py"] };
  assert.equal(line("finished", { ...passed, others: 810 }),
    `check | Task finished, tests of the changed files pass: test_calc.py | 810 other test files did not run · changed: calc.py · ${END}`);
  assert.match(line("finished", { ...passed, others: 1 }), /1 other test file did not run/);
  assert.doesNotMatch(line("tests fail", { red: [red(["test_add"])], of_change: ["a"], others: 9 }), /did not run/);
});

test("the scripts the job does not need stand behind the changed files", () => {
  assert.equal(line("finished", { unneeded: ["list_files.sh"] }, ["list_files.sh"]),
    ` | Task finished | changed: list_files.sh · not needed by the job: list_files.sh · ${END}`);
});

for (const [name, end, tests, expected] of [
  ["green", "finished", { passed: true }, "check | Task finished, tests pass"],
  ["green, tests of the change", "finished", { passed: true, of_change: ["tests/test_calc.py", "tests/test_b.py"], others: 0 },
    "check | Task finished, tests of the changed files pass: test_calc.py, test_b.py"],
  ["green, tests of the change without a name", "finished", { passed: true, unnamed: true, of_change: ["CalcTest.kt"], others: 0 },
    "check | Task finished, the tests of the changed files ran and none failed: CalcTest.kt"],
  ["no tests at the end", "finished", { why: why("off") }, " | Task finished, no tests ran"],
  ["all tests after the click", "finished", { passed: true, every: 40 }, "check | Task finished, all tests pass (40 test files)"],
  ["green without a name of a test", "finished", { passed: true, unnamed: true }, "check | Task finished, the tests ran and none failed"],
  ["red", "tests fail", { red: [red(["test_add", "test_sub"])] }, "close | Tests fail: test_add, test_sub"],
  ["a question cut off", "not finished", { answer: "cut" }, "warning | Task ended, the answer broke off"],
  ["a question without an answer", "not finished", { answer: "empty" }, "warning | Task ended, there is no final answer"],
  ["a reply that only repeated itself", "not finished", { repeating: true }, "warning | Task ended, the model only repeated itself"],
  ["green, the text cut off", "finished", { passed: true, answer: "held" }, "warning | Task finished, tests pass, the answer broke off"],
  ["red, the text cut off", "tests fail", { red: [red(["test_add"])], answer: "error" }, "close | Tests fail: test_add, the answer broke off"],
  ["program missing", "finished", { why: why("missing", ["pytest"]) },
    "warning | Task finished, not tested: pytest is not installed"],
  ["green, a changed test", "finished", { passed: true, weaker: ["test_calc.py"] },
    "warning | Task finished, tests pass, but test_calc.py was changed after it failed"],
  ["green, changes after a failed test", "finished", { passed: true, touched: ["a.c:3"] },
    "check | Task finished, tests pass, with changes in a.c:3 after a failed test run: check that they are what you asked for"],
  ["green without a name, changes after a failed test", "finished", { passed: true, unnamed: true, touched: ["a.c:3"] },
    "check | Task finished, the tests ran and none failed, with changes in a.c:3 after a failed test run: check that they are what you asked for"],
  ["green, a failed test with fewer assertions", "finished", { passed: true, weaker: ["test_calc.py"], touched: ["test_calc.py:3"] },
    "warning | Task finished, tests pass, but test_calc.py was changed after it failed: check that the changes in test_calc.py:3 are what you asked for"],
  ["green, checks taken out", "finished", { passed: true, taken: ["test_calc.py"] },
    "warning | Task finished, tests pass, but checks were removed or switched off in test_calc.py"],
  ["checks taken out, no test ran", "finished", { taken: ["test_calc.py"] },
    "warning | Task finished, checks were removed or switched off in test_calc.py"],
  ["green, checks taken out and another changed", "finished", { passed: true, taken: ["a.py"], weaker: ["b.py"], touched: ["b.py:3"] },
    "warning | Task finished, tests pass, but checks were removed or switched off in a.py, but b.py was changed after it failed: check that the changes in b.py:3 are what you asked for"],
  ["green, two changed tests", "finished", { passed: true, weaker: ["test_a.py", "test_b.py"] },
    "warning | Task finished, tests pass, but test_a.py and test_b.py were changed after they failed"],
  ["green, five changed tests", "finished", { passed: true, weaker: ["a", "b", "c", "d", "e"] },
    "warning | Task finished, tests pass, but a, b, c and 2 more were changed after they failed"],
  ["cut", "tests fail", { cut: true }, "warning | The last test run did not finish"],
  ["red, not run again", "tests fail", { red: [red(["test_add"], { stale: true })] },
    "close | Tests fail: test_add (not run again since the last change)"],
  ["red before the task", "tests fail", { red: [red(["test_old"], { old: true })] },
    "close | Tests fail: test_old (already before this task)"],
  ["red and cut", "tests fail", { red: [red(["test_add"])], cut: true },
    "close | Tests fail: test_add, the last test run did not finish"],
  ["broken off and cut", "not finished", { cut: true }, "warning | Task ended, the last test run did not finish"],
  ["broken off and red", "not finished", { red: [red(["test_add"])] }, "close | Task ended, tests fail: test_add"],
  ["broken off and gone", "not finished", { gone: ["test_calc.py"] },
    "warning | Task ended, failed and is gone: test_calc.py"],
  ["stopped and red", "stopped", { red: [red(["test_add"])] }, "close | Task ended, tests fail: test_add"],
  ["green and gone", "finished", { passed: true, gone: ["test_calc.py"] },
    "warning | Task finished, failed and is gone: test_calc.py"],
  ["broken off", "not finished", { passed: true, why: why("late") }, "warning | Task ended"],
  ["an unknown reason", "finished", { why: why("new group", [], "the moon is full") },
    "warning | Task finished, not tested: the moon is full"],
  ["a reason without parts", "finished", { why: { text: "the moon is full" } },
    "warning | Task finished, not tested: the moon is full"],
  ["refused edits never made", "not finished", { left: ["src/a.py:7,11", "b.py:2"] },
    "warning | Task ended, edits never made: src/a.py:7,11, b.py:2"],
  ["refused edits nobody was asked about", "finished", { passed: true, left: ["b.py:2"] },
    "warning | Task finished, tests pass, edits never made: b.py:2"],
  ["red and refused edits", "tests fail", { red: [red(["test_add"])], left: ["b.py:2"] },
    "close | Tests fail: test_add, edits never made: b.py:2"],
  ["an old name that is left", "finished", { passed: true, named: ["Log.cs:7", "src/a.cs:2,9"] },
    "warning | Task finished, tests pass, old name still at: Log.cs:7, src/a.cs:2,9"],
  ["red and an old name", "tests fail", { red: [red(["test_add"])], named: ["b.py:2"] },
    "close | Tests fail: test_add, old name still at: b.py:2"],
  ["a file a check changed", "finished", { passed: true, by_check: ["src/X.java"] },
    "warning | Task finished, tests pass, files changed while a check ran: src/X.java"],
  ["a file a check changed in a stopped task", "stopped", { by_check: ["a.txt"] },
    "warning | Task ended, files changed while a check ran: a.txt"],
  ["code that does not compile", "not finished", { not_built: true }, "warning | Task ended, the code does not compile"],
  ["what was not checked", "finished", { passed: true, not_checked: ["go vet", "mypy"] },
    "check | Task finished, tests pass, check incomplete: go vet, mypy"],
  ["regular work without a job", "finished", { no_job: true }, "warning | Task finished, no scheduled job was set up"],
  ["the same after another way was tried", "not finished", { no_job: true }, "warning | Task ended, no scheduled job was set up"],
  ["no word about tests", "finished", undefined, " | Task finished"],
]) {
  test(`the finish line: ${name}`, () => assert.equal(line(end, tests), `${expected} | changed: calc.py · ${END}`));
}

test("the finish line of a question names no file", () => {
  assert.equal(line("finished", {}, []), ` | Task finished | ${END}`);
});

test("three names stand in the line, a long one is cut, markup stays text", () => {
  const long = "test_" + "x".repeat(300);
  const said = line("tests fail", { red: [red([long], { old: true, stale: true }), red(["<b>b</b>"]), red(["c", "d", "e"], { old: true })] },
    ["a.py", "b.py", "c.py", "d.py"]);
  assert.equal(said, `close | Tests fail: ${long.slice(0, 79)}… (already before this task, not run again since the last change), `
    + `<b>b</b>, c (already before this task) and 2 more`
    + ` | changed: a.py, b.py, c.py and 1 more · ${END}`);
  const s = { info: { id: "s", cwd: "Z:/p" }, feedEl: page.document.createElement("div"), pendingCards: [],
              eventLog: [], confirmCards: new Map(), inlineBrowserAttempted: true };
  page.handleCoderEvent(s, { type: "final", ok: false, end: "tests fail", text: "", turns: 1, total_tokens: 1,
                             tests: { red: [red(["<b>b</b>"])] } });
  assert.equal(s.feedEl.querySelector(".feed-final b b"), null);
  assert.match(s.feedEl.querySelector(".feed-final").textContent, /^Tests fail: <b>b<\/b>/);
});

for (const [code, words, expected] of [
  ["en", "Do not run any tests.", 'not tested: the task says "Do not run any tests."'],
  ["de", "Führe keine Tests aus.", "nicht getestet: in Ihrer Aufgabe steht „Führe keine Tests aus.“"],
  ["es", "No ejecutes ninguna prueba.", "sin probar: la tarea dice «No ejecutes ninguna prueba.»"],
  ["fr", "N'exécute aucun test.", "non testé : votre tâche dit « N'exécute aucun test. »"],
  ["en", 'do not run <b>x</b> "a" „b“ «c»\n{names} $& now', 'not tested: the task says "do not run <b>x</b> "a" „b“ «c»\n{names} $& now"'],
]) {
  test(`the words of the task stand in the line in ${code}: ${words.slice(0, 20)}`, () => {
    const { window: win } = loadApp();
    if (code !== "en") runScript(win, `_catalog = ${readFileSync(new URL(`../localm/plugins/gui/static/i18n/${code}.json`, import.meta.url), "utf-8")};`);
    const tests = { why: why("order", [words]) };
    assert.ok(line("finished", tests, [], win).includes(`, ${expected} | `), line("finished", tests, [], win));
    const s = { info: { id: "s", cwd: "Z:/p" }, feedEl: win.document.createElement("div"), pendingCards: [],
                eventLog: [], confirmCards: new Map(), inlineBrowserAttempted: true };
    win.handleCoderEvent(s, { type: "final", ok: true, end: "finished", text: "", turns: 1, total_tokens: 1, tests });
    assert.equal(s.feedEl.querySelector(".feed-final b b"), null);
    assert.ok(s.feedEl.querySelector(".feed-final").textContent.includes(expected));
  });
}

for (const [code, expected] of [
  ["de", "Tests schlagen fehl: test_add (schon vor dieser Aufgabe, seit der letzten Änderung nicht noch einmal gelaufen) | geändert: calc.py"],
  ["es", "Fallan estas pruebas: test_add (ya antes de esta tarea, sin repetir desde el último cambio) | modificado: calc.py"],
  ["fr", "Des tests échouent : test_add (déjà avant cette tâche, pas relancé depuis la dernière modification) | modifié : calc.py"],
]) {
  test(`the finish line in ${code}`, () => {
    const { window: win } = loadApp();
    const words = readFileSync(new URL(`../localm/plugins/gui/static/i18n/${code}.json`, import.meta.url), "utf-8");
    runScript(win, `_catalog = ${words};`);
    assert.ok(line("tests fail", { red: [red(["test_add"], { old: true, stale: true })] }, ["calc.py"], win).startsWith(`close | ${expected}`));
  });
}

for (const [code, expected] of [
  ["de", "mit Änderungen in a.c:3 nach einem fehlgeschlagenen Testlauf: prüfen Sie, ob sie das sind, was Sie wollten"],
  ["es", "con cambios en a.c:3 tras una ejecución de pruebas fallida: comprueba que sean lo que pediste"],
  ["fr", "avec des modifications dans a.c:3 après une exécution des tests qui a échoué : vérifiez que ce sont celles que vous avez demandées"],
]) {
  test(`changes after a failed test in ${code}`, () => {
    const { window: win } = loadApp();
    const words = readFileSync(new URL(`../localm/plugins/gui/static/i18n/${code}.json`, import.meta.url), "utf-8");
    runScript(win, `_catalog = ${words};`);
    assert.ok(line("finished", { passed: true, touched: ["a.c:3"] }, [], win).includes(`, ${expected} | `));
  });
}

for (const [code, expected] of [
  ["de", "die Tests liefen und keiner schlug fehl"], ["es", "las pruebas se ejecutaron y ninguna falló"], ["fr", "les tests ont tourné et aucun n'a échoué"],
]) {
  test(`tests that ran without a name in ${code}`, () => {
    const { window: win } = loadApp();
    const words = readFileSync(new URL(`../localm/plugins/gui/static/i18n/${code}.json`, import.meta.url), "utf-8");
    runScript(win, `_catalog = ${words};`);
    assert.ok(line("finished", { passed: true, unnamed: true }, [], win).includes(`, ${expected} | `));
  });
}

for (const [code, last, told, settings] of [
  ["en", "files changed while a check ran: src/X.java", "While checkstyle ran, files changed: src/X.java. This can come from the project's own build, or", "project's own settings"],
  ["de", "während einer Prüfung geänderte Dateien: src/X.java", "Während checkstyle lief, haben sich Dateien geändert: src/X.java. Das kann vom eigenen Build des Projekts", "eigenen Einstellungen des Projekts"],
  ["es", "archivos que cambiaron durante una comprobación: src/X.java", "Mientras se ejecutaba checkstyle, cambiaron archivos: src/X.java. Puede venir de la propia compilación del proyecto", "propia configuración del proyecto"],
  ["fr", "fichiers modifiés pendant une vérification : src/X.java", "Pendant l'exécution de checkstyle, des fichiers ont changé : src/X.java. Cela peut venir de la compilation propre au projet", "réglages propres au projet"],
]) {
  test(`a file that a check changed is told once and in the last line, in ${code}`, () => {
    const { window: win } = loadApp();
    if (code !== "en") {
      const words = readFileSync(new URL(`../localm/plugins/gui/static/i18n/${code}.json`, import.meta.url), "utf-8");
      runScript(win, `_catalog = ${words};`);
    }
    const s = { info: { id: "s1", cwd: "Z:/proj", mode: "log" }, feedEl: win.document.createElement("div"), pendingCards: [],
                busy: true, eventLog: [], confirmCards: new Map(), inlineBrowserAttempted: true };
    const said = (name, from, file) => `While ${name} ran, files changed: ${file}. This can come from the project's own ${from}, or from somebody who saved them meanwhile.`;
    const text = said("checkstyle", "build", "src/X.java"), other = said("eslint", "settings", "b.txt");
    win.handleCoderEvent(s, { type: "info", code: "changed_by_build", name: "checkstyle", file: "src/X.java", text });
    win.handleCoderEvent(s, { type: "info", code: "changed_by_check", name: "eslint", file: "b.txt", text: other });
    win.handleCoderEvent(s, { type: "user", keep_fixing: true, text: "go on" });
    win.handleCoderEvent(s, { type: "final", ok: false, end: "stopped", text: `Done.\n\n[${text}]\n\n[${other}]`, turns: 1, total_tokens: 5,
                              changed_files: ["src/A.java"], tests: { by_check: ["src/X.java", "b.txt"] } });
    const lines = [...s.feedEl.querySelectorAll(".feed-info")].map((n) => n.textContent);
    assert.equal(lines.filter((l) => l.includes("src/X.java")).length, 1, JSON.stringify(lines));
    assert.ok(lines[0].startsWith(told), lines[0]);
    assert.deepEqual(lines.filter((l) => l.includes("b.txt")).map((l) => l.includes("eslint") && l.includes(settings)), [true], JSON.stringify(lines));
    const end = s.feedEl.querySelector(".feed-final").textContent;
    assert.ok(end.includes(last) && end.includes("src/A.java"), end);
  });
}

for (const [code, expected] of [
  ["en", "Task ended, the code does not compile, check incomplete: go vet"], ["de", "Aufgabe beendet, der Code lässt sich nicht kompilieren, Prüfung unvollständig: go vet"],
  ["es", "Tarea terminada, el código no compila, comprobación incompleta: go vet"], ["fr", "Tâche arrêtée, le code ne compile pas, vérification incomplète : go vet"],
]) {
  test(`code that does not compile in ${code}`, () => {
    const { window: win } = loadApp();
    if (code !== "en") {
      const words = readFileSync(new URL(`../localm/plugins/gui/static/i18n/${code}.json`, import.meta.url), "utf-8");
      runScript(win, `_catalog = ${words};`);
    }
    assert.ok(line("not finished", { not_built: true, not_checked: ["go vet"] }, [], win).startsWith(`warning | ${expected} | `));
  });
}

test("the line about what was not checked is no part of the answer", () => {
  const out = page.splitFinalNotes("Done.\n\n[not finished: the code does not compile: x.go: no]\n\n[not checked: go vet did not check x.go: a [b] c]");
  assert.equal(out.body, "Done.");
  assert.equal(out.notes.length, 2);
});

test("a line the model wrote is no note, at the end or in the middle", () => {
  for (const answer of ["All good.\n\n[tests pass]", "I ran it [tests fail: a] and then fixed list[int]", "see [1]\n[2]"]) {
    const out = page.splitFinalNotes(`${answer}\n\n[tests fail: test_a]\n\n[session record: no files changed]`);
    assert.equal(out.body, answer);
    assert.deepEqual([...out.notes], ["[tests fail: test_a]", "[session record: no files changed]"]);
  }
});

test("the line about files that changed during a check is a note and no part of the answer", () => {
  const note = "[While eslint ran, files changed: b.txt. This can come from the project's own settings, or from somebody who saved them meanwhile.]";
  const out = page.splitFinalNotes(`Done.\n\n${note}\n\n[session record: no files changed]`);
  assert.equal(out.body, "Done.");
  assert.deepEqual([...out.notes], [note, "[session record: no files changed]"]);
});

test("the line about an old name is a note and no part of the answer", () => {
  const out = page.splitFinalNotes("Done.\n\n[a name that was taken away still stands at: b.py:2]\n\n[session record: no files changed]");
  assert.equal(out.body, "Done.");
  assert.deepEqual([...out.notes], ["[a name that was taken away still stands at: b.py:2]", "[session record: no files changed]"]);
});

test("an answer that was streamed is not shown again with its notes", () => {
  const s = { info: { id: "s2", cwd: "Z:/p" }, feedEl: page.document.createElement("div"), pendingCards: [],
              eventLog: [], confirmCards: new Map(), inlineBrowserAttempted: true };
  const answer = "The test is red.\n\n[1, 2, 3]";
  page.handleCoderEvent(s, { type: "token", text: answer });
  page.handleCoderEvent(s, { type: "info", code: "run_end", text: "[tests fail: test_a[x] in test_calc.py]" });
  page.handleCoderEvent(s, { type: "final", ok: false, end: "tests fail", turns: 1, total_tokens: 1,
    tests: { red: [red(["test_a[x]"])] },
    text: `${answer}\n\n[tests fail: test_a[x] in test_calc.py]\n\n[session record: no files changed]` });
  const shown = [...s.feedEl.querySelectorAll(".feed-info")];
  assert.equal(shown.length, 1);
  assert.equal(shown[0].querySelector("details:not([open]) > summary").textContent, "Record of this task");
  assert.equal(shown[0].querySelector("code").textContent, "[tests fail: test_a[x] in test_calc.py]\n[session record: no files changed]");
});

const session = () => ({ info: { id: "s3", cwd: "Z:/p" }, feedEl: page.document.createElement("div"), pendingCards: [],
                         eventLog: [], confirmCards: new Map(), inlineBrowserAttempted: true });
const RED = { type: "final", ok: false, end: "tests fail", text: "", turns: 1, total_tokens: 1, tests: { red: [red(["test_a"])] } };
const buttons = (s) => [...s.feedEl.querySelectorAll(".feed-final button")];

test("what the last line does not say stays in sight", () => {
  const s = session();
  page.handleCoderEvent(s, { ...RED, text: "[not finished: x needed a yes]\n\n[tests fail: test_a]\n\n[not checked: go vet did not check x.go]\n\n[session record: no files changed]" });
  const shown = [...s.feedEl.querySelectorAll(".feed-info")];
  assert.equal(shown[0].textContent, "[not finished: x needed a yes] \u00b7 [not checked: go vet did not check x.go]");
  assert.equal(shown[1].querySelector("code").textContent, "[tests fail: test_a]\n[session record: no files changed]");
});

test("a bracket in a file's name or a line about changed tests behind them keeps no note in the answer", () => {
  const record = "[session record: 2 file(s) changed: app/[id]/page.txt, a.py]";
  const warning = "This session changed files a passing check cannot vouch for - review these by hand:\n  Test files:\n    - tests/test_a.py";
  const out = page.splitFinalNotes(`Done [1].\n\n[tests fail: test_a]\n\n${record}\n\n${warning}`);
  assert.equal(out.body, "Done [1].");
  assert.deepEqual([...out.notes], ["[tests fail: test_a]", record, warning]);
  const s = session();
  page.handleCoderEvent(s, { ...RED, text: `Done.\n\n[tests fail: test_a]\n\n${record}\n\n${warning}` });
  assert.equal(s.feedEl.querySelector(".feed-info details code").textContent, `[tests fail: test_a]\n${record}`);
  assert.ok([...s.feedEl.querySelectorAll(".feed-info")].some((n) => n.textContent === warning));
});

test("a stop before all tests had run is in the last line", () => {
  assert.equal(line("stopped", { red: [red(["test_a"])], halted: true }), "close | Task ended, tests fail: test_a, stopped before all tests had run | changed: calc.py \u00b7 3 turns, 900 tokens");
});

test("the icon is decoration, the words are read", () => {
  const s = session();
  page.handleCoderEvent(s, RED);
  const icon = s.feedEl.querySelector('.feed-final [data-icon-name="close"]');
  assert.equal(icon.getAttribute("aria-hidden"), "true");
  assert.equal(s.feedEl.querySelector(".feed-final").textContent.trim(), "Tests fail: test_a 1 turn, 1 tokens");
});

test("a resumed session and the export name the click", () => {
  const s = session();
  page.handleCoderEvent(s, { type: "history", role: "user", text: "Keep fixing", keep_fixing: true });
  assert.match(s.feedEl.lastElementChild.textContent, /Keep fixing/);
  for (const ev of [RED, { type: "keep_fixing", id: "one" }, { type: "keep_fixing", id: null, started: true }, RED,
                    { type: "keep_fixing", id: null }]) page.handleCoderEvent(s, ev);
  const out = page.coderLogToMarkdown(s.eventLog, "# t");
  assert.equal(out.match(/\*\*.*\*\*: Keep fixing/g).length, 1);
});

test("the button stands on the newest line while the server offers it", () => {
  const s = session();
  page.handleCoderEvent(s, RED);
  assert.equal(buttons(s).length, 0);
  page.handleCoderEvent(s, { type: "keep_fixing", id: "one" });
  page.handleCoderEvent(s, { type: "keep_fixing", id: null, started: true });
  assert.equal(buttons(s).length, 0);
  assert.equal(s.busy, true);
  assert.match(s.feedEl.lastElementChild.textContent, /Keep fixing/);
  page.handleCoderEvent(s, RED);
  page.handleCoderEvent(s, { type: "keep_fixing", id: "two" });
  assert.equal(s.busy, false);
  assert.equal(buttons(s).length, 1);
  assert.equal(buttons(s)[0].closest(".feed-final"), [...s.feedEl.querySelectorAll(".feed-final")].pop());
  page.handleCoderEvent(s, { type: "keep_fixing", id: null });
  assert.equal(buttons(s).length, 0);
});

test("a click sends the id of the offer once, a refusal gives the button back", async () => {
  const s = session();
  page.handleCoderEvent(s, RED);
  page.handleCoderEvent(s, { type: "keep_fixing", id: "one" });
  const sent = [], before = page.fetch;
  page.fetch = async (url, opts) => {
    if (!String(url).endsWith("/keep-fixing")) return before(url, opts);
    sent.push([url, opts.method, JSON.parse(opts.body).id]);
    return { ok: false, status: 409, statusText: "", json: async () => ({ detail: "This offer is no longer open" }) };
  };
  const [button] = buttons(s);
  button.click();
  button.click();
  assert.equal(button.disabled, true);
  await new Promise((done) => setTimeout(done, 20));
  page.fetch = before;
  assert.deepEqual(sent, [["/api/coder/sessions/s3/keep-fixing", "POST", "one"]]);
  assert.equal(button.disabled, false);
});

test("the notes about a cut answer are not part of it", () => {
  const half = "The fault is in add: it";
  const out = page.splitFinalNotes(`${half}\n\n[cut off: this answer reached the reply length limit and ends here]`
    + "\n\n[not finished: the answer is cut off]\n\n[session record: no files changed]");
  assert.equal(out.body, half);
  assert.equal(out.notes.length, 3);
  assert.equal(page.splitFinalNotes(`${half}\n\n[tests fail: test_add]\n\n[the answer is cut off]`).body, half);
});
