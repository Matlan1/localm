// SPDX-License-Identifier: AGPL-3.0-or-later
// The line of a scheduled job the coder set up: its texts and buttons in every state,
// what a click sends, that it follows the server, and its texts in every language.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { loadApp, loadAppWithPages, runScript } from "./harness.mjs";

const JOB = {
  id: "j1", name: "Morning tests", task: "Run the tests", folder: "D:\\shop", scope: null,
  programs: true, when: { kind: "daily", time: "09:00" }, paid: null, private: false,
  stored: true, on: false, ran_at: null, next_run: null, running: null,
  started: false, why: null, replaces: null, answer: { choice: "ask", of: "all", chosen: true },
};
const NEXT = Date.UTC(2026, 11, 28, 8, 0) / 1000;
const settle = () => new Promise((r) => setTimeout(r, 20));

test("what a job may do is one sentence, with the tools a project asks before", async () => {
  const { window } = loadApp();
  const say = (programs, asks) => window.jobRightsText({ programs, asks });
  assert.equal(say(true, []), "Can run programs.");
  assert.equal(say(false, ["run_shell"]), "Only reads and changes files in its folder.");
  const but = "Can run programs, but not run_shell, run_tests: this project asks first, and in a job nobody answers.";
  assert.equal(say(true, ["run_shell", "run_tests"]), but);
  const { card } = await cardFor(() => ({ ...JOB, asks: ["run_shell", "run_tests"] }));
  assert.ok(seen(card, ".sched-what").endsWith(but));
});

/** The card for a server that answers `answer(method, body)`: a job, or {status, detail}. */
async function cardFor(answer) {
  const { window } = loadApp();
  const calls = [];
  window.fetch = async (url, opts = {}) => {
    if (!String(url).includes("/schedules/")) return { ok: true, status: 200, json: async () => ({}) };
    const call = { url: String(url), method: opts.method || "GET", body: opts.body && JSON.parse(opts.body) };
    calls.push(call);
    const got = await answer(call.method, call.body);
    const status = got.status || 200;
    return { ok: status < 300, status, statusText: "status " + status, json: async () => got };
  };
  const card = window.buildScheduleCard({ info: { id: "sid1" } },
    { type: "coder_schedule", job_id: "j1", name: "Morning tests", when: JOB.when });
  window.document.body.appendChild(card);
  await settle();
  return { window, card, calls };
}
const seen = (card, cls) => card.querySelector(cls).textContent;
const allButtons = (card) => [...card.querySelectorAll(".buttons button[data-action]")].map((b) => b.dataset.action);
const buttons = (card) => allButtons(card).filter((action) => action !== "details");
const click = async (card, action) => {
  card.querySelector(`button[data-action="${action}"]`).click();
  await settle();
};

const STATES = [
  ["new", {}, /^Off until you turn it on\.$/, ["on", "remove"]],
  ["private", { stored: false, private: true }, /^Off until .* saved only when you turn it on\.$/, ["on", "remove"]],
  ["on, never ran", { on: true, next_run: NEXT }, /^On\. First run: .*28/, ["run", "off", "remove"]],
  ["on, has run", { on: true, next_run: NEXT, ran_at: 5 }, /^On\. Next run: .*28/, ["run", "off", "remove"]],
  ["on without asking", { on: true, next_run: NEXT, started: true }, /^Started without asking\. First run: .*28/,
    ["run", "off", "remove"]],
  ["waiting for a reason", { why: "outside" }, /^Off until .* may have read a web page .*so it asks\.$/, ["on", "remove"]],
  ["in place of another", { replaces: "Small" }, /^Off until .* takes the place of the job "Small"/, ["on", "remove"]],
  ["running", { on: true, next_run: NEXT, running: 185 }, /running, 3 min$/, ["off", "remove"]],
];
for (const [name, change, state, actions] of STATES) {
  test(`the card of a job that is ${name}`, async () => {
    const { card } = await cardFor(() => ({ ...JOB, ...change }));
    assert.equal(seen(card, "b"), change.on ? "Morning tests" : "New scheduled job: Morning tests");
    assert.match(seen(card, ".sched-what"), /^Every day at 0?9:00.*\. Can run programs\.$/);
    assert.match(seen(card, ".sched-state"), state);
    assert.deepEqual(buttons(card), actions);
    assert.equal(seen(card, ".sched-next summary"), "When the coder schedules work: Ask me first (all folders)");
    const details = seen(card, ".sched-details");
    for (const part of ["Task: Run the tests", "Folder: D:\\shop", "local model", "only while LocaLM is open"]) {
      assert.ok(details.includes(part), part);
    }
    assert.equal(details.includes("Keeps no record"), !!change.private);
    assert.ok(card.querySelector(".sched-details").hidden);
    assert.equal(allButtons(card).at(-1), "details");
    assert.equal(card.querySelector(".btn-primary"), null, "no loud button in a line");
  });
}

test("a time on a computer with another clock says whose time it is", async () => {
  const here = -new Date().getTimezoneOffset();
  const what = async (change) => seen((await cardFor(() => ({ ...JOB, ...change }))).card, ".sched-what");
  const said = "This is the time of day on the computer LocaLM runs on.";
  assert.match(await what({ utc_offset: here + 60 }), new RegExp(`^Every day at 0?9:00.*\\. ${said} Can run programs\\.$`));
  assert.ok((await what({ utc_offset: here - 60, when: { kind: "other", schedule: "0 9 * 1 *" } })).includes(said));
  assert.ok(!(await what({ utc_offset: here })).includes(said));
  assert.ok(!(await what({ utc_offset: here + 60, when: { kind: "minutes", minutes: 30 } })).includes(said));
});

test("rights, money and a file limit are said", async () => {
  const { card } = await cardFor(() => ({ ...JOB, programs: false, paid: "OpenAI", scope: "src/**" }));
  assert.match(seen(card, ".sched-what"),
    /Only reads and changes files in its folder\. Can cost money: OpenAI checks its changes\.$/);
  assert.ok(seen(card, ".sched-details").includes("D:\\shop (src/**)"));
});

test("every kind of time line reads as a sentence", () => {
  const { window } = loadApp();
  const say = (when) => window.scheduleText(when);
  assert.match(say({ kind: "weekly", time: "18:30", days: [0, 6] }), /^Mondays and Sundays at (06:30 PM|6:30 PM|18:30)\.$/);
  assert.match(say({ kind: "weekly", time: "07:45", days: [0, 1, 2, 3, 4] }), /^Monday to Friday at /);
  assert.match(say({ kind: "monthly", time: "09:00", day: 28 }), /^On day 28 of every month at/);
  assert.match(say({ kind: "monthly", time: "09:00", day: 31 }), /^On day 31 at .*, only in months that have it\.$/);
  assert.equal(say({ kind: "minutes", minutes: 1 }), "Every minute.");
  assert.equal(say({ kind: "minutes", minutes: 60 }), "Every hour.");
  assert.equal(say({ kind: "minutes", minutes: 1440 }), "Every 24 hours.");
  assert.equal(say({ kind: "minutes", minutes: 2880 }), "Every 2 days.");
  assert.equal(say({ kind: "minutes", minutes: 90 }), "Every 90 minutes.");
  assert.equal(say({ kind: "seconds", seconds: 90 }), "Every 90 seconds.");
  assert.equal(say({ kind: "other", schedule: "*/5 * * * *" }), "cron: */5 * * * *");
});

test("a click sends one request and the card shows what the server answers", async () => {
  let job = { ...JOB };
  const { card, calls } = await cardFor((method, body) => {
    if (method === "POST") job = { ...job, on: body.on, next_run: body.on ? NEXT : null };
    if (method === "DELETE") job = { gone: true };
    return job;
  });
  const on = card.querySelector('button[data-action="on"]');
  on.click(); on.click();
  await settle();
  assert.deepEqual(calls.filter((c) => c.method === "POST").map((c) => c.body), [{ on: true }]);
  assert.equal(calls[0].url, "/api/coder/sessions/sid1/schedules/j1");
  assert.match(seen(card, ".sched-state"), /^On\. First run/);
  await click(card, "off");
  assert.match(seen(card, ".sched-state"), /^Off until/);
  await click(card, "remove");
  assert.equal(seen(card, ".sched-state"), "This job was removed.");
  assert.deepEqual(buttons(card), []);
  assert.ok(card.classList.contains("answered") && card.querySelector(".sched-details").hidden);
  assert.deepEqual(allButtons(card), []);
  assert.equal(seen(card, "b"), "Morning tests");
});

test("removing a job that has results asks first", async () => {
  const { window, card, calls } = await cardFor(() => ({ ...JOB, ran_at: 5 }));
  await click(card, "remove");
  assert.equal(calls.filter((c) => c.method === "DELETE").length, 0);
  const modal = window.document.getElementById("modal");
  assert.match(modal.textContent, /Delete job "Morning tests"\?.*also removes its results/s);
  [...modal.querySelectorAll("button")].find((b) => b.textContent === "Remove").click();
  await settle();
  assert.equal(calls.filter((c) => c.method === "DELETE").length, 1);
});

const ON = { ...JOB, on: true, next_run: NEXT };
/** A card with a job that is on, whose run ends with what `finish` is called with. */
async function runFrom() {
  let finish;
  const got = await cardFor(() => ON);
  const { window } = got;
  const reads = window.fetch;
  got.runs = [];
  window.fetch = async (url, opts = {}) => {
    if (!String(url).endsWith("/run")) return reads(url, opts);
    got.runs.push([opts.method, String(url)]);
    const [status, body] = await new Promise((r) => { finish = r; });
    return { ok: status < 300, status, statusText: "", json: async () => body };
  };
  got.toasts = () => window.document.getElementById("toast").textContent;
  got.finish = async (status, body) => { finish([status, body]); await settle(); };
  return got;
}

test("Run now starts the job once by the Jobs page's own way and comes back when the run ends", async () => {
  const { card, calls, runs, finish, toasts } = await runFrom();
  await click(card, "run");
  assert.deepEqual(runs, [["POST", "/api/jobs/j1/run"]]);
  assert.deepEqual(buttons(card), ["off", "remove"], "no second start while it runs");
  const before = calls.length;
  await finish(200, { status: "ok" });
  assert.equal(calls.length, before + 1, "the card reads the job again");
  assert.deepEqual(buttons(card), ["run", "off", "remove"]);
  assert.match(toasts(), /Job "Morning tests" ran \(ok\)/);
});

for (const [name, status, body, said] of [
  ["fails", 200, { status: "error", error: "no model" }, /Job "Morning tests" failed: no model/],
  ["ends with failing tests", 200, { status: "tests fail" }, /ran, and tests fail/],
  ["is stopped", 200, { status: "stopped" }, /Job "Morning tests" stopped/],
  ["is refused", 409, { detail: "A job run is already in progress" }, /Run failed: A job run is already in progress/],
]) {
  test(`a run that ${name} is said`, async () => {
    const { card, finish, toasts } = await runFrom();
    await click(card, "run");
    await finish(status, body);
    assert.match(toasts(), said);
    assert.deepEqual(buttons(card), ["run", "off", "remove"]);
  });
}

test("a card that shows a run reads again until it has ended", async () => {
  let answer = { ...ON, running: 3 };
  const { window, card, calls } = await cardFor(() => answer);
  assert.match(seen(card, ".sched-state"), /running, 3 s$/);
  const before = calls.length;
  answer = { ...ON, ran_at: 5 };
  await new Promise((r) => setTimeout(r, 5200));
  assert.equal(calls.length, before + 1);
  assert.match(seen(card, ".sched-state"), /^On\. Next run/);
  card.remove();
  window.close();
});

test("a card that is drawn again keeps the focus on the same button, never on another", async () => {
  let answer = ON;
  const { window, card } = await cardFor(() => answer);
  const focused = () => window.document.activeElement.dataset.action;
  card.querySelector('[data-action="remove"]').focus();
  window.dispatchEvent(new window.Event("focus"));
  await settle();
  assert.equal(focused(), "remove");
  card.querySelector('[data-action="run"]').focus();
  answer = { ...ON, running: 1 };
  window.dispatchEvent(new window.Event("focus"));
  await settle();
  assert.equal(window.document.activeElement, card, "the button is gone, so the card has it");
  card.remove();
});

test("a job whose task starts a program without the right says so and offers it", async () => {
  let job = { ...JOB, programs: false, needs_programs: true };
  const { card, calls } = await cardFor((method) => (method === "POST" ? (job = { ...JOB }) : job));
  assert.match(seen(card, ".sched-what"), /Only reads and changes files in its folder\.$/);
  assert.equal(seen(card, ".sched-needs"), "This task needs to run a program, but the job may not run any. It would not finish.");
  assert.deepEqual(buttons(card), ["programs", "on", "remove"]);
  await click(card, "programs");
  assert.deepEqual([calls.at(-1).method, calls.at(-1).url.endsWith("/schedules/j1/programs")], ["POST", true]);
  assert.match(seen(card, ".sched-what"), /Can run programs\.$/);
  assert.ok(card.querySelector(".sched-needs").hidden);
  assert.deepEqual(buttons(card), ["on", "remove"]);
  assert.match(seen(card, ".sched-state"), /^Off until/);
});

test("a change that fails is said and leaves the card as it was", async () => {
  const { card } = await cardFor((method) => (
    method === "POST" ? { status: 500, detail: "disk full" } : JOB));
  await click(card, "on");
  assert.equal(seen(card, ".sched-problem"), "Could not change the job: disk full");
  assert.match(seen(card, ".sched-state"), /^Off until/);
  assert.deepEqual(buttons(card), ["on", "remove"]);
  assert.ok(![...card.querySelectorAll(".buttons button")].some((b) => b.disabled));
});

test("a card that cannot be read keeps its name and offers nothing", async () => {
  const { card } = await cardFor(() => ({ status: 409, detail: "The Jobs plugin is switched off." }));
  assert.equal(seen(card, "b"), "New scheduled job: Morning tests");
  assert.equal(seen(card, ".sched-problem"), "The job could not be read: The Jobs plugin is switched off.");
  assert.match(seen(card, ".sched-what"), /^Every day at/);
  assert.deepEqual(allButtons(card), []);
});

test("a card that could be read once loses its buttons while it cannot, and gets them back", async () => {
  let answer = JOB;
  const { window, card } = await cardFor(() => answer);
  answer = { status: 409, detail: "off" };
  window.dispatchEvent(new window.Event("focus"));
  await settle();
  assert.deepEqual(allButtons(card), ["details"]);
  answer = JOB;
  window.dispatchEvent(new window.Event("focus"));
  await settle();
  assert.deepEqual(buttons(card), ["on", "remove"]);
  assert.ok(card.querySelector(".sched-problem").hidden);
});

test("the card follows a change made elsewhere when the window gets the focus", async () => {
  let job = JOB;
  const { window, card, calls } = await cardFor(() => job);
  job = { ...JOB, on: true, next_run: NEXT, name: "Renamed" };
  window.dispatchEvent(new window.Event("focus"));
  await settle();
  assert.match(seen(card, ".sched-state"), /^On\./);
  assert.equal(seen(card, "b"), "Renamed");
  card.remove();
  const before = calls.length;
  window.dispatchEvent(new window.Event("focus"));
  await settle();
  assert.equal(calls.length, before);
});

test("name, task and folder stay text", async () => {
  const evil = "<img src=x onerror=alert(1)>";
  const { card } = await cardFor(() => ({ ...JOB, name: evil, task: evil, folder: evil, scope: evil }));
  assert.equal(card.querySelector("img"), null);
  assert.equal(seen(card, "b"), "New scheduled job: " + evil);
});

test("a feed that is read again draws its cards again", async () => {
  const { window } = loadApp({ fetchImpl: async (url, opts = {}) => (/\/events/.test(String(url))
    ? { ok: true, status: 200, body: { getReader: () => ({ read: () => new Promise(() => {}), cancel() {} }) }, opts }
    : { ok: true, status: 200, statusText: "", json: async () => JOB, text: async () => "" }) });
  for (const id of ["a", "b", "c", "d"]) {
    window.__info = { id, cwd: "Z:/" + id, busy: false };
    window.registerSession(window.__info, { replay: false });
  }
  window.activateSession("a");
  await settle();
  const s = window.eval("coder").sessions.get("a");
  const event = { type: "coder_schedule", job_id: "j1", name: "n", when: JOB.when };
  window.handleCoderEvent(s, event);
  assert.equal(s.feedEl.querySelectorAll(".schedule-card").length, 1);
  window.activateSession("d");
  await settle();
  window.activateSession("a");
  await settle();
  window.handleCoderEvent(s, event);
  await settle();
  assert.equal(s.feedEl.querySelectorAll(".schedule-card").length, 1);
});

test("a new card has the earlier ones read again", async () => {
  const { window } = loadApp();
  let gone = false;
  window.fetch = async (url) => ({ ok: true, status: 200,
    json: async () => (gone && String(url).endsWith("/j1") ? { gone: true } : JOB) });
  const s = { info: { id: "sid1" }, feedEl: window.document.createElement("div"), confirmCards: new Map(), log: [] };
  window.document.body.appendChild(s.feedEl);
  window.handleCoderEvent(s, { type: "coder_schedule", job_id: "j1", name: "n" });
  await settle();
  gone = true;
  window.handleCoderEvent(s, { type: "coder_schedule", job_id: "j2", name: "n" });
  await settle();
  const [first, second] = s.feedEl.querySelectorAll(".schedule-card");
  assert.equal(seen(first, ".sched-state"), "This job was removed.");
  assert.deepEqual(buttons(second), ["on", "remove"]);
});

test("the beginning of the task stands above the buttons, without Details", async () => {
  const task = "\n\n   \nRun the tests\n\n\nand write the result to a file" + " x".repeat(300);
  const { card } = await cardFor(() => ({ ...JOB, task }));
  const shown = card.querySelector(".sched-task");
  assert.match(shown.textContent, /^Task: Run the tests and write the result to a file x x/);
  assert.equal(shown.closest(".sched-details"), null);
  assert.ok(shown.compareDocumentPosition(card.querySelector(".buttons")) & 4, "it stands before the buttons");
  assert.ok(seen(card, ".sched-details").includes(task), "the whole text stays in Details");
});

test("Details unfolds below the line and stays open when the job is read again", async () => {
  const { window, card } = await cardFor(() => ON);
  const button = () => card.querySelector('[data-action="details"]');
  const more = card.querySelector(".sched-details");
  assert.equal(button().getAttribute("aria-expanded"), "false");
  button().focus();
  button().click();
  assert.deepEqual([more.hidden, button().getAttribute("aria-expanded")], [false, "true"]);
  assert.ok(button().compareDocumentPosition(more) & 4, "it stands below the buttons");
  window.dispatchEvent(new window.Event("focus"));
  await settle();
  assert.deepEqual([more.hidden, button().getAttribute("aria-expanded")], [false, "true"]);
  assert.equal(window.document.activeElement, button());
  button().click();
  assert.deepEqual([more.hidden, button().getAttribute("aria-expanded")], [true, "false"]);
});

test("a job that is removed while its Details are open leaves no empty place", async () => {
  const { card } = await cardFor((method) => (method === "DELETE" ? { gone: true } : JOB));
  await click(card, "details");
  assert.equal(card.querySelector(".sched-details").hidden, false);
  await click(card, "remove");
  assert.equal(card.querySelector(".sched-details").hidden, true);
});

test("the question for the next jobs stands below the line and goes with the job", async () => {
  const { card } = await cardFor((method) => (method === "DELETE" ? { gone: true }
    : { ...JOB, answer: { choice: "ask", of: "all", chosen: false } }));
  const question = card.querySelector(".sched-next");
  assert.deepEqual([question.hidden, question.open], [false, true]);
  assert.ok(card.querySelector(".sched-details").compareDocumentPosition(question) & 4, "it stands below Details");
  assert.equal(card.querySelector(".notice-row").contains(question), false);
  await click(card, "remove");
  assert.equal(question.hidden, true);
});

test("a card is read again when its session or the Coder is shown", async () => {
  const { window } = loadAppWithPages();
  let on = false;
  window.fetch = async (url) => ({ ok: true, status: 200,
    json: async () => (String(url).includes("/schedules/") ? { ...JOB, on, next_run: NEXT } : {}) });
  runScript(window, `
    for (const id of ["sid1", "sid2"]) {
      const feedEl = document.createElement("div");
      document.body.appendChild(feedEl);
      coder.sessions.set(id, { info: { id, cwd: "/p" }, feedEl, pendingCards: [], confirmCards: new Map(), log: [] });
    }
    window.__s = coder.sessions.get("sid1");
    activateSession("sid1");
  `);
  window.handleCoderEvent(window.__s, { type: "coder_schedule", job_id: "j1", name: "n" });
  await settle();
  const card = window.__s.feedEl.querySelector(".schedule-card");
  assert.match(seen(card, ".sched-state"), /^Off/);
  on = true;
  window.onViewShown("coder");
  await settle();
  assert.match(seen(card, ".sched-state"), /^On\./);
  window.activateSession("sid2");
  on = false;
  window.activateSession("sid1");
  await settle();
  assert.match(seen(card, ".sched-state"), /^Off/);
});

test("one event more for the same job makes no second card", async () => {
  const { window } = loadApp();
  window.fetch = async () => ({ ok: true, status: 200, json: async () => JOB });
  const s = { info: { id: "sid1" }, feedEl: window.document.createElement("div"), confirmCards: new Map(), log: [] };
  window.document.body.appendChild(s.feedEl);
  for (let i = 0; i < 2; i++) window.handleCoderEvent(s, { type: "coder_schedule", job_id: "j1", name: "n" });
  assert.ok(s.feedEl.querySelector(".schedule-card").classList.contains("held"), "a stray click must not answer it");
  await settle();
  assert.equal(s.feedEl.querySelectorAll(".schedule-card").length, 1);
});

test("the texts are there in every language with their placeholders", () => {
  const base = new URL("../localm/plugins/gui/static/", import.meta.url);
  const english = Object.fromEntries([...readFileSync(new URL("app/i18n-en.js", base), "utf8")
    .matchAll(/^ {2}"((?:coder\.schedule\.|jobs\.(?:waiting|byCoder))[^"]*)": (".*"),\r?$/gm)]
    .map((m) => [m[1], JSON.parse(m[2])]));
  assert.equal(Object.keys(english).length, 67);
  const marks = (s) => [...s.matchAll(/\{\w+\}/g)].map((m) => m[0]).sort();
  for (const code of ["de", "es", "fr"]) {
    const texts = JSON.parse(readFileSync(new URL(`i18n/${code}.json`, base), "utf8"));
    for (const [key, text] of Object.entries(english)) {
      assert.deepEqual(marks(texts[key] || ""), marks(text), `${code} ${key}`);
      assert.ok(texts[key], `${code} ${key}`);
    }
  }
});
