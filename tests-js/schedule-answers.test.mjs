// SPDX-License-Identifier: AGPL-3.0-or-later
// "When the coder schedules work": the question on a job's card, the list in Settings and
// the choice in the window that starts a session.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, loadAppWithPages, runScript } from "./harness.mjs";

const settle = () => new Promise((r) => setTimeout(r, 20));
const DATA = { general: "ask", on: 0, jobs: true, folders: [
  { folder: "D:\\shop", choice: "start", state: "ok" }, { folder: "D:\\old", choice: "risky", state: "missing" },
  { folder: "D:\\new", choice: "start", state: "replaced" }] };

/** The page with a server that answers `reply(method, url, body)`; what was sent is in `sent`. */
function page(reply = () => DATA) {
  const { window } = loadApp();
  const sent = [];
  window.fetch = async (url, opts = {}) => {
    const [method, body] = [opts.method || "GET", opts.body && JSON.parse(opts.body)];
    if (method !== "GET") sent.push([method, String(url), body]);
    const got = await reply(method, String(url), body);
    return { ok: !got.detail, status: got.detail ? 400 : 200, statusText: "", json: async () => got };
  };
  return { window, sent };
}

function question(answer, reply = () => ({ ...DATA, answer: { choice: "start", of: "all", chosen: true } })) {
  const { window, sent } = page(reply);
  let saved = 0;
  const q = window.scheduleQuestion("j1", () => "D:\\shop", () => { saved += 1; });
  window.document.body.appendChild(q.box);
  q.show(answer);
  return { q, box: q.box, sent, saved: () => saved, radio: (v) => q.box.querySelector(`input[value="${v}"]`),
    save: async () => { q.box.querySelector("button").click(); await settle(); } };
}
const NEW = { choice: "ask", of: "all", chosen: false };

test("the question is open until the user has chosen, then one line with the answer", () => {
  const fresh = question(NEW);
  assert.equal(fresh.box.open, true);
  assert.equal(fresh.box.querySelector("summary").textContent, "Next time, should the coder ask you first?");
  assert.equal(fresh.radio("ask").checked, true);
  for (const [of, said] of [["folder", "this folder"], ["all", "all folders"], ["D:\\", "D:\\"]]) {
    const { box } = question({ choice: "risky", of, chosen: true });
    assert.equal(box.open, false);
    assert.equal(box.querySelector("summary").textContent,
      `When the coder schedules work: Ask me only for risky ones (${said})`);
  }
  assert.equal(question(null).box.hidden, true, "nobody is asked who may not answer");
});

test("an answer is kept for this folder or for all folders", async () => {
  const { radio, box, sent, saved, save } = question(NEW);
  radio("start").checked = true;
  await save();
  assert.deepEqual(sent, [["PUT", "/api/coder/schedule-choices", { folder: "D:\\shop", choice: "start" }]]);
  box.querySelector("select").value = "all";
  await save();
  assert.deepEqual(sent[1], ["PATCH", "/v1/config", { coder_schedules: "start" }]);
  assert.equal(saved(), 2);
  assert.match(box.textContent, /Saved\. It counts from the next job on\./);
});

test("an answer for all folders says when a closer one still counts here", async () => {
  for (const [of, said] of [["D:\\", "Ask me first (D:\\)."], ["folder", "Ask me first."]]) {
    const { box, save } = question(NEW, () => ({ ...DATA, answer: { choice: "ask", of, chosen: true } }));
    box.querySelector("select").value = "all";
    await save();
    assert.ok(box.textContent.endsWith(`Saved. In this folder another answer still counts: ${said}`), box.textContent);
  }
});

test("a failed save names the reason and the button comes back", async () => {
  const { box, saved, save } = question(NEW, () => ({ detail: "disk full" }));
  await save();
  assert.match(box.textContent, /Not saved: disk full/);
  assert.equal(box.querySelector("button").disabled, false);
  assert.equal(saved(), 0);
});

test("reading the card again keeps what was picked and not saved yet", () => {
  const { q, radio, box } = question(NEW);
  radio("start").checked = true;
  radio("start").dispatchEvent(new box.ownerDocument.defaultView.Event("change", { bubbles: true }));
  q.show(NEW);
  assert.equal(radio("start").checked, true);
});

async function settings(data, ...choices) {
  const { window, sent } = page((method, url, body) => (method === "GET" ? data
    : url.endsWith("turn-off") ? { ...data, on: 0 } : url.endsWith("discard") ? { ...data, folders: [] }
      : { ...data, folders: data.folders.filter((f) => f.folder !== body.folder || body.choice) }));
  for (const choice of choices) window.noteGeneralAnswer(choice);
  const box = window.buildScheduleAnswers();
  const field = window.document.body.appendChild(window.document.createElement("div"));
  field.append(window.document.createElement("select"), box);
  await settle();
  const press = async (text) => {
    [...box.querySelectorAll("button")].find((b) => b.textContent === text).click();
    await settle();
  };
  return { box, sent, press };
}

test("Settings lists the folders with their own answer; each can be changed or dropped", async () => {
  const { box, sent, press } = await settings(DATA);
  assert.equal(box.querySelector("summary").textContent, "Folders with their own answer (3)");
  assert.deepEqual([...box.querySelectorAll(".sched-path")].map((n) => n.textContent), ["D:\\shop", "D:\\old", "D:\\new"]);
  assert.match(box.textContent, /Folder not found.*This folder was replaced since you chose, so the coder asks again/);
  const select = box.querySelector("select");
  assert.equal(select.value, "start");
  select.value = "ask";
  select.onchange();
  await settle();
  await press("Use the general answer");
  assert.deepEqual(sent.map((s) => s[2]), [{ folder: "D:\\shop", choice: "ask" }, { folder: "D:\\shop", choice: null }]);
  assert.equal(box.querySelectorAll(".sched-path").length, 2);
  assert.equal(box.ownerDocument.activeElement, box.querySelector("summary"));
});

test("moving with the arrow keys keeps nothing until the person is done", async () => {
  const { box, sent } = await settings(DATA);
  const select = box.querySelector("select");
  const key = (name, value) => {
    select.dispatchEvent(new select.ownerDocument.defaultView.KeyboardEvent("keydown", { key: name }));
    if (value) { select.value = value; select.onchange(); }
  };
  key("ArrowUp", "risky");
  key("ArrowUp", "ask");
  await settle();
  assert.deepEqual(sent, []);
  key("Enter");
  await settle();
  assert.deepEqual(sent.map((s) => s[2]), [{ folder: "D:\\shop", choice: "ask" }]);
  assert.equal(box.querySelector("select"), select, "the control stays, so the focus does");
  assert.match(box.querySelector("[aria-live]").textContent, /^Saved/);
  key("ArrowDown", "risky");
  select.onblur();
  await settle();
  assert.equal(sent.length, 2, "leaving it counts as done");
});

test("after 'Ask me first' the jobs that are on can be turned off or left", async () => {
  const on = { ...DATA, folders: [], on: 3 };
  assert.equal((await settings(on, "start")).box.textContent, "", "only right after that answer");
  const left = await settings(on, "ask");
  assert.match(left.box.textContent, /^3 jobs the coder made are on\./);
  await left.press("Keep them on");
  assert.equal(left.box.textContent, "");
  assert.deepEqual(left.sent, []);
  assert.match((await settings(on, "ask", undefined)).box.textContent, /^3 jobs/, "another section was saved since");
  const off = await settings(on, "ask");
  await off.press("Turn them off");
  assert.deepEqual(off.sent.map((s) => s.slice(0, 2)), [["POST", "/api/coder/schedule-choices/turn-off"]]);
  assert.equal(off.box.textContent, "");
});

test("answers that cannot be read are said, and nothing shows to who may not see them", async () => {
  const damaged = await settings({ ...DATA, folders: null });
  assert.match(damaged.box.textContent, /could not be read, so every new job waits.*all folders follow the general answer/);
  assert.deepEqual(damaged.sent, [], "never by itself");
  await damaged.press("Discard them");
  assert.deepEqual(damaged.sent.map((s) => s.slice(0, 2)), [["POST", "/api/coder/schedule-choices/discard"]]);
  assert.equal(damaged.box.ownerDocument.activeElement, damaged.box.parentElement.querySelector("select"));
  assert.equal((await settings({ detail: "Owner only" })).box.textContent, "");
});

test("the window that starts a session has the folder's answer and keeps only a change", async () => {
  const answer = { choice: "start", of: "folder", chosen: true };
  let without = { choice: "ask", of: "all", chosen: false };
  const { window, sent } = page((method) => (method === "GET" ? { ...DATA, answer, without } : DATA));
  const box = window.document.getElementById("setup-schedules");
  await window.showFolderAnswer("D:\\shop");
  const select = box.querySelector("select");
  assert.equal(box.hidden, false);
  assert.equal(select.value, "start");
  assert.equal(select.options[0].textContent, "General answer: Ask me first");
  await window.keepFolderAnswer("D:\\shop");
  assert.deepEqual(sent, [], "nothing was changed");
  select.value = "";
  await window.keepFolderAnswer("D:\\other");
  assert.deepEqual(sent, [], "another folder was typed since");
  await window.keepFolderAnswer("D:\\shop");
  assert.deepEqual(sent.map((s) => s[2]), [{ folder: "D:\\shop", choice: null }]);
  without = { choice: "ask", of: "D:\\", chosen: true };
  await window.showFolderAnswer("D:\\shop");
  assert.equal(box.querySelector("option").textContent, "As in the folder above (D:\\): Ask me first");
  await window.showFolderAnswer("");
  assert.equal(box.hidden, true);
});

test("a pick for one folder is never kept for the next one", async () => {
  const without = { choice: "ask", of: "all", chosen: false };
  let hold = null;
  const { window, sent } = page((method, url) => {
    const got = { ...DATA, answer: without, without };
    return url.includes("other") ? new Promise((done) => { hold = () => done(got); }) : got;
  });
  await window.showFolderAnswer("D:\\shop");
  const box = window.document.getElementById("setup-schedules");
  box.querySelector("select").value = "start";
  await window.showFolderAnswer("D:\\shop");
  assert.equal(box.querySelector("select").value, "start", "coming back to the page keeps the pick");
  const shown = window.showFolderAnswer("D:\\other");
  await settle();
  await window.keepFolderAnswer("D:\\other");
  assert.deepEqual(sent, []);
  hold();
  await shown;
  assert.equal(box.querySelector("select").value, "");
});

test("a replaced folder is shown as replaced and can be answered again", async () => {
  const without = { choice: "ask", of: "all", chosen: false };
  const { window, sent } = page(() => ({ ...DATA, without,
    answer: { choice: "ask", of: "folder", chosen: false, replaced: true } }));
  await window.showFolderAnswer("D:\\shop");
  const select = window.document.querySelector("#setup-schedules select");
  assert.match(String(select.selectedOptions[0]?.textContent), /^This folder was replaced since you chose/);
  await window.keepFolderAnswer("D:\\shop");
  assert.deepEqual(sent, []);
  select.value = "start";
  await window.keepFolderAnswer("D:\\shop");
  assert.deepEqual(sent.map((s) => s[2]), [{ folder: "D:\\shop", choice: "start" }]);
});

test("without the Jobs plugin or for a key the window shows no such choice", async () => {
  for (const got of [{ ...DATA, jobs: false }, { detail: "Owner only" }]) {
    const { window } = page(() => ({ without: { choice: "ask", of: "all", chosen: false }, ...got }));
    await window.showFolderAnswer("D:\\shop");
    assert.equal(window.document.getElementById("setup-schedules").hidden, true);
  }
});

test("the window follows the typed folder and keeps the choice before the session starts", async () => {
  const without = { choice: "ask", of: "all", chosen: false };
  const { window, sent } = page((method, url) => (url.includes("schedule-choices")
    ? { ...DATA, answer: without, without } : { detail: "no session in this test" }));
  window.document.getElementById("setup-cwd").value = "D:\\shop";
  await window.refreshResumable();
  await settle();
  window.document.getElementById("setup-schedules-answer").value = "risky";
  await window.startCoderSession();
  await settle();
  assert.deepEqual(sent.map((s) => s.slice(0, 2)), [
    ["PUT", "/api/coder/schedule-choices"], ["POST", "/api/coder/sessions"]]);
  assert.deepEqual(sent[0][2], { folder: "D:\\shop", choice: "risky" });
});

test("a pick is kept when Continue goes to a session that is open already", async () => {
  const without = { choice: "ask", of: "all", chosen: false };
  const { window, sent } = page((method, url) => (url.includes("schedule-choices") ? { ...DATA, answer: without, without } : {}));
  runScript(window, `coder.sessions.set("s1", { busy: false, feedEl: document.createElement("div"),
    info: { id: "s1", cwd: "D:\\\\shop", model: "m", total_tokens: 0, turns: 0, backend_info: { backend: "local" } } });`);
  window.document.getElementById("setup-cwd").value = "D:\\shop";
  await window.showFolderAnswer("D:\\shop");
  window.document.getElementById("setup-schedules-answer").value = "risky";
  await window.startCoderSession({ resume: true });
  await settle();
  assert.deepEqual(sent.filter((s) => s[1].includes("schedule-choices")).map((s) => s[2]),
    [{ folder: "D:\\shop", choice: "risky" }]);
});

test("the window has the newest answer whenever the Coder page is opened", async () => {
  let without = { choice: "ask", of: "all", chosen: false };
  const { window } = loadAppWithPages({ fetchImpl: async (url) => ({ ok: true, status: 200, headers: { get: () => null },
    text: async () => "", json: async () => (String(url).includes("schedule-choices") ? { ...DATA, answer: without, without } : {}) }) });
  await settle();
  window.document.getElementById("setup-cwd").value = "D:\\shop";
  const shown = async () => {
    window.onViewShown("coder");
    await settle();
    return window.document.querySelector("#setup-schedules option")?.textContent;
  };
  assert.equal(await shown(), "General answer: Ask me first");
  without = { choice: "start", of: "all", chosen: true };
  assert.equal(await shown(), "General answer: Start without asking");
});

test("Settings shows the answers below the field, in Basic only while coder and Jobs are on", async () => {
  const { window } = loadAppWithPages({ fetchImpl: async () => ({ ok: true, status: 200, json: async () => DATA }) });
  const field = { key: "coder_schedules", widget: "select", options: ["ask", "risky", "start"], default: "ask" };
  const control = window.buildSettingControl(field);
  const box = control.node.querySelector(".sched-answers");
  await settle();
  assert.match(box.textContent, /Folders with their own answer/);
  runScript(window, `_settingsView = "basic"; _settingsViewEditing = false;
    window.__has = [["coder", "jobs"], ["coder"], ["jobs"]].map((on) =>
      settingsViewHas("f:coder_schedules", (p) => on.includes(p)));`);
  assert.deepEqual([...window.__has], [true, false, false]);
});
