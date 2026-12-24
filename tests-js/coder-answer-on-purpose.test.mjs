// SPDX-License-Identifier: AGPL-3.0-or-later
// A question of the coder is only answered on purpose: it never puts the keyboard
// on a button, a press by mouse or finger counts only once the card has stood
// still for half a second, the feed stands still while a question waits, and the
// way to the question by keyboard is Ctrl+K.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, runScript } from "./harness.mjs";

function setup({ confirmStatus = 200 } = {}) {
  const posts = [];
  const { window: w } = loadApp({ fetchImpl: async (url, opts = {}) => {
    if (String(url).endsWith("/confirm")) {
      posts.push(JSON.parse(opts.body));
      if (confirmStatus === "wait") await new Promise(() => {});
      return { ok: confirmStatus === 200, status: confirmStatus, json: async () => ({}) };
    }
    return { ok: true, status: 200, json: async () => ({}) };
  } });
  runScript(w, `
    const feedEl = document.createElement("div");
    document.body.appendChild(feedEl);
    window.__s = { info: { id: "sid1", cwd: "/proj" }, feedEl, busy: true, liveBody: null, liveText: "",
      liveReasoning: "", pendingCards: [], confirmCards: new Map(), closed: false };
    coder.sessions.set("sid1", window.__s);
    coder.activeId = "sid1";
    window.__shown = [];
    window.HTMLElement.prototype.scrollIntoView = function () { window.__shown.push(this); };
    window.__now = 1000000;
    Date.now = () => window.__now;
    window.__holds = new Map();
    const realSet = window.setTimeout;
    window.setTimeout = (fn, ms, ...a) => {
      if (ms !== 500) return realSet(fn, ms, ...a);
      const id = "hold" + window.__holds.size;
      window.__holds.set(id, { fn, at: window.__now + ms });
      return id;
    };
    const realClear = window.clearTimeout;
    window.clearTimeout = (id) => {
      if (window.__holds.has(id)) window.__holds.set(id, { fn() {}, at: Infinity });
      else realClear(id);
    };
    document.hasFocus = () => window.__hasFocus !== false;
  `);
  const s = w.__s;
  let height = 1000;
  let top = 700;
  Object.defineProperty(s.feedEl, "clientHeight", { get: () => 300 });
  Object.defineProperty(s.feedEl, "scrollHeight", { get: () => height + 100 * s.feedEl.children.length });
  Object.defineProperty(s.feedEl, "scrollTop", { get: () => top, set: (v) => { top = v; } });
  return {
    w, s, posts,
    pass(ms) {
      w.__now += ms;
      for (const [id, hold] of w.__holds) {
        if (hold.at > w.__now) continue;
        w.__holds.set(id, { fn() {}, at: Infinity });
        hold.fn();
      }
    },
    ask(id, extra = {}) {
      w.handleCoderEvent(s, { type: "confirm_request", confirm_id: id, tool: "run_shell",
        args: { command: `echo ${id}` }, diff: null, ...extra });
      return s.confirmCards.get(id).card;
    },
    top: () => top,
  };
}

const settle = (ms = 5) => new Promise((r) => setTimeout(r, ms));
const main = (card) => card.querySelector(".btn-primary");

/** A press by mouse or finger on *target*, as a browser sends it. */
function press(w, target, x = 10, y = 10) {
  const at = { bubbles: true, cancelable: true, clientX: x, clientY: y };
  target.dispatchEvent(new w.MouseEvent("pointerdown", at));
  if (target.dispatchEvent(new w.MouseEvent("mousedown", { ...at, detail: 1 }))) target.focus();
  target.dispatchEvent(new w.MouseEvent("click", { ...at, detail: 1 }));
}

const KINDS = [
  ["a command", {}],
  ["a plan", { tool: "exit_plan_mode", args: { plan: "x" } }],
  ["a turn limit", { tool: "turn_limit", args: { turns: 4, max_turns: 4, extend_by: 4 } }],
  ["project checks", { tool: "project_checks", args: { checks: ["npm test"], can_remember: true }, exact: true }],
];

for (const [name, extra] of KINDS) {
  test(`${name}: the keyboard stays in the message box, else goes to the card and no button`, async () => {
    const a = setup();
    const box = a.w.document.getElementById("coder-input");
    a.w.document.getElementById("coder-composer").style.display = "block";
    box.focus();
    assert.equal(a.w.document.activeElement, box, "control: the message box can have the keyboard");
    a.ask("c1", extra);
    await settle();
    assert.equal(a.w.document.activeElement, box);
    box.blur();
    a.w.handleCoderEvent(a.s, { type: "confirm_resolved", confirm_id: "c1", approved: false });
    const card = a.ask("c2", extra);
    await settle();
    assert.equal(a.w.document.activeElement, card);
    assert.equal(card.getAttribute("role"), "group");
    const named = a.w.document.getElementById(card.getAttribute("aria-labelledby"));
    assert.equal(named, card.querySelector(".title"));
  });

  test(`${name}: every button is off while the answer is on its way, and back after a refusal`, async () => {
    const waiting = setup({ confirmStatus: "wait" });
    const card = waiting.ask("c1", extra);
    main(card).click();
    assert.ok([...card.querySelectorAll(".buttons button")].every((b) => b.disabled));
    main(card).click();
    assert.equal(waiting.posts.length, 1);
    const refused = setup({ confirmStatus: 409 });
    const open = refused.ask("c1", extra);
    main(open).click();
    await settle();
    assert.ok([...open.querySelectorAll(".buttons button")].every((b) => !b.disabled));
    assert.ok(!open.classList.contains("answered"));
  });
}

test("a press counts from half a second after the card came, and the buttons look off until then", () => {
  const a = setup();
  const card = a.ask("c1");
  assert.ok(card.classList.contains("held"));
  a.pass(499);
  press(a.w, main(card));
  assert.equal(a.posts.length, 0);
  assert.notEqual(a.w.document.activeElement, main(card), "a press that does not count leaves no keyboard on the button");
  assert.ok(card.classList.contains("held"));
  a.pass(1);
  assert.ok(!card.classList.contains("held"));
  press(a.w, main(card), 300, 300);
  assert.equal(a.posts.length, 1);
});

test("the always-allow box is held with the buttons", () => {
  const a = setup();
  const card = a.ask("c1");
  const box = card.querySelector(".always-allow input");
  press(a.w, box);
  assert.equal(box.checked, false);
  a.pass(500);
  press(a.w, box, 300, 300);
  assert.equal(box.checked, true);
});

test("the press that brings the window to the front does not count", () => {
  const a = setup();
  const card = a.ask("c1");
  a.pass(5000);
  a.w.__hasFocus = false;
  press(a.w, main(card));
  assert.equal(a.posts.length, 0, "the window had no keyboard when the press began");
  a.w.__hasFocus = true;
  a.w.dispatchEvent(new a.w.Event("focus"));
  assert.ok(card.classList.contains("held"));
  a.pass(499);
  press(a.w, main(card), 300, 300);
  assert.equal(a.posts.length, 0);
  a.pass(500);
  press(a.w, main(card), 10, 10);
  assert.equal(a.posts.length, 1);
});

test("the rest of a double click does not count, a quick press elsewhere does", () => {
  for (const [x, ms, counts] of [[50, 499, false], [51, 499, true], [10, 500, true]]) {
    const a = setup();
    const card = a.ask("c1");
    a.pass(5000);
    press(a.w, a.w.document.body, 10, 10);
    a.pass(ms);
    press(a.w, main(card), x, 10);
    assert.equal(a.posts.length, counts ? 1 : 0, `${x - 10} px, ${ms} ms`);
  }
});

test("a second question moves neither the feed nor the keyboard, and is shown once the first is answered", async () => {
  const a = setup();
  const first = a.ask("c1");
  await settle();
  const before = a.top();
  a.w.__shown.length = 0;
  const second = a.ask("c2");
  a.w.handleCoderEvent(a.s, { type: "info", text: "a line of the other sub-agent" });
  await settle();
  assert.equal(a.top(), before);
  assert.deepEqual([...a.w.__shown], []);
  assert.equal(a.w.document.activeElement, first);
  a.pass(500);
  assert.ok(!second.classList.contains("held"));
  main(first).focus();
  main(first).click();
  await settle();
  assert.ok(a.w.__shown.includes(second));
  assert.equal(a.w.document.activeElement, second);
  assert.ok(second.classList.contains("held"), "it moved, so its buttons are off again");
});

test("live text does not move the feed while a question waits, and the feed follows again after it", async () => {
  const a = setup();
  a.s.feedEl.scrollTop = a.s.feedEl.scrollHeight - 300;
  const card = a.ask("c1");
  await settle();
  for (const event of [{ type: "token", text: "still thinking" }, { type: "info", text: "a line" }]) {
    a.s.feedEl.scrollTop = a.s.feedEl.scrollHeight - 300;
    a.s.feedShownAt = a.top();
    a.w.handleCoderEvent(a.s, event);
    assert.equal(a.top(), a.s.feedShownAt, event.type);
  }
  main(card).click();
  await settle();
  assert.equal(a.top(), a.s.feedEl.scrollHeight);
});

test("a feed the user scrolled up, before the question or while it waited, is left there", async () => {
  const before = setup();
  before.s.feedEl.scrollTop = 100;
  before.ask("c1");
  await settle();
  before.w.handleCoderEvent(before.s, { type: "confirm_resolved", confirm_id: "c1", timed_out: true });
  assert.equal(before.top(), 100);
  const meanwhile = setup();
  meanwhile.ask("c1");
  await settle();
  meanwhile.s.feedEl.scrollTop = 100;
  meanwhile.w.handleCoderEvent(meanwhile.s, { type: "confirm_resolved", confirm_id: "c1", timed_out: true });
  assert.equal(meanwhile.top(), 100);
});

test("a question that came while another page was open is shown, and held, when the coder is opened", async () => {
  const a = setup();
  const card = a.ask("c1");
  await settle();
  a.pass(5000);
  a.w.__shown.length = 0;
  a.w.revealOldestPending(false);
  assert.deepEqual([...a.w.__shown], [card]);
  assert.ok(card.classList.contains("held"));
});

test("the next question gets the keyboard from the line of the one answered before it", async () => {
  const a = setup();
  const first = a.ask("c1");
  await settle();
  main(first).focus();
  main(first).click();
  await settle();
  assert.equal(a.w.document.activeElement, a.s.feedEl.querySelector(".answer > summary"), "control: it stays on the line of the answer");
  const second = a.ask("c2");
  await settle();
  assert.equal(a.w.document.activeElement, second);
});

test("the buttons of the card for a running server are held as well", async () => {
  const a = setup();
  const calls = [];
  const real = a.w.fetch;
  a.w.fetch = async (url, opts) => { calls.push(String(url)); return real(url, opts); };
  a.w.handleCoderEvent(a.s, { type: "job_port", job_id: "job_a", open: true, url: "http://127.0.0.1:8080" });
  const stop = () => a.s.feedEl.querySelector("button[data-action=stop]");
  press(a.w, stop());
  assert.ok(!calls.some((u) => u.endsWith("/stop")));
  a.pass(500);
  press(a.w, stop(), 300, 300);
  assert.ok(calls.some((u) => u.endsWith("/stop")));
});

test("a played back session shows its oldest open question, not its end", async () => {
  const a = setup();
  const first = a.ask("c1");
  a.ask("c2");
  await settle();
  a.w.__shown.length = 0;
  a.s.feedEl.scrollTop = 0;
  a.w.handleCoderEvent(a.s, { type: "replay_done" });
  assert.equal(a.top(), 0);
  assert.deepEqual([...a.w.__shown], [first]);
  a.w.handleCoderEvent(a.s, { type: "confirm_resolved", confirm_id: "c1", approved: true });
  a.w.handleCoderEvent(a.s, { type: "confirm_resolved", confirm_id: "c2", approved: true });
  a.s.feedEl.scrollTop = 0;
  a.w.handleCoderEvent(a.s, { type: "replay_done" });
  assert.equal(a.top(), a.s.feedEl.scrollHeight);
});

test("the hidden status line says once that a question waits, and is empty after the answer", async () => {
  const a = setup();
  a.ask("c1");
  await settle();
  const line = a.w.document.getElementById("coder-announce");
  assert.equal(line.getAttribute("role"), "status");
  assert.equal(line.textContent, "Answer needed: Run this command?");
  const said = line.firstChild;
  a.w.tickCoderBusyIndicator();
  assert.equal(line.firstChild, said);
  a.w.handleCoderEvent(a.s, { type: "confirm_resolved", confirm_id: "c1", approved: true });
  assert.equal(line.textContent, "");
});

test("Ctrl+K offers the waiting question first and leads to its card", async () => {
  const a = setup();
  const labels = () => a.w.cmdkCommands().map((c) => c.label);
  assert.ok(!labels().some((l) => l.startsWith("Answer needed")));
  const card = a.ask("c1");
  a.ask("c2", { tool: "write_file" });
  await settle();
  a.w.document.getElementById("coder-input").focus();
  assert.equal(labels()[0], "Answer needed: Run this command?");
  a.w.cmdkCommands()[0].run();
  assert.equal(a.w.document.activeElement, card);
  assert.equal(a.posts.length, 0);
});
