// SPDX-License-Identifier: AGPL-3.0-or-later
// While a run waits for the user's answer, the Coder page says so: the busy
// pill, the page title and the card's position in the feed.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, runScript } from "./harness.mjs";

const okFetch = () => async () => ({ ok: true, status: 200, json: async () => ({}) });

function setup(extra = "") {
  const { window } = loadApp({ fetchImpl: okFetch() });
  runScript(window, `
    const feedEl = document.createElement("div");
    document.body.appendChild(feedEl);
    window.__s = { info: { id: "sid1" }, feedEl, busy: true,
      phaseStartedAt: Date.now() - 400000, lastEventAt: Date.now() - 340000,
      liveBody: null, liveText: "", liveReasoning: "", pendingCards: [],
      confirmCards: new Map(), closed: false };
    coder.sessions.set("sid1", window.__s);
    coder.activeId = "sid1";
    const node = document.getElementById("coder-state");
    node.textContent = "working…";
    node.className = "job-state st-running";
    ${extra}
  `);
  return window;
}

const request = (id, tool = "write_file") => ({
  type: "confirm_request", confirm_id: id, tool, args: { path: "a.py" }, diff: null,
});
const pill = (w) => w.document.getElementById("coder-state");
const settle = (ms = 5) => new Promise((r) => setTimeout(r, ms));
const SPY = `
  window.__revealed = [];
  window.HTMLElement.prototype.scrollIntoView = function () { window.__revealed.push(this); };
`;

test("a pending approval card replaces the 'no output' readout with the waiting text", () => {
  const w = setup();
  w.tickCoderBusyIndicator();
  assert.match(pill(w).textContent, /no output for/, "control: without a card the stall readout shows");
  w.handleCoderEvent(w.__s, request("c1"));
  w.tickCoderBusyIndicator();
  assert.match(pill(w).textContent, /^waiting for your approval: write_file \(\d+s\)$/);
  assert.doesNotMatch(pill(w).textContent, /no output/);
  assert.ok(pill(w).classList.contains("waiting-approval"));
  w.handleCoderEvent(w.__s, { type: "confirm_resolved", confirm_id: "c1", approved: true });
  w.tickCoderBusyIndicator();
  assert.match(pill(w).textContent, /^working\S+ \d+m \d+s$/, "answered: the normal readout is back");
  assert.ok(!pill(w).classList.contains("waiting-approval"));
});

test("a plan card and several pending cards get their own wording", () => {
  const w = setup();
  w.handleCoderEvent(w.__s, { ...request("p1", "exit_plan_mode"), args: { plan: "do it" } });
  w.tickCoderBusyIndicator();
  assert.match(pill(w).textContent, /^waiting for your decision on the plan/);
  w.handleCoderEvent(w.__s, request("c2"));
  w.tickCoderBusyIndicator();
  assert.match(pill(w).textContent, /^waiting for your answer: 2 requests/);
  w.handleCoderEvent(w.__s, { type: "confirm_resolved", confirm_id: "p1", approved: true });
  w.tickCoderBusyIndicator();
  assert.match(pill(w).textContent, /^waiting for your approval: write_file/);
});

test("the page title carries a marker while any card is pending and is restored after", () => {
  const w = setup();
  w.document.title = "LocaLM";
  w.handleCoderEvent(w.__s, request("c1"));
  w.tickCoderBusyIndicator();
  assert.equal(w.document.title, "Answer needed - LocaLM");
  w.tickCoderBusyIndicator();
  assert.equal(w.document.title, "Answer needed - LocaLM", "no double prefix on a second tick");
  w.handleCoderEvent(w.__s, { type: "confirm_resolved", confirm_id: "c1", approved: false });
  assert.equal(w.document.title, "LocaLM");
});

test("a card appended while the feed is scrolled up is scrolled into view and focused", async () => {
  const w = setup(`
    Object.defineProperty(window.__s.feedEl, "scrollHeight", { value: 5000, configurable: true });
    Object.defineProperty(window.__s.feedEl, "clientHeight", { value: 500, configurable: true });
    window.__s.feedEl.scrollTop = 0;
    ${SPY}
  `);
  w.handleCoderEvent(w.__s, request("c1"));
  await settle();
  const card = w.__s.feedEl.querySelector(".confirm-card");
  assert.equal(w.__revealed.length, 1);
  assert.ok(w.__revealed[0] === card);
  assert.equal(w.document.activeElement, card.querySelector(".buttons button"));
});

test("typing in another card's feedback box is not interrupted by a new card", async () => {
  const w = setup(SPY);
  w.handleCoderEvent(w.__s, { ...request("p1", "exit_plan_mode"), args: { plan: "x" } });
  await settle();
  const box = w.__s.feedEl.querySelector("textarea.plan-feedback");
  w.__revealed.length = 0;
  box.focus();
  w.handleCoderEvent(w.__s, request("c2"));
  await settle();
  assert.equal(w.__revealed.length, 0);
  assert.equal(w.document.activeElement, box);
});

test("clicking the waiting pill brings the oldest pending card into view", async () => {
  const w = setup(SPY);
  w.handleCoderEvent(w.__s, request("c1"));
  await settle();
  w.__revealed.length = 0;
  pill(w).dispatchEvent(new w.MouseEvent("click", { bubbles: true }));
  assert.equal(w.__revealed.length, 1);
  assert.ok(w.__revealed[0].classList.contains("confirm-card"));
});
