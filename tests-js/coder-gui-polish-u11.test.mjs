// SPDX-License-Identifier: AGPL-3.0-or-later
// Coder page polish: the final answer shows once with the harness's bracketed
// lines as one small line, the continue button has a singular, a non-owner is
// told the lessons and hooks are owner only, and a note that was already
// remembered says so.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp } from "./harness.mjs";

const settle = () => new Promise((r) => setTimeout(r, 0));

function session(window, id = "s1") {
  const feedEl = window.document.createElement("div");
  return { info: { id, cwd: "Z:/proj", mode: "log" }, feedEl, pendingCards: [],
           eventLog: [], confirmCards: new Map(), inlineBrowserAttempted: true };
}

function infoLines(s) {
  return [...s.feedEl.querySelectorAll(".feed-info")].map((n) => n.textContent);
}

function json(body, ok = true) {
  return { ok, status: ok ? 200 : 400, statusText: "x", json: async () => body, text: async () => "" };
}

const ANSWER = "## What I did\n1. fixed it";

test("a max-turns run whose answer was streamed shows the answer once, why it ended, and folds the record away", () => {
  const { window } = loadApp();
  const s = session(window);
  window.handleCoderEvent(s, { type: "token", text: ANSWER });
  window.handleCoderEvent(s, { type: "final", ok: false, turns: 40, total_tokens: 5,
    changed_files: [],
    text: `${ANSWER}\n\n[max_turns=40 reached]\n\n[session record: 4 file(s) changed: a.py]` });
  const lines = infoLines(s);
  assert.ok(!lines.some((l) => l.includes("What I did")), JSON.stringify(lines));
  assert.deepEqual(lines, ["[max_turns=40 reached]", "Record of this task[session record: 4 file(s) changed: a.py]"]);
});

test("a final text that differs from the streamed one still shows, without its notes", () => {
  const { window } = loadApp();
  const s = session(window);
  window.handleCoderEvent(s, { type: "token", text: "partial" });
  window.handleCoderEvent(s, { type: "final", ok: false, turns: 1, total_tokens: 5,
    changed_files: [], text: "the closing summary\n\n[max_turns=1 reached]" });
  assert.deepEqual(infoLines(s), ["the closing summary", "[max_turns=1 reached]"]);
});

test("splitFinalNotes leaves bracketed text inside the answer alone", () => {
  const { window } = loadApp();
  const out = window.splitFinalNotes("see [1] and [max_turns=3 reached] here\n\n[session record: no files changed]");
  assert.equal(out.body, "see [1] and [max_turns=3 reached] here");
  assert.deepEqual([...out.notes], ["[session record: no files changed]"]);
});

test("the continue button says 1 turn and 2 turns", async () => {
  let turns = 1;
  const { window } = loadApp({ fetchImpl: async (url) => {
    if (String(url).includes("/api/coder/resumable")) {
      return json({ resumable: true, turns, interrupted_at: "2026-11-20T10:00:00" });
    }
    return json({});
  } });
  window.document.getElementById("setup-cwd").value = "Z:/proj";
  await window.refreshResumable();
  const label = () => [...window.document.querySelectorAll("button")]
    .map((b) => b.textContent).find((x) => x.startsWith("Continue last session ("));
  assert.match(label(), /\(1 turn, /);
  turns = 2;
  await window.refreshResumable();
  assert.match(label(), /\(2 turns, /);
});

test("the continue button names whether the last session finished or was interrupted", async () => {
  let state = "finished";
  const { window } = loadApp({ fetchImpl: async (url) => {
    if (String(url).includes("/api/coder/resumable")) {
      return json({ resumable: true, turns: 3, state, interrupted_at: "2026-11-20T10:00:00" });
    }
    return json({});
  } });
  window.document.getElementById("setup-cwd").value = "Z:/proj";
  const label = () => [...window.document.querySelectorAll("button")]
    .map((b) => b.textContent).find((x) => x.startsWith("Continue last session ("));
  await window.refreshResumable();
  assert.match(label(), /\(finished, 3 turns, /);
  state = "interrupted";
  await window.refreshResumable();
  assert.match(label(), /\(interrupted, 3 turns, /);
});

test("the continue button says a finished session is saved too when it continues an interrupted one", async () => {
  let alternative = { id: "b", state: "finished", turns: 4 };
  const { window } = loadApp({ fetchImpl: async (url) => {
    if (String(url).includes("/api/coder/resumable")) {
      return json({ resumable: true, turns: 2, state: "interrupted", alternative,
                    interrupted_at: "2026-11-20T10:00:00" });
    }
    return json({});
  } });
  window.document.getElementById("setup-cwd").value = "Z:/proj";
  const button = () => [...window.document.querySelectorAll("button")]
    .find((b) => b.textContent.startsWith("Continue last session ("));
  await window.refreshResumable();
  assert.match(button().textContent, /\(interrupted, 2 turns, /);
  assert.match(button().title, /finished, 4 turns/);
  alternative = undefined;
  await window.refreshResumable();
  assert.equal(button().title, "");
});

test("a non-owner is told lessons and hooks are owner only", async () => {
  const { window } = loadApp({ fetchImpl: async (url) => {
    const u = String(url);
    if (u.includes("/api/coder/episodes")) return json({ episodes: [], authorized: false });
    if (u.includes("/api/coder/hooks")) return json({ configured: false, authorized: false });
    return json({});
  } });
  window.document.getElementById("setup-cwd").value = "Z:/proj";
  await window.openEpisodesModal("live");
  await settle();
  assert.match(window.document.getElementById("modal-body").textContent, /private to the server owner/);
  assert.doesNotMatch(window.document.getElementById("modal-body").textContent, /No (stored )?lessons|No tool hooks/i);
  await window.openHooksModal();
  await settle();
  assert.match(window.document.getElementById("modal-body").textContent, /private to the server owner/);
});

test("adding a note that is already there says so", async () => {
  let added = true;
  const { window } = loadApp({ fetchImpl: async (url, opts = {}) => {
    if (String(url).endsWith("/memory") && opts.method === "POST") return json({ added, exists: true, text: "- a" });
    if (String(url).endsWith("/memory")) return json({ exists: false, text: "" });
    return json({});
  } });
  const toasts = [];
  window.toast = (msg) => toasts.push(String(msg));
  const s = session(window, "m1");
  await window.openCoderMemoryModal(s);
  const add = async () => {
    window.document.getElementById("mem-add").value = "a";
    const btn = [...window.document.querySelectorAll("#modal-body button")]
      .find((b) => b.textContent.trim() === "remember");
    await btn.onclick();
    await settle();
  };
  await add();
  added = false;
  await add();
  assert.match(toasts[0], /^Remembered/);
  assert.match(toasts[1], /^Already remembered/);
});
