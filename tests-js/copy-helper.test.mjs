// SPDX-License-Identifier: AGPL-3.0-or-later
// The shared copy helpers: the async clipboard API is used whenever the page has
// one and a refusal or a silence is a failure; only a page with no async
// clipboard at all (plain http away from localhost) falls back to
// document.execCommand("copy"). Every copy button in the GUI goes through them.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { loadApp } from "./harness.mjs";

const STATIC = new URL("../localm/plugins/gui/static/", import.meta.url);
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const stack = (win) => [...win.document.querySelectorAll("#toast-errors .toast-error-text")]
  .map((n) => n.textContent);

async function boot() {
  const { window: win } = loadApp();
  await wait(60);
  win.dismissAllErrorToasts();
  return win;
}

function setClipboard(win, value) {
  Object.defineProperty(win.navigator, "clipboard", { configurable: true, value });
}

/** Hold the helper's 3 s wait so a test can fire it by hand. */
function holdWaitTimers(win) {
  const real = win.setTimeout.bind(win);
  const held = [];
  win.setTimeout = (fn, ms, ...args) => {
    if (ms === 3000) { held.push(fn); return `held-${held.length}`; }
    return real(fn, ms, ...args);
  };
  const realClear = win.clearTimeout.bind(win);
  win.clearTimeout = (id) => { if (typeof id !== "string" || !id.startsWith("held-")) realClear(id); };
  return held;
}

function stubExecCommand(win, result) {
  const seen = { calls: 0, value: null, readOnly: null, connected: null };
  win.document.execCommand = (name) => {
    seen.calls++;
    const box = win.document.activeElement;
    seen.value = box && box.value;
    seen.readOnly = box && box.readOnly;
    seen.connected = !!(box && box.isConnected);
    seen.selected = box && box.value.slice(box.selectionStart, box.selectionEnd);
    seen.name = name;
    return result;
  };
  return seen;
}

test("the async clipboard is used when the page has one", async () => {
  const win = await boot();
  const writes = [];
  setClipboard(win, { writeText: (t) => { writes.push(t); return Promise.resolve(); } });
  const seen = stubExecCommand(win, true);
  assert.equal(await win.copyText("hello"), true);
  assert.deepEqual(writes, ["hello"]);
  assert.equal(win.copyText.lastPath, "api");
  assert.equal(seen.calls, 0, "execCommand is not the first choice");
});

test("the write is started inside the click, before any await", async () => {
  const win = await boot();
  const writes = [];
  setClipboard(win, { writeText: (t) => { writes.push(t); return Promise.resolve(); } });
  const pending = win.copyText("now");
  assert.deepEqual(writes, ["now"], "writeText ran synchronously");
  await pending;
});

test("a refused write is a failure and does not fall back to execCommand", async () => {
  const win = await boot();
  setClipboard(win, { writeText: () => Promise.reject(new Error("NotAllowedError")) });
  const seen = stubExecCommand(win, true);
  assert.equal(await win.copyText("x"), false);
  assert.equal(win.copyText.lastPath, "failed:api");
  assert.equal(seen.calls, 0, "a refusal on a page that has the API is reported, not worked around");
});

test("a write that never answers is a failure once the wait is over", async () => {
  const win = await boot();
  const held = holdWaitTimers(win);
  setClipboard(win, { writeText: () => new Promise(() => {}) });
  const seen = stubExecCommand(win, true);
  const pending = win.copyText("x");
  assert.equal(held.length, 1, "the helper bounds the wait");
  held[0]();
  assert.equal(await pending, false);
  assert.equal(win.copyText.lastPath, "failed:api");
  assert.equal(seen.calls, 0);
});

test("a write that throws at once is a failure", async () => {
  const win = await boot();
  setClipboard(win, { writeText: () => { throw new Error("boom"); } });
  assert.equal(await win.copyText("x"), false);
  assert.equal(win.copyText.lastPath, "failed:api");
});

test("a page with no async clipboard copies through execCommand and cleans up", async () => {
  const win = await boot();
  setClipboard(win, undefined);
  const seen = stubExecCommand(win, true);
  const before = win.document.querySelectorAll("textarea").length;
  assert.equal(await win.copyText("plain http text"), true);
  assert.equal(win.copyText.lastPath, "execCommand");
  assert.equal(seen.name, "copy");
  assert.equal(seen.value, "plain http text");
  assert.equal(seen.selected, "plain http text", "the whole text is selected when it copies");
  assert.equal(seen.readOnly, true);
  assert.equal(seen.connected, true);
  assert.equal(win.document.querySelectorAll("textarea").length, before, "the textarea is removed");
});

test("the fallback gives the focus and the selection back", async () => {
  const win = await boot();
  setClipboard(win, undefined);
  stubExecCommand(win, true);
  const input = win.document.createElement("input");
  input.value = "secret-key-value";
  win.document.body.appendChild(input);
  input.focus();
  input.setSelectionRange(2, 9);
  assert.equal(await win.copyText("copied"), true);
  assert.equal(win.document.activeElement, input);
  assert.equal(input.selectionStart, 2);
  assert.equal(input.selectionEnd, 9);
  assert.equal(input.value, "secret-key-value");
});

test("with no clipboard and no execCommand the copy fails", async () => {
  const win = await boot();
  setClipboard(win, undefined);
  delete win.document.execCommand;
  assert.equal(await win.copyText("x"), false);
  assert.equal(win.copyText.lastPath, "failed:execCommand");
});

test("an execCommand that reports failure or throws is a failure and cleans up", async () => {
  const win = await boot();
  setClipboard(win, undefined);
  stubExecCommand(win, false);
  assert.equal(await win.copyText("x"), false);
  win.document.execCommand = () => { throw new Error("denied"); };
  assert.equal(await win.copyText("x"), false);
  assert.equal(win.document.querySelectorAll("textarea[aria-hidden]").length, 0);
});

test("a copy button toasts a failure and keeps its label", async () => {
  const win = await boot();
  setClipboard(win, { writeText: () => Promise.reject(new Error("no")) });
  const btn = win.document.createElement("button");
  btn.textContent = "Copy";
  assert.equal(await win.copyTextWithFeedback(btn, "x", "Copy", "Copied"), false);
  assert.equal(btn.textContent, "Copy");
  assert.deepEqual(stack(win), ["Could not copy - your browser blocked clipboard access"]);
});

test("a copy button shows Copied on success and goes back", async () => {
  const win = await boot();
  setClipboard(win, { writeText: () => Promise.resolve() });
  const btn = win.document.createElement("button");
  btn.textContent = "Copy";
  assert.equal(await win.copyTextWithFeedback(btn, "x", "Copy", "Copied"), true);
  assert.equal(btn.textContent, "Copied");
  await wait(1300);
  assert.equal(btn.textContent, "Copy");
  assert.deepEqual(stack(win), []);
});

test("an image is copied through ClipboardItem and a missing API is a clean false", async () => {
  const win = await boot();
  const blob = new win.Blob(["x"], { type: "image/png" });
  const written = [];
  win.ClipboardItem = class { constructor(map) { this.map = map; } };
  setClipboard(win, { write: (items) => { written.push(items); return Promise.resolve(); } });
  assert.equal(await win.copyImageBlob(blob), true);
  assert.deepEqual(Object.keys(written[0][0].map), ["image/png"]);

  setClipboard(win, { write: () => Promise.reject(new Error("no")) });
  assert.equal(await win.copyImageBlob(blob), false);

  setClipboard(win, undefined);
  assert.equal(await win.copyImageBlob(blob), false);

  delete win.ClipboardItem;
  setClipboard(win, { write: () => Promise.resolve() });
  assert.equal(await win.copyImageBlob(blob), false);
  assert.equal(await win.copyImageBlob(null), false);
});

test("an image write that never answers is a failure once the wait is over", async () => {
  const win = await boot();
  const held = holdWaitTimers(win);
  win.ClipboardItem = class { constructor(map) { this.map = map; } };
  setClipboard(win, { write: () => new Promise(() => {}) });
  const pending = win.copyImageBlob(new win.Blob(["x"], { type: "image/png" }));
  assert.equal(held.length, 1);
  held[0]();
  assert.equal(await pending, false);
});

test("only helpers.js touches the clipboard API; every other file goes through it", () => {
  const offenders = [];
  const walk = (dir) => {
    for (const entry of fs.readdirSync(new URL(dir, STATIC), { withFileTypes: true })) {
      if (entry.isDirectory()) {
        if (entry.name !== "vendor" && entry.name !== "node_modules") walk(`${dir}${entry.name}/`);
        continue;
      }
      if (!/\.(js|mjs|html)$/.test(entry.name)) continue;
      const rel = `${dir}${entry.name}`;
      if (rel === "app/helpers.js") continue;
      const src = fs.readFileSync(new URL(rel, STATIC), "utf8");
      if (/navigator\.clipboard|ClipboardItem|execCommand\s*\(/.test(src.replace(/\/\/[^\n]*/g, ""))) {
        offenders.push(rel);
      }
    }
  };
  walk("");
  assert.deepEqual(offenders, [], "these files use the clipboard directly; use copyText, copyTextWithFeedback or copyImageBlob");
});
