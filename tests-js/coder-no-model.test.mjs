// SPDX-License-Identifier: AGPL-3.0-or-later
// A coder session on this LocaLM's active model says that no model is loaded
// before a task is sent, and keeps the task and the attached files. A session
// with a model of its own, or on another server, sends.
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, runScript } from "./harness.mjs";

function setup(info, models = {}) {
  const posted = [];
  const { window } = loadApp({
    fetchImpl: async (url, options = {}) => {
      const sent = /\/api\/coder\/sessions\/sid1\/(message|estimate)$/.exec(String(url));
      if (sent) posted.push({ to: sent[1], ...JSON.parse(options.body) });
      return { ok: true, status: 200, json: async () => ({ status: "started" }) };
    },
  });
  const toasts = [];
  window.toast = (msg) => toasts.push(String(msg));
  window.__info = { id: "sid1", cwd: "/work", ...info };
  window.__models = { models: [], active: "", ...models };
  runScript(window, `
    modelCache = window.__models;
    coder.sessions.set("sid1", { info: window.__info, busy: false,
                                 feedEl: document.createElement("div"),
                                 pendingCards: new Map() });
    coder.activeId = "sid1";
    coder.docs = [{ name: "note.txt", text: "from a file", chars: 11, truncated: false }];
    renderCoderAttachChips();
    $("coder-input").value = "say hello";
  `);
  const shown = () => ({
    box: window.document.getElementById("coder-input").value,
    chips: window.document.getElementById("coder-attach-chips").textContent,
    toasts: toasts.join("\n"),
  });
  return { window, posted, shown };
}

const ACTIVE = { model: "", model_pinned: false };

function assertKept({ box, chips }) {
  assert.equal(box, "say hello");
  assert.match(chips, /note\.txt/);
}

for (const [name, run] of [["a task", "sendCoderTask"], ["an estimate", "estimateCoderTask"]]) {
  test(`${name} is not sent while no model is loaded, and stays in the box`, async () => {
    const { window, posted, shown } = setup(ACTIVE);
    await window[run]();
    assert.deepEqual(posted, []);
    assertKept(shown());
    assert.ok(shown().toasts.includes(window.t("chat.noModelToast")), shown().toasts);
  });
}

test("a key that cannot load models is told that the owner can", async () => {
  const { window, posted, shown } = setup(ACTIVE, { limited: true });
  await window.sendCoderTask();
  assert.deepEqual(posted, []);
  assert.ok(shown().toasts.includes(window.t("chat.noModelLimited")), shown().toasts);
});

test("while the first model loads the task stays and the load is named", async () => {
  const { window, posted, shown } = setup(ACTIVE, { loading: "first" });
  await window.sendCoderTask();
  assert.deepEqual(posted, []);
  assertKept(shown());
  assert.ok(shown().toasts.includes(window.t("chat.stillLoading", { model: "first" })), shown().toasts);
});

test("a key that may only use the coder cannot see the model, so its task is sent", async () => {
  const { window, posted } = setup(ACTIVE);
  runScript(window, `chat.allowed = false; setRights({ core: { models: false } });`);
  await window.sendCoderTask();
  assert.equal(posted.length, 1);
});

for (const [name, info, models] of [
  ["a loaded model", ACTIVE, { active: "loaded" }],
  ["a model that the next request loads again", ACTIVE, { resumable: "rested" }],
  ["a model of its own", { model: "own", model_pinned: true }, {}],
  ["another server", { model: "", backend_info: { backend: "url", target: "http://127.0.0.1:1/v1" } }, {}],
]) {
  test(`a session with ${name} sends the task`, async () => {
    const { window, posted, shown } = setup(info, models);
    await window.sendCoderTask();
    assert.equal(posted.length, 1);
    assert.equal(posted[0].typed, "say hello");
    assert.match(posted[0].text, /from a file/);
    assert.equal(shown().box, "");
    assert.equal(shown().chips, "");
  });
}
