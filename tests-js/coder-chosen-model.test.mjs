// SPDX-License-Identifier: AGPL-3.0-or-later
// A coder session and the merge of stored lessons use the model the sidebar shows, also one
// another LocaLM answers with. Without a model the merge is not asked for, and a merge the
// model did not answer says so.
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

const MERGED = { groups: 1, merged: 1, replaced: 2, archived: 2, skipped: 0, unanswered: 0, reason: "" };

async function setup({ active = "", resumable = "", peer = false, report = MERGED } = {}) {
  const posted = [];
  const toasts = [];
  const { window: win } = loadAppWithPages({
    fetchImpl: async (url, opts = {}) => {
      const path = String(url);
      let answer = {};
      if (opts.method === "POST" && /\/api\/coder\/(sessions|episodes\/consolidate)$/.test(path)) {
        posted.push(JSON.parse(opts.body));
        answer = path.endsWith("sessions") ? { id: "s1", cwd: "/work", notes: [] } : report;
      } else if (path.startsWith("/api/coder/episodes")) {
        answer = { cwd: "/work", episodes: [{ id: "ep1", outcome: "ok", turns: 2, lesson: "run the tests" }] };
      }
      return { ok: true, status: 200, json: async () => answer, text: async () => "" };
    },
  });
  win.toast = (m) => toasts.push(String(m));
  win.__set = { active, resumable, peer };
  runScript(win, `
    refreshModels = async () => {};
    modelCache = { models: [], active: window.__set.active, resumable: window.__set.resumable };
    _peerSelected = window.__set.peer ? window.__set.active : null;
  `);
  win.document.getElementById("setup-cwd").value = "/work";
  return { win, posted, toasts };
}

async function merge(win) {
  await win.openEpisodesModal("live");
  [...win.document.querySelectorAll("#modal-body button")]
    .find((b) => b.textContent === win.t("coder.episodes.consolidateBtn")).click();
  await new Promise((r) => setTimeout(r, 10));
}

test("a session started while another LocaLM answers gets that model, not as a pin", async () => {
  const { win, posted } = await setup({ active: "there", peer: true });
  await win.startCoderSession();
  assert.equal(posted[0].model, "there");
  assert.equal(posted[0].pin, false);
});

test("a model picked in the form is a pin, whatever the sidebar shows", async () => {
  const { win, posted } = await setup({ active: "there", peer: true });
  await win.startCoderSession({ model: "picked" });
  assert.equal(posted[0].model, "picked");
  assert.ok(!("pin" in posted[0]));
});

test("a session with a model of this LocaLM, or on another server, names none", async () => {
  const here = await setup({ active: "here" });
  await here.win.startCoderSession();
  assert.ok(!("model" in here.posted[0]) && !("pin" in here.posted[0]));

  const away = await setup({ active: "there", peer: true });
  away.win.document.getElementById("setup-backend").value = "openai";
  await away.win.startCoderSession();
  assert.ok(!("model" in away.posted[0]) && !("pin" in away.posted[0]));
});

test("lessons are not merged while no model is loaded", async () => {
  const { win, posted, toasts } = await setup();
  await merge(win);
  assert.deepEqual(posted, []);
  assert.deepEqual(toasts, [win.t("chat.noModelToast")]);
});

for (const [name, models, sent] of [
  ["the loaded model", { active: "here" }, { cwd: "/work" }],
  ["a model the next request loads again", { resumable: "rested" }, { cwd: "/work" }],
  ["the model of another LocaLM", { active: "there", peer: true }, { cwd: "/work", model: "there" }],
]) {
  test(`lessons are merged by ${name}`, async () => {
    const { win, posted } = await setup(models);
    await merge(win);
    assert.deepEqual(posted, [sent]);
  });
}

test("a merge says apart what the model did not answer and what it could not merge", async () => {
  const { win, toasts } = await setup({
    active: "here",
    report: { ...MERGED, groups: 4, merged: 1, skipped: 3, unanswered: 2, reason: "model down" },
  });
  await merge(win);
  assert.ok(toasts.includes(win.t("coder.episodes.unanswered", { skipped: 2, reason: "model down" })), toasts);
  assert.ok(toasts.includes(win.t("coder.episodes.skipped", { skipped: 1 })), toasts);

  const none = await setup({ active: "here", report: { ...MERGED, skipped: 1, unanswered: 1, reason: "model down" } });
  await merge(none.win);
  assert.ok(!none.toasts.some((m) => m.includes("no usable merge")), none.toasts);
});
