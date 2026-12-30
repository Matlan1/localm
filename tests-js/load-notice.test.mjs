// SPDX-License-Identifier: AGPL-3.0-or-later
// The load-notice card (app/models-sidebar.js): a model load that failed or was refused,
// shown with the reason and the action that fixes it. The custom-code card says that the
// model ships its own code, that localm runs it only if allowed, what allowing means, and
// gives a direct way to the setting.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages } from "./harness.mjs";

const okFetch = async () => ({ ok: true, status: 200, json: async () => ({ notices: [] }), text: async () => "" });

function load(fetchImpl = okFetch) {
  return loadAppWithPages({ fetchImpl }).window;
}

const customCode = (extra) => ({
  model: "Ouro-2.6B", code: "custom_code", reason: "'Ouro-2.6B' requires custom code ...",
  fix: { kind: "setting", key: "hf_trust_remote_code" }, at: 100, owner: true, previous: null, ...extra,
});

const failed = (extra) => ({
  model: "Big", code: "refused", reason: "ran out of memory", fix: null, at: 200,
  owner: true, previous: "Small", ...extra,
});

const card = (w, id = "chat-load-notice") => w.document.getElementById(id);
const buttons = (box) => [...box.querySelectorAll("button")].map((b) => b.textContent);

test("a custom-code notice says what the model ships, what localm does and what allowing means", () => {
  const w = load();
  w.applyLoadNotices([customCode()]);
  const box = card(w);
  assert.equal(box.hidden, false);
  const text = box.textContent;
  assert.match(text, /Ouro-2\.6B was not loaded/);
  assert.match(text, /ships its own program code/);
  assert.match(text, /only if you allow it/);
  assert.match(text, /your account's permissions/);
  assert.match(text, /source you trust/);
});

test("the owner gets a button to the setting and one to load again; the same card shows on the Models page", () => {
  const w = load();
  w.applyLoadNotices([customCode()]);
  assert.deepEqual(buttons(card(w)), ["Open the setting", "Load Ouro-2.6B again", "Dismiss"]);
  assert.deepEqual(buttons(card(w, "models-load-notice")), ["Open the setting", "Load Ouro-2.6B again", "Dismiss"]);
});

test("Open the setting goes to the setting named by the notice", () => {
  const w = load();
  const opened = [];
  w.gotoSetting = (key) => opened.push(key);
  w.applyLoadNotices([customCode()]);
  card(w).querySelector("button").click();
  assert.deepEqual(opened, ["hf_trust_remote_code"]);
});

test("a person who may not change the setting is told who can, and gets no button to it", () => {
  const w = load();
  w.applyLoadNotices([customCode({ owner: false })]);
  const box = card(w);
  assert.deepEqual(buttons(box), ["Dismiss"]);
  assert.match(box.textContent, /Only the person who runs this LocaLM can allow it/);
});

test("another failure shows the server's reason and offers the model it unloaded", () => {
  const w = load();
  w.applyLoadNotices([failed()]);
  const box = card(w);
  assert.match(box.textContent, /ran out of memory/);
  assert.deepEqual(buttons(box), ["Load Small again", "Dismiss"]);
});

test("a reason is shown as text, never as markup", () => {
  const w = load();
  w.applyLoadNotices([failed({ reason: "<img src=x onerror=alert(1)>" })]);
  assert.equal(card(w).querySelector("img"), null);
  assert.match(card(w).textContent, /<img src=x/);
});

test("dismiss hides a notice until a newer one for the model arrives", () => {
  const w = load();
  w.applyLoadNotices([failed()]);
  [...card(w).querySelectorAll("button")].find((b) => b.textContent === "Dismiss").click();
  assert.equal(card(w).hidden, true);
  w.applyLoadNotices([failed()]);
  assert.equal(card(w).hidden, true);
  w.applyLoadNotices([failed({ at: 300 })]);
  assert.equal(card(w).hidden, false);
});

test("dismiss tells the server to forget the notice, so another page does not show it again", () => {
  const calls = [];
  const w = load(async (url, init) => {
    calls.push({ url, method: init && init.method, body: init && init.body });
    return { ok: true, status: 200, json: async () => ({}), text: async () => "" };
  });
  w.applyLoadNotices([failed()]);
  [...card(w).querySelectorAll("button")].find((b) => b.textContent === "Dismiss").click();
  const sent = calls.find((c) => c.url === "/api/load-notices/dismiss");
  assert.equal(sent.method, "POST");
  assert.deepEqual(JSON.parse(sent.body), { model: "Big" });
});

test("a poll that brings the same notices leaves the card as it is, so focus and the alert are kept", () => {
  const w = load();
  w.applyLoadNotices([customCode()]);
  const before = card(w).firstChild;
  w.applyLoadNotices([customCode()]);
  assert.equal(card(w).firstChild, before);
  w.applyLoadNotices([customCode({ at: 101 })]);
  assert.notEqual(card(w).firstChild, before);
});

test("a failed pick toasts the reason only when no card carries it", async () => {
  const w = load();
  const toast = () => w.document.getElementById("toast").textContent;
  await w.toastLoadFailure("Ouro-2.6B", "models.switch.loadFailedToast", new Error("the reason"));
  assert.match(toast(), /Model load failed: the reason/);
  w.document.getElementById("toast").textContent = "";
  const withCard = load(async () => ({ ok: true, status: 200, json: async () => ({ notices: [customCode()] }), text: async () => "" }));
  await withCard.toastLoadFailure("Ouro-2.6B", "models.switch.loadFailedToast", new Error("the reason"));
  assert.equal(withCard.document.getElementById("toast").textContent, "");
  assert.equal(withCard.document.getElementById("chat-load-notice").hidden, false);
});

test("a load that is made once more is told in one sentence, without a button and without saying it failed", () => {
  const w = load();
  w.applyLoadNotices([failed({ code: "again", model: "Big", reason: "the server's words" })]);
  assert.equal(card(w).textContent,
    "Another program took graphics memory while Big was loading. LocaLM loads it again with what is free now.");
  assert.equal(card(w).querySelectorAll("button, h4").length, 0);
});

test("an empty list hides the card, and a live frame replaces what was shown", () => {
  const w = load();
  w.applyLoadNotices([failed()]);
  assert.equal(card(w).hidden, false);
  w._applyLiveFrame({ type: "load_notices", notices: [customCode()] });
  assert.equal(card(w).querySelectorAll(".load-notice").length, 1);
  assert.match(card(w).textContent, /Ouro-2\.6B/);
  w._applyLiveFrame({ type: "load_notices", notices: [] });
  assert.equal(card(w).hidden, true);
});

test("pollLoadNotices shows what GET /api/load-notices returns and keeps the card when the read fails", async () => {
  let reply = { ok: true, json: async () => ({ notices: [failed()] }) };
  const w = load(async () => reply);
  await w.pollLoadNotices();
  assert.equal(card(w).querySelectorAll(".load-notice").length, 1);
  reply = { ok: false, status: 500, json: async () => ({}) };
  await w.pollLoadNotices();
  assert.equal(card(w).querySelectorAll(".load-notice").length, 1);
});

test("a stale custom-code notice tells the owner the settings changed and still offers load again", () => {
  const w = load();
  w.applyLoadNotices([customCode({ stale: true })]);
  const text = card(w).textContent;
  assert.match(text, /settings changed since this was refused/);
  assert.doesNotMatch(text, /After you allow it/);
  assert.deepEqual(buttons(card(w)), ["Open the setting", "Load Ouro-2.6B again", "Dismiss"]);
});

test("a stale notice for a person who may not change the setting still says who can", () => {
  const w = load();
  w.applyLoadNotices([customCode({ stale: true, owner: false })]);
  const text = card(w).textContent;
  assert.match(text, /Only the person who runs this LocaLM can allow it/);
  assert.doesNotMatch(text, /settings changed since/);
});

const reason = (code, extra) => failed({ code, reason: "DEVELOPER TEXT", detail: "", previous: null, kind: "chat", ...extra });

test("each failure shows a plain sentence and offers one action", () => {
  const expected = {
    damaged: [/damaged, or it is not a model/, "Remove the model"],
    files_missing: [/Files of this model are missing/, "Remove the model"],
    unreadable: [/cannot open this model's file/, "Try again"],
    unsupported: [/cannot chat with this file/, "Choose another model"],
    reconvert: [/Download a newer conversion/, "Choose another model"],
    needs_conversion: [/has to be converted/, "Convert the model"],
    newer_runtime: [/newer than the model runtime/, "Check for updates"],
    runtime_missing: [/runtime that runs models is not installed/, "Install the runtime"],
    runtime_broken: [/runtime that runs models did not start/, "Repair the runtime"],
    no_memory: [/not enough free memory/, "Change the context size"],
    crash: [/crashed while loading/, "Try again"],
    load_failed: [/could not be loaded/, "Try again"],
  };
  for (const [code, [sentence, label]] of Object.entries(expected)) {
    const w = load();
    w.applyLoadNotices([reason(code)]);
    assert.match(card(w).textContent, sentence, code);
    assert.deepEqual(buttons(card(w)), [label, "Dismiss"], code);
  }
});

test("a finding is shown under the sentence, and the developer text of a runtime failure is not", () => {
  const w = load();
  w.applyLoadNotices([reason("damaged", { detail: "the file ends early" })]);
  assert.match(card(w).textContent, /the file ends early/);
  assert.doesNotMatch(card(w).textContent, /DEVELOPER TEXT/);
  w.applyLoadNotices([reason("runtime_missing", { at: 201 })]);
  assert.doesNotMatch(card(w).textContent, /DEVELOPER TEXT/);
});

test("an action only the owner may take is not offered to anyone else", () => {
  const w = load();
  w.applyLoadNotices([reason("runtime_missing", { owner: false })]);
  assert.deepEqual(buttons(card(w)), ["Dismiss"]);
  assert.match(card(w).textContent, /Only the person who runs this LocaLM can fix this/);
});

test("the runtime button starts the runtime setup", () => {
  const w = load();
  let started = 0;
  w.installRuntimeFromElsewhere = () => { started += 1; };
  w.applyLoadNotices([reason("runtime_missing")]);
  card(w).querySelector("button").click();
  assert.equal(started, 1);
});

test("a failed embedding model is not offered as a chat model to load", () => {
  const w = load();
  w.applyLoadNotices([reason("load_failed", { kind: "embedder" })]);
  assert.deepEqual(buttons(card(w)), ["Dismiss"]);
});

test("a start model that cannot load says why and leads to the setting", () => {
  const w = load();
  const opened = [];
  w.gotoSetting = (key) => opened.push(key);
  const gone = (extra) => ({ model: "Beta", code: "start_gone", kind: "start", problem: "removed", reason: "r",
    fix: null, at: 300, owner: true, previous: null, ...extra });
  w.applyLoadNotices([gone()]);
  assert.match(card(w).textContent, /Beta \(no longer in LocaLM\) is set to load at start\. LocaLM starts without a model\./);
  assert.deepEqual(buttons(card(w)), ["Open the setting", "Dismiss"]);
  card(w).querySelector("button").click();
  assert.deepEqual(opened, ["start_model"]);

  w.applyLoadNotices([gone({ problem: "kind", at: 301 })]);
  assert.match(card(w).textContent, /Beta \(cannot chat\) is set to load at start\./);
  w.applyLoadNotices([gone({ owner: false, at: 302 })]);
  assert.deepEqual(buttons(card(w)), ["Dismiss"]);
});
