// SPDX-License-Identifier: AGPL-3.0-or-later
// What the empty chat page says while no model is loaded.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

const NONE = "No model is loaded. You can choose one in the sidebar.";

test("the empty chat names the model that answers, or says that none is loaded", async () => {
  const list = { models: [{ name: "alpha" }], active: "" };
  const json = (data) => ({ ok: true, status: 200, headers: { get: () => null }, json: async () => data, text: async () => "" });
  const { window: win } = loadAppWithPages({ fetchImpl: async (url) => json(
    String(url).startsWith("/api/models") ? { ...list } : { models: [], conversations: [], plugins: [] }) });
  runScript(win, "window.__models = () => refreshModels();");
  const hint = () => win.document.querySelector("#chat-messages .empty-hint");
  const says = async (change, text) => {
    Object.assign(list, { active: "", resumable: "", loading: "", limited: false, models: [{ name: "alpha" }] }, change);
    await win.__models();
    assert.ok(hint().textContent.includes(text), `${JSON.stringify(change)}: ${hint().textContent}`);
  };
  await says({}, NONE);
  const drawn = hint();
  await says({}, NONE);
  assert.equal(hint(), drawn, "the same words are not drawn again");
  await says({ active: "alpha" }, "Chat with alpha.");
  await says({ resumable: "alpha" }, "Chat with alpha.");
  await says({ loading: "alpha" }, "Chat with alpha.");
  await says({ limited: true }, "No model is loaded. The owner of this LocaLM can load one.");
  await says({ models: [] }, "Chat with your local model.");
});
