// SPDX-License-Identifier: AGPL-3.0-or-later
// The Coder tab saves and removes a key holder's own provider key, and asks for
// a provider's models only when the model box is opened.
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, runScript } from "./harness.mjs";

const OWN = "/api/coder/provider-keys";
const MODELS = /^\/api\/coder\/providers\/(\w+)\/models$/;

function setup({ holder = true, sessions = [] } = {}) {
  const calls = [];
  const state = { own: false };
  const reply = (body) => ({ ok: true, status: 200, json: async () => body });
  const fetchImpl = async (url, opts = {}) => {
    const u = String(url);
    const body = opts.body ? JSON.parse(opts.body) : null;
    calls.push({ url: u, method: opts.method || "GET", body });
    if (u === OWN) {
      return reply({ holder, providers: { anthropic: { own: state.own }, openai: { own: false } } });
    }
    if (u.startsWith(OWN + "/")) {
      state.own = !!body.api_key;
      return reply({ own: state.own, warnings: [] });
    }
    if (MODELS.test(u)) return reply({ models: ["claude-a", "claude-b"], problem: "" });
    return reply({});
  };
  const { window } = loadApp({ fetchImpl });
  window.__sessions = sessions;
  runScript(window, `
    for (const s of window.__sessions) {
      s.feedEl = document.createElement("div");
      coder.sessions.set(s.info.id, s);
    }
    if (window.__sessions.length) coder.activeId = window.__sessions[0].info.id;
  `);
  return { window, calls, $: (id) => window.document.getElementById(id) };
}

async function flush() {
  for (let i = 0; i < 8; i++) await new Promise((r) => setTimeout(r, 10));
}

function fire(window, node, type) {
  node.dispatchEvent(new window.Event(type, { bubbles: true }));
}

async function choose(app, value) {
  app.$("setup-backend").value = value;
  fire(app.window, app.$("setup-backend"), "change");
  await flush();
}

const asked = (calls) => calls.filter((c) => MODELS.test(c.url));
const saves = (calls) => calls.filter((c) => c.method === "PUT");

test("a key holder saves and removes their own key from the Coder tab", async () => {
  const app = setup();
  await choose(app, "anthropic");
  assert.equal(app.$("setup-own-key").style.display, "");
  assert.equal(app.$("setup-own-key-line").textContent, "");
  assert.equal(app.$("setup-own-key-remove").style.display, "none");

  app.$("setup-backend-key").value = "sk-mine";
  app.$("setup-own-key-save").click();
  await flush();
  assert.deepEqual(saves(app.calls).map((c) => c.body), [{ api_key: "sk-mine" }]);
  assert.equal(app.$("setup-backend-key").value, "");
  assert.match(app.$("setup-own-key-line").textContent, /saved Anthropic key/);
  assert.equal(app.$("setup-own-key-remove").style.display, "");

  app.$("setup-own-key-remove").click();
  await flush();
  assert.deepEqual(saves(app.calls).at(-1).body, { api_key: "" });
  assert.equal(app.$("setup-own-key-line").textContent, "");
});

test("the owner and a custom address get no key row", async () => {
  const owner = setup({ holder: false });
  await choose(owner, "anthropic");
  assert.equal(owner.$("setup-own-key").style.display, "none");
  const holder = setup();
  await choose(holder, "url");
  assert.equal(holder.$("setup-own-key").style.display, "none");
});

test("typing sends nothing; opening the model box asks once with the typed key", async () => {
  const app = setup();
  await choose(app, "anthropic");
  const key = app.$("setup-backend-key");
  for (const text of ["s", "sk", "sk-typed"]) {
    key.value = text;
    fire(app.window, key, "input");
  }
  await flush();
  assert.equal(asked(app.calls).length, 0);
  fire(app.window, app.$("setup-backend-model"), "focus");
  await flush();
  fire(app.window, app.$("setup-backend-model"), "focus");
  await flush();
  assert.equal(asked(app.calls).length, 1);
  assert.equal(asked(app.calls)[0].body.backend_api_key, "sk-typed");
  assert.deepEqual([...app.$("setup-backend-models").children].map((o) => o.value),
                   ["claude-a", "claude-b"]);
});

test("a running provider session offers its models and keeps its model when left empty", async () => {
  const session = {
    info: { id: "r1", cwd: "/p/r1", model: "claude-a", model_pinned: false,
            backend_info: { backend: "anthropic", leaves_machine: true,
                            target: "https://api.anthropic.com/v1" } },
    busy: false,
  };
  const app = setup({ sessions: [session] });
  app.window.openSessionControls();
  const input = app.$("ctl-model");
  assert.equal(input.value, "claude-a");
  fire(app.window, input, "focus");
  input.onfocus?.();
  await flush();
  assert.deepEqual(asked(app.calls).map((c) => c.body), [{ session_id: "r1" }]);
  assert.equal(input.value, "");
  input.onblur?.();
  assert.equal(input.value, "claude-a");
});
