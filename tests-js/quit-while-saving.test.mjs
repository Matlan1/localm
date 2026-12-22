// SPDX-License-Identifier: AGPL-3.0-or-later
// Stop, Restart, Update, rollback and repair ask before they act while localm's
// app window is writing a file.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

const ok = (body) => ({
  ok: true, status: 200, headers: { get: () => null },
  json: async () => body, text: async () => "",
});
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const until = async (what, limit = 4000) => {
  for (let waited = 0; waited < limit; waited += 50) {
    if (what()) return;
    await sleep(50);
  }
  throw new Error("never happened");
};

const ONE = { count: 1, failed: 0, files: ["clip.wav"] };
const NONE = { count: 0, failed: 0 };

async function setup(state) {
  const server = { state, calls: [], cancel: { count: 0 } };
  const fetchImpl = async (url, opts = {}) => {
    const u = String(url);
    server.calls.push(`${opts.method || "GET"} ${u}`);
    if (u.endsWith("/saving")) {
      if (server.lost > 0) { server.lost -= 1; throw new TypeError("connection dropped"); }
      return ok(server.state);
    }
    if (u.endsWith("/saving/cancel")) return ok(server.cancel);
    return ok({});
  };
  const { window } = loadAppWithPages({ fetchImpl });
  await sleep(60);
  server.calls.length = 0;
  const toasts = [];
  window.__toasts = toasts;
  runScript(window, "confirmDanger = (title, body, label, go) => go();");
  const acted = () => server.calls.filter((c) => c.startsWith("POST ") && !c.includes("/saving")
    && !c.includes("/api/gui-error"));
  const buttons = () => [...window.document.querySelectorAll("#modal-body button")];
  const shown = () => window.document.getElementById("modal").style.display !== "none";
  return { window, server, acted, buttons, shown };
}

function ask(app, expression = "okToQuit()") {
  runScript(app.window, `window.__answer = undefined; ${expression}.then((v) => { window.__answer = v; });`);
}

test("with nothing being saved there is no question", async () => {
  const app = await setup(NONE);
  ask(app);
  await until(() => app.window.__answer === true);
  assert.equal(app.shown(), false);
});

test("the question names the file and has Wait and Quit anyway", async () => {
  const app = await setup(ONE);
  ask(app);
  await until(() => app.shown());
  assert.ok(app.window.document.getElementById("modal-body").textContent.includes("clip.wav is still being saved."));
  assert.deepEqual(app.buttons().map((b) => b.textContent), ["Wait", "Quit anyway"]);
});

for (const [label, press] of [["Wait", (app) => app.buttons()[0].click()],
                              ["closing the question", (app) => app.window.document.getElementById("modal-close").click()]]) {
  test(`${label} goes on once the file is saved`, async () => {
    const app = await setup(ONE);
    ask(app);
    await until(() => app.shown());
    press(app);
    await sleep(1200);
    assert.equal(app.window.__answer, undefined);
    app.server.state = NONE;
    await until(() => app.window.__answer === true);
    assert.ok(!app.server.calls.some((c) => c.includes("/saving/cancel")));
  });
}

test("Quit anyway cancels the file and goes on", async () => {
  const app = await setup(ONE);
  ask(app);
  await until(() => app.shown());
  app.buttons()[1].click();
  await until(() => app.window.__answer === true);
  assert.ok(app.server.calls.includes("POST /v1/server/saving/cancel"));
});

test("a file that cannot be cancelled keeps localm running", async () => {
  const app = await setup(ONE);
  app.server.cancel = { count: 1 };
  ask(app);
  await until(() => app.shown());
  app.buttons()[1].click();
  await until(() => app.window.__answer === false);
});

test("a save that fails while waiting keeps localm running", async () => {
  const app = await setup(ONE);
  ask(app);
  await until(() => app.shown());
  app.server.state = { count: 0, failed: 1 };
  await until(() => app.window.__answer === false);
  assert.equal(app.shown(), false);
});

test("stopping another instance asks about that instance's files first", async () => {
  const app = await setup(ONE);
  const inner = app.window.fetch.bind(app.window);
  app.window.fetch = async (url, opts) => (String(url) === "/api/instances"
    ? ok({ instances: [{ instance_id: "abc123", alive: true, same_install: true, address: "x" }] })
    : inner(url, opts));
  runScript(app.window, "refreshInstancesCard();");
  await until(() => app.window.document.querySelector("#instances-list .btn-danger"));
  app.window.document.querySelector("#instances-list .btn-danger").click();
  await until(() => app.shown());
  assert.ok(app.server.calls.includes("GET /api/instances/abc123/saving"));
  assert.deepEqual(app.acted(), []);
  app.buttons()[0].click();
  app.server.state = NONE;
  await until(() => app.acted().includes("POST /api/instances/abc123/stop"));
});

test("a look that fails during the wait is repeated, not taken for saved", async () => {
  const app = await setup(ONE);
  ask(app);
  await until(() => app.shown());
  app.buttons()[0].click();
  app.server.lost = 3;
  await until(() => app.server.lost === 0);
  await sleep(700);
  assert.equal(app.window.__answer, undefined);
  app.server.state = NONE;
  await until(() => app.window.__answer === true);
});

test("a server that stops answering ends the wait without quitting", async () => {
  const app = await setup(ONE);
  app.window.setTimeout = ((real) => (fn, ms) => real(fn, ms === 500 ? 1 : ms))(app.window.setTimeout.bind(app.window));
  ask(app);
  await until(() => app.shown());
  app.server.lost = 1000;
  await until(() => app.window.__answer === false);
  assert.deepEqual(app.acted(), []);
});

test("a server that cannot be asked at the first look is not asked further", async () => {
  const app = await setup(ONE);
  app.server.lost = 1;
  ask(app);
  await until(() => app.window.__answer === true);
  assert.equal(app.shown(), false);
});

for (const [name, start, request] of [
  ["Stop", "document.getElementById('server-shutdown').click()", "POST /v1/server/shutdown"],
  ["Restart", "document.getElementById('server-restart').click()", "POST /v1/server/restart"],
  ["Update now", "updateApply()", "POST /api/update/apply"],
  ["repair", "updateRepair()", "POST /api/update/repair"],
  ["rollback", "updateRollback()", "POST /api/update/rollback"],
  ["installing a chosen version",
   "_postSelectedVersion({ version: '9.9.9', installable: true }, {})", "POST /api/update/apply"],
]) {
  test(`${name} sends nothing until the file is saved`, async () => {
    const app = await setup(ONE);
    runScript(app.window, `${start};`);
    await until(() => app.shown());
    app.buttons()[0].click();
    await sleep(1200);
    assert.deepEqual(app.acted(), []);
    app.server.state = NONE;
    await until(() => app.acted().includes(request));
  });
}
