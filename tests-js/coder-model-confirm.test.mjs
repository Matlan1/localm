// SPDX-License-Identifier: AGPL-3.0-or-later
// A coder session start or model switch whose model load needs confirmation
// answers 409 with detail {status: "confirm_required"}. The coder page asks
// with the model picker's dialog and re-posts with force only on consent.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

const CONFIRM_409 = [409, {
  detail: { status: "confirm_required", model: "model-b",
            detail: "loading needs to free model-a" },
}];

function reply([status, data]) {
  return { ok: status < 400, status, json: async () => data, text: async () => "" };
}

function makeFetch(calls, { create = [], model = [] } = {}) {
  return async (url, opts = {}) => {
    const u = String(url);
    const method = opts.method || "GET";
    if (u === "/api/coder/sessions" && method === "POST") {
      calls.push({ url: u, body: JSON.parse(opts.body) });
      return reply(create.shift());
    }
    if (/^\/api\/coder\/sessions\/[^/]+\/model$/.test(u) && method === "POST") {
      calls.push({ url: u, body: JSON.parse(opts.body) });
      return reply(model.shift());
    }
    return { ok: true, status: 200, json: async () => ({}), text: async () => "" };
  };
}

function tick() { return new Promise((r) => setTimeout(r, 0)); }

test("start: a confirm_required 409 asks, and a confirmed retry carries force", async () => {
  const calls = [];
  const asked = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(calls, {
    create: [CONFIRM_409, [200, { id: "s1", cwd: "/tmp/project", model: "model-b", notes: [] }]],
  }) });
  win.confirmDangerAsync = async (title, message) => { asked.push(message); return true; };
  win.document.getElementById("setup-cwd").value = "/tmp/project";

  await win.startCoderSession({ model: "model-b" });
  await tick();

  assert.deepEqual(asked, ["loading needs to free model-a"], "the server's detail is what the user is asked");
  assert.equal(calls.length, 2, "one retry after consent");
  assert.equal(calls[0].body.force, undefined, "the first post does not force");
  assert.equal(calls[1].body.force, true, "the retry forces");
  assert.equal(calls[1].body.model, "model-b");
  assert.doesNotMatch(win.document.getElementById("toast").textContent, /Failed to start session/);
});

test("start: declining the confirm posts nothing more and shows no failure", async () => {
  const calls = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(calls, { create: [CONFIRM_409] }) });
  win.confirmDangerAsync = async () => false;
  win.document.getElementById("setup-cwd").value = "/tmp/project";

  await win.startCoderSession({ model: "model-b" });
  await tick();

  assert.equal(calls.length, 1, "no forced retry without consent");
  assert.doesNotMatch(win.document.getElementById("toast").textContent, /Failed to start session/);
  assert.equal(win.document.getElementById("setup-start").disabled, false, "the start button is usable again");
});

test("start: an ordinary error detail is still shown as text", async () => {
  const calls = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(calls, {
    create: [[503, { detail: "Model load was superseded by a newer request: model-c" }]],
  }) });
  win.confirmDangerAsync = async () => assert.fail("only confirm_required asks");
  win.document.getElementById("setup-cwd").value = "/tmp/project";

  await win.startCoderSession({ model: "model-b" });
  await tick();

  assert.equal(calls.length, 1);
  assert.match(win.document.getElementById("toast").textContent,
    /Failed to start session: Model load was superseded by a newer request: model-c/);
});

test("model switch: a confirm_required 409 asks, and a confirmed retry carries force", async () => {
  const calls = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(calls, {
    model: [CONFIRM_409, [200, { id: "s1", model: "model-b" }]],
  }) });
  win.confirmDangerAsync = async () => true;

  const updated = await win.postSessionModel("s1", "model-b");

  assert.deepEqual(calls.map((c) => c.body),
    [{ model: "model-b", pin: true }, { model: "model-b", pin: true, force: true }]);
  assert.equal(updated.model, "model-b");
});

test("model switch: declining the confirm returns null and posts nothing more", async () => {
  const calls = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(calls, { model: [CONFIRM_409] }) });
  win.confirmDangerAsync = async () => false;

  const updated = await win.postSessionModel("s1", "model-b");

  assert.equal(updated, null);
  assert.equal(calls.length, 1);
});

// A running session s1 for /p/alpha on model-a, made the active one.
function seedSession(win) {
  runScript(win, `
    coder.sessions.set("s1", { info: { id: "s1", cwd: "/p/alpha", model: "model-a",
                                       total_tokens: 0, turns: 0, patch_mode: false,
                                       backend_info: { backend: "local" } },
                               busy: false, feedEl: document.createElement("div") });
    activateSession("s1");
  `);
}

function sessionInfo(win) {
  runScript(win, `window.__s1info = coder.sessions.get("s1").info;`);
  return win.__s1info;
}

test("session controls: declining the confirm keeps the session as it was, with no error", async () => {
  const calls = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(calls, { model: [CONFIRM_409] }) });
  seedSession(win);
  win.confirmDangerAsync = async () => false;

  await win.switchActiveSessionModel("model-b");
  await tick();

  const info = sessionInfo(win);
  assert.ok(info, "the session keeps its info");
  assert.equal(info.model, "model-a");
  assert.equal(calls.length, 1);
  assert.doesNotMatch(win.document.getElementById("toast").textContent,
    /Could not switch model|Model switched/);
});

test("resume onto an open session: declining the model confirm keeps it as it was, with no error", async () => {
  const calls = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(calls, { model: [CONFIRM_409] }) });
  seedSession(win);
  win.confirmDangerAsync = async () => false;
  win.document.getElementById("setup-cwd").value = "/p/alpha";

  await win.startCoderSession({ resume: true, model: "model-b" });
  for (let i = 0; i < 5; i++) await tick();

  const info = sessionInfo(win);
  assert.ok(info, "the session keeps its info");
  assert.equal(info.model, "model-a");
  assert.deepEqual(calls.map((c) => c.body), [{ model: "model-b", pin: true }]);
  assert.doesNotMatch(win.document.getElementById("toast").textContent, /Could not switch model/);
});

test("model switch: a busy 409 rejects with the server's text", async () => {
  const calls = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(calls, {
    model: [[409, { detail: "Session is busy; cannot switch models mid-task" }]],
  }) });
  win.confirmDangerAsync = async () => assert.fail("only confirm_required asks");

  await assert.rejects(win.postSessionModel("s1", "model-b"),
    /Session is busy; cannot switch models mid-task/);
  assert.equal(calls.length, 1);
});

const UNLOAD_ASK_409 = [409, {
  detail: { status: "confirm_required", model: "model-b", reason: "unload_ask",
            peers: ["'model-b' (port 8642)"], unloaded: [],
            detail: "Loading 'model-b' unloads 'model-b' (port 8642) of another localm instance." },
}];

test("start: an unload that would stop another instance's copy offers to use that copy", async () => {
  const calls = [];
  const base = makeFetch(calls, {
    create: [UNLOAD_ASK_409, [200, { id: "s1", cwd: "/tmp/project", model: "model-b", notes: [] }]],
  });
  const fetchImpl = async (url, opts = {}) => {
    const u = String(url);
    const json = (obj) => ({ ok: true, status: 200, json: async () => obj, text: async () => "" });
    if (u === "/v1/models/model-b/peer-offer") {
      return json({ available: true, peer: { instance_id: "peer-1", host: "127.0.0.1", port: 8642,
        scheme: "http", model: "model-b", root_dir: "D:/work/other", requires_key: false } });
    }
    if (u === "/v1/models/model-b/peer-route") {
      calls.push({ url: u, body: JSON.parse(opts.body) });
      return json({ status: "routed", model: "model-b" });
    }
    return base(url, opts);
  };
  const { window: win } = loadAppWithPages({ fetchImpl });
  win.confirmDangerAsync = async () => assert.fail("the unload dialog is not reached");
  win.document.getElementById("setup-cwd").value = "/tmp/project";

  const pending = win.startCoderSession({ model: "model-b" });
  await new Promise((r) => setTimeout(r, 200));
  const use = [...win.document.querySelectorAll("#modal button")].find((b) => b.textContent === "Use it");
  assert.ok(use, "the offer has a Use it button");
  assert.match(win.document.querySelector("#modal").textContent, /D:\/work\/other/);
  use.click();
  await pending;
  await tick();

  const posts = calls.filter((c) => c.url === "/api/coder/sessions");
  assert.equal(posts.length, 2);
  assert.equal(posts[1].body.force, undefined, "the retry does not force an unload");
  assert.ok(calls.some((c) => c.url === "/v1/models/model-b/peer-route"), "the route was accepted");
});

test("start: the start button says the model is loading until the server answers", async () => {
  let release;
  const gate = new Promise((r) => { release = r; });
  const fetchImpl = async (url, opts = {}) => {
    if (String(url) === "/api/coder/sessions" && (opts.method || "GET") === "POST") {
      await gate;
      return reply([200, { id: "s1", cwd: "/tmp/project", model: "model-b", notes: [] }]);
    }
    return { ok: true, status: 200, json: async () => ({}), text: async () => "" };
  };
  const { window: win } = loadAppWithPages({ fetchImpl });
  win.document.getElementById("setup-cwd").value = "/tmp/project";
  const btn = win.document.getElementById("setup-start");
  const before = btn.textContent;

  const pending = win.startCoderSession({ model: "model-b" });
  await tick();
  assert.equal(btn.textContent, "Loading model-b...");
  release();
  await pending;
  await tick();
  assert.equal(btn.textContent, before);
});

const RAM_409 = (peers = []) => [409, {
  detail: { status: "confirm_required", model: "model-b", reason: "ram_short",
            peers, detail: "ram text" },
}];

function withPeerOffers(inner, offers) {
  return async (url, opts = {}) => {
    if (String(url).includes("/peer-offer")) {
      offers.push(String(url));
      return reply([200, { available: false, peer: null }]);
    }
    return inner(url, opts);
  };
}

test("start: a ram_short confirm is answered with ram_ok and never force", { timeout: 5000 }, async () => {
  const calls = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(calls, {
    create: [RAM_409(), [200, { id: "s1", cwd: "/tmp/project", model: "model-b", notes: [] }]],
  }) });
  const asked = [];
  win.confirmDangerAsync = async (title, message) => { asked.push(message); return true; };
  win.document.getElementById("setup-cwd").value = "/tmp/project";

  await win.startCoderSession({ model: "model-b" });
  await tick();

  assert.deepEqual([...asked], ["ram text"]);
  assert.equal(calls.length, 2);
  assert.equal(calls[1].body.ram_ok, true);
  assert.equal(calls[1].body.force, undefined);
});

test("start: a ram_short confirm with a peer offers the peer's copy first", { timeout: 5000 }, async () => {
  const calls = [];
  const offers = [];
  const { window: win } = loadAppWithPages({ fetchImpl: withPeerOffers(makeFetch(calls, {
    create: [RAM_409(["'model-b' (port 8642)"]),
             [200, { id: "s1", cwd: "/tmp/project", model: "model-b", notes: [] }]],
  }), offers) });
  win.confirmDangerAsync = async () => true;
  win.document.getElementById("setup-cwd").value = "/tmp/project";

  await win.startCoderSession({ model: "model-b" });
  await tick();

  assert.equal(offers.length, 1);
  assert.match(offers[0], /\/v1\/models\/model-b\/peer-offer$/);
});

test("start: a ram_short confirm without a peer does not look for one", { timeout: 5000 }, async () => {
  const calls = [];
  const offers = [];
  const { window: win } = loadAppWithPages({ fetchImpl: withPeerOffers(makeFetch(calls, {
    create: [RAM_409(), [200, { id: "s1", cwd: "/tmp/project", model: "model-b", notes: [] }]],
  }), offers) });
  win.confirmDangerAsync = async () => true;
  win.document.getElementById("setup-cwd").value = "/tmp/project";

  await win.startCoderSession({ model: "model-b" });
  await tick();

  assert.deepEqual(offers, []);
});

test("start: a ram_short the server repeats after ram_ok is a failed start", { timeout: 5000 }, async () => {
  const calls = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(calls, {
    create: [RAM_409(), RAM_409()],
  }) });
  win.confirmDangerAsync = async () => true;
  win.document.getElementById("setup-cwd").value = "/tmp/project";

  await win.startCoderSession({ model: "model-b" });
  await tick();

  assert.equal(calls.length, 2, "asked once, then stopped");
  assert.match(win.document.getElementById("toast").textContent,
    /Failed to start session: ram text/);
});

test("start: a second question after the RAM answer is asked and both answers are sent",
  { timeout: 5000 }, async () => {
    const calls = [];
    const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(calls, {
      create: [RAM_409(), CONFIRM_409,
               [200, { id: "s1", cwd: "/tmp/project", model: "model-b", notes: [] }]],
    }) });
    win.confirmDangerAsync = async () => true;
    win.document.getElementById("setup-cwd").value = "/tmp/project";

    await win.startCoderSession({ model: "model-b" });
    await tick();

    assert.equal(calls.length, 3);
    assert.equal(calls[2].body.ram_ok, true);
    assert.equal(calls[2].body.force, true);
  });

test("model switch: a ram_short confirm is answered with ram_ok", { timeout: 5000 }, async () => {
  const calls = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(calls, {
    model: [RAM_409(), [200, { id: "s1", model: "model-b" }]],
  }) });
  win.confirmDangerAsync = async () => true;

  const updated = await win.postSessionModel("s1", "model-b");

  assert.deepEqual(calls.map((c) => c.body),
    [{ model: "model-b", pin: true }, { model: "model-b", pin: true, ram_ok: true }]);
  assert.equal(updated.model, "model-b");
});

const RAM_PEER_409 = [409, {
  detail: { status: "confirm_required", model: "model-b", reason: "ram_short",
            peers: ["'model-b' (port 8642)"], detail: "ram text" },
}];

test("start: a ram_short with another instance's copy routes to it without asking or sending an answer",
  { timeout: 5000 }, async () => {
    const calls = [];
    const base = makeFetch(calls, {
      create: [RAM_PEER_409, [200, { id: "s1", cwd: "/tmp/project", model: "model-b", notes: [] }]],
    });
    const fetchImpl = async (url, opts = {}) => {
      const u = String(url);
      const json = (obj) => ({ ok: true, status: 200, json: async () => obj, text: async () => "" });
      if (u === "/v1/models/model-b/peer-offer") {
        return json({ available: true, peer: { instance_id: "peer-1", host: "127.0.0.1", port: 8642,
          scheme: "http", model: "model-b", root_dir: "D:/work/other", requires_key: false } });
      }
      if (u === "/v1/models/model-b/peer-route") {
        calls.push({ url: u, body: JSON.parse(opts.body) });
        return json({ status: "routed", model: "model-b" });
      }
      return base(url, opts);
    };
    const { window: win } = loadAppWithPages({ fetchImpl });
    win.confirmDangerAsync = async () => assert.fail("no dialog once the peer's copy is used");
    win.document.getElementById("setup-cwd").value = "/tmp/project";

    const pending = win.startCoderSession({ model: "model-b" });
    await new Promise((r) => setTimeout(r, 200));
    const use = [...win.document.querySelectorAll("#modal button")].find((b) => b.textContent === "Use it");
    assert.ok(use, "the offer has a Use it button");
    use.click();
    await pending;
    await tick();

    const posts = calls.filter((c) => c.url === "/api/coder/sessions");
    assert.equal(posts.length, 2);
    assert.equal(posts[1].body.ram_ok, undefined, "the retry sends no RAM answer");
    assert.equal(posts[1].body.force, undefined, "the retry does not force");
    assert.ok(calls.some((c) => c.url === "/v1/models/model-b/peer-route"), "the route was accepted");
  });

test("start: RAM answered yes and the next question declined posts nothing more",
  { timeout: 5000 }, async () => {
    const calls = [];
    const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(calls, {
      create: [RAM_409(), CONFIRM_409],
    }) });
    const answers = [true, false];
    win.confirmDangerAsync = async () => answers.shift();
    win.document.getElementById("setup-cwd").value = "/tmp/project";

    await win.startCoderSession({ model: "model-b" });
    await tick();

    assert.equal(calls.length, 2, "no third post");
    assert.equal(calls[1].body.ram_ok, true);
    assert.equal(answers.length, 0, "both questions were asked");
    assert.doesNotMatch(win.document.getElementById("toast").textContent, /Failed to start session/);
  });

test("start: a declined ram_short question posts nothing more", { timeout: 5000 }, async () => {
  const calls = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(calls, { create: [RAM_409()] }) });
  win.confirmDangerAsync = async () => false;
  win.document.getElementById("setup-cwd").value = "/tmp/project";

  await win.startCoderSession({ model: "model-b" });
  await tick();

  assert.equal(calls.length, 1);
  assert.doesNotMatch(win.document.getElementById("toast").textContent, /Failed to start session/);
});
