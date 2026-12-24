// SPDX-License-Identifier: AGPL-3.0-or-later
// Tests for the PWA service worker (localm/plugins/gui/static/sw.js).
//
// sw.js is a classic service-worker script using the `self`, `caches` and
// `fetch` globals, not an ES module. It runs in a sandboxed VM context with
// mocked globals; the event handlers it registers are captured and driven with
// fake events to assert its routing decisions.

import { test } from "node:test";
import assert from "node:assert/strict";
import vm from "node:vm";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const HERE = dirname(fileURLToPath(import.meta.url));
const SW_SRC = readFileSync(
  join(HERE, "..", "localm", "plugins", "gui", "static", "sw.js"), "utf8");

// Run sw.js in a sandbox with mocked SW globals and return the handlers it
// registers via self.addEventListener(...). Only the top-level const
// definitions and the addEventListener calls run here; the install, activate
// and fetch bodies run only when dispatched.
function loadSW() {
  const handlers = {};
  const self = {
    location: { origin: "https://localhost:8642" },
    addEventListener: (type, fn) => { handlers[type] = fn; },
    skipWaiting: () => {},
    clients: { claim: () => {} },
  };
  const caches = {
    open: async () => ({ put: () => {}, add: () => {}, addAll: () => {} }),
    match: async () => undefined,
    keys: async () => [],
    delete: async () => {},
  };
  const sandbox = {
    self, caches, URL, Promise, console,
    fetch: async () => ({ ok: true, clone: () => ({}) }),
  };
  vm.runInNewContext(SW_SRC, sandbox, { filename: "sw.js" });
  return handlers;
}

// Drive the fetch handler with a fake GET event for `path` and report whether
// the SW took over the response (called respondWith) or passed it through to the
// network (returned without responding).
function swHandles(handlers, path, mode = "no-cors") {
  let handled = false;
  handlers.fetch({
    request: { method: "GET", url: "https://localhost:8642" + path, mode },
    respondWith: () => { handled = true; },
  });
  return handled;
}

test("the service worker never intercepts /localm-ca.crt (J2)", () => {
  const h = loadSW();
  assert.equal(swHandles(h, "/localm-ca.crt"), false,
    "the CA cert must pass through to the network, not be SW-handled");
  assert.equal(swHandles(h, "/localm-ca.crt", "navigate"), false,
    "even a navigate-mode cert request must not fall back to cached index.html");
});

test("the service worker still bypasses API traffic and handles shell assets", () => {
  const h = loadSW();
  assert.equal(swHandles(h, "/api/models"), false, "/api is always live (bypassed)");
  assert.equal(swHandles(h, "/v1/models"), false, "/v1 is always live (bypassed)");
  assert.equal(swHandles(h, "/plugins/jobs/jobs.js"), false, "/plugins is live (bypassed)");
  assert.equal(swHandles(h, "/app.js"), true, "shell assets are SW-handled (cache-first)");
});

test("the service worker never intercepts the server-state endpoints", () => {
  // /whoami, /health and /debug/* are server state, not shell assets. They sit
  // outside the /api and /v1 prefixes, so without an explicit bypass they fall
  // into the cache-first branch: cached on the first ok response, then served
  // from Cache Storage forever, never reaching the server again.
  //
  // fetch(..., {cache: "no-store"}) does NOT prevent this. That option governs
  // the HTTP cache; Cache Storage is a separate store the SW consults itself.
  //
  // /whoami is the load-bearing one. It carries instance_id, which the reconnect
  // overlay polls to notice a RESTARTED server (pages/models.js). Served from a
  // frozen cache entry the id can never change, so the reconnect never completes.
  const h = loadSW();
  assert.equal(swHandles(h, "/whoami"), false,
    "/whoami must stay live: a cached instance_id breaks reconnect detection");
  assert.equal(swHandles(h, "/health"), false, "/health must stay live");
  assert.equal(swHandles(h, "/debug/stacks"), false, "/debug/* must stay live");
  assert.equal(swHandles(h, "/openapi.json"), false,
    "the list of API calls must stay live: it changes with the enabled plugins");
  assert.equal(swHandles(h, "/docs/swagger-ui.js"), false, "/docs/* comes from the server");

  // The bypass must not have swallowed the shell. These are the near-miss
  // prefixes: a path that merely STARTS with a bypassed word is still an asset.
  assert.equal(swHandles(h, "/app/helpers.js"), true, "shell assets still cached");
  assert.equal(swHandles(h, "/healthy-icon.png"), true,
    "a static asset whose name merely starts with a bypassed word stays cached");
  assert.equal(swHandles(h, "/whoami-widget.js"), true,
    "the bypass matches whole path segments, not prefixes");
});

// Load the SW with a caches mock that reports `existingKeys` and records every
// caches.delete() call, so we can drive the activate handler and assert WHICH
// caches it purges.
function loadSWWithCaches(existingKeys) {
  const deleted = [];
  const handlers = {};
  const self = {
    location: { origin: "https://localhost:8642" },
    addEventListener: (type, fn) => { handlers[type] = fn; },
    skipWaiting: () => {},
    clients: { claim: () => {} },
  };
  const caches = {
    open: async () => ({ put: () => {}, add: () => {}, addAll: () => {} }),
    match: async () => undefined,
    keys: async () => existingKeys.slice(),
    delete: async (k) => { deleted.push(k); return true; },
  };
  vm.runInNewContext(SW_SRC, {
    self, caches, URL, Promise, console,
    fetch: async () => ({ ok: true, clone: () => ({}) }),
  }, { filename: "sw.js" });
  return { handlers, deleted };
}

test("navigations are network-first (the shell is never served stale from cache when online)", async () => {
  // Auth correctness depends on this: a navigation must reach the server so the
  // loopback session auto-seed / one-time-token handoff runs and the fresh shell
  // (with the current CSRF derivation) is delivered - never a cached logged-in/out
  // shell. The cached index.html is only a fallback when the network fails.
  const handlers = {};
  let networkHit = false;
  const self = {
    location: { origin: "https://localhost:8642" },
    addEventListener: (t, f) => { handlers[t] = f; },
    skipWaiting: () => {}, clients: { claim: () => {} },
  };
  const caches = {
    open: async () => ({ put: () => {}, add: () => {}, addAll: () => {} }),
    match: async () => ({ cached: true }),   // a cache entry EXISTS...
    keys: async () => [], delete: async () => {},
  };
  const netResp = { ok: true, network: true, clone: () => ({}) };
  vm.runInNewContext(SW_SRC, {
    self, caches, URL, Promise, console,
    fetch: async () => { networkHit = true; return netResp; },
  }, { filename: "sw.js" });

  let responded;
  handlers.fetch({
    request: { method: "GET", url: "https://localhost:8642/", mode: "navigate" },
    respondWith: (p) => { responded = p; },
  });
  const res = await responded;
  assert.equal(networkHit, true, "a navigation must hit the network first");
  assert.equal(res.network, true, "...and return the live response, not the cached shell");
});

test("index.html ships the pre-SW /?localm_reset=1 kill switch inside <head>", () => {
  const html = readFileSync(
    join(HERE, "..", "localm", "plugins", "gui", "static", "index.html"), "utf8");
  const guardIdx = html.indexOf("localm_reset=1");
  assert.ok(guardIdx !== -1, "the kill-switch guard must be present");
  // It must live in <head> so it runs before the deferred app modules (which a
  // wedged SW could serve stale) - the one recovery path a bad SW cannot break.
  assert.ok(guardIdx < html.indexOf("</head>"), "the kill switch must be in <head>");
  assert.ok(guardIdx < html.indexOf('src="/app/main.js"'),
    "the kill switch must precede the app module entry");
});

test("activate purges only OLD shell caches, never the transformers model cache (REC-KOKORO-RELOAD)", async () => {
  // CACHE in the source is a placeholder the GUI server replaces with a
  // content digest on every /sw.js request; read it from the source so this
  // test tracks whatever placeholder shape check_hygiene enforces.
  const m = SW_SRC.match(/const CACHE = "([^"]+)"/);
  assert.ok(m, "sw.js must define a CACHE constant");
  const current = m[1];

  const { handlers, deleted } = loadSWWithCaches(
    ["localm-shell-v1", "localm-shell-vOLD", current, "transformers-cache"]);

  // Drive the activate handler and wait for its waitUntil() work to finish.
  let work;
  await handlers.activate({ waitUntil: (p) => { work = p; } });
  await work;

  assert.ok(!deleted.includes("transformers-cache"),
    "the Kokoro/transformers model cache must survive a shell-version bump");
  assert.ok(!deleted.includes(current),
    "the current shell cache must not be deleted");
  assert.deepEqual(deleted.sort(), ["localm-shell-v1", "localm-shell-vOLD"].sort(),
    "only stale localm-shell-* caches are purged");
});
