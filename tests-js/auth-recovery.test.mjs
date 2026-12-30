// SPDX-License-Identifier: AGPL-3.0-or-later

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, runScript } from "./harness.mjs";

// Polls until fn() is true. The timeout is a failure bound, not a delay: every
// wait below sits on a chain of awaited fetch stubs that resolve at once.
const settle = (ms = 0) => new Promise((r) => setTimeout(r, ms));
async function waitFor(fn, timeout = 15000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) { if (fn()) return true; await settle(15); }
  return false;
}
// The load-time bootAuthProbe() has reached its verdict: lockUI / unlockUI /
// onServerUnreachable each set window.__localmLocked, and the open-mode
// stale-shell path sets the localm.shellReset marker instead.
async function bootSettled(window) {
  assert.ok(await waitFor(() => window.__localmLocked !== undefined
    || window.sessionStorage.getItem("localm.shellReset") === "1"),
    "the load-time bootAuthProbe() never reached a verdict");
}
// The one-shot latch onShellTokenRejected() flips synchronously on entry, so
// whether the fetch wrapper routed a 403 into the recovery is readable the
// moment the awaited fetch returns.
function recoveryStarted(window) {
  runScript(window, "window.__recoveryStarted = _shellRecoveryStarted;");
  return window.__recoveryStarted;
}
const keyless401 = () => Promise.resolve({
  ok: false, status: 401, json: async () => ({}), text: async () => "",
});
const allOk = () => Promise.resolve({
  ok: true, status: 200, json: async () => ({ models: [], active: "" }), text: async () => "",
});
const down = () => Promise.reject(new Error("ECONNREFUSED"));

// Best-effort: jsdom's location.reload cannot always be redefined.
function stubReload(window) {
  try { Object.defineProperty(window.location, "reload", { configurable: true, value: () => {} }); }
  catch { /* jsdom no-op nav */ }
}
function stubSWAndCaches(window) {
  const unregistered = [];
  const deleted = [];
  Object.defineProperty(window.navigator, "serviceWorker", {
    configurable: true,
    value: { getRegistrations: async () => [{ unregister: async () => { unregistered.push(1); return true; } }] },
  });
  Object.defineProperty(window, "caches", {
    configurable: true,
    value: { keys: async () => ["localm-shell-v10"], delete: async (k) => { deleted.push(k); return true; } },
  });
  return { unregistered, deleted };
}

test("AUTH-1b: a successful login that still boots 401 self-heals (SW reset + reload, once)", async () => {
  const { window } = loadApp({ fetchImpl: keyless401 });
  await bootSettled(window);   // load-time probe: 401, no marker -> gate shown, NO reset
  stubReload(window);
  const { unregistered, deleted } = stubSWAndCaches(window);
  window.sessionStorage.setItem("localm.loginOk", "1");   // a prior login succeeded

  const ok1 = await window.bootAuthProbe();
  assert.equal(ok1, false, "still locked (it reloads to recover)");
  assert.equal(unregistered.length, 1, "the stale service worker was unregistered");
  assert.deepEqual(deleted, ["localm-shell-v10"], "its caches were dropped");
  assert.equal(window.sessionStorage.getItem("localm.swReset"), "1", "the one-shot guard is set");
  assert.equal(window.sessionStorage.getItem("localm.loginOk"), null, "the login marker was consumed");

  // A second wedged probe, guard already set, just shows the gate.
  const ok2 = await window.bootAuthProbe();
  assert.equal(ok2, false);
  assert.equal(unregistered.length, 1, "no second reset (guarded - cannot loop)");
  assert.notEqual(window.document.getElementById("key-gate").style.display, "none", "the gate is shown");
});

test("AUTH-1b: a 401 with NO prior login just shows the gate (no SW nuke)", async () => {
  const { window } = loadApp({ fetchImpl: keyless401 });
  await bootSettled(window);
  stubReload(window);
  const { unregistered, deleted } = stubSWAndCaches(window);
  // no loginOk marker
  const ok = await window.bootAuthProbe();
  assert.equal(ok, false);
  assert.equal(unregistered.length, 0, "an ordinary keyless 401 never resets the SW");
  assert.equal(deleted.length, 0);
  assert.notEqual(window.document.getElementById("key-gate").style.display, "none", "the key gate is shown");
});

test("AUTH-1b: an UNREACHABLE server shows the reconnect overlay, not the key gate", async () => {
  const { window } = loadApp({ fetchImpl: down });
  await bootSettled(window);
  const ov = window.document.getElementById("reconnect-overlay");
  assert.ok(ov, "a reconnect overlay is created");
  assert.notEqual(ov.style.display, "none", "and shown");
  assert.equal(window.document.getElementById("key-gate").style.display, "none",
    "the key gate is NOT shown for a server-down state (so the key is not re-entered in a loop)");
  assert.equal(window.document.getElementById("app").style.display, "none", "no app behind it");
  assert.equal(window.__localmLocked, true, "locked");
});

test("AUTH-1b: submitting the gate with a good key marks the login (so the reload can self-heal)", async () => {
  const fetchImpl = async (url) => (String(url).includes("/api/session") ? allOk() : keyless401());
  const { window } = loadApp({ fetchImpl });
  stubReload(window);
  await bootSettled(window);
  window.document.getElementById("key-gate-input").value = "good-key";
  window.document.getElementById("key-gate-submit").click();
  assert.ok(await waitFor(() => window.sessionStorage.getItem("localm.loginOk") === "1"),
    "a successful login is marked so a still-401 reload self-heals instead of looping");
});

// --- the open-mode shell token --------------------------------------------
const SHELL = "SHELL-TOKEN-FROM-THE-OLD-PROCESS";
const forbidden = () => Promise.resolve({
  ok: false, status: 403,
  json: async () => ({ detail: "Open-mode management requires the localm GUI shell" }),
  text: async () => "",
});

test("RESTART: an open-mode boot whose shell token is STALE (403) never unlocks " +
     "the shell, and attempts the recovery", async () => {
  const { window } = loadApp({ fetchImpl: forbidden, shellToken: SHELL });
  await bootSettled(window);
  // The load-time probe already ran; assert on what it left behind.
  assert.notEqual(window.__localmLocked, false,
    "a 403 must never reach unlockUI() - that is what presented a dead shell as a live one");
  assert.equal(window.sessionStorage.getItem("localm.shellReset"), "1",
    "the stale-shell recovery ran (drop the SW + caches, reload for a fresh token)");
});

test("RESTART: a 403 that SURVIVES the one-shot recovery says so instead of " +
     "reloading again or unlocking", async () => {
  const { window } = loadApp({ fetchImpl: forbidden, shellToken: SHELL });
  await bootSettled(window);
  // The guard is already set; re-arm the in-page latch so the probe runs again.
  runScript(window, "_shellRecoveryStarted = false;");
  const { unregistered } = stubSWAndCaches(window);
  const ok = await window.bootAuthProbe();
  assert.equal(ok, false, "still not authed");
  assert.equal(unregistered.length, 0, "no second SW reset - the recovery cannot loop");
  const ov = window.document.getElementById("shell-stale-overlay");
  assert.ok(ov, "an explanatory overlay is created");
  assert.notEqual(ov.style.display, "none",
    "and shown - the failure is stated, not swallowed into a silently dead shell");
});

// The server marks a 403 that rejected the shell token with this header.
const REJECTED = { get: (n) => (String(n).toLowerCase() === "x-localm-shell-rejected" ? "1" : null) };
const NO_HEADERS = { get: () => null };
const okBody = { ok: true, status: 200, json: async () => ({ models: [], active: "" }), text: async () => "" };
const rejectedToken = { ok: false, status: 403, headers: REJECTED, json: async () => ({}), text: async () => "" };
const policyRefusal = (detail) => ({
  ok: false, status: 403, headers: NO_HEADERS, json: async () => ({ detail }), text: async () => "",
});

test("RESTART: a shell-token 403 on an ORDINARY call (the real restart case: the " +
     "page booted fine, then the server re-execed) triggers the recovery", async () => {
  // Boot healthy in open mode.
  let status = 200;
  const fetchImpl = async () => (status === 200 ? okBody : rejectedToken);
  const { window } = loadApp({ fetchImpl, shellToken: SHELL });
  await bootSettled(window);
  assert.equal(window.__localmLocked, false, "premise: this boot unlocked normally");

  stubReload(window);
  const { unregistered, deleted } = stubSWAndCaches(window);
  status = 403;                       // the server re-execed; the token is stale
  await window.fetch("/api/stats", { headers: window.authHeaders() });
  assert.equal(recoveryStarted(window), true,
    "the fetch wrapper routed the ordinary-route 403 into the shell recovery");
  assert.ok(await waitFor(() => deleted.length > 0),
    "the recovery dropped the SW caches (its last step before the reload)");

  assert.equal(unregistered.length, 1,
    "the fetch wrapper recognised a rejected shell token and recovered - without " +
    "this the app just keeps 403ing with no signal");
  assert.deepEqual(deleted, ["localm-shell-v10"],
    "the SW caches go too: sw.js falls a navigation back to its PRECACHED index.html, " +
    "which carries whatever token was live when the worker installed");
});

test("RESTART: a 403 from /api/image-proxy is the route saying the feature is OFF, " +
     "so it must NOT trigger the shell recovery", async () => {
  // The test above is this one's control: the SAME 403, the SAME shell token, on
  // an ordinary route, DOES recover. Only the path differs.
  //
  // /api/image-proxy answers 403 whenever "Show remote images in replies" is off,
  // which is the shipped default, and helpers.js sends it with authHeaders(). So
  // in open mode a model reply carrying `![](https://host/x.png)` produced a 403
  // on a shell-token request, the wrapper read that as a rejected credential, and
  // the page unregistered its service worker, dropped its caches and reloaded -
  // mid-reply. Measured in a real browser: proxy OFF reloaded the page every
  // time, proxy ON never did, same page and same image URL.
  let status = 200;
  const fetchImpl = async (url) => (status === 200 ? okBody
    : String(url).startsWith("/api/image-proxy") ? policyRefusal("") : rejectedToken);
  const { window } = loadApp({ fetchImpl, shellToken: SHELL });
  await bootSettled(window);
  assert.equal(window.__localmLocked, false, "premise: this boot unlocked normally");

  stubReload(window);
  const { unregistered, deleted } = stubSWAndCaches(window);
  status = 403;
  await window.fetch(
    "/api/image-proxy?url=" + encodeURIComponent("https://example.invalid/a.png"),
    { headers: window.authHeaders() });

  assert.equal(recoveryStarted(window), false,
    "the fetch wrapper must not route the image proxy's own 403 into the shell recovery");
  assert.equal(unregistered.length, 0,
    "the service worker must survive: the credential was fine, the feature is off");
  assert.deepEqual(deleted, [], "and its caches with it");
  assert.equal(window.sessionStorage.getItem("localm.shellReset"), null,
    "the one-shot recovery guard was never armed");

  // Positive control, same window: a later REAL stale-token 403 on an ordinary
  // route still gets its single recovery, and the harness observes it.
  await window.fetch("/api/stats", { headers: window.authHeaders() });
  assert.equal(recoveryStarted(window), true,
    "positive control: an ordinary-route 403 in this same window IS routed into the recovery");
  assert.ok(await waitFor(() => deleted.length > 0),
    "positive control: the recovery's cache drop is observable from this harness");
  assert.equal(unregistered.length, 1, "exactly the control's recovery ran, not an earlier one");
  assert.equal(window.sessionStorage.getItem("localm.shellReset"), "1");
});

test("RESTART: a 403 from /api/discover/search is the route's own net_mode=off " +
     "answer, so it must NOT trigger the shell recovery either", async () => {
  // Same shape as the image-proxy case above: net_mode=off makes
  // discover.py's _ensure_online refuse, and _discover_status maps that
  // specific refusal to 403 - a real, expected outcome of a model search, not
  // a rejected credential. Reproduces a live browser bug: searching while
  // net_mode=off reloaded the whole app to the Chat tab mid-search, discarding
  // the query and any results already on screen.
  let status = 200;
  const NETOFF = "Network access is off. Turn it on, or allow model downloads while network access is off, in Settings > Server & network.";
  const fetchImpl = async (url) => (status === 200 ? okBody
    : String(url).startsWith("/api/discover/") ? policyRefusal(NETOFF) : rejectedToken);
  const { window } = loadApp({ fetchImpl, shellToken: SHELL });
  await bootSettled(window);
  assert.equal(window.__localmLocked, false, "premise: this boot unlocked normally");

  stubReload(window);
  const { unregistered, deleted } = stubSWAndCaches(window);
  status = 403;
  await window.fetch(
    "/api/discover/search?q=smollm&formats=gguf&types=llm",
    { headers: window.authHeaders() });

  assert.equal(recoveryStarted(window), false,
    "the fetch wrapper must not route the search route's own 403 into the shell recovery");
  assert.equal(unregistered.length, 0,
    "the service worker must survive: the credential was fine, net_mode said no");
  assert.deepEqual(deleted, [], "and its caches with it");
  assert.equal(window.sessionStorage.getItem("localm.shellReset"), null,
    "the one-shot recovery guard was never armed");

  // Positive control, same window: a later REAL stale-token 403 on an ordinary
  // route still gets its single recovery, and the harness observes it.
  await window.fetch("/api/stats", { headers: window.authHeaders() });
  assert.equal(recoveryStarted(window), true,
    "positive control: an ordinary-route 403 in this same window IS routed into the recovery");
  assert.ok(await waitFor(() => deleted.length > 0),
    "positive control: the recovery's cache drop is observable from this harness");
  assert.equal(unregistered.length, 1, "exactly the control's recovery ran, not an earlier one");
  assert.equal(window.sessionStorage.getItem("localm.shellReset"), "1");
});

test("RESTART: a network-policy 403 from ANY route (here /api/web/retrieve, not on " +
     "any list) leaves the page alone; a header-marked rejection on the same route " +
     "still recovers", async () => {
  let mode = "ok";
  const fetchImpl = async () => (mode === "ok" ? okBody
    : mode === "policy" ? policyRefusal("Network access is off.") : rejectedToken);
  const { window } = loadApp({ fetchImpl, shellToken: SHELL });
  await bootSettled(window);
  assert.equal(window.__localmLocked, false, "premise: this boot unlocked normally");

  stubReload(window);
  const { unregistered, deleted } = stubSWAndCaches(window);
  mode = "policy";
  await window.fetch("/api/web/retrieve", { method: "POST", headers: window.authHeaders() });
  assert.equal(recoveryStarted(window), false, "a policy refusal is not a rejected credential");
  assert.equal(unregistered.length, 0);
  assert.deepEqual(deleted, []);
  assert.equal(window.sessionStorage.getItem("localm.shellReset"), null);

  mode = "rejected";
  await window.fetch("/api/web/retrieve", { method: "POST", headers: window.authHeaders() });
  assert.equal(recoveryStarted(window), true, "the same route with a rejected token recovers");
  assert.ok(await waitFor(() => deleted.length > 0));
  assert.equal(unregistered.length, 1);
});

test("RESTART: a 403 with NO shell token is NOT swept into the shell recovery", async () => {
  const { window } = loadApp({ fetchImpl: forbidden });   // no shellToken
  await bootSettled(window);
  assert.equal(window.__localmLocked, false,
    "the probe reached its ordinary verdict on the 403 instead of the recovery branch");
  assert.equal(recoveryStarted(window), false,
    "no shell token means this is some other 403, not a stale open-mode shell");
  assert.equal(window.sessionStorage.getItem("localm.shellReset"), null);
});

test("RESTART: sentShellToken tells the two credential modes apart - it is what " +
     "keeps this recovery off every other kind of 403", async () => {
  const { window } = loadApp({ fetchImpl: allOk, shellToken: SHELL });
  await bootSettled(window);

  window.__LOCALM_CSRF__ = "";                       // open mode
  assert.equal(window.sentShellToken(window.authHeaders()), true,
    "an open-mode request carries the shell bearer, so a 403 on it IS the stale-token case");

  window.__LOCALM_CSRF__ = "a-session-token";         // session mode
  assert.equal(window.sentShellToken(window.authHeaders()), false,
    "a session request sends X-CSRF-Token and no bearer - never route it here");

  assert.equal(window.sentShellToken({ Authorization: "Bearer somebody-elses-token" }), false,
    "matching the VALUE, not just the presence of a bearer, keeps this off a " +
    "hand-built Authorization header that has nothing to do with the shell token");
  assert.equal(window.sentShellToken(null), false, "no headers at all is not a shell request");
});

// Replaces setInterval so the reconnect poll can be stepped by hand, and counts
// clearInterval calls as reload decisions: the poll clears its own interval only
// on the line immediately before it reloads.
function armPoll(window) {
  const state = { reloadDecisions: 0, poll: null, down: false };
  window.setInterval = (fn) => { state.poll = fn; return 42; };
  window.clearInterval = () => { state.reloadDecisions += 1; };
  return state;
}

test("RESTART: the reconnect poll does not reload until it has seen the server " +
     "actually go DOWN, when the caller never observed a down", async () => {
  const state = { down: false };
  const fetchImpl = async () => {
    if (state.down) throw new Error("ECONNREFUSED");
    return { ok: true, status: 200, json: async () => ({ models: [] }), text: async () => "" };
  };
  const { window } = loadApp({ fetchImpl, shellToken: SHELL });
  await bootSettled(window);
  const p = armPoll(window);

  window.onServerUnreachable();          // the restart path: no down observed yet
  assert.ok(p.poll, "a reconnect poll was armed");
  await p.poll();
  assert.equal(p.reloadDecisions, 0,
    "the first answer may still be the OLD process mid-unload - do not reload into it");

  state.down = true;                     // the re-exec: the server goes away
  await p.poll();
  assert.equal(p.reloadDecisions, 0, "still down - keep waiting");

  state.down = false;                    // the NEW process answers
  await p.poll();
  assert.equal(p.reloadDecisions, 1,
    "a down-then-up transition proves this is a new process - now reload for a fresh token");
});

test("RESTART: the wait for a down is BOUNDED - a re-exec faster than one poll " +
     "must not strand the user on the overlay forever", async () => {
  const { window } = loadApp({ fetchImpl: allOk, shellToken: SHELL });
  await bootSettled(window);
  const p = armPoll(window);
  window.onServerUnreachable();
  await p.poll();
  await p.poll();
  assert.equal(p.reloadDecisions, 0, "still holding out for a down");
  await p.poll();
  assert.equal(p.reloadDecisions, 1,
    "bounded: after 3 straight answers it reloads regardless, which is the " +
    "pre-existing behaviour - and if that lands on the doomed process, the " +
    "shell-token recovery picks it up");
});

test("RESTART: a caller that DID observe the server down still reloads on the " +
     "first answer (no added latency for a plain outage)", async () => {
  const { window } = loadApp({ fetchImpl: allOk, shellToken: SHELL });
  await bootSettled(window);
  const p = armPoll(window);

  window.onServerUnreachable({ sawDown: true });   // bootAuthProbe's path
  await p.poll();
  assert.equal(p.reloadDecisions, 1,
    "a confirmed outage reloads as soon as the server answers - the extra wait " +
    "applies only to the restart path, which has not seen a down yet");
});

test("RESTART: with a priorInstanceId, the poll waits for a DIFFERENT " +
     "instance_id rather than reloading after a bounded count of \"still " +
     "reachable\" answers - the old process keeps answering /whoami with its " +
     "own id throughout its unload-and-wait sequence, well past that bound", async () => {
  const state = { instanceId: "old-proc" };
  const fetchImpl = async (url) => {
    if (String(url) === "/whoami") {
      return { ok: true, status: 200, json: async () => ({ instance_id: state.instanceId }),
        text: async () => "" };
    }
    return { ok: true, status: 200, json: async () => ({ models: [] }), text: async () => "" };
  };
  const { window } = loadApp({ fetchImpl, shellToken: SHELL });
  await bootSettled(window);
  const p = armPoll(window);

  window.onServerUnreachable({ priorInstanceId: "old-proc" });
  assert.ok(p.poll, "a reconnect poll was armed");

  for (let i = 0; i < 6; i++) {
    await p.poll();
    assert.equal(p.reloadDecisions, 0,
      `poll ${i + 1}: still the OLD process's instance_id - must not reload into it`);
  }

  state.instanceId = "new-proc";   // the re-exec'd process is up
  await p.poll();
  assert.equal(p.reloadDecisions, 1,
    "a DIFFERENT instance_id proves this is the new process - reload now");
});

test("RESTART: with a priorInstanceId, a /whoami answer with no instance_id " +
     "field falls back to the bounded up-poll count", async () => {
  const fetchImpl = async (url) => {
    if (String(url) === "/whoami") {
      return { ok: true, status: 200, json: async () => ({}), text: async () => "" };
    }
    return { ok: true, status: 200, json: async () => ({ models: [] }), text: async () => "" };
  };
  const { window } = loadApp({ fetchImpl, shellToken: SHELL });
  await bootSettled(window);
  const p = armPoll(window);

  window.onServerUnreachable({ priorInstanceId: "old-proc" });
  await p.poll();
  await p.poll();
  assert.equal(p.reloadDecisions, 0, "still within the fallback bound");
  await p.poll();
  assert.equal(p.reloadDecisions, 1,
    "no instance_id to compare against - falls back to the bounded-count heuristic");
});

test("AUTH-1b: a 200 boot clears the recovery markers and reveals the app", async () => {
  const { window } = loadApp({ fetchImpl: allOk });
  await bootSettled(window);
  window.sessionStorage.setItem("localm.loginOk", "1");
  window.sessionStorage.setItem("localm.swReset", "1");
  const ok = await window.bootAuthProbe();
  assert.equal(ok, true, "authed");
  assert.equal(window.sessionStorage.getItem("localm.loginOk"), null, "markers cleared on success");
  assert.equal(window.sessionStorage.getItem("localm.swReset"), null);
  assert.equal(window.document.getElementById("app").style.display, "", "app revealed");
  assert.equal(window.document.getElementById("key-gate").style.display, "none", "gate hidden");
});

test("RESTART: after 2 minutes without any answer the overlay says so, and an answer " +
     "takes it back", async () => {
  const state = { down: false };
  const fetchImpl = async (url) => {
    if (state.down) throw new TypeError("failed to fetch");
    if (String(url) === "/whoami") {
      return { ok: true, status: 200, json: async () => ({ instance_id: "old-proc" }), text: async () => "" };
    }
    return { ok: true, status: 200, json: async () => ({ models: [] }), text: async () => "" };
  };
  const { window } = loadApp({ fetchImpl, shellToken: SHELL });
  await bootSettled(window);
  const p = armPoll(window);
  let now = 1000;
  window.Date.now = () => now;
  window.onServerUnreachable({ priorInstanceId: "old-proc" });
  const said = () => window.document.querySelector("#reconnect-overlay .reconnect-note").textContent;

  state.down = true;
  await p.poll();
  now += 119000;
  await p.poll();
  assert.equal(said(), "", "under 2 minutes: nothing more is said");
  assert.equal(window.document.querySelector("#reconnect-overlay .reconnect-msg:not(.reconnect-note)").hidden,
    false, "under 2 minutes the headline says that nothing answers");
  now += 2000;
  await p.poll();
  assert.match(said(), /2 minutes/);
  const top = window.document.querySelector("#reconnect-overlay .reconnect-msg:not(.reconnect-note)");
  assert.equal(top.hidden, true, "the 2-minute sentence stands alone");
  assert.ok(window.document.querySelector("#reconnect-overlay .reconnect-note")
    .compareDocumentPosition(window.document.querySelector("#reconnect-overlay .reconnect-reset"))
    & window.Node.DOCUMENT_POSITION_FOLLOWING, "the text stands above the button");

  const headline = window.document.querySelector("#reconnect-overlay .reconnect-msg:not(.reconnect-note)");
  state.down = false;
  await p.poll();
  assert.match(said(), /getting ready to restart/, "the old server answers again");
  assert.equal(headline.hidden, true, "it answers: nothing says that it does not");
});

test("RESTART: while the server says why the new one has not started, the overlay says it",
     async () => {
  const state = { waiting: "No such file or directory", instanceId: "old-proc", down: false };
  const fetchImpl = async (url) => {
    if (String(url) === "/whoami") {
      if (state.down) throw new TypeError("fetch failed");
      return { ok: true, status: 200, text: async () => "",
        json: async () => ({ instance_id: state.instanceId, restart_waiting: state.waiting }) };
    }
    return { ok: true, status: 200, json: async () => ({ models: [] }), text: async () => "" };
  };
  const { window } = loadApp({ fetchImpl, shellToken: SHELL });
  await bootSettled(window);
  const p = armPoll(window);
  window.onServerUnreachable({ priorInstanceId: "old-proc" });
  const said = () => window.document.querySelector("#reconnect-overlay .reconnect-note").textContent;

  await p.poll();
  assert.match(said(), /No such file or directory/);
  assert.equal(p.reloadDecisions, 0);

  state.down = true;
  await p.poll();
  assert.equal(said(), "");                       // it no longer says that it is trying
  state.down = false;
  await p.poll();
  assert.match(said(), /No such file or directory/);

  state.waiting = undefined;
  await p.poll();
  assert.match(said(), /getting ready to restart/);
  state.instanceId = "new-proc";
  await p.poll();
  assert.equal(p.reloadDecisions, 1);
});

test("RESTART: a 503 that says the start is waiting opens the overlay by itself", async () => {
  const waiting = { restart_waiting: "No such file or directory" };
  const fetchImpl = async (url) => {
    const said = String(url) === "/whoami" ? { instance_id: "old-proc", ...waiting }
      : String(url).startsWith("/api/blocked") ? waiting : { models: [] };
    const status = String(url).startsWith("/api/blocked") ? 503 : 200;
    const answer = { ok: status === 200, status, json: async () => said, text: async () => "" };
    return { ...answer, clone: () => answer };
  };
  const { window } = loadApp({ fetchImpl, shellToken: SHELL });
  await bootSettled(window);
  const p = armPoll(window);
  const overlay = () => window.document.querySelector("#reconnect-overlay");
  assert.equal(overlay(), null);

  await window.fetch("/api/blocked");
  await new Promise((resolve) => setTimeout(resolve, 20));

  assert.notEqual(overlay(), null);
  await p.poll();
  assert.match(overlay().textContent, /No such file or directory/);
});

/** A booted page whose /whoami is answered by *answer()*, and its overlay's note. */
async function waiting(answer, seen) {
  const booted = { done: false };
  const fetchImpl = async (url, init) => {
    if (booted.done && String(url) === "/whoami") {
      seen?.(init);
      return answer();
    }
    return { ok: true, status: 200, json: async () => ({ instance_id: "old-proc", models: [] }),
      text: async () => "" };
  };
  const { window } = loadApp({ fetchImpl, shellToken: SHELL });
  await bootSettled(window);
  booted.done = true;
  const p = armPoll(window);
  const said = () => window.document.querySelector("#reconnect-overlay .reconnect-note").textContent;
  return { window, p, said };
}

test("RESTART: an address that now leads elsewhere is said, with a Reload button", async () => {
  const { window, p, said } = await waiting(() => ({ ok: false, status: 0, type: "opaqueredirect" }));
  window.onServerUnreachable({ priorInstanceId: "old-proc" });
  await p.poll();
  await p.poll();

  assert.match(said(), /now redirects/);
  assert.equal(window.document.querySelectorAll("#reconnect-overlay .reconnect-reload").length, 1);
  assert.equal(p.reloadDecisions, 0);
});

test("RESTART: the probe asks past the cache, and the Reload button goes with the redirect", async () => {
  let redirecting = true;
  const asked = [];
  const answer = () => (redirecting ? { ok: false, status: 0, type: "opaqueredirect" }
    : { ok: false, status: 404 });
  const { window, p, said } = await waiting(answer, (init) => asked.push(init && init.cache));
  window.onServerUnreachable({ priorInstanceId: "old-proc" });
  await p.poll();
  redirecting = false;
  await p.poll();

  assert.deepEqual(asked, ["no-store", "no-store"]);
  assert.match(said(), /Another program is answering/);
  assert.equal(window.document.querySelectorAll("#reconnect-overlay .reconnect-reload").length, 0);
});

test("RESTART: another program at the address is not taken for LocaLM", async () => {
  for (const options of [{ priorInstanceId: "old-proc" }, undefined]) {
    const { window, p, said } = await waiting(() => ({ ok: false, status: 404 }));
    window.onServerUnreachable(options);
    for (let i = 0; i < 4; i += 1) await p.poll();
    assert.match(said(), /Another program is answering/);
    assert.equal(p.reloadDecisions, 0);
  }
});

test("RESTART: a proxy's 502 and a refusal are not another program", async () => {
  for (const status of [502, 400, 403]) {
    const { window, p, said } = await waiting(() => ({ ok: false, status }));
    window.onServerUnreachable({ priorInstanceId: "old-proc" });
    await p.poll();

    assert.equal(said(), "", `status ${status}`);
  }
});

test("RESTART: the 2 minutes count only while nothing answers", async () => {
  let other = false;
  const { window, p, said } = await waiting(() => {
    if (other) return { ok: false, status: 404 };
    throw new TypeError("failed to fetch");
  });
  let now = 1000;
  window.Date.now = () => now;
  window.onServerUnreachable({ priorInstanceId: "old-proc" });
  await p.poll();
  other = true;
  now += 130000;
  await p.poll();
  other = false;
  now += 1000;
  await p.poll();

  assert.doesNotMatch(said(), /2 minutes/);
});

test("RESTART: what is known arrives also when the overlay is already up", async () => {
  const { window, said } = await waiting(() => { throw new TypeError("failed to fetch"); });
  window.onServerUnreachable({ sawDown: true });
  window.onServerUnreachable({ priorInstanceId: "old-proc", wait: { work: "repair", address: null } });

  assert.match(said(), /is repairing itself/);
});

test("RESTART: the overlay says what is known beforehand, also while nothing answers", async () => {
  const { window, p, said } = await waiting(() => { throw new TypeError("failed to fetch"); });
  window.onServerUnreachable({ priorInstanceId: "old-proc",
    wait: { work: "update", address: { scheme: "https", host: null, local_only: false } } });

  assert.match(said(), /update is being installed/);
  assert.match(said(), /After that, LocaLM is available at https:\/\//);
  assert.equal(said().split("\n").length, 2, "a line each");
  await p.poll();
  assert.match(said(), /update is being installed/);
});

test("RESTART: a restart that ends network access says where LocaLM is then", async () => {
  const { window, said } = await waiting(() => ({ ok: false, status: 502 }));
  window.onServerUnreachable({ priorInstanceId: "old-proc",
    wait: { work: null, address: { scheme: "http", host: "127.0.0.1", local_only: true } } });

  assert.match(said(), /only available on the computer it runs on: http:\/\/127\.0\.0\.1/);
});

// ---- the line that says nothing answers -------------------------------------

const unreachableLine = (window) =>
  window.document.querySelector("#reconnect-overlay .reconnect-msg:not(.reconnect-note)");
/** A booted page from then on reached by no request, and its overlay's note. */
async function nothingAnswers() {
  const booted = { done: false };
  const fetchImpl = async () => {
    if (booted.done) throw new TypeError("failed to fetch");
    return { ok: true, status: 200, json: async () => ({ models: [] }), text: async () => "" };
  };
  const { window } = loadApp({ fetchImpl, shellToken: SHELL });
  await bootSettled(window);
  booted.done = true;
  const p = armPoll(window);
  const said = () => window.document.querySelector("#reconnect-overlay .reconnect-note").textContent;
  return { window, p, said };
}

test("RESTART: during an update only its sentence stands while nothing answers", async () => {
  const { window, p, said } = await nothingAnswers();
  window.onRestartStep({ type: "restart", step: "update", instance_id: undefined });
  assert.equal(unreachableLine(window).hidden, true, "also before the first poll");
  await p.poll();

  assert.equal(unreachableLine(window).hidden, true);
  assert.match(said(), /installing an update/);
});

test("RESTART: with named work only its sentence stands while nothing answers", async () => {
  for (const work of ["update", "repair", "card"]) {
    const { window, p, said } = await nothingAnswers();
    window.onServerUnreachable({ wait: { work, address: null } });
    assert.equal(unreachableLine(window).hidden, true, `${work}: before the first poll`);
    await p.poll();

    assert.equal(unreachableLine(window).hidden, true, work);
    assert.notEqual(said(), "", work);
  }
});

test("RESTART: the line does not show up while a poll is still asking", async () => {
  const seen = [];
  const booted = { done: false };
  let window;
  const fetchImpl = async (url) => {
    if (booted.done) {
      if (String(url) !== "/whoami") seen.push(unreachableLine(window).hidden);
      throw new TypeError("failed to fetch");
    }
    return { ok: true, status: 200, json: async () => ({ models: [] }), text: async () => "" };
  };
  ({ window } = loadApp({ fetchImpl, shellToken: SHELL }));
  await bootSettled(window);
  const p = armPoll(window);
  booted.done = true;
  window.onServerUnreachable({ wait: { work: "repair", address: null } });
  await p.poll();

  assert.deepEqual(seen, [true]);
});

test("RESTART: work that becomes known later takes the line away at once", async () => {
  const { window, p } = await nothingAnswers();
  window.onServerUnreachable({ sawDown: true });
  await p.poll();
  assert.equal(unreachableLine(window).hidden, false);
  window.onServerUnreachable({ wait: { work: "repair", address: null } });

  assert.equal(unreachableLine(window).hidden, true);
});

test("RESTART: with nothing known about the work the line stays", async () => {
  const address = { scheme: "http", host: "127.0.0.1", local_only: true };
  for (const options of [{ sawDown: true }, { wait: { work: null, address } }]) {
    const { window, p } = await nothingAnswers();
    window.onServerUnreachable(options);
    assert.equal(unreachableLine(window).hidden, false);
    await p.poll();

    assert.equal(unreachableLine(window).hidden, false);
    assert.equal(resetButton(window).hidden, false, "the key button stays too");
  }
});

test("RESTART: no key button with named work, and it is back after 2 minutes of silence", async () => {
  const { window, p } = await nothingAnswers();
  let now = 1000;
  window.Date.now = () => now;
  window.onServerUnreachable({ wait: { work: "repair", address: null } });
  assert.equal(resetButton(window).hidden, true, "before the first poll");
  await p.poll();
  assert.equal(resetButton(window).hidden, true);
  now += 130000;
  await p.poll();

  assert.equal(resetButton(window).hidden, false);
});

// ---- a restart this page only heard of ------------------------------------

async function heard() {
  const state = { who: { instance_id: "old-proc" }, down: false };
  const setup = await waiting(() => {
    if (state.down) throw new TypeError("failed to fetch");
    return { ok: true, status: 200, json: async () => ({ ...state.who }) };
  });
  const { window } = setup;
  const shown = () => window.document.querySelector("#reconnect-overlay").style.display !== "none";
  const frame = (step) => window.onRestartStep(
    { type: "restart", step, instance_id: "old-proc" });
  const poll = async () => { await setup.p.poll(); await settle(30); };
  return { ...setup, state, shown, frame, poll };
}

test("RESTART: a tab that only heard of a restart says the step and comes back as it was", async () => {
  const { window, said, state, shown, frame, poll } = await heard();
  frame("unloading");
  assert.ok(shown());
  assert.match(said(), /stopping what is running and unloading the models/);
  state.who = { instance_id: "new-proc", version: "1.0.0" };
  await poll();

  assert.ok(!shown(), "the page is shown again, not reloaded");
  assert.equal(window.__localmLocked, false);
});

test("RESTART: a listening tab comes back without a reload when another version answers too", async () => {
  const { window, state, shown, frame, poll } = await heard();
  window.document.querySelector("#chat-input").value = "half a sentence";
  frame("update");
  state.who = { instance_id: "new-proc", version: "1.0.1" };
  await poll();

  assert.ok(!shown());
  assert.equal(window.document.querySelector("#chat-input").value, "half a sentence");
});

test("RESTART: the tab that asked reloads although a step frame came first", async () => {
  const { window, state, shown, frame, poll } = await heard();
  frame("unloading");
  window.onServerUnreachable({ priorInstanceId: "old-proc", wait: undefined });
  state.who = { instance_id: "new-proc", version: "1.0.0" };
  await poll();

  assert.ok(shown());
});

test("RESTART: a tab that asked takes no step frame before its own overlay is up", async () => {
  const { window, said, frame } = await heard();
  window.__localmAskedRestart = true;
  frame("unloading");
  assert.equal(window.document.querySelector("#reconnect-overlay"), null);

  window.onServerUnreachable({ priorInstanceId: "old-proc", wait: null });
  frame("repair");
  assert.match(said(), /is repairing itself now/);
});

test("RESTART: each step is said while the old server answers", async () => {
  const { said, state, frame, poll } = await heard();
  frame("unloading");
  for (const [step, words] of [["card", /for another graphics card/],
    ["repair", /repairing itself now/], ["parts", /new versions of its components/],
    ["rollback", /putting the previous version back/], ["restart", /is restarting now/],
    ["update", /installing an update/], ["something-new", /is getting ready to restart/]]) {
    state.who = { instance_id: "old-proc", restart_step: step };
    await poll();
    assert.match(said(), words, step);
  }
});

test("RESTART: a restart the server gives up brings a listening tab back", async () => {
  const { shown, frame, poll } = await heard();
  frame("unloading");
  await poll();
  await poll();
  assert.ok(shown(), "one or two answers without a step are not enough");
  await poll();

  assert.ok(!shown());
});

test("RESTART: a refused start keeps a listening tab waiting and says the reason", async () => {
  const { said, state, shown, frame, poll } = await heard();
  frame("unloading");
  state.who = { instance_id: "old-proc", restart_waiting: "No such file or directory" };
  for (let i = 0; i < 4; i++) await poll();

  assert.ok(shown());
  assert.match(said(), /No such file or directory/);
});

test("RESTART: a stop is said, stays said, and the tab comes back when LocaLM runs again", async () => {
  const { window, said, state, shown, frame, poll } = await heard();
  let now = 1000;
  window.Date.now = () => now;
  frame("stopping");
  assert.match(said(), /is being shut down/);
  state.down = true;
  await poll();
  assert.equal(unreachableLine(window).hidden, true, "only the stop is said");
  now += 130000;
  await poll();
  assert.match(said(), /is being shut down/);
  assert.doesNotMatch(said(), /2 minutes/);
  state.down = false;
  state.who = { instance_id: "new-proc", version: "1.0.0" };
  await poll();

  assert.ok(!shown());
});

test("RESTART: an update is still said while nothing answers", async () => {
  const { said, state, frame, poll } = await heard();
  frame("update");
  state.down = true;
  await poll();

  assert.match(said(), /installing an update/);
});

test("RESTART: the step stands for the known work, not beside it", async () => {
  const { window, said, frame } = await heard();
  window.onServerUnreachable({ priorInstanceId: "old-proc",
    wait: { work: "card", address: { scheme: "https", host: null, local_only: false } } });
  frame("card");

  assert.equal(said().split("\n").length, 2, said());
  assert.match(said(), /for another graphics card/);
  assert.match(said(), /After that, LocaLM is available at/);
});

test("RESTART: a restart frame of the live channel opens the overlay", async () => {
  const { window, said } = await heard();
  runScript(window, '_applyLiveFrame({ type: "restart", step: "parts", instance_id: "old-proc" });');

  assert.match(said(), /new versions of its components/);
});

test("RESTART: work that a step carried out is not said as still to come", async () => {
  const { window, said, state, frame, poll } = await heard();
  window.onServerUnreachable({ priorInstanceId: "old-proc", wait: { work: "repair", address: null } });
  frame("repair");
  state.who = { instance_id: "old-proc", restart_step: "restart" };
  await poll();
  assert.equal(said(), "LocaLM is restarting now.");
  state.down = true;
  await poll();

  assert.doesNotMatch(said(), /repairing/);
});

test("RESTART: work not carried out yet stays said beside the last word", async () => {
  const { window, said, frame } = await heard();
  window.onServerUnreachable({ priorInstanceId: "old-proc", wait: { work: "repair", address: null } });
  frame("restart");

  assert.match(said(), /is restarting now\.\n.*is repairing itself/);
});

test("RESTART: the update's last word stands for the update work, not beside it", async () => {
  const { window, said, frame } = await heard();
  window.onServerUnreachable({ priorInstanceId: "old-proc", wait: { work: "update", address: null } });
  frame("update");

  assert.equal(said(), "LocaLM is restarting and installing an update. This can take a few minutes.");
});

const resetButton = (window) =>
  window.document.querySelector("#reconnect-overlay .reconnect-reset:not(.reconnect-reload)");

test("RESTART: no key button while a step is said, and it is back after 2 minutes of silence", async () => {
  const { window, state, frame, poll } = await heard();
  let now = 1000;
  window.Date.now = () => now;
  frame("unloading");
  assert.equal(resetButton(window).hidden, true);
  state.down = true;
  await poll();
  assert.equal(resetButton(window).hidden, true, "silence right after a step");
  now += 130000;
  await poll();

  assert.equal(resetButton(window).hidden, false);
});

test("RESTART: after a stop the key button stays away", async () => {
  const { window, state, frame, poll } = await heard();
  let now = 1000;
  window.Date.now = () => now;
  frame("stopping");
  assert.equal(resetButton(window).hidden, true);
  state.down = true;
  await poll();
  now += 130000;
  await poll();

  assert.equal(resetButton(window).hidden, true);
});

test("RESTART: the key button is there when no step is known", async () => {
  const { window, state, frame, poll } = await heard();
  frame("unloading");
  state.who = { instance_id: "old-proc", restart_waiting: "No such file or directory" };
  await poll();

  assert.equal(resetButton(window).hidden, false);
});
