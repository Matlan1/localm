// SPDX-License-Identifier: AGPL-3.0-or-later
// /v1/config reports a stable per-data-directory instance_id. The GUI compares
// it against the id last confirmed for this origin
// (localStorage["localm.instanceId"]) and discards every instance-scoped cached
// key on a mismatch, or when no id has ever been confirmed, before rendering,
// merging, or uploading any of it.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, runScript } from "./harness.mjs";

const drain = async (n = 12) => {
  for (let i = 0; i < n; i++) await new Promise((r) => setTimeout(r, 0));
};

// Polls until fn() is true. The timeout is a failure bound, not a delay: the
// waits below sit on the pushConversation debounce (600 ms) and on boot chains.
const settle = (ms = 0) => new Promise((r) => setTimeout(r, ms));
async function waitFor(fn, timeout = 15000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) { if (fn()) return true; await settle(15); }
  return false;
}

// A conversation that exists only to prove the harness observes a debounced
// PUT: pushing it after the boot has settled arms a timer BEHIND any timer the
// boot could have armed, so its PUT arriving proves an earlier boot push would
// have arrived too.
const CONTROL_CONV = JSON.stringify({
  id: "control-push", title: "control", updated_at: 1, pinned: false,
  folder: null, branches: [], messages: [{ role: "user", content: "ping" }],
});
async function pushControlConversation(window, putCalls) {
  runScript(window, `pushConversation(${CONTROL_CONV});`);
  assert.ok(await waitFor(() => putCalls.some((u) => u.endsWith("/control-push"))),
    "positive control: a pushConversation() armed after boot must reach the " +
    "fetch stub as a PUT, or this window cannot observe uploads at all");
}

// A cached conversation with a real title and message content.
const FOREIGN_CONV = {
  id: "foreign-1", title: "Someone else's private chat", updated_at: 999,
  pinned: false, folder: null, branches: [],
  messages: [{ role: "user", content: "my secret plan" },
             { role: "assistant", content: "here is the reply" }],
};

// configStatus and configThrows select the /v1/config outcome. They are kept
// separate: a non-ok answer reaches refreshCtxLimit through the `if (r.ok)`
// branch, a rejected fetch through the `catch`.
function makeFetch({ instanceId, putCalls, indexConversations = [],
                    configStatus = 200, configThrows = false } = {}) {
  return async (url, opts) => {
    const u = String(url);
    if (u === "/v1/config") {
      if (configThrows) throw new TypeError("Failed to fetch");
      if (configStatus !== 200) {
        return { ok: false, status: configStatus, text: async () => "",
                 json: async () => ({}) };
      }
      return { ok: true, status: 200, text: async () => "", json: async () => (
        { effective_mode: "log", n_ctx_max: 16384, instance_id: instanceId }) };
    }
    if (u.startsWith("/api/conversations?")) {
      return { ok: true, status: 200, text: async () => "", json: async () => (
        { enabled: true, total: indexConversations.length,
          conversations: indexConversations }) };
    }
    if (opts && opts.method === "PUT" && u.startsWith("/api/conversations/")) {
      if (putCalls) putCalls.push(u);
      return { ok: true, status: 200, text: async () => "", json: async () => ({}) };
    }
    return { ok: true, status: 200, text: async () => "", json: async () => (
      { models: [], active: "", conversations: [], plugins: [] }) };
  };
}

test("AUD-INSTANCEID: a brand-new pairing (no cached instance id) never renders " +
     "or uploads a foreign cached conversation", async () => {
  const putCalls = [];
  const { window } = loadApp({
    fetchImpl: makeFetch({ instanceId: "backend-new", putCalls }),
    // A prior backend populated this origin's cache; no localm.instanceId is
    // cached yet.
    seedLocalStorage: { "localm.conversations": JSON.stringify([FOREIGN_CONV]) },
  });
  runScript(window, "window.chatState = chat;");
  await drain();

  assert.equal(window.chatState.conversations.length, 0,
    "the foreign conversation must never enter the in-memory list");
  const listText = window.document.getElementById("conv-list").textContent;
  assert.ok(!listText.includes("Someone else's private chat"),
    "the foreign conversation title must never be painted to the sidebar");
  assert.equal(putCalls.length, 0,
    "the foreign conversation must never be uploaded to the new backend's store");
  // The wipe removes the key outright; a later saveConversations() from the
  // now-empty chat.conversations may re-write it as "[]".
  const persisted = JSON.parse(window.localStorage.getItem("localm.conversations") || "[]");
  assert.deepEqual(persisted, [],
    "the stale cache is wiped on disk too, not merely ignored in memory");
  assert.equal(window.localStorage.getItem("localm.instanceId"), "backend-new",
    "the confirmed backend id is now cached for the next restart");
});

test("AUD-INSTANCEID: a mismatched instance id (a DIFFERENT backend now behind " +
     "this origin) discards the old cache and never uploads it", async () => {
  const putCalls = [];
  const { window } = loadApp({
    fetchImpl: makeFetch({ instanceId: "backend-b", putCalls }),
    seedLocalStorage: {
      "localm.instanceId": "backend-a",   // a PREVIOUSLY confirmed, different backend
      "localm.conversations": JSON.stringify([FOREIGN_CONV]),
    },
  });
  runScript(window, "window.chatState = chat;");
  await drain();

  assert.equal(window.chatState.conversations.length, 0,
    "the other backend's conversation is discarded once the mismatch is confirmed");
  assert.equal(putCalls.length, 0, "never re-uploaded to the new backend");
  assert.equal(window.localStorage.getItem("localm.instanceId"), "backend-b");
  const persisted = JSON.parse(window.localStorage.getItem("localm.conversations") || "[]");
  assert.deepEqual(persisted, []);
});

test("AUD-INSTANCEID: a CONFIRMED same-instance restart still renders and " +
     "syncs a not-yet-uploaded local-only chat (legitimate offline-sync case)", async () => {
  const putCalls = [];
  const { window } = loadApp({
    fetchImpl: makeFetch({ instanceId: "backend-same", putCalls }),
    seedLocalStorage: {
      "localm.instanceId": "backend-same",   // already confirmed for THIS backend
      "localm.conversations": JSON.stringify([{
        id: "local-only-1", title: "Not yet synced", updated_at: 1, pinned: false,
        folder: null, branches: [], messages: [{ role: "user", content: "hi" }],
      }]),
    },
  });
  runScript(window, "window.chatState = chat;");
  await drain();

  assert.equal(window.chatState.conversations.length, 1,
    "a legitimate offline-composed chat is kept for the SAME confirmed instance");
  const listText = window.document.getElementById("conv-list").textContent;
  assert.ok(listText.includes("Not yet synced"));

  // pushConversation debounces 600 ms: wait for the PUT, not the clock.
  assert.ok(await waitFor(() => putCalls.some((u) => u.includes("local-only-1"))),
    "a confirmed same-instance restart still syncs the not-yet-uploaded chat " +
    "back to ITS OWN server (the legitimate use case must survive the fix)");
});

test("AUD-INSTANCEID: privacy mode clears the in-memory list and repaints, " +
     "not just the on-disk cache", async () => {
  const { window } = loadApp({
    fetchImpl: makeFetch({ instanceId: "backend-x" }),
    seedLocalStorage: {
      "localm.instanceId": "backend-x",
      "localm.conversations": JSON.stringify([FOREIGN_CONV]),
    },
  });
  // Override /v1/config to report privacy mode for THIS test.
  runScript(window, `
    window.fetch = async (url) => {
      const u = String(url);
      if (u === "/v1/config") {
        return { ok: true, status: 200, text: async () => "",
          json: async () => ({ effective_mode: "privacy", n_ctx_max: 16384,
                                instance_id: "backend-x" }) };
      }
      return { ok: true, status: 200, text: async () => "",
        json: async () => ({ models: [], active: "", conversations: [], plugins: [] }) };
    };
    window.chatState = chat;
    refreshCtxLimit();
  `);
  await drain();

  assert.equal(window.chatState.privacy, true);
  assert.equal(window.chatState.conversations.length, 0,
    "the in-memory list must be cleared too, not just the localStorage key");
  const listText = window.document.getElementById("conv-list").textContent;
  assert.ok(!listText.includes("Someone else's private chat"),
    "the sidebar must be repainted, not left showing the stale list");
  assert.equal(window.localStorage.getItem("localm.conversations"), null);
});

test("AUD-INSTANCEID: a mismatch also clears the Coder tab's stale " +
     "\"Project directory\" input, not just localStorage", async () => {
  // init.js seeds $("setup-cwd").value from localm.coderCwd synchronously at
  // boot whenever any instance id was previously cached.
  const { window } = loadApp({
    fetchImpl: makeFetch({ instanceId: "backend-b" }),
    seedLocalStorage: {
      "localm.instanceId": "backend-a",
      "localm.coderCwd": "D:\\example\\other-install\\project",
    },
  });
  await drain();
  assert.equal(window.document.getElementById("setup-cwd").value, "",
    "the foreign coderCwd path must not remain in the Coder tab's input " +
    "after the instance-id mismatch is confirmed");
});

test("GUI-LIVE-WIPE: a SECOND refreshCtxLimit() call in privacy mode (the 30s " +
     "poll, init.js) must not wipe a conversation the poll itself did not start " +
     "- it should only ever wipe stale content the FIRST time privacy mode is " +
     "confirmed for this page load", async () => {
  const { window } = loadApp({
    fetchImpl: makeFetch({ instanceId: "backend-x" }),
  });
  runScript(window, `
    window.fetch = async (url) => {
      const u = String(url);
      if (u === "/v1/config") {
        return { ok: true, status: 200, text: async () => "",
          json: async () => ({ effective_mode: "privacy", n_ctx_max: 16384,
                                instance_id: "backend-x" }) };
      }
      return { ok: true, status: 200, text: async () => "",
        json: async () => ({ models: [], active: "", conversations: [], plugins: [] }) };
    };
    window.chatState = chat;
    refreshCtxLimit();
  `);
  await drain();
  assert.equal(window.chatState.privacy, true);
  assert.equal(window.chatState.conversations.length, 0,
    "sanity check: the first call still wipes stale content as before");

  // A live conversation in this same tab. renderConvList() is called here
  // because the real send path renders from runCompletion(), not
  // refreshCtxLimit().
  runScript(window, `
    chat.conversations.push({
      id: "live-1", title: "Say the word BANANA", updated_at: 1000,
      pinned: false, folder: null, branches: [],
      messages: [{ role: "user", content: "Say the word BANANA and nothing else." },
                 { role: "assistant", content: "Banana" }],
    });
    chat.activeId = "live-1";
    renderConvList();
  `);
  assert.equal(window.chatState.conversations.length, 1);

  // The 30s poll (init.js: setInterval(refreshCtxLimit, 30000)) fires again,
  // still in privacy mode.
  runScript(window, "refreshCtxLimit();");
  await drain();

  assert.equal(window.chatState.conversations.length, 1,
    "a second privacy-mode confirmation must NOT wipe the tab's own live " +
    "conversation - only the first confirmation may reset stale content");
  assert.equal(window.chatState.activeId, "live-1");
  const listText = window.document.getElementById("conv-list").textContent;
  assert.ok(listText.includes("Say the word BANANA"),
    "the live conversation must still be rendered in the sidebar after the " +
    "second poll tick");
});

test("GUI-LIVE-WIPE: leaving privacy mode re-arms the wipe latch, so a LATER " +
     "return to privacy mode wipes newly-accumulated non-privacy leftovers " +
     "again (AUD-PRIV-2)", async () => {
  const { window } = loadApp({
    fetchImpl: makeFetch({ instanceId: "backend-x" }),
  });

  // 1) First privacy-mode confirmation: wipes and arms the latch.
  runScript(window, `
    window.__mode = "privacy";
    window.fetch = async (url) => {
      const u = String(url);
      if (u === "/v1/config") {
        return { ok: true, status: 200, text: async () => "",
          json: async () => ({ effective_mode: window.__mode, n_ctx_max: 16384,
                                instance_id: "backend-x" }) };
      }
      return { ok: true, status: 200, text: async () => "",
        json: async () => ({ models: [], active: "", conversations: [], plugins: [] }) };
    };
    window.chatState = chat;
    refreshCtxLimit();
  `);
  await drain();
  assert.equal(window.chatState.privacy, true);
  assert.equal(window.chatState.conversations.length, 0);

  // 2) The server restarts out of privacy mode (log/full) and the tab
  // accumulates a new conversation.
  runScript(window, `window.__mode = "log"; refreshCtxLimit();`);
  await drain();
  assert.equal(window.chatState.privacy, false,
    "sanity check: the tab now sees non-privacy mode");

  runScript(window, `
    chat.conversations.push({
      id: "leftover-1", title: "Non-privacy leftover", updated_at: 1000,
      pinned: false, folder: null, branches: [],
      messages: [{ role: "user", content: "hi" }, { role: "assistant", content: "hello" }],
    });
    chat.activeId = "leftover-1";
    renderConvList();
  `);
  assert.equal(window.chatState.conversations.length, 1);

  // 3) The server restarts back into privacy mode.
  runScript(window, `window.__mode = "privacy"; refreshCtxLimit();`);
  await drain();

  assert.equal(window.chatState.privacy, true);
  assert.equal(window.chatState.conversations.length, 0,
    "the second privacy-mode confirmation must wipe the non-privacy leftover, " +
    "not leave it painted in the sidebar for the rest of the tab's life");
  const listText2 = window.document.getElementById("conv-list").textContent;
  assert.ok(!listText2.includes("Non-privacy leftover"),
    "the sidebar must be repainted clean on the second privacy confirmation too");
});

// Answers /v1/config with window.__mode and records every PUT to the
// conversation store in window.__puts.
const MODE_SWITCH_FETCH = `
  window.__puts = [];
  window.fetch = async (url, opts) => {
    const u = String(url);
    if (u === "/v1/config") {
      return { ok: true, status: 200, text: async () => "",
        json: async () => ({ effective_mode: window.__mode, n_ctx_max: 16384,
                              instance_id: "backend-x" }) };
    }
    if (u.startsWith("/api/conversations/") && opts && opts.method === "PUT") {
      window.__puts.push(u);
    }
    if (u.startsWith("/api/conversations")) {
      return { ok: true, status: 200, text: async () => "",
        json: async () => ({ enabled: window.__mode !== "privacy", conversations: [] }) };
    }
    return { ok: true, status: 200, text: async () => "",
      json: async () => ({ models: [], active: "", conversations: [], plugins: [] }) };
  };
  window.chatState = chat;
`;

test("a Settings switch out of privacy mode while the page is open keeps the " +
     "conversation on screen in this tab only, unsaved, and drops the privacy hint",
     async () => {
  const { window } = loadApp({ fetchImpl: makeFetch({ instanceId: "backend-x" }) });
  runScript(window, `window.__mode = "privacy";` + MODE_SWITCH_FETCH + `refreshCtxLimit();`);
  await drain();
  assert.equal(window.chatState.privacy, true);
  assert.ok(window.document.getElementById("privacy-hint"),
    "precondition: privacy mode shows its hint");

  runScript(window, `
    chat.conversations.push({
      id: "typed-in-privacy", title: "Typed in privacy", updated_at: 1000,
      pinned: false, folder: null, branches: [],
      messages: [{ role: "user", content: "keep me" }, { role: "assistant", content: "ok" }],
    });
    chat.activeId = "typed-in-privacy";
    saveConversations();
  `);
  assert.equal(window.localStorage.getItem("localm.conversations"), null,
    "precondition: nothing is stored while in privacy mode");

  runScript(window, `window.__mode = "full"; refreshCtxLimit();`);
  await drain();

  assert.equal(window.chatState.privacy, false);
  assert.equal(window.document.getElementById("privacy-hint"), null,
    "the privacy hint must go once the server reports a non-privacy mode");
  runScript(window, `window.__held = chat.conversations.find((c) => c.title === "Typed in privacy");`);
  assert.ok(window.__held, "the conversation typed under privacy mode stays on screen");
  assert.equal(window.__held.tabOnly, true);
  assert.ok(window.document.querySelector(".conv-item.conv-tab-only"),
    "its sidebar row says it is kept in this tab only");

  // It is continued after the switch: still never written.
  runScript(window, `
    window.__held.messages.push({ role: "user", content: "keep me too" });
    saveConversations(window.__held);
  `);
  // A conversation started after the switch is saved, which also proves this
  // window observes the store's PUTs.
  runScript(window, `
    chat.conversations.unshift({ id: "after-switch", title: "After", updated_at: 2000,
      pinned: false, folder: null, branches: [],
      messages: [{ role: "user", content: "save me" }] });
    saveConversations(chat.conversations[0]);
  `);
  assert.ok(await waitFor(() => window.__puts.some((u) => u.endsWith("/after-switch"))),
    "positive control: a conversation started after the switch reaches the store");
  const stored = window.localStorage.getItem("localm.conversations") || "";
  assert.ok(stored.includes("save me"));
  assert.ok(!stored.includes("keep me"),
    "a conversation held under privacy mode is not written to this browser");
  assert.equal(window.__puts.length, 1, `only the new conversation is stored: ${window.__puts}`);
});

test("a Settings switch into privacy mode while the page is open stops pushing " +
     "to the server store and drops the history-saved hint", async () => {
  const { window } = loadApp({ fetchImpl: makeFetch({ instanceId: "backend-x" }) });
  runScript(window, `window.__mode = "full";` + MODE_SWITCH_FETCH +
            `refreshCtxLimit().then(initServerConversations);`);
  await drain();
  assert.equal(window.chatState.persist, true, "precondition: the store is in use");
  assert.ok(window.document.getElementById("persist-hint"),
    "precondition: full mode shows the history-saved hint");
  runScript(window, `
    pushConversation({ id: "before-switch", title: "x", updated_at: 1, pinned: false,
      folder: null, branches: [], messages: [{ role: "user", content: "hi" }] });
  `);
  assert.ok(await waitFor(() => window.__puts.some((u) => u.endsWith("/before-switch"))),
    "positive control: a push before the switch reaches the store");

  runScript(window, `window.__mode = "privacy"; refreshCtxLimit();`);
  await drain();

  assert.equal(window.chatState.privacy, true);
  assert.equal(window.chatState.persist, false);
  assert.equal(window.document.getElementById("persist-hint"), null);
  runScript(window, `
    pushConversation({ id: "after-switch", title: "x", updated_at: 1, pinned: false,
      folder: null, branches: [], messages: [{ role: "user", content: "secret" }] });
  `);
  await settle(700);
  assert.equal(window.__puts.filter((u) => u.endsWith("/after-switch")).length, 0,
    "nothing typed after the switch into privacy mode may reach the store");
});

test("a conversation save still waiting when the mode switches into privacy " +
     "is not sent", async () => {
  const { window } = loadApp({ fetchImpl: makeFetch({ instanceId: "backend-x" }) });
  runScript(window, `window.__mode = "full";` + MODE_SWITCH_FETCH +
            `refreshCtxLimit().then(initServerConversations);`);
  await drain();
  assert.equal(window.chatState.persist, true, "precondition: the store is in use");
  runScript(window, `
    pushConversation({ id: "queued", title: "x", updated_at: 1, pinned: false,
      folder: null, branches: [], messages: [{ role: "user", content: "secret" }] });
    window.__mode = "privacy";
    refreshCtxLimit();
  `);
  await drain();
  assert.equal(window.chatState.persist, false, "precondition: privacy took effect first");
  await settle(700);
  assert.equal(window.__puts.filter((u) => u.endsWith("/queued")).length, 0,
    "a save queued before the switch must not reach the store after it");
});

test("reconcileInstanceId: a matching id returns \"confirmed\" (nothing wiped)", () => {
  const { window } = loadApp();
  window.localStorage.setItem("localm.instanceId", "same-id");
  window.localStorage.setItem("localm.conversations", JSON.stringify([FOREIGN_CONV]));
  const state = window.reconcileInstanceId("same-id");
  assert.equal(state, "confirmed");
  assert.ok(window.localStorage.getItem("localm.conversations"),
    "cache is left untouched on a confirmed match");
});

test("reconcileInstanceId: a missing server id returns \"unknown\" (older " +
     "server, no information to act on)", () => {
  const { window } = loadApp();
  window.localStorage.setItem("localm.conversations", JSON.stringify([FOREIGN_CONV]));
  const state = window.reconcileInstanceId(undefined);
  assert.equal(state, "unknown");
  assert.ok(window.localStorage.getItem("localm.conversations"),
    "nothing is wiped without a server id to compare against");
});

test("reconcileInstanceId: a mismatch returns \"mismatched\", wipes every " +
     "instance-scoped key and re-caches the new id", () => {
  const { window } = loadApp();
  window.localStorage.setItem("localm.instanceId", "old");
  runScript(window, "window.__keys = INSTANCE_SCOPED_KEYS;");
  for (const key of window.__keys) window.localStorage.setItem(key, "x");
  const state = window.reconcileInstanceId("new");
  assert.equal(state, "mismatched");
  for (const key of window.__keys) {
    assert.equal(window.localStorage.getItem(key), null, `${key} must be wiped on a mismatch`);
  }
  assert.equal(window.localStorage.getItem("localm.instanceId"), "new");
});

test("instanceCacheTrusted: false with no cached id, true once one is cached", () => {
  const { window } = loadApp();
  assert.equal(window.instanceCacheTrusted(), false);
  window.localStorage.setItem("localm.instanceId", "abc");
  assert.equal(window.instanceCacheTrusted(), true);
});

test("AUD-INSTANCEID: the startup overlay stays up until refreshCtxLimit's " +
     "instance-id check resolves, even when refreshModels resolves FIRST " +
     "(closes the flash-of-stale-content race, not just the no-cache case)", async () => {
  // This origin already confirmed pairing with a different backend
  // ("backend-a"), so instanceCacheTrusted() is true at boot and the cached
  // conversation list is painted into the DOM synchronously behind the opaque
  // startup overlay.
  let resolveConfig;
  const configGate = new Promise((r) => (resolveConfig = r));
  const fetchImpl = async (url) => {
    const u = String(url);
    if (u === "/v1/config") {
      await configGate;   // held back so refreshModels settles first
      return { ok: true, status: 200, text: async () => "", json: async () => (
        { effective_mode: "log", n_ctx_max: 16384, instance_id: "backend-new" }) };
    }
    if (u.startsWith("/api/conversations?")) {
      return { ok: true, status: 200, text: async () => "", json: async () => (
        { enabled: true, total: 0, conversations: [] }) };
    }
    // /api/models, /api/session and everything else resolve immediately, so
    // refreshModels() is the first of the two chains to settle.
    return { ok: true, status: 200, text: async () => "", json: async () => (
      { models: [], active: "", conversations: [], plugins: [] }) };
  };
  const { window } = loadApp({
    fetchImpl,
    seedLocalStorage: {
      "localm.instanceId": "backend-a",
      "localm.conversations": JSON.stringify([FOREIGN_CONV]),
    },
  });

  const ov = window.document.getElementById("startup-overlay");
  const convList = window.document.getElementById("conv-list");
  // init.js paints the trusted cache into the sidebar synchronously at script
  // load, so the stale title is already in the DOM when loadApp() returns.
  assert.ok(convList.textContent.includes("Someone else's private chat"),
    "precondition: the foreign cached list was painted synchronously at boot");
  // refreshModels() writes the disabled "No model loaded" placeholder into the
  // empty #model-select when it settles, so that option is the signal that the
  // models chain has resolved while /v1/config is still gated.
  const modelSelect = window.document.getElementById("model-select");
  assert.equal(modelSelect.options.length, 0,
    "precondition: #model-select is empty until refreshModels() settles");
  assert.ok(await waitFor(() => modelSelect.options.length > 0),
    "precondition: refreshModels() settled (its placeholder option was written)");
  assert.equal(ov.style.display, "flex",
    "the overlay must still be covering the shell: refreshCtxLimit has not " +
    "resolved yet, so the mismatch has not been detected/corrected");
  assert.ok(convList.textContent.includes("Someone else's private chat"),
    "the stale paint is still in the DOM at this point, hidden behind the overlay");

  resolveConfig();   // let /v1/config (and the instance-id reconciliation) proceed
  assert.ok(await waitFor(() => ov.style.display === "none"),
    "the overlay hides once refreshCtxLimit (and initServerConversations) settle too");
  assert.ok(!window.document.getElementById("conv-list").textContent
    .includes("Someone else's private chat"),
    "by the time the overlay comes down, the foreign conversation is gone from the DOM");
});

// --------------------------------------------------------------------------- //
//  A confirmed mismatch re-asserts the landing PAGE, not only the             //
//  conversation cache and the cwd input.                                      //
// --------------------------------------------------------------------------- //

test("AUD-INSTANCEID residual 1: a confirmed mismatch corrects the landing PAGE " +
     "too, not just the cache - a savedView from a DIFFERENT prior backend was " +
     "already restored optimistically before the round trip could catch it", async () => {
  // /v1/config is held back so init.js's setTimeout(0) savedView restore runs
  // first, the ordering a real network round trip produces.
  let resolveConfig;
  const configGate = new Promise((r) => (resolveConfig = r));
  const fetchImpl = async (url) => {
    const u = String(url);
    if (u === "/v1/config") {
      await configGate;
      return { ok: true, status: 200, text: async () => "", json: async () => (
        { effective_mode: "log", n_ctx_max: 16384, instance_id: "backend-b" }) };
    }
    if (u.startsWith("/api/conversations?")) {
      return { ok: true, status: 200, text: async () => "", json: async () => (
        { enabled: true, total: 0, conversations: [] }) };
    }
    return { ok: true, status: 200, text: async () => "", json: async () => (
      { models: [], active: "", conversations: [], plugins: [] }) };
  };
  const { window } = loadApp({
    fetchImpl,
    seedLocalStorage: {
      "localm.instanceId": "backend-a",   // a PREVIOUSLY confirmed, DIFFERENT backend
      "localm.activeView": "models",      // that backend's last-open page
    },
  });

  assert.ok(await waitFor(() =>
    window.document.getElementById("view-models").classList.contains("active")),
    "precondition: the foreign savedView is restored optimistically (init.js's " +
    "setTimeout(0) fast path), before the instance-id round trip can catch it");

  resolveConfig();   // let refreshCtxLimit's round trip proceed and detect the mismatch
  assert.ok(await waitFor(() =>
    window.document.getElementById("view-chat").classList.contains("active")),
    "the confirmed mismatch must correct the landing page back to chat once " +
    "detected, not leave the foreign install's page showing indefinitely");
  assert.equal(window.document.getElementById("view-models").classList.contains("active"),
    false, "the foreign view is no longer the active one");
});

// --------------------------------------------------------------------------- //
//  Only a CONFIRMED match authorises an upload. "unknown" - an old server or  //
//  a failed round trip - does not.                                            //
// --------------------------------------------------------------------------- //

test("AUD-INSTANCEID residual 2: an UNKNOWN instance state (old server, no " +
     "instance_id field) still renders an already-cached local-only conversation " +
     "but must NEVER upload it - only a CONFIRMED match may write to the backend", async () => {
  const putCalls = [];
  const { window } = loadApp({
    // instanceId left undefined: cfg.instance_id comes back missing, as from
    // an older server.
    fetchImpl: makeFetch({ instanceId: undefined, putCalls, indexConversations: [] }),
    seedLocalStorage: {
      // A previously-confirmed pairing, so init.js's synchronous boot-time fast
      // path does not wipe the cache outright.
      "localm.instanceId": "backend-old",
      "localm.conversations": JSON.stringify([{
        id: "local-only-2", title: "Not yet synced (old server)", updated_at: 1,
        pinned: false, folder: null, branches: [], messages: [{ role: "user", content: "hi" }],
      }]),
    },
  });
  runScript(window, "window.chatState = chat;");
  await drain();

  assert.equal(window.chatState.conversations.length, 1,
    "an unconfirmed (unknown) instance state still renders whatever is already " +
    "cached - it is not a confirmed mismatch, so nothing is wiped");
  const listText = window.document.getElementById("conv-list").textContent;
  assert.ok(listText.includes("Not yet synced (old server)"));

  runScript(window, "window.__pushTimers = _convPushTimers;");
  assert.equal(window.__pushTimers.size, 0,
    "an UNCONFIRMED (unknown) instance state must never even schedule an upload " +
    "of a local-only conversation - only a CONFIRMED match may");
  await pushControlConversation(window, putCalls);
  assert.deepEqual(putCalls, ["/api/conversations/control-push"],
    "an UNCONFIRMED (unknown) instance state must never upload a local-only " +
    "conversation to the backend's own store - only a CONFIRMED match may");
});

// --------------------------------------------------------------------------- //
//  The FAILED-ROUND-TRIP half: a /v1/config that never answers skips the       //
//  reconciliation entirely, and must still leave the instance UNCONFIRMED      //
//  rather than at the permissive boot defaults.                                //
// --------------------------------------------------------------------------- //

// A conversation cached under a previously confirmed pairing.
const CACHED_LOCAL_ONLY = {
  id: "local-only-3", title: "Cached under an unverified pairing", updated_at: 1,
  pinned: false, folder: null, branches: [], messages: [{ role: "user", content: "hi" }],
};
const CACHED_SEED = {
  "localm.instanceId": "backend-a",
  "localm.conversations": JSON.stringify([CACHED_LOCAL_ONLY]),
};

test("AUD-INSTANCEID residual 2: a NON-OK /v1/config (HTTP 500) leaves the " +
     "instance UNCONFIRMED - the cached conversation still renders, but must " +
     "never be uploaded to a backend that was never identified", async () => {
  const putCalls = [];
  const { window } = loadApp({
    fetchImpl: makeFetch({ instanceId: "backend-a", putCalls, configStatus: 500 }),
    seedLocalStorage: { ...CACHED_SEED },
  });
  runScript(window, "window.chatState = chat; window.__pushTimers = _convPushTimers;");
  await drain();

  assert.equal(window.__pushTimers.size, 0,
    "a failed /v1/config round trip cannot even schedule an upload of a cached " +
    "conversation into the store of a backend whose identity was never confirmed");
  await pushControlConversation(window, putCalls);
  assert.deepEqual(putCalls, ["/api/conversations/control-push"],
    "a failed /v1/config round trip cannot authorise writing a cached " +
    "conversation into the store of a backend whose identity was never confirmed");
  assert.equal(window.chatState.instanceState, "unknown",
    "a round trip that FAILED is not a confirmed match - it is no information");
  assert.equal(window.chatState.instanceMatch, false,
    "instanceMatch is the upload gate and must be false without a real match");

  assert.equal(window.chatState.conversations.length, 1,
    "nothing is wiped on a failed round trip - it is not a confirmed mismatch");
  assert.ok(window.document.getElementById("conv-list").textContent
    .includes("Cached under an unverified pairing"),
    "the user's own cached conversation still renders while the server is unreachable");
  assert.ok(window.localStorage.getItem("localm.conversations"),
    "and it is still on disk, so a later confirmed boot can still sync it");
});

test("AUD-INSTANCEID residual 2: a THROWN /v1/config fetch (server down, the " +
     "connection never completes) leaves the instance UNCONFIRMED too - the " +
     "reject path reaches the guard through catch, not through if (r.ok)", async () => {
  const putCalls = [];
  const { window } = loadApp({
    fetchImpl: makeFetch({ instanceId: "backend-a", putCalls, configThrows: true }),
    seedLocalStorage: { ...CACHED_SEED },
  });
  runScript(window, "window.chatState = chat; window.__pushTimers = _convPushTimers;");
  await drain();

  assert.equal(window.__pushTimers.size, 0,
    "a rejected /v1/config cannot even schedule an upload - the reject path " +
    "must reach the same unconfirmed state as a non-ok answer");
  await pushControlConversation(window, putCalls);
  assert.deepEqual(putCalls, ["/api/conversations/control-push"],
    "a rejected /v1/config cannot authorise an upload either - the catch used " +
    "to swallow it and leave the boot defaults standing as though confirmed");
  assert.equal(window.chatState.instanceState, "unknown");
  assert.equal(window.chatState.instanceMatch, false);

  assert.equal(window.chatState.conversations.length, 1,
    "an unreachable server still shows the user their own cached conversations");
  assert.ok(window.localStorage.getItem("localm.conversations"));
});

test("AUD-INSTANCEID residual 2: the unconfirmed WARNING is one per breakage, " +
     "but the unconfirmed STATE is re-asserted on every failed poll", async () => {
  // refreshCtxLimit is polled every 30s (init.js): the warning line is deduped,
  // the flags are re-asserted on every failed poll.
  const { window } = loadApp({ fetchImpl: makeFetch({ instanceId: "backend-a" }) });
  runScript(window, `
    window.chatState = chat;
    window.__warns = [];
    console.warn = (m) => { if (!/live stats stream/.test(String(m))) window.__warns.push(String(m)); };
    window.fetch = async (url) => {
      if (String(url) === "/v1/config") return { ok: false, status: 503,
        text: async () => "", json: async () => ({}) };
      return { ok: true, status: 200, text: async () => "",
        json: async () => ({ models: [], active: "", conversations: [], plugins: [] }) };
    };
  `);

  runScript(window, "refreshCtxLimit();");
  await drain();
  assert.equal(window.__warns.length, 1, "the first failed poll says so once");
  assert.equal(window.chatState.instanceMatch, false);

  // Force the flags back to permissive between polls.
  runScript(window, `chat.instanceMatch = true; chat.instanceState = "confirmed";`);
  runScript(window, "refreshCtxLimit();");
  await drain();

  assert.equal(window.chatState.instanceMatch, false,
    "every failed poll re-asserts the gate - deduping the LINE must never " +
    "dedupe the STATE, or the second poll silently re-opens the upload path");
  assert.equal(window.chatState.instanceState, "unknown");
  assert.equal(window.__warns.length, 1,
    "...while the console still carries exactly one line for this outage");
});

// --------------------------------------------------------------------------- //
//  The PRIVACY half of the same failed round trip: until /v1/config has said   //
//  which mode the server runs in, neither localStorage write funnel may write. //
//  A privacy-mode transcript must not reach disk during a 503 / dropped        //
//  connection at boot, and chat.privacy's boot default (false) is not an       //
//  answer.                                                                     //
// --------------------------------------------------------------------------- //

// Both write funnels, driven with content that occurs nowhere else in the app.
const WRITE_BOTH_FUNNELS = `
  lsSetScoped("localm.activeView", "settings");
  chat.conversations.unshift({ id: "c1", title: "t", updated_at: 1, pinned: false,
    folder: null, branches: [], messages: [{ role: "user", content: "secret-prompt-7Q4M" }] });
  saveConversations(chat.conversations[0]);
`;

for (const [label, fetchOpts] of [
  ["a THROWN /v1/config fetch", { configThrows: true }],
  ["a 503 from /v1/config", { configStatus: 503 }],
]) {
  test(`privacy: ${label} at boot leaves the mode UNKNOWN, and neither ` +
       "localStorage write funnel writes until it is confirmed", async () => {
    const { window } = loadApp({
      fetchImpl: makeFetch({ instanceId: "backend-a", ...fetchOpts }),
    });
    runScript(window, "window.chatState = chat;");
    await drain();

    assert.equal(window.chatState.modeKnown, false,
      "a failed round trip is no answer about the server's session mode");
    runScript(window, WRITE_BOTH_FUNNELS);

    assert.equal(window.localStorage.getItem("localm.activeView"), null,
      "lsSetScoped must not write while the session mode is unconfirmed");
    assert.equal(window.localStorage.getItem("localm.conversations"), null,
      "saveConversations must not write a transcript while the session mode is " +
      "unconfirmed - the server may be in privacy mode");
    for (const key of Object.keys(window.localStorage)) {
      assert.ok(!String(window.localStorage.getItem(key)).includes("secret-prompt-7Q4M"),
        `the prompt reached localStorage under ${key}`);
    }
  });
}

test("privacy: a confirmed non-privacy mode opens both write funnels (the control " +
     "for the unconfirmed-mode gate)", async () => {
  const { window } = loadApp({
    fetchImpl: makeFetch({ instanceId: "backend-a" }),   // answers effective_mode "log"
  });
  runScript(window, "window.chatState = chat;");
  await drain();

  assert.equal(window.chatState.modeKnown, true);
  assert.equal(window.chatState.privacy, false);
  runScript(window, WRITE_BOTH_FUNNELS);
  await drain();

  assert.equal(window.localStorage.getItem("localm.activeView"), "settings",
    "positive control: lsSetScoped writes once a non-privacy mode is confirmed");
  assert.ok(String(window.localStorage.getItem("localm.conversations"))
    .includes("secret-prompt-7Q4M"),
    "positive control: saveConversations caches the transcript in log mode");
});

test("privacy: a later failed poll does not reopen the gate, and does not " +
     "forget a confirmed answer either", async () => {
  const { window } = loadApp({
    fetchImpl: makeFetch({ instanceId: "backend-a" }),
  });
  runScript(window, "window.chatState = chat;");
  await drain();
  assert.equal(window.chatState.modeKnown, true);

  // The server goes away: the poll fails from now on.
  runScript(window, `
    window.fetch = async (url) => {
      if (String(url) === "/v1/config") throw new TypeError("Failed to fetch");
      return { ok: true, status: 200, text: async () => "",
        json: async () => ({ models: [], active: "", conversations: [], plugins: [] }) };
    };
    refreshCtxLimit();
  `);
  await drain();

  assert.equal(window.chatState.modeKnown, true,
    "the last confirmed answer stands across a failed poll");
  runScript(window, WRITE_BOTH_FUNNELS);
  await drain();
  assert.equal(window.localStorage.getItem("localm.activeView"), "settings",
    "a confirmed log mode keeps writing through an outage");
});

// A write attempted BEFORE /v1/config answers is neither dropped nor leaked: it
// waits, then lands once a non-privacy mode is confirmed and is discarded once
// privacy mode is.
function makeModeFetch(mode) {
  return async (url) => {
    const u = String(url);
    if (u === "/v1/config") {
      return { ok: true, status: 200, text: async () => "", json: async () => (
        { effective_mode: mode, n_ctx_max: 16384, instance_id: "backend-a" }) };
    }
    return { ok: true, status: 200, text: async () => "", json: async () => (
      { models: [], active: "", conversations: [], plugins: [] }) };
  };
}

test("privacy: a write made before /v1/config answers is replayed once a " +
     "non-privacy mode is confirmed", async () => {
  const { window } = loadApp({
    fetchImpl: makeModeFetch("log"),
    seedLocalStorage: { "localm.instanceId": "backend-a" },
  });
  runScript(window, "window.chatState = chat;");
  // No drain: the round trip has not landed, and the writes are attempted now.
  assert.equal(window.chatState.modeKnown, false);
  runScript(window, WRITE_BOTH_FUNNELS);
  assert.equal(window.localStorage.getItem("localm.activeView"), null,
    "nothing lands before the mode is known");
  assert.equal(window.localStorage.getItem("localm.conversations"), null);

  await drain();

  assert.equal(window.chatState.modeKnown, true);
  assert.equal(window.localStorage.getItem("localm.activeView"), "settings",
    "the queued lsSetScoped write lands once log mode is confirmed");
  assert.ok(String(window.localStorage.getItem("localm.conversations"))
    .includes("secret-prompt-7Q4M"),
    "the queued conversation cache write lands once log mode is confirmed");
});

test("privacy: a write made before /v1/config answers is discarded once " +
     "privacy mode is confirmed", async () => {
  const { window } = loadApp({ fetchImpl: makeModeFetch("privacy") });
  runScript(window, "window.chatState = chat;");
  assert.equal(window.chatState.modeKnown, false);
  runScript(window, WRITE_BOTH_FUNNELS);

  await drain();

  assert.equal(window.chatState.modeKnown, true);
  assert.equal(window.chatState.privacy, true);
  for (const key of Object.keys(window.localStorage)) {
    assert.ok(!String(window.localStorage.getItem(key)).includes("secret-prompt-7Q4M"),
      `the prompt reached localStorage under ${key}`);
  }
  assert.equal(window.localStorage.getItem("localm.activeView"), null);
  assert.equal(window.localStorage.getItem("localm.conversations"), null);
  // And the queue is gone: a later confirmation cannot resurrect it.
  runScript(window, "chat.privacy = false; settlePendingScopedWrites();");
  assert.equal(window.localStorage.getItem("localm.activeView"), null,
    "a discarded queue must not be replayed later");
});
