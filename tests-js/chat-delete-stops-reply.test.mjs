// SPDX-License-Identifier: AGPL-3.0-or-later
// A chat that is removed from the list ends the turn that was writing into it:
// the request is aborted, the message box is free again and what is queued for
// the open chat is sent. A delete that was not confirmed ends nothing.
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, loadAppWithPages, runScript } from "./harness.mjs";
import { makeServer } from "./chat-store-server.mjs";

const settle = (ms = 0) => new Promise((r) => setTimeout(r, ms));
const drain = async (n = 15) => { for (let i = 0; i < n; i++) await settle(0); };
async function waitFor(fn, timeout = 15000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) { if (fn()) return true; await settle(15); }
  return !!fn();
}
const user = (content) => ({ role: "user", content });

/** A response body that sends one piece of a reply and then stays open until
 *  `finish()` is called or *signal* is aborted. */
function openReply(signal) {
  const enc = new TextEncoder();
  const chunk = (delta, finish = null) => enc.encode(
    "data: " + JSON.stringify({ choices: [{ delta, finish_reason: finish }] }) + "\n\n");
  const queue = [chunk({ content: "Partial reply" })];
  let waiter = null;
  let ended = false;
  const next = () => {
    if (!waiter) return;
    const { resolve, reject } = waiter;
    if (signal.aborted) { waiter = null; reject(Object.assign(new Error("aborted"), { name: "AbortError" })); }
    else if (queue.length) { waiter = null; resolve({ done: false, value: queue.shift() }); }
    else if (ended) { waiter = null; resolve({ done: true }); }
  };
  signal.addEventListener("abort", next);
  return {
    finish() { queue.push(chunk({}, "stop")); ended = true; next(); },
    response: {
      ok: true, status: 200, headers: { get: () => null },
      body: { getReader: () => ({
        read: () => new Promise((resolve, reject) => { waiter = { resolve, reject }; next(); }),
        releaseLock() {},
        cancel: async () => {},
      }) },
    },
  };
}

/** A conversation server with the chats c1 "Doomed" and c2 "Other" whose chat
 *  requests stay open. `server.replies` lists them in order. */
function twoChats() {
  const server = makeServer();
  server.put("c1", { title: "Doomed", updated_at: 2,
    messages: [user("a"), { role: "assistant", content: "b" }] });
  server.put("c2", { title: "Other", updated_at: 1, messages: [user("c")] });
  server.replies = [];
  const real = server.fetch;
  server.fetch = (url, opts = {}) => {
    if (!String(url).includes("/v1/chat/completions")) return real(url, opts);
    const reply = openReply(opts.signal);
    Object.assign(reply, { signal: opts.signal, sent: String(opts.body) });
    server.replies.push(reply);
    return Promise.resolve(reply.response);
  };
  return server;
}

/** *server* with every *method* request to a matching URL answered by *answer*. */
function intercept(server, method, part, answer) {
  const real = server.fetch;
  server.fetch = (url, opts = {}) =>
    (opts.method || "GET") === method && String(url).includes(part) ? answer(url, opts) : real(url, opts);
}

async function boot(server, { load = loadApp } = {}) {
  const { window: win } = load({
    fetchImpl: (url, opts) => server.fetch(url, opts),
    seedLocalStorage: { "localm.instanceId": server.instance },
  });
  runScript(win, "window.chat = chat;");
  assert.ok(await waitFor(() => win.chat.modeKnown && win.chat.persist));
  await drain();
  runScript(win, "modelCache.active = 'stand-in';");
  return win;
}

const rowOf = (win, title) => [...win.document.querySelectorAll("#conv-list .conv-item")]
  .find((r) => r.textContent.includes(title));
const conv = (win, title) => win.chat.conversations.find((c) => c.title === title);

async function open(win, title) {
  rowOf(win, title).click();
  assert.ok(await waitFor(() => conv(win, title) && !conv(win, title)._meta));
  await drain();
}

function type(win, text) {
  win.document.getElementById("chat-input").value = text;
  return win.sendChat();
}

async function confirmDelete(win, title) {
  [...rowOf(win, title).querySelectorAll("button.del")].at(-1).click();
  win.document.querySelector("#modal-body button.btn-danger").click();
  await drain();
}

/** A reply that is being written into the chat "Doomed". */
async function replying(server, win) {
  await open(win, "Doomed");
  type(win, "say something long");
  assert.ok(await waitFor(() => server.replies.length === 1));
  await drain();
  return server.replies[0];
}

const ended = async (win, reply) => {
  assert.ok(await waitFor(() => reply.signal.aborted && !win.chatBusy()),
    `aborted=${reply.signal.aborted} busy=${win.chatBusy()}`);
};

test("deleting a chat ends the reply being written into it", async () => {
  const server = twoChats();
  const win = await boot(server);
  const reply = await replying(server, win);
  await confirmDelete(win, "Doomed");
  await ended(win, reply);
  await settle(700);
  assert.ok(!server.files.has("c1"), "nothing of the deleted chat is stored again");
  assert.equal(win.document.querySelectorAll("#chat-messages .msg-row.assistant").length, 0);
});

test("what is queued in the open chat is sent once the deleted chat's reply has ended", async () => {
  const server = twoChats();
  const win = await boot(server);
  const reply = await replying(server, win);
  await open(win, "Other");
  await type(win, "queued question");
  assert.equal(win.chat.queue.length, 1);
  await confirmDelete(win, "Doomed");
  assert.ok(reply.signal.aborted);
  assert.ok(await waitFor(() => server.replies.length === 2), "the queued message is sent");
  assert.ok(server.replies[1].sent.includes("queued question"));
  assert.ok(!server.replies[1].signal.aborted);
  server.replies[1].finish();
  assert.ok(await waitFor(() => !win.chatBusy()));
});

test("Stop still leaves what is queued", async () => {
  const server = twoChats();
  const win = await boot(server);
  const reply = await replying(server, win);
  await type(win, "queued question");
  win.document.getElementById("chat-send").onclick();
  await ended(win, reply);
  await drain();
  assert.equal(server.replies.length, 1);
  assert.equal(win.chat.queue.length, 1);
});

test("deleting another chat leaves the reply running", async () => {
  const server = twoChats();
  const win = await boot(server);
  const reply = await replying(server, win);
  await confirmDelete(win, "Other");
  assert.equal(rowOf(win, "Other"), undefined);
  assert.ok(!reply.signal.aborted);
  reply.finish();
  assert.ok(await waitFor(() => !win.chatBusy()));
});

test("a delete that fails leaves the reply running", async () => {
  const server = twoChats();
  let answer;
  intercept(server, "DELETE", "/api/conversations/", () => new Promise((r) => { answer = r; }));
  const win = await boot(server);
  const reply = await replying(server, win);
  await confirmDelete(win, "Doomed");
  assert.ok(!reply.signal.aborted, "nothing ends while the delete is out");
  answer({ ok: false, status: 500, statusText: "x", headers: { get: () => null }, json: async () => ({}) });
  await drain();
  assert.ok(!reply.signal.aborted);
  assert.ok(rowOf(win, "Doomed"));
  reply.finish();
  assert.ok(await waitFor(() => !win.chatBusy()));
});

test("delete all that keeps some chats ends the reply of a chat it removed and does not save it", async () => {
  const server = twoChats();
  intercept(server, "DELETE", "/api/conversations/c2", async () =>
    ({ ok: false, status: 500, statusText: "x", headers: { get: () => null }, json: async () => ({}) }));
  const win = await boot(server, { load: loadAppWithPages });
  const reply = await replying(server, win);
  runScript(win, "confirmDanger = (a, b, c, fn) => { window.__done = fn(); };");
  win.document.getElementById("gui-clear-convs").onclick();
  await win.__done;
  assert.equal(rowOf(win, "Doomed"), undefined);
  await ended(win, reply);
  // Longer than the wait before a save is sent.
  await settle(900);
  const removed = server.calls.indexOf("DELETE /api/conversations/c1");
  assert.ok(removed >= 0);
  assert.deepEqual(server.calls.slice(removed).filter((c) => c === "PUT /api/conversations/c1"), []);
  assert.match(win.document.getElementById("toast").textContent, /could not be deleted/);
});

const refused = () =>
  ({ ok: false, status: 500, statusText: "x", headers: { get: () => null }, json: async () => ({}) });

/** Presses "delete all" and confirms it. `window.__done` settles when it has run. */
function deleteAll(win) {
  runScript(win, "confirmDanger = (a, b, c, fn) => { window.__done = fn(); };");
  win.document.getElementById("gui-clear-convs").onclick();
}

/** Makes the DELETE of c2 wait; the returned function refuses it. */
function holdSecondDelete(server) {
  let answer;
  intercept(server, "DELETE", "/api/conversations/c2", () => new Promise((r) => { answer = r; }));
  return async () => {
    assert.ok(await waitFor(() => answer), "the delete of c2 is asked for");
    answer(refused());
  };
}

test("a reply that ends while delete all is still running is not saved", async () => {
  const server = twoChats();
  const refuse = holdSecondDelete(server);
  const win = await boot(server, { load: loadAppWithPages });
  const reply = await replying(server, win);
  deleteAll(win);
  assert.ok(await waitFor(() => server.deleted.has("c1")));
  await drain();
  reply.finish();
  assert.ok(await waitFor(() => !win.chatBusy()));
  await settle(900);
  assert.deepEqual(server.calls.filter((c) => c === "PUT /api/conversations/c1"), []);
  await refuse();
  await win.__done;
  assert.match(win.document.getElementById("toast").textContent, /could not be deleted/);
});

test("delete all does not store a chat whose first save was still waiting", async () => {
  const server = twoChats();
  intercept(server, "DELETE", "/api/conversations/c2", async () => refused());
  const win = await boot(server, { load: loadAppWithPages });
  win.newConversation();
  type(win, "not stored yet");
  assert.ok(await waitFor(() => server.replies.length === 1));
  const id = conv(win, "not stored yet").id;
  assert.ok(!server.files.has(id));
  deleteAll(win);
  await win.__done;
  await ended(win, server.replies[0]);
  await settle(900);
  assert.equal(conv(win, "not stored yet"), undefined);
  assert.ok(!server.files.has(id), "the chat delete all took away is not stored");
});

test("a chat still listed after an OK delete is saved again", async () => {
  const server = twoChats();
  intercept(server, "DELETE", "/api/conversations/c2", async () =>
    ({ ok: true, status: 200, headers: { get: () => null }, json: async () => ({}) }));
  const win = await boot(server, { load: loadAppWithPages });
  deleteAll(win);
  await win.__done;
  await open(win, "Other");
  type(win, "after the delete");
  assert.ok(await waitFor(() => server.replies.length === 1));
  server.replies[0].finish();
  assert.ok(await waitFor(() => !win.chatBusy()));
  assert.ok(await waitFor(() => server.files.get("c2").messages.length === 3), "the new turn is stored");
});

test("a chat started while delete all runs and not yet stored stays and is saved", async () => {
  const server = twoChats();
  const refuse = holdSecondDelete(server);
  const win = await boot(server, { load: loadAppWithPages });
  deleteAll(win);
  assert.ok(await waitFor(() => server.deleted.has("c1")));
  win.newConversation();
  type(win, "started meanwhile");
  assert.ok(await waitFor(() => server.replies.length === 1));
  await refuse();
  await win.__done;
  const id = conv(win, "started meanwhile")?.id;
  assert.ok(id, "the new chat is still listed");
  assert.ok(!server.replies[0].signal.aborted);
  server.replies[0].finish();
  assert.ok(await waitFor(() => !win.chatBusy()));
  assert.ok(await waitFor(() => server.files.get(id)?.messages.length === 2));
});

test("a chat dropped as deleted elsewhere ends its reply", async () => {
  const server = twoChats();
  const win = await boot(server);
  const reply = await replying(server, win);
  assert.ok(await waitFor(() => !conv(win, "say something long") && !conv(win, "Doomed").unsaved));
  runScript(win, "dropDeletedElsewhere(currentConv());");
  assert.equal(rowOf(win, "Doomed"), undefined);
  await ended(win, reply);
});

test("deleting a chat ends a regenerated reply", async () => {
  const server = twoChats();
  const win = await boot(server);
  await open(win, "Doomed");
  runScript(win, "regenerate(currentConv());");
  assert.ok(await waitFor(() => server.replies.length === 1));
  await confirmDelete(win, "Doomed");
  await ended(win, server.replies[0]);
});

test("deleting a chat ends a compaction of it", async () => {
  const server = twoChats();
  server.put("c1", { title: "Doomed", updated_at: 3, messages: Array.from({ length: 10 },
    (_, i) => (i % 2 ? { role: "assistant", content: "r" + i } : user("q" + i))) });
  let signal;
  intercept(server, "POST", "/v1/chat/completions", (url, opts) => new Promise((resolve, reject) => {
    signal = opts.signal;
    signal.addEventListener("abort", () => reject(Object.assign(new Error("aborted"), { name: "AbortError" })));
  }));
  const win = await boot(server);
  await open(win, "Doomed");
  win.document.getElementById("compact-conv").onclick();
  assert.ok(await waitFor(() => signal), "the summary is asked for");
  await confirmDelete(win, "Doomed");
  await ended(win, { signal });
});

test("deleting a chat ends its /web search", async () => {
  const server = twoChats();
  let signal;
  intercept(server, "POST", "/api/web/retrieve", (url, opts) => new Promise((resolve, reject) => {
    signal = opts.signal;
    signal.addEventListener("abort", () => reject(Object.assign(new Error("aborted"), { name: "AbortError" })));
  }));
  const win = await boot(server);
  await open(win, "Doomed");
  type(win, "/web something");
  assert.ok(await waitFor(() => signal), "the search is asked for");
  await confirmDelete(win, "Doomed");
  await ended(win, { signal });
  assert.equal(server.replies.length, 0);
});
