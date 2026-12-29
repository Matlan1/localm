// SPDX-License-Identifier: AGPL-3.0-or-later
// A deleted chat leaves the list only when the server has answered that it is
// deleted or was not stored. Until then it is listed, greyed, and nothing of it
// is written; a delete that was refused, failed or not answered leaves it as it
// was.
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp, loadAppWithPages, runScript } from "./harness.mjs";
import { makeServer } from "./chat-store-server.mjs";

const settle = (ms = 0) => new Promise((r) => setTimeout(r, ms));
const drain = async (n = 15) => { for (let i = 0; i < n; i++) await settle(0); };
async function waitFor(fn, timeout = 15000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) { if (fn()) return true; await settle(15); }
  return false;
}
const user = (content) => ({ role: "user", content });
const NOT_DELETED = "Not deleted, this chat is still saved.";

async function boot(server, { cached = null, wait = true, load = loadApp } = {}) {
  const { window: win } = load({
    fetchImpl: (url, opts) => server.fetch(url, opts),
    seedLocalStorage: { "localm.instanceId": server.instance,
      ...(cached ? { "localm.conversations": JSON.stringify(cached) } : {}) },
  });
  runScript(win, `window.chat = chat; window.__toasts = [];
    const __toast = toast; toast = (m, e) => { window.__toasts.push(String(m)); __toast(m, e); };`);
  if (!wait) return win;
  assert.ok(await waitFor(() => win.chat.modeKnown && (win.chat.persist || win.chat.privacy)));
  await drain();
  return win;
}

const rowOf = (win, title) => [...win.document.querySelectorAll("#conv-list .conv-item")]
  .find((r) => r.textContent.includes(title));
const delOf = (win, title) => [...rowOf(win, title).querySelectorAll("button.del")].at(-1);
const conv = (win, title) => win.chat.conversations.find((c) => c.title === title);
const cached = (win) => JSON.parse(win.localStorage.getItem("localm.conversations") || "[]");
const deletes = (server) => server.calls.filter((c) => c.startsWith("DELETE "));

async function confirmDelete(win, title) {
  delOf(win, title).click();
  win.document.querySelector("#modal-body button.btn-danger").click();
  await drain();
}

function twoChats() {
  const server = makeServer();
  server.put("c1", { title: "Doomed", updated_at: 2, messages: [user("a")] });
  server.put("c2", { title: "Kept", updated_at: 1, messages: [user("b")] });
  return server;
}

/** *server* with every DELETE answered by *answer* instead of the store. */
function onDelete(server, answer) {
  const real = server.fetch;
  server.fetch = (url, opts = {}) => {
    if ((opts.method || "GET") !== "DELETE") return real(url, opts);
    server.calls.push("DELETE " + url);
    return answer();
  };
}

function assertKept(win, server) {
  assert.ok(rowOf(win, "Doomed"), "still listed");
  assert.ok(!rowOf(win, "Doomed").classList.contains("conv-deleting"));
  assert.equal(delOf(win, "Doomed").disabled, false);
  assert.ok(win.__toasts.includes(NOT_DELETED), win.__toasts.join(" | "));
  assert.ok(server.files.has("c1"));
}

test("a delete the server answers takes the chat off the list", async () => {
  const server = twoChats();
  const win = await boot(server);
  await confirmDelete(win, "Doomed");
  assert.equal(rowOf(win, "Doomed"), undefined);
  assert.ok(!server.files.has("c1"));
  assert.equal(win.__toasts.length, 0, win.__toasts.join(" | "));
});

test("a chat the server no longer stores leaves the list without a message", async () => {
  const server = twoChats();
  const win = await boot(server);
  server.files.delete("c1");
  await confirmDelete(win, "Doomed");
  assert.equal(rowOf(win, "Doomed"), undefined);
  assert.equal(win.__toasts.length, 0, win.__toasts.join(" | "));
});

test("a delete the server fails keeps the chat and says so", async () => {
  const server = twoChats();
  onDelete(server, async () => ({ ok: false, status: 500, headers: { get: () => null },
    json: async () => ({}), text: async () => "" }));
  const win = await boot(server);
  await confirmDelete(win, "Doomed");
  assertKept(win, server);
});

test("a delete that cannot reach the server keeps the chat and says so", async () => {
  const server = twoChats();
  onDelete(server, async () => { throw new TypeError("Failed to fetch"); });
  const win = await boot(server);
  await confirmDelete(win, "Doomed");
  assertKept(win, server);
});

test("a chat whose delete failed is saved again with what was added while it was out", async () => {
  const server = twoChats();
  let fail;
  onDelete(server, () => new Promise((_, reject) => { fail = reject; }));
  const win = await boot(server);
  rowOf(win, "Doomed").click();
  await drain();
  await confirmDelete(win, "Doomed");
  const c = conv(win, "Doomed");
  c.messages.push(user("written while the delete was out"));
  win.saveConversations(c);
  await settle(900);
  assert.equal(server.puts.length, 0, "nothing is written while the delete is out");
  fail(new TypeError("Failed to fetch"));
  assert.ok(await waitFor(() => server.files.get("c1").messages.length === 2));
});

test("an unanswered delete keeps the chat in this browser's cache", async () => {
  const server = twoChats();
  onDelete(server, () => new Promise(() => {}));
  const win = await boot(server);
  rowOf(win, "Doomed").click();
  await drain();
  await confirmDelete(win, "Doomed");
  const other = conv(win, "Kept");
  rowOf(win, "Kept").click();
  await drain();
  other.messages.push(user("typed elsewhere"));
  win.saveConversations(other);
  await drain();
  assert.ok(cached(win).some((c) => c.id === "c1"));
});

test("a failed delete of a chat that was never opened writes nothing to it", async () => {
  const server = twoChats();
  let fail;
  onDelete(server, () => new Promise((_, reject) => { fail = reject; }));
  const win = await boot(server);
  await confirmDelete(win, "Kept");
  rowOf(win, "Kept").click();
  await drain();
  fail(new TypeError("Failed to fetch"));
  await settle(900);
  assert.deepEqual(server.puts, []);
  assert.ok(win.__toasts.includes(NOT_DELETED));
});

test("an unanswered delete leaves the chat listed and greyed, and a second click does nothing", async () => {
  const server = twoChats();
  onDelete(server, () => new Promise(() => {}));
  const win = await boot(server);
  await confirmDelete(win, "Doomed");
  assert.ok(rowOf(win, "Doomed").classList.contains("conv-deleting"));
  assert.equal(delOf(win, "Doomed").disabled, true);
  delOf(win, "Doomed").click();
  await drain();
  assert.equal(win.document.getElementById("modal").style.display, "none");
  assert.equal(deletes(server).length, 1);
  assert.equal(win.__toasts.length, 0, win.__toasts.join(" | "));
});

test("a sync while the delete is out does not call it deleted elsewhere", async () => {
  const server = twoChats();
  let answer;
  onDelete(server, () => new Promise((r) => { answer = r; }));
  const win = await boot(server);
  rowOf(win, "Doomed").click();
  await drain();
  await confirmDelete(win, "Doomed");
  server.remove("c1");
  await win.syncConversations();
  await drain();
  assert.ok(rowOf(win, "Doomed"));
  assert.equal(win.__toasts.length, 0, win.__toasts.join(" | "));
  answer({ ok: true, status: 200, headers: { get: () => null },
    json: async () => ({ status: "deleted", id: "c1" }), text: async () => "" });
  assert.ok(await waitFor(() => !rowOf(win, "Doomed")));
  assert.equal(win.__toasts.length, 0, win.__toasts.join(" | "));
});

test("a delete made before the first list has come reaches the server", async () => {
  const server = twoChats();
  let release;
  const held = new Promise((r) => { release = r; });
  server.hold = async (method, url) => { if (url.startsWith("/api/conversations?")) await held; };
  const row = { id: "c1", title: "Doomed", updated_at: 2, inst: "backend-x", prin: "owner",
    rev: server.files.get("c1").rev, messages: [user("a")] };
  const win = await boot(server, { cached: [row], wait: false });
  assert.ok(await waitFor(() => rowOf(win, "Doomed")), "the cached chat is listed");
  assert.equal(win.chat.persist, false, "the list has not come");
  await confirmDelete(win, "Doomed");
  assert.ok(await waitFor(() => !server.files.has("c1")));
  assert.ok(await waitFor(() => !rowOf(win, "Doomed")));
  release();
  assert.ok(await waitFor(() => win.chat.persist));
  await drain();
  assert.equal(rowOf(win, "Doomed"), undefined, "it does not come back with the list");
  assert.ok(!cached(win).some((c) => c.id === "c1"));
});

test("delete all before the first list has come deletes on the server", async () => {
  const server = twoChats();
  let lists = 0;
  server.hold = async (method, url) => {
    if (url.startsWith("/api/conversations?") && !lists++) await new Promise(() => {});
  };
  const win = await boot(server, { wait: false, load: loadAppWithPages });
  assert.ok(await waitFor(() => win.chat.modeKnown && lists === 1));
  runScript(win, "confirmDanger = (a, b, c, fn) => { window.__done = fn(); };");
  win.document.getElementById("gui-clear-convs").onclick();
  await win.__done;
  assert.equal(server.files.size, 0);
});

test("a chat in privacy mode leaves the list at once", async () => {
  const server = makeServer();
  server.mode = "privacy";
  const win = await boot(server);
  win.newConversation();
  await drain();
  const before = win.chat.conversations.length;
  [...win.document.querySelectorAll("#conv-list .conv-item button.del")].at(-1).click();
  win.document.querySelector("#modal-body button.btn-danger").click();
  assert.equal(win.chat.conversations.length, before - 1);
  assert.equal(deletes(server).length, 0);
});
