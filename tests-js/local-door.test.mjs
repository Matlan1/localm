// SPDX-License-Identifier: AGPL-3.0-or-later
// How the page of a server without an API key gets its shell token at the start:
// from the second local port, and only when the page itself is on this computer.

import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp } from "./harness.mjs";

const TOKEN = "the-token";
const NONE = { get: () => null };
const answer = (status, text = "", json = {}) => ({
  ok: status < 400, status, headers: NONE, text: async () => text, json: async () => json,
});
const page = (door) => `<html><head><script nonce="n">window.__LOCALM_DOOR__=${JSON.stringify(door)};</script>`;

// A server whose door on *port* wants *value*. *served* is the door a fresh page names.
function server({ port = 28642, value = "now", served = { port, value }, up = true } = {}) {
  const s = { asked: [], up };
  s.fetchImpl = async (url, init = {}) => {
    const u = String(url);
    s.asked.push(u);
    if (!s.up) throw new TypeError("Failed to fetch");
    if (u === `http://127.0.0.1:${port}/`) return answer(init.body === value ? 200 : 403, init.body === value ? TOKEN : "");
    if (u.startsWith("http://127.0.0.1:")) throw new TypeError("Failed to fetch");
    if (u === "/") return answer(200, page(served));
    const auth = init.headers && init.headers.Authorization;
    if (u.startsWith("/api/") || u.startsWith("/v1/")) {
      return auth === "Bearer " + TOKEN ? answer(200, "", { models: [], active: "" }) : answer(403);
    }
    return answer(200, "", {});
  };
  return s;
}

async function until(fn, timeout = 3000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) { if (fn()) return true; await new Promise((r) => setTimeout(r, 15)); }
  return false;
}

function boot(s, { url, door } = {}) {
  const { dom, window } = loadApp({ fetchImpl: s.fetchImpl, url, door });
  const seen = { window, reloads: 0 };
  dom.virtualConsole.on("jsdomError", (e) => {
    if (/navigation/i.test(String(e && e.message))) seen.reloads += 1;
  });
  return seen;
}
const gateText = (w) => (w.document.getElementById("key-gate").style.display === "none"
  ? "" : w.document.getElementById("key-gate-msg").textContent);

test("the page asks the door first and opens with its token", async () => {
  const s = server();
  const { window } = boot(s, { door: { port: 28642, value: "now" } });
  assert.ok(await until(() => window.__localmLocked === false));
  assert.equal(s.asked[0], "http://127.0.0.1:28642/", "nothing is asked before the door");
  assert.equal(window.authHeaders().Authorization, "Bearer " + TOKEN);
});

test("a page from the cache asks again with the door of a fresh page", async () => {
  const s = server();
  const { window } = boot(s, { door: { port: 28642, value: "of an earlier run" } });
  assert.ok(await until(() => window.__localmLocked === false));
  assert.ok(s.asked.includes("/"));
  assert.equal(gateText(window), "");
});

test("a page on another address sends nothing to this computer and says to set a key", async () => {
  const s = server();
  const { window } = boot(s, { url: "https://llm.example.internal/", door: {} });
  assert.ok(await until(() => window.__localmLocked === true));
  assert.match(gateText(window), /^This LocaLM has no API key, so it opens only on the computer/);
  assert.deepEqual(s.asked.filter((u) => u.startsWith("http")), []);
});

test("a visitor through a proxy who sees the door does not ask it either", async () => {
  const s = server();
  const { window } = boot(s, { url: "https://llm.example.internal/", door: { port: 28642, value: "now" } });
  assert.ok(await until(() => window.__localmLocked === true));
  assert.deepEqual(s.asked.filter((u) => u.startsWith("http")), []);
});

test("a page on this computer without a token reloads once, then says to set a key", async () => {
  const s = server({ port: 1, served: {} });
  const first = boot(s, { door: {} });
  assert.ok(await until(() => first.reloads === 1));
  assert.equal(gateText(first.window), "");
  first.window.sessionStorage.setItem("localm.shellReset", "1");
  await first.window.bootAuthProbe();
  assert.match(gateText(first.window), /^This LocaLM has no API key/);
  assert.equal(first.reloads, 1);
});

test("while LocaLM is off the page waits for it and does not ask for a key", async () => {
  const s = server({ up: false });
  const { window } = boot(s, { door: { port: 28642, value: "now" } });
  assert.ok(await until(() => window.document.getElementById("reconnect-overlay")));
  assert.equal(gateText(window), "");
});

test("a server open to the network without a key shows the app as before", async () => {
  const s = server();
  const { window } = boot(s, { url: "http://192.0.2.7:8642/" });
  assert.ok(await until(() => window.__localmLocked === false));
  assert.equal(gateText(window), "");
  assert.deepEqual(s.asked.filter((u) => u.startsWith("http")), []);
});
