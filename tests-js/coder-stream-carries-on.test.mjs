// SPDX-License-Identifier: AGPL-3.0-or-later
// A coder session's feed after a lost connection, and the picture of its browser on
// a page the browser keeps for the Back button.
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp } from "./harness.mjs";

const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const text = (n, t) => ({ type: "info", text: t, ...(n ? { seq: n } : {}) });

/** An events route whose connections the test feeds and ends by hand. */
function server() {
  const conns = [];
  const enc = new TextEncoder();
  const fetchImpl = async (url, opts = {}) => {
    const m = /\/events\?(.*)$/.exec(String(url));
    if (!m) return { ok: true, status: 200, json: async () => ({ sessions: [] }) };
    const queue = [];
    let wake = null;
    const put = (x) => { queue.push(x); if (wake) { wake(); wake = null; } };
    const conn = {
      how: m[1], open: true,
      send: (...events) => put({ done: false, value: enc.encode(events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join("")) }),
      end: () => { conn.open = false; put({ done: true }); },
    };
    opts.signal?.addEventListener("abort", () => { conn.open = false; put({ abort: true }); });
    conns.push(conn);
    return { ok: true, status: 200, body: { getReader: () => ({ async read() {
      while (!queue.length) await new Promise((r) => { wake = r; });
      const x = queue.shift();
      if (x.abort) throw new DOMException("aborted", "AbortError");
      return x;
    } }) } };
  };
  return { fetchImpl, conns };
}

async function open(replay) {
  const { fetchImpl, conns } = server();
  const { window } = loadApp({ fetchImpl });
  window.registerSession({ id: "a", cwd: "Z:/a", busy: false }, { replay });
  window.activateSession("a");
  await wait(20);
  const s = window.eval("coder").sessions.get("a");
  const lines = () => [...s.feedEl.querySelectorAll(".feed-info")].map((n) => n.textContent);
  return { window, conns, s, lines };
}

test("after a lost connection the feed carries on, nothing missing and nothing twice", async () => {
  const { conns, s } = await open(false);
  const word = (seq, w) => ({ type: "token", text: w, seq });
  assert.equal(conns[0].how, "after=0");
  conns[0].send(word(1, "one "), word(2, "two "));
  await wait(20);
  conns[0].end();
  await wait(20);
  assert.equal(conns[1].how, "after=2");
  conns[1].send(word(2, "two "), word(3, "three"));
  await wait(20);
  assert.equal(s.liveText, "one two three");
});

test("reset draws the feed anew", async () => {
  const { conns, s, lines } = await open(false);
  conns[0].send(text(1, "one Rex"), text(2, "two"));
  await wait(20);
  conns[0].send({ type: "reset" }, text(0, "one -"), text(0, "two"), { type: "replay_done", seq: 9 });
  await wait(20);
  assert.deepEqual(lines(), ["one -", "two"], "a line that did not change is shown again");
  assert.equal(s.replaying, false);
  conns[0].end();
  await wait(20);
  assert.equal(conns[1].how, "after=9");
});

test("a history that broke off is asked for again from the start", async () => {
  const { conns, lines } = await open(true);
  assert.equal(conns[0].how, "replay=true");
  conns[0].send(text(0, "one"));
  await wait(20);
  conns[0].end();
  await wait(20);
  assert.equal(conns[1].how, "replay=true");
  conns[1].send(text(0, "one"), text(0, "two"), { type: "replay_done", seq: 2 });
  await wait(20);
  assert.deepEqual(lines(), ["one", "two"]);
});

test("the picture of the coder's browser ends with the page that is left and comes back with it", async () => {
  const { window } = await open(false);
  const s = window.eval("coder").sessions.get("a");
  const picture = new AbortController();
  s.inlineBrowser = { abort: picture };
  window.dispatchEvent(new window.Event("pagehide"));
  assert.ok(picture.signal.aborted);
  const shown = [];
  s.inlineBrowser = { get abort() { shown.push("picture"); return {}; } };
  const back = new window.Event("pageshow");
  back.persisted = true;
  window.dispatchEvent(back);
  assert.ok(shown.length, "it is asked for again");
});
