// SPDX-License-Identifier: AGPL-3.0-or-later
// The connections of the page's windows: what a window follows comes on one, every
// connection that is held takes one of five places all windows share, and one is
// always left for a click.
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadApp } from "./harness.mjs";

const LIMIT = { timeout: 20000 };
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
async function until(cond, what) {
  for (let i = 0; i < 400; i++) { if (cond()) return; await wait(10); }
  assert.fail(what || String(cond));
}
const frame = (i, ev) => `event: ${i}\ndata: ${JSON.stringify(ev)}\n\n`;

/** The server all windows of a test talk to. `held` are its open /api/watch and lasting
 *  answers; a window without a place gets what `news` says and the end. */
function server({ news = () => [] } = {}) {
  const held = new Set();
  const s = { held, asked: [], most: 0, lasting: [], refuse: null, plain: [] };
  const answer = (sources, signal, start) => {
    const c = { sources, open: true };
    const body = new ReadableStream({ start(out) {
      c.send = (...events) => out.enqueue(new TextEncoder().encode(events.map(([i, ev]) => frame(i, ev)).join("")));
      c.raw = (text) => out.enqueue(new TextEncoder().encode(text));
      c.end = () => { c.open = false; held.delete(c); out.close(); };
      signal?.addEventListener("abort", () => {
        if (!c.open) return;
        c.open = false; held.delete(c); out.error(new DOMException("aborted", "AbortError"));
      });
    } });
    start(c);
    return new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } });
  };
  s.fetchImpl = async (url, opts = {}) => {
    const u = new URL(String(url), "http://localhost:8642/");
    if (opts.signal?.aborted) throw new DOMException("aborted", "AbortError");
    if (u.pathname === "/api/watch") {
      if (s.refuse) return s.refuse();
      const sources = u.searchParams.getAll("s");
      const hold = u.searchParams.get("hold") !== "0";
      return answer(sources, opts.signal, (c) => {
        s.asked.push({ sources, hold, cache: opts.cache });
        c.send(...sources.map((_, i) => [i, { type: "started" }]), ...news(sources));
        if (!hold) c.end();
        else { held.add(c); s.most = Math.max(s.most, held.size); }
      });
    }
    if (u.pathname === "/v1/chat/completions" && opts.method === "POST") {
      return answer([], opts.signal, (c) => { held.add(c); s.lasting.push(c); s.most = Math.max(s.most, held.size); });
    }
    s.plain.push([u.pathname, opts.cache]);
    return new Response("{}", { status: 200, headers: { "Content-Type": "application/json" } });
  };
  return s;
}

/** A navigator.locks as the Web Locks standard describes it, for the windows of one test. */
function someLocks() {
  let held = [];
  let waiting = [];
  const lost = () => new DOMException("The lock was taken or given up.", "AbortError");
  const fits = (r) => !held.some((h) => h.name === r.name && (h.mode === "exclusive" || r.mode === "exclusive"));
  const give = (r) => {
    held.push(r);
    // A window hears a little later that it was given a lock.
    wait(1).then(() => r.run({ name: r.name, mode: r.mode }))
      .then((v) => { back(r); r.resolve(v); }, (e) => { back(r); r.reject(e); });
  };
  const back = (r) => {
    held = held.filter((h) => h !== r);
    for (const next of waiting.filter((w) => w.name === r.name)) {
      if (!fits(next)) break;
      waiting = waiting.filter((w) => w !== next);
      give(next);
    }
  };
  return {
    request: (name, ...rest) => new Promise((resolve, reject) => {
      const run = rest.pop();
      const { mode = "exclusive", ifAvailable, steal, signal } = rest[0] || {};
      const r = { name, mode, run, resolve, reject };
      if (signal?.aborted) { reject(lost()); return; }
      if (steal) {
        const robbed = held.filter((h) => h.name === name);
        held = held.filter((h) => h.name !== name);
        give(r);
        // Another window hears of it a little later.
        setTimeout(() => { for (const h of robbed) h.reject(lost()); }, 5);
      } else if (fits(r) && !waiting.some((w) => w.name === name)) give(r);
      else if (ifAvailable) Promise.resolve(run(null)).then(resolve, reject);
      else {
        waiting.push(r);
        signal?.addEventListener("abort", () => {
          if (waiting.includes(r)) { waiting = waiting.filter((w) => w !== r); reject(lost()); }
        });
      }
    }),
    query: async () => ({ held: held.map(({ name, mode }) => ({ name, mode })) }),
  };
}

function page(s, locks) {
  const { window } = loadApp({ fetchImpl: s.fetchImpl, streams: true, locks });
  window.eval("WATCH_ASK_MS = 60");
  return window;
}

/** Follow *url* in *window*: what came so far, and how it ended. */
function reading(window, url) {
  const ctl = new AbortController();
  const got = { events: [], ended: null, status: null, stop: () => ctl.abort() };
  (async () => {
    const r = await window.fetch(url, { signal: ctl.signal });
    got.status = r.status;
    if (r.body) await window.readSSE(r, (d) => got.events.push(JSON.parse(d)));
    got.ended = "end";
  })().catch((e) => { got.ended = e.name; });
  return got;
}
const session = (id, how = "after=0") => `/api/coder/sessions/${id}/events?${how}`;
const last = (s) => s.asked[s.asked.length - 1];

test("what a window follows comes on one connection, each reader gets its own", LIMIT, async () => {
  const s = server();
  const w = page(s, someLocks());
  const a = reading(w, session("a"));
  const b = reading(w, "/api/jobs/j1/events?after=3");
  await until(() => a.status === 200 && b.status === 200);
  assert.equal(s.held.size, 1);
  assert.ok(last(s).hold);
  const [c] = s.held;
  c.send([c.sources.indexOf("coder:a:0"), { type: "info", text: "x", seq: 7 }], [c.sources.indexOf("job:j1:3"), { type: "line", seq: 4 }]);
  await until(() => a.events.length && b.events.length);
  assert.deepEqual(a.events, [{ type: "info", text: "x", seq: 7 }]);
  assert.deepEqual(b.events, [{ type: "line", seq: 4 }]);

  const late = reading(w, session("b", "replay=true"));
  await until(() => late.status === 200);
  assert.deepEqual([...last(s).sources].sort(), ["coder:a:7", "coder:b:replay", "job:j1:4", "live"].sort());
  assert.equal(a.ended, null, "a new source does not end the others");
});

test("two windows that ask for the same address do not wait for each other in the browser's cache", LIMIT, async () => {
  const s = server();
  const locks = someLocks();
  const all = [page(s, locks), page(s, locks)].map((w) => reading(w, session("a")));
  await until(() => all.every((r) => r.status === 200));
  assert.ok(s.asked.length >= 2);
  assert.deepEqual([...new Set(s.asked.map((x) => x.cache))], ["no-store"]);
});

test("a stream with a connection of its own goes past the browser's cache too", LIMIT, async () => {
  const s = server();
  const w = page(s, someLocks());
  await until(() => s.held.size === 1);
  s.plain.length = 0;
  await w.fetch("/api/plugins/voice/install-deps/events", { headers: { a: "b" } });
  await w.fetch("/api/models/packages/install/events");
  await w.fetch("/api/models");
  w.eval("followed = new Array(WATCH_MOST).fill({ name: 'live', at: '0' })");
  await w.fetch(session("a"));
  w.eval("followed = []");
  const cache = Object.fromEntries(s.plain);
  assert.equal(cache["/api/plugins/voice/install-deps/events"], "no-store");
  assert.equal(cache["/api/models/packages/install/events"], "no-store");
  assert.equal(cache["/api/coder/sessions/a/events"], "no-store");
  assert.equal(cache["/api/models"], undefined, "an ordinary request is left as it is");
});

test("a history that is cut off comes again from its start", LIMIT, async () => {
  const s = server();
  const w = page(s, someLocks());
  const a = reading(w, session("a", "replay=true"));
  await until(() => a.status === 200);
  let [c] = s.held;
  c.send([c.sources.indexOf("coder:a:replay"), { type: "info", text: "half" }]);
  await until(() => a.events.length === 1);
  reading(w, session("b"));
  await until(() => last(s).sources.includes("coder:b:0"));
  assert.ok(last(s).sources.includes("coder:a:replay"));
  await until(() => a.events.some((e) => e.type === "reset"));
  [c] = s.held;
  c.send([c.sources.indexOf("coder:a:replay"), { type: "replay_done", seq: 5 }]);
  await until(() => a.events.at(-1).type === "replay_done");
  reading(w, session("c"));
  await until(() => last(s).sources.includes("coder:c:0"));
  assert.ok(last(s).sources.includes("coder:a:5"));
});

test("a source that ends, is refused or is given up", LIMIT, async () => {
  const s = server();
  const w = page(s, someLocks());
  const a = reading(w, session("a"));
  const b = reading(w, session("b"));
  await until(() => a.status === 200 && b.status === 200);
  const [c] = s.held;
  c.send([c.sources.indexOf("coder:a:0"), { type: "ended", status: 200 }]);
  await until(() => a.ended === "end");
  b.stop();
  await until(() => b.ended === "AbortError");
  await until(() => !last(s).sources.some((x) => x.startsWith("coder")));
  const gone = reading(w, session("gone"));
  s.refuse = () => new Response("{}", { status: 403, headers: { "X-Test": "why" } });
  await until(() => gone.status !== null);
  assert.equal(gone.status, 403);
});

test("a connection that is lost fails its readers, who ask again", LIMIT, async () => {
  const s = server();
  const w = page(s, someLocks());
  const a = reading(w, session("a"));
  await until(() => a.status === 200);
  [...s.held][0].end();
  await until(() => a.ended !== null);
  assert.equal(a.ended, "TypeError");
});

test("seven windows hold five connections; the others ask and miss nothing", LIMIT, async () => {
  let n = 0;
  const s = server({ news: (sources) => sources.map((x, i) => [i, { type: "token", text: "t", seq: ++n }]).filter(([i]) => sources[i].startsWith("coder")) });
  const locks = someLocks();
  const pages = Array.from({ length: 7 }, () => page(s, locks));
  const all = pages.map((w) => reading(w, session("a")));
  await until(() => all.every((r) => r.events.length > 0), "every window hears");
  assert.equal(s.held.size, 5);
  assert.equal(s.most, 5);
  const asks = s.asked.filter((x) => !x.hold).length;
  await until(() => s.asked.filter((x) => !x.hold).length > asks + 2, "a window without a place asks again");
  for (const w of pages) w.eval("WATCH_ASK_MS = 60000");
  await wait(150);
  const before = s.asked.length;
  await wait(150);
  assert.equal(s.asked.length, before, "quiet between two looks");
  for (const w of pages) await w.fetch("/api/coder/sessions/a/confirm", { method: "POST", body: "{}" });
  await until(() => s.asked.length > before, "a window without a place looks at once after its own click");
  for (const r of all) {
    const numbers = r.events.map((e) => e.seq);
    assert.deepEqual(numbers, [...new Set(numbers)].sort((x, y) => x - y));
    assert.equal(r.ended, null);
  }
});

test("a request that lasts takes a stream's place, a sixth waits, and gives it back", LIMIT, async () => {
  const s = server();
  const locks = someLocks();
  const pages = Array.from({ length: 6 }, () => page(s, locks));
  const all = pages.map((w) => reading(w, session("a")));
  await until(() => all.every((r) => r.status === 200) && s.held.size === 5);
  const replies = pages.slice(0, 5).map((w) => w.fetch("/v1/chat/completions", { method: "POST", body: "{}" }));
  await until(() => s.lasting.length === 5 && s.held.size === 5);
  const stop = new AbortController();
  let sixth = null;
  pages[5].fetch("/v1/chat/completions", { method: "POST", signal: stop.signal }).catch((e) => { sixth = e.name; });
  let seventh = null;
  pages[5].fetch("/v1/chat/completions", { method: "POST" }).then((r) => { seventh = r.status; });
  await wait(100);
  assert.equal(s.lasting.length, 5, "no sixth beside five");
  stop.abort();
  await until(() => sixth !== null);
  assert.equal(sixth, "AbortError", "a request that waits can be stopped");
  const [first] = await Promise.all(replies);
  const read = first.text();
  s.lasting[0].end();
  await read;
  await until(() => seventh === 200, "the waiting one runs once a place is free");
  assert.ok(s.most <= 5, `${s.most} held at once`);
  assert.ok(all.every((r) => r.ended === null), "a stream that made room goes on");
});

test("a request that lasts and answers with no event stream gives its place back at once", LIMIT, async () => {
  const s = server();
  const locks = someLocks();
  const w = page(s, locks);
  let answered = 0;
  (async () => {
    for (let i = 0; i < 7; i++) {
      const r = await w.fetch("/api/models/load", { method: "POST" });
      assert.equal(r.status, 200);
      answered += 1;
    }
  })();
  await until(() => answered === 7);
});

test("without navigator.locks a window's stream makes room for its own lasting request", LIMIT, async () => {
  const s = server();
  const w = page(s, undefined);
  const a = reading(w, session("a"));
  await until(() => a.status === 200 && s.held.size === 1);
  const r = await w.fetch("/v1/chat/completions", { method: "POST" });
  await until(() => s.held.size === 1 && !last(s).hold);
  const read = r.text();
  s.lasting[0].end();
  await read;
  await until(() => s.held.size === 1 && last(s).hold);
  assert.equal(a.ended, null);
});

test("a page that is left holds no connection and carries on when it comes back", LIMIT, async () => {
  const s = server();
  const w = page(s, someLocks());
  const a = reading(w, session("a"));
  await until(() => a.status === 200);
  const [c] = s.held;
  c.send([c.sources.indexOf("coder:a:0"), { type: "info", seq: 3 }]);
  await until(() => a.events.length === 1);
  w.dispatchEvent(new w.Event("pagehide"));
  reading(w, session("b"));
  await wait(100);
  assert.equal(s.held.size, 0);
  assert.equal(a.ended, null);
  w.dispatchEvent(new w.Event("pageshow"));
  await until(() => s.held.size === 1 && last(s).sources.includes("coder:a:3"));
});

test("a hidden window keeps its place only while a coder session works or asks", LIMIT, async () => {
  const s = server();
  const w = page(s, someLocks());
  w.registerSession({ id: "a", cwd: "Z:/a", busy: true }, { replay: false });
  await until(() => s.held.size === 1 && last(s).sources.includes("coder:a:0"));
  Object.defineProperty(w.document, "hidden", { value: true, configurable: true });
  w.document.dispatchEvent(new w.Event("visibilitychange"));
  await wait(150);
  assert.equal(s.held.size, 1);
  w.eval("coder").sessions.get("a").busy = false;
  [...s.held][0].raw(": keepalive\n\n");
  await until(() => s.held.size === 0 && !last(s).hold);
});

test("a line separator inside a text reaches its own reader only", LIMIT, async () => {
  const s = server();
  const w = page(s, someLocks());
  const a = reading(w, session("a"));
  const b = reading(w, session("b"));
  await until(() => a.status === 200 && b.status === 200);
  const [c] = s.held;
  const text = "one\u2028two\u2029three";
  c.send([c.sources.indexOf("coder:a:0"), { type: "info", text, seq: 1 }]);
  await until(() => a.events.length === 1);
  await wait(50);
  assert.equal(a.events[0].text, text);
  assert.deepEqual(b.events, []);
});

test("two requests that last and come at once take two places", LIMIT, async () => {
  const s = server();
  const locks = someLocks();
  const pages = Array.from({ length: 5 }, () => page(s, locks));
  const all = pages.map((w) => reading(w, session("a")));
  await until(() => all.every((r) => r.status === 200) && s.held.size === 5);
  pages.forEach((w) => { w.fetch("/v1/chat/completions", { method: "POST", body: "{}" }); });
  await until(() => s.lasting.length === 5);
  const { held } = await locks.query();
  assert.equal(held.filter((l) => l.name.startsWith("localm-lasting-")).length, 5);
  assert.equal(new Set(held.filter((l) => l.name.startsWith("localm-place-")).map((l) => l.name)).size, 5);
  assert.ok(s.most <= 5, `${s.most} held at once`);
});

test("a request that lasts and is stopped gives its place back though nobody reads on", LIMIT, async () => {
  const s = server();
  const locks = someLocks();
  const w = page(s, locks);
  const stop = new AbortController();
  await w.fetch("/v1/chat/completions", { method: "POST", signal: stop.signal });
  s.lasting[0].raw("data: 1\n\n");
  await wait(30);
  const lasting = async () => (await locks.query()).held.filter((l) => l.name.startsWith("localm-lasting-")).length;
  assert.equal(await lasting(), 1);
  stop.abort();
  await wait(30);
  assert.equal(await lasting(), 0);
});

test("a window that does not answer holds up no request, and its place is not taken twice", LIMIT, async () => {
  const s = server();
  const locks = someLocks();
  const never = () => new Promise(() => {});
  locks.request("localm-place-0", () => locks.request("localm-watching-0", { mode: "shared" }, never)).catch(() => {});
  const pages = Array.from({ length: 4 }, () => page(s, locks));
  for (const w of pages) w.eval("WATCH_YIELD_MS = 50");
  const all = pages.map((w) => reading(w, session("a")));
  await until(() => all.every((r) => r.status === 200) && s.held.size === 4);
  for (const w of pages.slice(0, 2)) w.fetch("/v1/chat/completions", { method: "POST", body: "{}" });
  await until(() => s.lasting.length === 2);
  await wait(30);
  const lasting = (await locks.query()).held.filter((l) => l.name.startsWith("localm-lasting-")).map((l) => l.name);
  assert.deepEqual(lasting.sort(), ["localm-lasting-0", "localm-lasting-1"]);
});

test("a stream that loses its place closes at once, however slow the timers of its window are", LIMIT, async () => {
  const s = server();
  const locks = someLocks();
  const pages = Array.from({ length: 5 }, () => page(s, locks));
  await until(() => s.held.size === 5);
  await wait(60);
  for (const w of pages) {
    const real = w.setTimeout;
    w.setTimeout = (fn, ms, ...rest) => real.call(w, fn, Math.max(ms || 0, 300), ...rest);
  }
  pages[0].fetch("/v1/chat/completions", { method: "POST", body: "{}" });
  await until(() => s.lasting.length === 1);
  assert.equal(s.most, 5);
});

test("a request sees a stream that is just taking its place", LIMIT, async () => {
  const s = server();
  const locks = someLocks();
  const never = () => new Promise(() => {});
  for (const n of [1, 2, 3, 4]) locks.request(`localm-place-${n}`, () => locks.request(`localm-lasting-${n}`, { mode: "shared" }, never));
  const b = page(s, locks);
  await until(() => s.held.size === 1);
  b.eval("_closeLive()");
  await until(() => s.held.size === 0);
  await wait(60);
  const { request } = locks;
  let sent = false;
  locks.request = (name, ...rest) => {
    if (name !== "localm-place-0" || sent) return request(name, ...rest);
    sent = true;
    const run = rest.pop();
    const got = request(name, ...rest, async (lock) => { await wait(50); return run(lock); });
    b.fetch("/v1/chat/completions", { method: "POST", body: "{}" });
    return got;
  };
  page(s, locks);
  await until(() => s.lasting.length === 1, "the request takes the stream's place");
});

test("a request that is stopped while it waits to choose takes no place over", LIMIT, async () => {
  const s = server();
  const locks = someLocks();
  const pages = Array.from({ length: 5 }, () => page(s, locks));
  await until(() => s.held.size === 5);
  await wait(60);
  let go;
  locks.request("localm-choosing", () => new Promise((r) => { go = r; }));
  await until(() => go);
  const stop = new AbortController();
  let said = null;
  pages[0].fetch("/v1/chat/completions", { method: "POST", signal: stop.signal }).catch((e) => { said = e.name; });
  await wait(30);
  s.asked.length = 0;
  stop.abort();
  go();
  await until(() => said !== null);
  await wait(100);
  assert.equal(said, "AbortError");
  assert.deepEqual(s.asked, [], "every window keeps its connection");
  assert.equal(s.held.size, 5);
});

test("a window keeps its place when it follows one source more", LIMIT, async () => {
  const s = server();
  const locks = someLocks();
  const pages = Array.from({ length: 6 }, () => page(s, locks));
  const all = pages.map((w) => reading(w, session("a")));
  await until(() => all.every((r) => r.status === 200) && s.held.size === 5);
  for (const w of pages) w.eval("WATCH_ASK_MS = 60000");
  await wait(150);
  s.asked.length = 0;
  const { request } = locks;
  const wanted = [];
  locks.request = (name, ...rest) => { wanted.push(name); return request(name, ...rest); };
  const holds = pages[all.findIndex((_, i) => !pages[i].eval("asking"))];
  reading(holds, session("b"));
  await until(() => s.asked.some((x) => x.sources.includes("coder:b:0")));
  assert.ok(s.asked.find((x) => x.sources.includes("coder:b:0")).hold);
  assert.deepEqual(wanted, [], "it asks for no place anew");
});

test("a window that follows nothing any more holds no place", LIMIT, async () => {
  const s = server();
  const locks = someLocks();
  const w = page(s, locks);
  await until(() => s.held.size === 1);
  w.eval("_closeLive()");
  const a = reading(w, session("a"));
  await until(() => a.status === 200);
  a.stop();
  await until(() => s.held.size === 0);
  await wait(60);
  assert.equal((await locks.query()).held.length, 0);
  const b = reading(w, session("b"));
  await until(() => b.status === 200);
  const [c] = s.held;
  c.send([0, { type: "ended", status: 200 }]);
  c.end();
  await until(() => b.ended === "end");
  await wait(60);
  assert.equal((await locks.query()).held.length, 0, "the server ended what it followed");
});
