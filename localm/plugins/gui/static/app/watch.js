// SPDX-License-Identifier: AGPL-3.0-or-later
/* The connections of this window. A browser opens six to one address over all its
 * windows. What the page follows comes on one, GET /api/watch; it and every request
 * that lasts take one of WATCH_PLACES places the windows share. One connection stays
 * free for a click. */
"use strict";

// --- ES module imports (auto-generated boundary; bodies unchanged) ---
import { authHeaders } from "./helpers.js";

const WATCH_PLACES = 5;
export let WATCH_ASK_MS = 3000;      // between two looks of a window without a place
const WATCH_GATHER_MS = 20;          // sources that come together share one connection
let WATCH_YIELD_MS = 2000;           // how long a request waits for a stream to close
const WATCH_MOST = 250;              // sources of one window; the server takes 256
const FOLLOWED = /^\/api\/(?:live$|coder\/sessions\/([\w-]+)\/events\?(?:after=(\d+)|replay=true)$|jobs\/([\w-]+)\/events(?:\?after=(\d+))?$)/;
const LASTING_GET = /^\/api\/(models\/packages\/install|plugins\/[^/]+\/install-deps)\/events$/;
const LASTING_POST = new RegExp("^/(v1/chat/completions|api/(web/(lookups|search|fetch|retrieve)|models/(load|unload)|media/runtimes/unload" +
  "|jobs/[^/]+/run|voice/transcribe|memory/consolidate|coder/(episodes/consolidate|languages/install-python|sessions(/[^/]+/(compact|estimate|model|cwd))?)))$");

let watchLocks = null;       // navigator.locks; missing on a page over plain http from another device
const placeNumbers = [...Array(WATCH_PLACES).keys()];
const aborted = () => new DOMException("The request was aborted.", "AbortError");

/** Take place *i* for *kind*, "watching" or "lasting", which a lock of that name says.
 *  Resolves with the function that gives it back, or null when it is not to be had.
 *  *lost* is called when another window takes it over. */
function takePlace(i, kind, options, lost) {
  return new Promise((resolve) => {
    let free = null;
    watchLocks.request(`localm-place-${i}`, options, (lock) => {
      if (!lock) { resolve(null); return null; }
      const held = new Promise((done) => { free = done; });
      watchLocks.request(`localm-${kind}-${i}`, { mode: "shared" }, () => held);
      resolve(free);
      return held;
    }).catch(() => { if (free) { lost?.(); free(); } else resolve(null); });
  });
}

async function freePlace(kind, lost) {
  for (const i of placeNumbers) {
    const free = await takePlace(i, kind, { ifAvailable: true }, lost);
    if (free) return free;
  }
  return null;
}

/** A place for a request that lasts: a free one, else one a stream gives up, else the
 *  first that comes free. Throws an AbortError when *signal* aborts before that. */
async function lastingPlace(signal) {
  const settled = new AbortController();
  signal?.addEventListener("abort", () => settled.abort(), { once: true });
  if (signal?.aborted) throw aborted();
  // One window at a time chooses a place.
  let closing = null;
  const now = await watchLocks.request("localm-choosing", async () => {
    if (signal?.aborted) throw aborted();
    const free = await freePlace("lasting");
    if (free) return free;
    const names = new Set((await watchLocks.query()).held.map((lock) => lock.name));
    const i = placeNumbers.find((n) => names.has(`localm-watching-${n}`) && !names.has(`localm-lasting-${n}`));
    if (i === undefined) return null;
    closing = `localm-watching-${i}`;
    return takePlace(i, "lasting", { steal: true });
  });
  // The stream's window frees this lock once it has closed its connection.
  if (closing) await watchLocks.request(closing, { signal: AbortSignal.timeout(WATCH_YIELD_MS) }, () => {}).catch(() => {});
  if (now) return now;
  return Promise.any(placeNumbers.map(async (n) => {
    const free = await takePlace(n, "lasting", { signal: settled.signal });
    if (free && !settled.signal.aborted) { settled.abort(); return free; }
    free?.();
    throw aborted();
  })).catch(() => { throw aborted(); });
}

let lastingHere = 0;

/** The answer of *start*, a request that lasts, made on a place of its own. The place
 *  is given back when its event stream has ended, or with the answer when it is none.
 *  Without navigator.locks this window's own stream makes room. */
async function onPlace(start, signal) {
  const free = watchLocks ? await lastingPlace(signal) : () => {};
  lastingHere += 1;
  if (!watchLocks) reopen();
  let over = false;
  const done = () => {
    if (over) return;
    over = true;
    lastingHere -= 1;
    free();
    if (!watchLocks) reopen();
  };
  signal?.addEventListener("abort", done, { once: true });
  try {
    const r = await start();
    if (!r.body || !/^text\/event-stream/.test(r.headers.get("Content-Type") || "")) { done(); return r; }
    const reader = r.body.getReader();
    return new Response(new ReadableStream({
      async pull(out) {
        try {
          const { done: end, value } = await reader.read();
          if (end) { done(); out.close(); } else out.enqueue(value);
        } catch (e) { done(); out.error(e); }
      },
      cancel(why) { done(); return reader.cancel(why); },
    }), { status: r.status, statusText: r.statusText, headers: r.headers });
  } catch (e) { done(); throw e; }
}

/* One followed source: `at` is the number of its newest event, or "replay" until the
 * history has come whole. */
let followed = [];
let watching = null;        // AbortController of the open or opening connection
let myPlace = null;         // {free}: the place this window's connection holds
let watchTimer = null;
let asking = false;         // this window has no place and looks from time to time
let atWork = () => false;
let pageLeft = false;       // the browser keeps the page for the Back button
const bytes = new TextEncoder();

/** *fn* says whether this window has to hear at once even while it is hidden. */
export function followWhenHidden(fn) { atWork = fn; }

function reopen(ms = WATCH_GATHER_MS) {
  clearTimeout(watchTimer);
  if (!pageLeft) watchTimer = setTimeout(connect, ms);
}

function drop(source, why) {
  if (!followed.includes(source)) return;
  followed = followed.filter((s) => s !== source);
  if (source.started) source.out.error(why); else source.fail(why);
}

function followSource(name, at, signal) {
  return new Promise((answer, fail) => {
    if (signal?.aborted) { fail(aborted()); return; }
    const source = { name, at, answer, fail, started: false, out: null };
    source.body = new ReadableStream({
      start(out) { source.out = out; },
      cancel() { followed = followed.filter((s) => s !== source); reopen(); },
    });
    signal?.addEventListener("abort", () => { drop(source, aborted()); reopen(); }, { once: true });
    followed.push(source);
    reopen();
  });
}

async function connect() {
  watching?.abort();
  const me = watching = new AbortController();
  const sources = [...followed];
  const wanted = sources.length > 0 && (!document.hidden || atWork());
  if (!wanted) leavePlace();
  // A history that was cut off comes again from its start.
  for (const s of sources) if (s.started && s.at === "replay") s.out.enqueue(bytes.encode('data: {"type": "reset"}\n\n'));
  if (!sources.length) return;
  if (watchLocks && wanted && !myPlace) {
    const got = { free: null, lost: false };
    got.free = await watchLocks.request("localm-choosing", () => freePlace("watching", () => { got.lost = true; if (myPlace === got) { myPlace = null; watching?.abort(); watching = null; reopen(0); } }));
    if (watching !== me) { got.free?.(); return; }
    if (got.free && !got.lost) myPlace = got;
  }
  const hold = watchLocks ? !!myPlace : wanted && !lastingHere;
  asking = !hold;
  try {
    const query = new URLSearchParams(sources.map((s) => ["s", s.name === "live" ? s.name : `${s.name}:${s.at}`]));
    if (!hold) query.set("hold", "0");
    // Past the browser's cache, which can let in one request at a time for an address.
    const r = await rawFetch(`/api/watch?${query}`, { headers: authHeaders(), signal: me.signal, cache: "no-store" });
    if (!r.ok) {
      const { status, statusText, headers } = r;
      const text = await r.text();
      for (const s of sources) {
        if (s.started) continue;
        followed = followed.filter((f) => f !== s);
        s.answer(new Response(text, { status, statusText, headers }));
      }
      throw new TypeError(`HTTP ${status}`);
    }
    await readFrames(r.body.getReader(), sources, hold, me);
    if (watching === me && hold) throw new TypeError("The connection ended.");
    if (watching === me) reopen(WATCH_ASK_MS);
  } catch (e) {
    if (watching === me) for (const s of sources) drop(s, e);
  } finally {
    me.abort();
    if (!followed.length) leavePlace();
  }
}

function leavePlace() {
  myPlace?.free();
  myPlace = null;
}

async function readFrames(reader, sources, hold, me) {
  const decoder = new TextDecoder();
  let rest = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done || watching !== me) return;
    const frames = (rest + decoder.decode(value, { stream: true })).split("\n\n");
    rest = frames.pop();
    for (const frame of frames) {
      const cut = frame.indexOf("\n");
      if (frame.startsWith("event: ")) passOn(sources[+frame.slice(7, cut)], frame.slice(cut + 1));
      else for (const s of followed) if (s.started) s.out.enqueue(bytes.encode(frame + "\n\n"));
    }
    // A hidden window gives its place back once nothing is at work in it.
    if (hold && watchLocks && document.hidden && !atWork()) { watching = null; reopen(0); return; }
  }
}

function passOn(source, data) {
  if (!followed.includes(source)) return;
  const ev = JSON.parse(data.slice(6));
  if (ev.type === "started") {
    if (!source.started) source.answer(new Response(source.body, { headers: { "Content-Type": "text/event-stream" } }));
    source.started = true;
    return;
  }
  if (ev.type === "ended") {
    followed = followed.filter((s) => s !== source);
    if (source.started) source.out.close(); else source.answer(new Response(null, { status: ev.status }));
    return;
  }
  if (ev.type === "reset") source.at = "replay";
  else if (Number.isInteger(ev.seq)) source.at = ev.seq;
  source.out.enqueue(bytes.encode(data + "\n\n"));
}

let rawFetch = null;

/** *raw*, the browser's fetch, with the page's connections kept in bounds: what the
 *  page follows shares one, a request that lasts waits for a place. Answers, errors
 *  and aborts are those of a request of its own. */
export function boundedFetch(raw) {
  rawFetch = raw;
  if (typeof ReadableStream === "undefined" || typeof Response === "undefined") return raw;
  watchLocks = navigator.locks;
  document.addEventListener("visibilitychange", () => { if (followed.length) reopen(); });
  window.addEventListener("pagehide", () => { pageLeft = true; clearTimeout(watchTimer); watching?.abort(); watching = null; leavePlace(); });
  window.addEventListener("pageshow", () => { if (pageLeft) { pageLeft = false; reopen(); } });
  return (input, init) => {
    const path = typeof input === "string" ? input : "";
    const method = (init?.method || "GET").toUpperCase();
    const m = method === "GET" && FOLLOWED.exec(path);
    if (m && followed.length < WATCH_MOST) {
      const [name, at] = m[1] ? [`coder:${m[1]}`, m[2] ?? "replay"] : m[3] ? [`job:${m[3]}`, m[4] ?? "0"] : ["live", "0"];
      return followSource(name, at, init?.signal);
    }
    // A stream goes past the browser's cache, as the shared connection does.
    if (m || method === "GET" && LASTING_GET.test(path)) init = { ...init, cache: "no-store" };
    if (method === "POST" ? LASTING_POST.test(path) : method === "GET" && LASTING_GET.test(path)) {
      return onPlace(() => raw(input, init), init?.signal);
    }
    const answer = raw(input, init);
    // A window without a place looks for news after its own click.
    if (method !== "GET" && asking && !document.hidden) answer.then(() => reopen(WATCH_GATHER_MS), () => {});
    return answer;
  };
}
