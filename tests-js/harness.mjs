// SPDX-License-Identifier: AGPL-3.0-or-later
// jsdom harness for the localm GUI. Loads the real index.html so every element
// the app's $() expects exists, stubs the browser and vendor globals the app
// touches at top level, and injects the app scripts as classic scripts, which
// jsdom executes in the window context. init.js's own boot sequence has no
// DOMContentLoaded/readyState gate, so it runs unconditionally on injection;
// the root after-hook below drains its dangling async chains before closing
// each window.
//
// jsdom builds a DOM but never lays out or paints, so nothing here observes
// rendered geometry or composed on-screen text.

import { JSDOM } from "jsdom";
import { after } from "node:test";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const STATIC = join(ROOT, "localm", "plugins", "gui", "static");

const read = (p) => readFileSync(join(STATIC, p), "utf-8");

// The GUI ships as native ES modules, which jsdom does not execute. Strip the
// generated import/export lines back to classic form so the module bodies can be
// injected as classic scripts sharing one realm.
const _IMPORT_BLOCK = /^\/\/ --- ES module imports.*\r?\n(?:import [^\n]*\r?\n)*\r?\n?/m;
function moduleToClassic(code) {
  return code
    .replace(_IMPORT_BLOCK, "")     // drop the auto-generated import block
    .replace(/^import [^\n]*\r?\n/gm, "")  // any stray import line
    .replace(/^export\s+/gm, "");   // drop the `export ` declaration prefix
}
const readClassic = (p) => moduleToClassic(read(p));

// pretendToBeVisual: true runs an internal requestAnimationFrame loop that keeps
// node's event loop alive after the tests finish, so every window is tracked and
// closed in a root after-hook.
const _openWindows = new Set();
// Requests of all windows that have not been answered yet.
let _unanswered = 0;

// Counts the requests made through win.fetch, also after a test or the app
// replaces it. The caller gets the implementation's result, or its failure.
function countRequests(win) {
  let current;
  const answered = () => { _unanswered -= 1; };
  Object.defineProperty(win, "fetch", {
    configurable: true,
    enumerable: true,
    get: () => current,
    set: (impl) => {
      current = typeof impl !== "function" ? impl : function (...args) {
        const answer = impl.apply(this, args);
        _unanswered += 1;
        return Promise.resolve(answer).finally(answered);
      };
    },
  });
}

// Resolves once no request has been open for 50 ms, or after one second.
async function requestsAnswered() {
  const end = Date.now() + 1000;
  for (let quiet = 0; quiet < 5 && Date.now() < end;) {
    await new Promise((r) => setTimeout(r, 10));
    quiet = _unanswered === 0 ? quiet + 1 : 0;
  }
}

after(async () => {
  // Drains dangling boot-chain promises (init.js's unawaited async IIFE and
  // its downstream fetch chains) against a still-valid document before
  // win.close() nulls it out from under them.
  if (_openWindows.size > 0) await requestsAnswered();
  for (const win of _openWindows) {
    try { win.close(); } catch { /* already torn down */ }
  }
  _openWindows.clear();
});

// Stubs for the vendored browser libs the app references at top level.
function installStubs(win, { fetchImpl } = {}) {
  win.marked = { setOptions() {}, parse: (s) => s };
  win.DOMPurify = { sanitize: (s) => s };
  win.hljs = { highlightElement() {}, highlightAuto: (s) => ({ value: s }) };
  win.katex = { renderToString: (s) => s };
  win.renderMathInElement = () => {};
  win.scrollTo = () => {};
  win.requestAnimationFrame = (cb) => setTimeout(cb, 0);
  win.cancelAnimationFrame = (id) => clearTimeout(id);
  if (!win.matchMedia) {
    win.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
  }
  win.EventSource = class { constructor() {} close() {} addEventListener() {} };
  if (!win.AbortController) win.AbortController = AbortController;   // node global
  // jsdom does not expose these on window; readSSE() needs TextDecoder to decode
  // a streamed fetch body.
  if (!win.TextDecoder) win.TextDecoder = TextDecoder;   // node global
  if (!win.TextEncoder) win.TextEncoder = TextEncoder;   // node global
  // jsdom's URL has no File-API static methods; blob-preview code (image
  // proxying, export links) calls these.
  if (!win.URL.createObjectURL) win.URL.createObjectURL = () => "blob:stub";
  if (!win.URL.revokeObjectURL) win.URL.revokeObjectURL = () => {};
  countRequests(win);
  win.fetch = fetchImpl
    || (async () => ({ ok: true, status: 200, json: async () => ({}), text: async () => "" }));
  // speechSynthesis: speak() calls are recorded in win.__spoken.
  win.__spoken = [];
  win.speechSynthesis = { speak: (u) => win.__spoken.push(u), cancel() {}, getVoices: () => [] };
  win.SpeechSynthesisUtterance = class { constructor(t) { this.text = t; } };
}

// The app/<name>.js sections, in load order. They share one global lexical
// environment, so this order must be preserved.
const APP_SCRIPTS = [
  "client-log", "helpers", "watch", "i18n-en", "i18n", "remedies", "icons", "picker", "theme", "logo", "tabs", "interrupted-pulls",
  "setup-card", "start-notes", "models-sidebar",
  "samplers", "chat", "chat-thinking", "media-gallery", "native-models", "native-workflows", "comfy-card", "image-inputs", "workflow-fields", "bugreport-attachments", "cmdk", "table-fit", "settings-perf", "memory-window", "settings-views", "settings-simple", "search-services",
  "coder-languages", "coder-steps", "schedule-answers", "coder", "slash", "handover", "init",
];

/**
 * A localStorage stand-in that throws (mirroring a real SecurityError - a
 * blocked/disabled store) for the given keys, and behaves as a normal
 * in-memory store - seeded from *seed* - for every other key. jsdom's own
 * Storage cannot be partially overridden (its methods are Proxy-trapped;
 * assigning e.g. `localStorage.getItem = fn` silently stores a value under
 * the key "getItem" instead of replacing the method), so a full replacement
 * object is used instead.
 */
class GuardedStorage {
  constructor(win, seed, blockedKeys) {
    this._win = win;
    this._data = { ...(seed || {}) };
    this._blocked = blockedKeys === true ? null : new Set(blockedKeys || []);
  }
  _blockedFor(key) { return this._blocked === null || this._blocked.has(key); }
  _throw() { throw new this._win.DOMException("Storage is blocked", "SecurityError"); }
  getItem(key) {
    if (this._blockedFor(key)) this._throw();
    return Object.prototype.hasOwnProperty.call(this._data, key) ? this._data[key] : null;
  }
  setItem(key, value) {
    if (this._blockedFor(key)) this._throw();
    this._data[key] = String(value);
  }
  removeItem(key) {
    if (this._blockedFor(key)) this._throw();
    delete this._data[key];
  }
  clear() { this._data = {}; }
  key(i) { return Object.keys(this._data)[i] ?? null; }
  get length() { return Object.keys(this._data).length; }
}

/**
 * Builds a jsdom window with the app scripts loaded and the DOMContentLoaded
 * init not run. Returns { dom, window }. Pass fetchImpl to control network.
 *
 * streams: true gives the page Response and ReadableStream, and *locks* as its
 * navigator.locks, so that app/watch.js keeps its connections in bounds.
 *
 * breakStorage: true blocks every localStorage key with a thrown
 * SecurityError; an array of key names blocks only those keys (everything
 * else - including anything in seedLocalStorage - reads/writes normally).
 * Use the array form to simulate storage that works in general but fails for
 * one specific read (a corrupted entry, a call mid-eviction), as opposed to
 * a store that is blocked outright.
 */
export function loadApp({ fetchImpl, url, shellToken, door, seedLocalStorage, breakStorage, streams, locks } = {}) {
  const html = read("index.html");
  const dom = new JSDOM(html, {
    // Pass url: "https://..." to exercise the HTTPS-only paths.
    url: url || "http://localhost:8642/",
    runScripts: "dangerously",   // execute scripts we inject (vendor src tags are not loaded)
    pretendToBeVisual: true,
  });
  const win = dom.window;
  _openWindows.add(win);   // closed in the after-hook so the process can exit
  installStubs(win, { fetchImpl });
  if (streams) {
    // What a browser has for streamed answers and jsdom has not. *locks* is the
    // navigator.locks of the page; windows given the same one share it.
    Object.assign(win, { Response, ReadableStream, AbortController, DOMException });
    if (locks) Object.defineProperty(win.navigator, "locks", { value: locks });
  }
  // Seeded before the app scripts run: helpers.js reads
  // window.__LOCALM_SHELL_TOKEN__ into a const at load.
  if (shellToken) win.__LOCALM_SHELL_TOKEN__ = shellToken;
  // What the server writes into the page of a server without an API key.
  if (door) win.__LOCALM_DOOR__ = door;
  if (breakStorage) {
    Object.defineProperty(win, "localStorage", {
      value: new GuardedStorage(win, seedLocalStorage, breakStorage), configurable: true,
    });
  } else if (seedLocalStorage) {
    // Also seeded before the app scripts run: some module-level state reads
    // localStorage at eval time.
    for (const [k, v] of Object.entries(seedLocalStorage)) win.localStorage.setItem(k, v);
  }

  // Injected in order as classic scripts: top-level function declarations land
  // on the window, top-level const/let in the shared global lexical environment.
  // The HTML's own <script src> tags are never fetched, so nothing auto-runs and
  // the DOMContentLoaded init does not re-run.
  for (const name of APP_SCRIPTS) {
    const script = win.document.createElement("script");
    script.textContent = readClassic(`app/${name}.js`);
    win.document.body.appendChild(script);
  }
  return { dom, window: win };
}

/**
 * Runs a snippet of code as a classic script in the window's realm. Top-level
 * `let`/`const` (pluginState, chat, ...) live in the shared global lexical
 * environment rather than on `window`, so they can only be set from another
 * classic script in the same realm.
 */
export function runScript(win, code) {
  const s = win.document.createElement("script");
  s.textContent = code;
  win.document.body.appendChild(s);
}

// The pages/<name>.js scripts, in load order. They share the realm's global
// lexical environment with the app scripts, so helpers ($, el, authHeaders,
// toast, ...) resolve by bare name.
const PAGE_SCRIPTS = [
  "dispatch", "models-remove", "models", "images", "plugins", "settings",
  "workflow", "music", "video", "knowledge",
];

/**
 * Loads the app scripts via loadApp, then the per-page scripts in the same
 * realm. The page scripts rely on helpers from the app scripts, so they run
 * after them, and their top-level `$("...").onclick = ...` wiring runs against
 * the real index.html elements. Takes and forwards the same options as loadApp,
 * plus beforePages(window), called before the page scripts run.
 * window.onViewShown, which the boot deep-link/restore path ends in, is
 * installed only by pages/dispatch.js, so that path needs this loader.
 */
export function loadAppWithPages(opts = {}) {
  const { dom, window } = loadApp(opts);
  if (opts.beforePages) opts.beforePages(window);
  for (const name of PAGE_SCRIPTS) {
    runScript(window, readClassic(`pages/${name}.js`));
  }
  return { dom, window };
}
