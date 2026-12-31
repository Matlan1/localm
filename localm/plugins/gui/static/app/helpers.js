// SPDX-License-Identifier: AGPL-3.0-or-later
/* localm GUI - shared helpers (split from app.js). Classic script: it
   shares the one global lexical environment with the other app/* and
   pages/* scripts, so every cross-section reference resolves by bare
   name exactly as before. */
"use strict";

// --- ES module imports ---
import { recordGuiError, setGuiErrorAuth } from "./client-log.js";
import { t, tOr } from "./i18n.js";
import { I18N_EN } from "./i18n-en.js";
import { isProgress, pageText, setReads } from "./remedies.js";

export const $ = (id) => document.getElementById(id);

// Read a JSON value from localStorage without letting a CORRUPT entry crash the
// caller. `JSON.parse(getItem(k) || "[]")` collapses two cases: a MISSING key
// (normal first run) and a PRESENT-but-malformed value (truncated write, quota
// loss, manual/extension edit). The `|| "[]"` only covers missing; a corrupt
// value still throws SyntaxError, and at module top level (chat.js state init)
// that aborts the whole ES-module graph, booting a blank shell with no recovery.
// Branch the two cases and surface corruption (rule 5: warn, do not swallow).
export function readStoredJSON(key, fallback) {
  let raw;
  try { raw = localStorage.getItem(key); }
  catch (e) { console.warn(`localm: localStorage unavailable for "${key}":`, e); return fallback; }
  if (raw === null) return fallback;                 // absent - the normal case
  try {
    return JSON.parse(raw);
  } catch (e) {
    console.warn(`localm: ignoring corrupt localStorage["${key}"] (kept a blank default):`, e);
    return fallback;
  }
}

/** Read a raw localStorage value, without letting a blocked or disabled
 *  store abort the caller. Returns *fallback* (default null) on any
 *  failure. */
export function safeStorageGet(key, fallback = null) {
  try { return localStorage.getItem(key); }
  catch (e) { console.warn(`localm: localStorage unavailable for "${key}":`, e); return fallback; }
}

/** Write a raw value to localStorage, without letting a blocked or disabled
 *  store abort the caller. Returns true on success, false otherwise. */
export function safeStorageSet(key, value) {
  try { localStorage.setItem(key, value); return true; }
  catch (e) { console.warn(`localm: could not save "${key}" to localStorage:`, e); return false; }
}

// AUD-INSTANCEID (canonical: see reconcileInstanceId below). localStorage is
// scoped by browser ORIGIN only, never by which backend DATA DIRECTORY runs
// behind it, and localm reuses the default port, so a fresh install can inherit
// a prior instance's origin and its localStorage bucket. Every key below is only
// meaningful for the connected backend, so all are wiped together when its
// instance id (served on /v1/config) does not match this origin's last-confirmed
// one. (localm.theme, localm.logoStyle, and the TTS voice picks are genuine
// device/browser preferences and are deliberately NOT in this list.)
//
// LM-DA-047: this list also doubles as the privacy-mode wipe list (chat.js's
// refreshCtxLimit) - both wipes must cover every key ANY call site writes only
// outside privacy mode, or a trace written before privacy mode was turned on
// survives it. Every such write goes through chat.js's lsSetScoped(key, value),
// which warns loudly (not silently) if `key` is missing here, and
// tests-js/privacy-scoped-keys.test.mjs source-scans every lsSetScoped call
// site and fails if one is missing - so the two lists (this one, and the set
// of actual write-gated call sites) cannot drift apart unnoticed again.
export const INSTANCE_SCOPED_KEYS = [
  "localm.conversations",
  "localm.chatOwner",
  "localm.activeView",
  "localm.coderCwd",
  "localm.kbAddPath",
  "localm.exportDir",
  "localm.convCollapsed",
  "localm.imgMoveDest",
  "localm.musicMoveDest",
  "localm.videoMoveDest",
  "localm.onboarded",
  "localm.webAccess",
  "localm.speakAloud",
  "localm.studioOpen",
  "localm.coderOpen",
  "localm.backendHintDismissed",
  "localm.recentErrors",
  "localm.thinkingTold",
];

export const INSTANCE_ID_KEY = "localm.instanceId";

/** True when this browser origin already confirmed the connected backend's id on
 *  an EARLIER /v1/config round trip. Gates every instance-scoped localStorage
 *  read that runs at boot BEFORE this page load's own round trip resolves (see
 *  init.js): a browser that never confirmed pairing with this exact backend must
 *  not trust, render, or upload data left by a different one at the same
 *  origin/port (AUD-INSTANCEID). */
export function instanceCacheTrusted() {
  try { return !!localStorage.getItem(INSTANCE_ID_KEY); }
  catch { return false; }
}

/** Reconcile the cached instance id against the one the connected backend just
 *  reported (cfg.instance_id from /v1/config). Returns one of three states -
 *  callers must not collapse them back into a boolean (that collapse is
 *  exactly what let an "unknown" read authorise an upload meant only for a
 *  "confirmed" one, AUD-INSTANCEID residual 2):
 *   - "confirmed": the cached id matches THIS backend - safe to render, merge
 *     AND upload.
 *   - "mismatched": the cache just belonged to a DIFFERENT backend, or had
 *     never been confirmed for this origin before (a brand-new pairing,
 *     exactly the cross-instance leak scenario) - every instance-scoped key is
 *     wiped before returning.
 *   - "unknown": a missing/falsy *serverInstanceId* (an older server that
 *     predates this field) or an unreadable localStorage means there is
 *     nothing to compare against - existing (optimistic) rendering is
 *     preserved, but callers must NOT treat this as a confirmed match for
 *     anything that writes data back to the backend. */
export function reconcileInstanceId(serverInstanceId) {
  if (!serverInstanceId) return "unknown";
  let cached;
  try { cached = localStorage.getItem(INSTANCE_ID_KEY); }
  catch { return "unknown"; }   // localStorage unavailable - nothing to protect or confirm
  if (cached === serverInstanceId) return "confirmed";
  for (const key of INSTANCE_SCOPED_KEYS) {
    try { localStorage.removeItem(key); } catch { /* best-effort wipe */ }
  }
  try { localStorage.setItem(INSTANCE_ID_KEY, serverInstanceId); }
  catch { /* storage full/blocked - callers still correct in-memory state */ }
  return "mismatched";
}

// S2: the API key is no longer kept in JS-readable localStorage. Open mode uses
// the per-process shell token (global, sent as a bearer HEADER); protected mode
// rides the HttpOnly session cookie (opaque session id, auto-sent same-origin)
// plus a session-DERIVED CSRF token authHeaders() reads from window.__LOCALM_CSRF__
// (fetched from GET /api/session).
// The page gets the token at its start, see _firstShellToken in init.js.
export let SHELL_TOKEN = window.__LOCALM_SHELL_TOKEN__ || "";

// Shell tokens this page sent before the current one.
const _previousShellTokens = new Set();

/** Make *token* the open-mode shell token authHeaders() sends. The token it
 *  replaces is remembered (see sentPreviousShellToken). An empty *token*, or
 *  the current one, changes nothing. */
export function setShellToken(token) {
  if (!token || token === SHELL_TOKEN) return;
  if (SHELL_TOKEN) _previousShellTokens.add(SHELL_TOKEN);
  SHELL_TOKEN = token;
  window.__LOCALM_SHELL_TOKEN__ = token;
}

export function readCookie(name) {
  const m = document.cookie.match(new RegExp("(?:^|; )" + name + "=([^;]*)"));
  if (!m) return "";
  // A cookie value is untrusted input. decodeURIComponent throws a URIError on
  // malformed percent-encoding; if that propagates authHeaders() throws, EVERY
  // fetch rejects unsent, and bootAuthProbe reports a reachable server as
  // "unreachable" (reconnect overlay, no way out). A bad cookie must never brick
  // the client, so decode best-effort and fall back to the raw value on failure.
  try { return decodeURIComponent(m[1]); }
  catch { return m[1]; }
}

// Extra headers naming the chat surface on a request to the chat routes; the
// server then records the exchange under the chat persistence override too.
export const CHAT_SURFACE_HEADERS = Object.freeze({ "X-Client-Id": "chat" });

export function authHeaders(extra = {}) {
  const h = { "Content-Type": "application/json", ...extra };
  const csrf = window.__LOCALM_CSRF__ || "";
  if (csrf) {
    // Session (cookie) mode: HttpOnly session cookie (auto-sent same-origin) + a
    // CSRF header. The token is DERIVED from the session server-side (fetched from
    // GET /api/session), NOT a readable cookie that could be cleared and desync
    // from the session (which 403'd every write - the reported bug). Do NOT also
    // send the shell-token bearer: the Authorization header wins over the cookie
    // server-side, and the open-mode shell token is rejected once auth is on.
    h["X-CSRF-Token"] = csrf;
  } else if (SHELL_TOKEN) {
    // Open mode: the per-process loopback shell token authorises local management.
    h["Authorization"] = "Bearer " + SHELL_TOKEN;
  }
  return h;
}
setGuiErrorAuth(() => authHeaders());

/** True when *headers* is a request header set WE built (authHeaders above) that
 *  carries the OPEN-MODE shell token as its credential.
 *
 *  The two auth modes are mutually exclusive by construction in authHeaders: a
 *  session sends `X-CSRF-Token` and deliberately NO bearer, open mode sends the
 *  shell bearer and has no CSRF token to send. So an Authorization header equal
 *  to our own shell token identifies an open-mode request exactly, and comparing
 *  the VALUE (not merely the presence of a bearer) keeps this from firing on some
 *  other caller's hand-built Authorization header.
 *
 *  Used by the 403 handler in init.js to tell "this process rotated the shell
 *  token out from under us" apart from every other reason a request can 403. */
export function sentShellToken(headers) {
  if (!SHELL_TOKEN || !headers) return false;
  const auth = headers instanceof Headers
    ? headers.get("Authorization")
    : (typeof headers === "object" ? headers["Authorization"] : null);
  return auth === "Bearer " + SHELL_TOKEN;
}

/** True when *headers* carries, as its bearer, a shell token this page used
 *  before setShellToken() replaced it. */
export function sentPreviousShellToken(headers) {
  if (!headers || !_previousShellTokens.size) return false;
  const auth = headers instanceof Headers
    ? headers.get("Authorization")
    : (typeof headers === "object" ? headers["Authorization"] : null);
  return typeof auth === "string" && auth.startsWith("Bearer ")
    && _previousShellTokens.has(auth.slice(7));
}

// Fetch the CSRF token for the current session and stash it for authHeaders().
// The token is an HMAC of the session computed server-side, so it is always in
// lockstep with the session cookie - there is no separate cookie to fall out of
// sync. Called at boot and by the 403-CSRF self-heal. Returns the token or "".
// Also stashes the answer's `required` as window.__LOCALM_AUTH_REQUIRED__ (false:
// no key is configured and Require an API key is off; left unchanged when the
// answer has no boolean `required`).
export async function refreshCsrf() {
  try {
    const r = await fetch("/api/session", { cache: "no-store" });
    if (!r.ok) return "";
    const j = await r.json();
    window.__LOCALM_CSRF__ = (j && j.csrf) || "";
    if (j && j.core) setReads(j.core);
    if (j && typeof j.required === "boolean") window.__LOCALM_AUTH_REQUIRED__ = j.required;
    return window.__LOCALM_CSRF__;
  } catch {
    return "";
  }
}

/** Mark *btn* busy (disabled, aria-busy="true") or idle again. No-op without a button. */
export function setBusy(btn, busy) {
  if (!btn) return;
  btn.disabled = !!busy;
  if (busy) btn.setAttribute("aria-busy", "true");
  else btn.removeAttribute("aria-busy");
}

/** The entry of the plugin *name* in /api/capabilities ({installed, enabled, active,
 *  ...}), or null when the list does not name it or could not be read. Never throws. */
export async function pluginEntry(name) {
  try {
    const r = await fetch("/api/capabilities", { headers: authHeaders() });
    if (!r.ok) return null;
    const data = await r.json();
    return (data.plugins || []).find((p) => p && p.name === name) || null;
  } catch {
    return null;
  }
}

/** Run the async *work* with *btn* disabled and showing *label*; the button's
 *  text and enabled state are restored afterwards, also when *work* throws, and
 *  left alone when the button has left the page. With no button, runs *work*
 *  as is. Returns what *work* returns.
 *
 *  *work* is given `asking`: it runs the async function passed to it, a question to
 *  the user, with the button's own text back on it, and returns what that returns.
 *  The button stays disabled: a disabled button is how others see that *work* runs. */
export async function whileBusy(btn, label, work) {
  if (!btn) return work((question) => question());
  const prevText = btn.textContent;
  const prevDisabled = btn.disabled;
  btn.disabled = true;
  btn.textContent = label;
  try {
    return await work(async (question) => {
      btn.textContent = prevText;
      try {
        return await question();
      } finally {
        btn.textContent = label;
      }
    });
  } finally {
    if (btn.isConnected) {
      btn.disabled = prevDisabled;
      btn.textContent = prevText;
    }
  }
}

/** Show *text* as an error message in *target* (when given) and record it the way an
 *  error toast is recorded: the Recent errors list and the server log. Nothing is
 *  recorded when *target* already shows exactly this text. */
export function showInlineError(target, text, source = "inline") {
  const msg = pageText(text);
  if (target) {
    if (target.textContent === msg) return;
    target.textContent = msg;
  }
  recordGuiError(msg, source);
}

export const TOAST_ERROR_STACK_MAX = 3;
// Undismissed error toasts kept for the "+N more" count; the oldest go first.
export const TOAST_ERROR_KEEP_MAX = 50;
// How long an info toast is shown, in ms.
export const TOAST_INFO_MS = 3500;
// How long an error toast is shown: TOAST_ERROR_MIN_MS plus TOAST_ERROR_MS_PER_CHAR
// per character of its text, at most TOAST_ERROR_MAX_MS.
export const TOAST_ERROR_MIN_MS = 8000;
export const TOAST_ERROR_MS_PER_CHAR = 60;
export const TOAST_ERROR_MAX_MS = 30000;
// Undismissed error toasts, oldest first:
// { text, count, remaining (ms left), since (when its timer started), timer }.
let _toastErrors = [];
// The element that had focus before focus moved into the error stack.
let _toastErrorFocusReturn = null;
// The error toast to announce on the next render (the one just added or raised).
let _toastErrorAnnounce = null;
// Whether the pointer is over, or focus is inside, the error stack.
const _toastErrorHold = { hover: false, focus: false };

/** How long, in ms, the error toast *text* stays on screen while nobody points
 *  at or focuses the error stack. Grows with the length of the text. */
export function errorToastLifetimeMs(text) {
  const len = String(text ?? "").length;
  return Math.min(TOAST_ERROR_MAX_MS, TOAST_ERROR_MIN_MS + TOAST_ERROR_MS_PER_CHAR * len);
}

/** Show *msg* as a toast and return a function that takes it back off screen.
 *
 *  An info toast replaces the previous info toast and hides after TOAST_INFO_MS.
 *  An error toast (isError true) joins the error stack (the newest
 *  TOAST_ERROR_STACK_MAX shown, the rest counted in a "+N more" row); an error
 *  equal to one already on the stack raises that one's count and restarts its
 *  time instead. It hides after errorToastLifetimeMs(text), counted only while
 *  the pointer is not over the stack and focus is not inside it, or earlier when
 *  its close button, Escape or the returned function removes it. Every error is
 *  recorded in the recent errors list and the server log, and stays there when
 *  its toast goes. #toast always holds the latest message and carries the
 *  "error" class for an error; it is shown only for an info toast.
 *
 *  The returned function, for a caller whose cause has passed, removes this
 *  toast if it is still shown: for an error, the stack entry with this text
 *  (whoever raised it); for an info toast, only while it is still the current
 *  one.
 *
 *  A message of the server in *msg* is shown as pageText() says it, unless *asIs*
 *  is true: then *msg* holds words a person wrote. *recorded* is what the recent errors
 *  list and the server log get in its place, for a *msg* with something private. */
export function toast(msg, isError = false, asIs = false, recorded = "") {
  const el = $("toast");
  const text = asIs ? String(msg ?? "") : pageText(msg);
  el.textContent = text;
  clearTimeout(el._t);
  if (isError) {
    el.className = "error";
    showErrorToast(text);
    recordGuiError(recorded || text, "toast");
    return () => dismissErrorToast(text);
  }
  el.className = "show";
  const timer = setTimeout(() => (el.className = ""), TOAST_INFO_MS);
  el._t = timer;
  return () => {
    if (el._t !== timer || el.className !== "show") return;
    clearTimeout(timer);
    el.className = "";
  };
}

function _errorToastsHeld() {
  return _toastErrorHold.hover || _toastErrorHold.focus;
}

// Start the timer of *entry* unless the stack is held or it already runs.
function _armErrorToast(entry) {
  if (entry.timer || _errorToastsHeld()) return;
  entry.since = Date.now();
  entry.timer = setTimeout(() => {
    entry.timer = null;
    if (!_toastErrors.includes(entry)) return;
    _toastErrors = _toastErrors.filter((e) => e !== entry);
    renderErrorToasts();
  }, Math.max(0, entry.remaining));
}

// Stop the timer of *entry*, keeping the time it has left.
function _pauseErrorToast(entry) {
  if (!entry.timer) return;
  clearTimeout(entry.timer);
  entry.timer = null;
  entry.remaining -= Date.now() - entry.since;
}

// Record a change of the hover or focus hold, and pause or resume every timer.
function _setErrorToastHold(kind, on) {
  const was = _errorToastsHeld();
  _toastErrorHold[kind] = on;
  const now = _errorToastsHeld();
  if (was === now) return;
  for (const entry of _toastErrors) {
    if (now) _pauseErrorToast(entry);
    else _armErrorToast(entry);
  }
}

/** Put *text* on the error toast stack (or raise the count of the same error
 *  already there and restart its time) without recording it anywhere. */
export function showErrorToast(text) {
  const i = _toastErrors.findIndex((e) => e.text === text);
  let entry;
  if (i >= 0) {
    [entry] = _toastErrors.splice(i, 1);
    entry.count += 1;
    _pauseErrorToast(entry);
    _toastErrors.push(entry);
  } else {
    entry = { text, count: 1, remaining: 0, since: 0, timer: null };
    _toastErrors.push(entry);
    if (_toastErrors.length > TOAST_ERROR_KEEP_MAX) _pauseErrorToast(_toastErrors.shift());
  }
  entry.remaining = errorToastLifetimeMs(text);
  _armErrorToast(entry);
  _toastErrorAnnounce = text;
  renderErrorToasts();
}

/** Remove the error toast for *text* from the stack. */
export function dismissErrorToast(text) {
  for (const e of _toastErrors) if (e.text === text) _pauseErrorToast(e);
  _toastErrors = _toastErrors.filter((e) => e.text !== text);
  renderErrorToasts();
}

/** Remove every error toast from the stack. */
export function dismissAllErrorToasts() {
  for (const e of _toastErrors) _pauseErrorToast(e);
  _toastErrors = [];
  renderErrorToasts();
}

/** The error toasts on the stack, oldest first, as `{ text, count }` copies. */
export function errorToasts() {
  return _toastErrors.map((e) => ({ text: e.text, count: e.count }));
}

// Focus the next close button, or, when the stack is empty, the element that had
// focus before focus moved into the stack.
function _focusNextErrorClose(box) {
  const next = box.querySelector(".toast-error-close");
  if (next) { next.focus(); return; }
  const back = _toastErrorFocusReturn;
  _toastErrorFocusReturn = null;
  if (back && back.isConnected && typeof back.focus === "function") back.focus();
}

/** Render the error toast stack into #toast-errors. */
export function renderErrorToasts() {
  const box = $("toast-errors");
  if (!box) return;
  if (!box._focusReturnWatched) {
    box._focusReturnWatched = true;
    box.addEventListener("focusin", (e) => {
      if (e.relatedTarget && !box.contains(e.relatedTarget)) _toastErrorFocusReturn = e.relatedTarget;
      _setErrorToastHold("focus", true);
    });
    box.addEventListener("focusout", (e) => {
      if (!e.relatedTarget || !box.contains(e.relatedTarget)) _setErrorToastHold("focus", false);
    });
    box.addEventListener("mouseenter", () => _setErrorToastHold("hover", true));
    box.addEventListener("mouseleave", () => _setErrorToastHold("hover", false));
  }
  const focused = box.contains(document.activeElement)
    ? document.activeElement.closest(".toast-error")?.dataset.text : undefined;
  const announce = _toastErrorAnnounce;
  _toastErrorAnnounce = null;
  box.replaceChildren();
  const shown = _toastErrors.slice(-TOAST_ERROR_STACK_MAX);
  const hidden = _toastErrors.length - shown.length;
  if (hidden > 0) {
    const row = el("div", "toast-error toast-error-more");
    const more = el("button", "toast-error-more-btn", t("toast.moreErrors", { count: hidden }));
    more.type = "button";
    more.onclick = () => { if (typeof window.openRecentErrors === "function") window.openRecentErrors(); };
    const all = el("button", "toast-error-dismiss-all", t("toast.dismissAll"));
    all.type = "button";
    all.onclick = () => dismissAllErrorToasts();
    row.append(more, all);
    box.appendChild(row);
  }
  for (const entry of shown) {
    const item = el("div", "toast-error");
    item.dataset.text = entry.text;
    if (entry.text === announce) item.setAttribute("role", "alert");
    const text = el("span", "toast-error-text", entry.text);
    item.appendChild(text);
    if (entry.count > 1) item.appendChild(el("span", "toast-error-count", t("toast.repeatCount", { count: entry.count })));
    const close = el("button", "toast-error-close", "×");
    close.type = "button";
    close.setAttribute("aria-label", t("toast.dismissError"));
    close.title = t("toast.dismissError");
    close.onclick = () => { dismissErrorToast(entry.text); _focusNextErrorClose(box); };
    item.appendChild(close);
    item.addEventListener("keydown", (e) => {
      if (e.key !== "Escape") return;
      e.preventDefault();
      e.stopPropagation();
      dismissErrorToast(entry.text);
      _focusNextErrorClose(box);
    });
    box.appendChild(item);
    if (focused === entry.text) close.focus();
  }
  box.hidden = _toastErrors.length === 0;
  if (box.hidden) _setErrorToastHold("hover", false);
  if (!box.contains(document.activeElement)) _setErrorToastHold("focus", false);
}

marked.setOptions({ breaks: true });

/** Split leading <think>…</think> reasoning from the visible reply.
 *  Handles a still-open block during streaming. */
export function splitThink(text) {
  const src = text || "";
  const lone = splitLoneClose(src);
  if (lone) return { think: lone.think.trim(), open: false, rest: lone.rest };
  const b = findThinkBlock(src, 0);
  if (!b) return { think: null, open: false, rest: src };
  return {
    think: src.slice(b.bodyStart, b.bodyEnd).trim(),
    open: !b.closed,
    rest: src.slice(0, b.start) + src.slice(b.end),
  };
}

/** The text renderMarkdown draws while a reply streams: the reasoning wrapped
 *  as a <think> block that stays open until the answer's first character
 *  arrives, so the box reads "Thinking..." (and open) while the model reasons
 *  and "Thoughts" once it answers. `ended` closes the block for a turn that is
 *  over without having answered. */
export function liveThinkText(reasoning, content, ended = false) {
  const lone = splitLoneClose(content || "");
  if (lone) {
    reasoning = [reasoning, lone.think.trim()].filter(Boolean).join("\n");
    content = lone.rest.replace(/^\s+/, "");
  }
  if (!reasoning) return content;
  const open = "<think>\n" + reasoning;
  return content || ended ? open + "\n</think>\n" + (content || "") : open;
}

/** *text* with every fenced block and inline code span overwritten by spaces
 *  (same length), so a tag inside code is never mistaken for a real one. */
function maskCode(text) {
  return text.replace(/(`{3,})[\s\S]*?(?:\1|$)|(`+)[^`\n][\s\S]*?\2(?!`)/g, (m) => " ".repeat(m.length));
}

/** First reasoning block in *src* at or after *from*, or null.
 *  The opening `<think>` is searched with code masked, so a tag quoted in code
 *  is not an opener. The closing `</think>` is searched in the raw text, so an
 *  unbalanced backtick inside the reasoning cannot hide it.
 *  A tag set off inside a line of text (a space, quote or bracket before it) is
 *  a mention, not an opener, unless its block is closed and a line break follows
 *  the tag.
 *  Returns {start, bodyStart, bodyEnd, end, closed}; an unclosed block runs to
 *  the end of *src*. See test "an unbalanced backtick in the reasoning does not
 *  swallow the answer". */
function findThinkBlock(src, from) {
  const masked = maskCode(src.slice(from));
  for (let i = masked.indexOf("<think>"); i >= 0; i = masked.indexOf("<think>", i + 7)) {
    const start = from + i;
    const bodyStart = start + 7;
    const close = src.indexOf("</think>", bodyStart);
    const line = src.slice(Math.max(from, src.lastIndexOf("\n", start - 1) + 1), start);
    const mention = line.trim() && /[\s"'\u201c\u2018([{*_]$/.test(line) &&
      (close < 0 || !/^[ \t]*\r?\n/.test(src.slice(bodyStart)));
    if (mention) continue;
    if (close < 0) return { start, bodyStart, bodyEnd: src.length, end: src.length, closed: false };
    return { start, bodyStart, bodyEnd: close, end: close + 8, closed: true };
  }
  return null;
}

/** A reply whose reasoning the model ended with a `</think>` it never opened
 *  (its template opens the reasoning for it, or it left the opening marker out):
 *  {think, rest} split at the last such close that starts its line and stands
 *  outside code, before any `<think>`; null when there is none. A close within
 *  a line of text is a mention. The rule of textnorm.LoneThinkClose, with
 *  maskCode's code spans: an inline span here needs its closing backticks,
 *  where the server, reading a stream, holds an unclosed one open until a
 *  blank line. */
export function splitLoneClose(src) {
  const masked = maskCode(src);
  const opener = masked.indexOf("<think>");
  const head = opener < 0 ? masked : masked.slice(0, opener);
  const closes = [];
  for (let i = head.indexOf("</think>"); i >= 0; i = head.indexOf("</think>", i + 8)) {
    if (/^[ \t]*$/.test(src.slice(src.lastIndexOf("\n", i - 1) + 1, i))) closes.push(i);
  }
  if (!closes.length) return null;
  let think = "";
  let last = 0;
  for (const i of closes) { think += src.slice(last, i); last = i + 8; }
  return { think, rest: src.slice(last) };
}

/** Reply text with reasoning blocks removed - what gets sent back to the
 *  model on later turns. */
export function stripThink(text) {
  const lone = splitLoneClose(text || "");
  const src = lone ? lone.rest : (text || "");
  let out = "";
  let last = 0;
  for (let b = findThinkBlock(src, 0); b; b = findThinkBlock(src, last)) {
    out += src.slice(last, b.start);
    last = b.end;
  }
  return (out + src.slice(last)).trim();
}

/** Regex source of one tool-call wrapper tag: `<tool_call>`, `</tool_call>`, the
 *  |-piped finetune forms (`<|tool_call|>`, `<tool_call|>`) and the bracket tags
 *  `[tool_call]` / `[/tool_call]` in any letter case. An opening tag of one form
 *  pairs with a closing tag of any other. */
export const TOOL_CALL_DELIM =
  String.raw`(?:<\|?\/?tool_call\|?>|\[\/?[Tt][Oo][Oo][Ll]_[Cc][Aa][Ll][Ll]\])`;

// The value of a tool call's query/queries/url/urls argument: one string or an
// array of strings. String-aware and linear: the text is model output.
const _CALL_ARG =
  /"(?:queries|query|urls|url)"\s*:\s*(\[\s*(?:"(?:[^"\\]|\\.)*"\s*(?:,\s*)?)*\]|"[^"]*")/g;

/** The questions or URLs a raw tool-call *block* names, each on one line. */
function _callArgs(block) {
  const out = [];
  for (const m of block.matchAll(_CALL_ARG)) {
    for (const s of m[1].matchAll(/"((?:[^"\\]|\\.)*)"/g)) {
      const value = s[1].replace(/\s+/g, " ").trim();
      if (value) out.push(value);
    }
  }
  return out;
}

/** Replace a raw tool-call block with a compact note. Runs in the DISPLAY and on
 *  the assistant history RE-SENT to the model, so a model never sees its own raw
 *  control tokens echoed back (feeding `<|tool_call>` markers back destabilised
 *  some finetunes into repetition - CHAT-TOOL-1). Matches every dialect
 *  `parseWebCall` EXECUTES (`<tool_call>`, the |-piped `<|tool_call|>` wrappers,
 *  the Gemma `call:{...}` prefix); name/query use tolerant regexes (inner JSON is
 *  often single-quoted / trailing-comma'd) so anything that ran is defanged too. */
export function formatToolCalls(text) {
  return (text || "").replace(
    new RegExp(TOOL_CALL_DELIM + "[\\s\\S]*?" + TOOL_CALL_DELIM, "g"),
    (block) => {
      const name = (block.match(/"name"\s*:\s*"(\w+)"/) || [])[1] || "";
      const args = _callArgs(block);
      const arg = args.join(name === "fetch_url" ? ", " : '", "');
      const what =
        name === "web_search" ? t("common.toolCall.webSearch", { arg }) :
        name === "fetch_url"  ? t("common.toolCall.readPage", { arg: arg || "" }) :
        arg ? t("common.toolCall.webRequest", { arg }) : t("common.toolCall.webRequestBare");
      return `\n> 🌐 *${what}*\n`;
    });
}

/** Remove the Qwen3-ASR transcript prefix (`language English<asr_text>`) and any
 *  stray `<asr_text>` tag from *text*. Used for display, Copy, Speak and the
 *  stored reply. */
export function stripAsrPrefix(text) {
  return (text || "")
    .replace(/language [^<\n]{0,40}<asr_text>/g, "")
    .replace(/<asr_text>/g, "");
}

/** Last-resort client scrub of model-internal control markers. The backend
 *  (localm/inference/textnorm.py) normalises these, but a third-party or
 *  plugged-in backend might not, so the GUI never renders raw channel tokens.
 *  Mirrors the server regexes; runs on the full accumulated text so there is no
 *  streaming-boundary concern here. */
export function scrubMarkers(text) {
  return stripAsrPrefix(text)
    .replace(/<\|"\|>/g, '"')
    .replace(/<\|?\s*channel\s*\|?>(thought|thinking|analysis|reasoning|commentary|reflection)\n?(<\|?\s*message\s*\|?>)?/g, "<think>\n")
    .replace(/<\s*channel\s*\|>|<\|?\s*channel\s*\|?>final\n?(<\|?\s*message\s*\|?>)?/g, "\n</think>\n")
    .replace(/<\|?\s*channel\s*\|?>|<\s*channel\s*\|>|<\|?\s*message\s*\|?>|<\|start\|>(assistant|user|system)?|<\|return\|>|<\|turn>(user|model|assistant|system)?\n?|<turn\|>|<\|tool>|<tool\|>|<\|think\|>|<think\|>|<unused\d+>?|\[TOOL_CALLS\]/g, "");
}

/** Point every REMOTE <img> in a rendered reply at localm's own image proxy, so
 *  the browser never contacts the remote host.
 *
 *  The shell's CSP is `img-src 'self' data: blob:`, so a model-linked remote
 *  image simply does not load - the one place localm rendered less than the
 *  comparable UIs do. They close it by letting the browser fetch the image
 *  directly, which hands the remote host the user's IP, User-Agent and referrer.
 *  This closes it without that: /api/image-proxy fetches server-side through the
 *  same netpolicy path as every other outbound request.
 *
 *  DELIBERATELY UNCONDITIONAL - the server decides, not this function. The
 *  feature is off by default and the route 403s until the owner turns it on, so
 *  a default install renders exactly as before (a broken image, same as today).
 *  Reading a config flag here instead would mean baking it into the page at load
 *  and going stale the moment the user toggles the setting, and would put a
 *  security decision in the browser where it cannot be enforced.
 *
 *  THAT HOLDS FOR THE `ask` STATE TOO, which is why the prompt is driven by the
 *  route's 428 rather than by this function reading the mode. The client never
 *  learns what the setting says; it attempts, and the answer it gets IS the
 *  current setting. *scope* identifies the conversation the render belongs to,
 *  and is what keeps one conversation's answers out of another's - see
 *  _imgOriginConsent.
 *
 *  Runs AFTER sanitisation, and only ever REPLACES a src attribute with a
 *  same-origin URL built through encodeURIComponent - it inserts no markup, so
 *  it is not a sanitize-then-modify hazard. data:, blob: and relative/same-origin
 *  sources are left exactly as they are: they already load, and routing them
 *  through the proxy would be a pointless round trip. */
/** remote href -> blob: URL once fetched, or the in-flight Promise for it.
 *
 *  Keyed on the URL, NOT on the element, and that is load-bearing rather than an
 *  optimisation: renderMarkdown reassigns innerHTML on every streamed chunk, so
 *  the <img> is a BRAND NEW element each time and any per-element "already done"
 *  flag is destroyed with its predecessor. Measured before this existed: three
 *  renders of one reply produced three fetches, so a streaming reply would have
 *  re-fetched every image on every token. The cache also removes the flicker of
 *  an image blanking and reloading mid-stream. */
const _imgProxyCache = new Map();
const _IMG_PROXY_CACHE_MAX = 64;

/** WHAT THE READER HAS AGREED TO, for the `ask` state of the setting.
 *
 *  Keyed on (scope, origin); the value is the reader's answer, TRUE OR FALSE.
 *  Both, because per-origin has to mean both: remembering only the yes left a
 *  refused host re-opening the dialog for its every other image.
 *
 *  The scope is the conversation the render belongs to (renderMarkdown's
 *  `imageScope` option), so a decision taken in one conversation is NOT VISIBLE
 *  in another - the
 *  cross-conversation leak is unrepresentable rather than prevented by a reset
 *  that a future seventh way of switching conversation could miss.
 *
 *  THE LIFETIME IS THIS MAP'S OWN: one page session. It is never written to
 *  localStorage, sessionStorage or the server, so a reload asks again, and a
 *  consent decision cannot outlive the context it was given in. It is also
 *  dropped by clearImageProxyCache(), which every settings save calls.
 *
 *  ORIGIN, not URL, and that is the decision rather than an optimisation: the
 *  exfiltration payload is IN the URL, so one prompt per URL would be one
 *  mis-click chance per exfiltration attempt. An origin is also the thing a
 *  reader can actually reason about.
 *
 *  A remembered NO can never keep an image out once the setting is `on`: it is
 *  only ever consulted on the route's 428, and `on` does not raise one. */
const _imgOriginConsent = new Map();
/** Dialogs are serialised through this: openModal drives a SINGLE #modal
 *  element, so two overlapping asks would leave the second silently replacing
 *  the first and the first's promise resolving off the wrong buttons. */
let _imgConsentQueue = Promise.resolve();
/** The ask waiting or open for each (scope, origin) key, so every image from
 *  one host shares one dialog and one answer, a closed dialog included. */
const _imgConsentPending = new Map();

function _consentKey(scope, origin) {
  // JSON rather than a delimiter: an origin cannot collide with a scope
  // whatever either of them contains, with no separator to reason about.
  return JSON.stringify([scope || "", origin]);
}

/** Drop every cached proxied image, release its object URL, and forget every
 *  per-origin consent.
 *
 *  MUST be called when the remote-image setting may have changed. Without it the
 *  OFF switch does not take effect for anything already on screen: the route
 *  starts refusing, but a cached blob keeps rendering for the REST OF THE PAGE
 *  SESSION, including in a conversation the user has not opened yet. That is the
 *  same staleness the response's `no-store` was added to fix, and strictly worse
 *  - a session outlasts the five minutes that was judged unacceptable there.
 *  Closing the HTTP cache while leaving this one open fixed half the defect.
 *
 *  Consent goes with it, for the same reason and on the same terms: the setting
 *  that governs asking may just have moved, so the safe reading of a save is
 *  that every earlier answer is stale. It costs one re-prompt, and the
 *  alternative is deciding which key moved, which puts a security decision
 *  behind a diff. */
export function clearImageProxyCache() {
  for (const v of _imgProxyCache.values()) {
    if (typeof v === "string") URL.revokeObjectURL(v);
  }
  _imgProxyCache.clear();
  _imgOriginConsent.clear();
}
window.clearImageProxyCache = clearImageProxyCache;

/** Ask the reader whether to load images from ONE origin in ONE conversation.
 *
 *  Resolves true ("Show images from this site"), false ("Do not load") or null
 *  when the dialog was closed without an answer (the x, or Escape); never
 *  rejects. Built on openModal like confirmDanger and promptText rather than
 *  window.confirm, which is suppressed outright in some mobile / PWA browsers:
 *  there it returns undefined with no error.
 *
 *  A close through the shared modal chrome is detected by polling for
 *  display:none - the same pattern promptText and the missing-model modal use. */
function askOriginConsent(origin) {
  return new Promise((resolve) => {
    let settled = false;
    let watch = null;
    const finish = (value) => {
      if (settled) return;
      settled = true;
      if (watch) clearInterval(watch);
      $("modal").style.display = "none";
      resolve(value);
    };
    openModal(t("common.imageConsent.title"), (body) => {
      body.appendChild(el("p", "", t("common.imageConsent.body", { origin })));
      body.appendChild(el("p", "", t("common.imageConsent.remember")));
      const row = el("div", "actions");
      const no = el("button", "btn-secondary", t("common.imageConsent.decline"));
      no.onclick = () => finish(false);
      const yes = el("button", "btn-secondary", t("common.imageConsent.allow"));
      yes.onclick = () => finish(true);
      row.appendChild(no);
      row.appendChild(yes);
      body.appendChild(row);
    });
    watch = setInterval(() => {
      if ($("modal").style.display === "none") finish(null);
    }, 200);
  });
}

/** The reader's answer for one scope+origin: the remembered one if there is one,
 *  otherwise a dialog. Serialised so only one is ever open, and shared by every
 *  request for the same key while it waits or is open (_imgConsentPending), so
 *  ten images from one host get one dialog. Resolves true, false or null (the
 *  dialog was closed without an answer). An allow or a "Do not load" is
 *  remembered; a closed dialog is not, so a later request asks again. */
function requestOriginConsent(scope, origin) {
  const key = _consentKey(scope, origin);
  if (_imgOriginConsent.has(key)) return Promise.resolve(_imgOriginConsent.get(key));
  if (_imgConsentPending.has(key)) return _imgConsentPending.get(key);
  const p = _imgConsentQueue
    .then(() => (_imgOriginConsent.has(key)
      ? _imgOriginConsent.get(key)
      : askOriginConsent(origin).then((ok) => {
        if (ok !== null) _imgOriginConsent.set(key, ok);
        return ok;
      })))
    .catch(() => null)
    .finally(() => _imgConsentPending.delete(key));
  _imgConsentPending.set(key, p);
  // The QUEUE swallows the answer: a declined ask must not stop the next one.
  _imgConsentQueue = p.then(() => undefined, () => undefined);
  return p;
}

function _rememberProxiedImage(href, objUrl) {
  if (_imgProxyCache.size >= _IMG_PROXY_CACHE_MAX) {
    const oldest = _imgProxyCache.keys().next().value;
    const stale = _imgProxyCache.get(oldest);
    _imgProxyCache.delete(oldest);
    // Only a settled entry holds a revocable URL; an in-flight Promise does not.
    if (typeof stale === "string") URL.revokeObjectURL(stale);
  }
  _imgProxyCache.set(href, objUrl);
}

/** A refusal the PROXY ROUTE issued, carrying the reason it gave. Distinct from a
 *  transport failure, which arrives at the same catch as an ordinary Error. */
class ImageProxyRefused extends Error {
  constructor(status, detail) {
    super(detail || ("HTTP " + status));
    this.status = status;
    this.detail = detail || "";
  }
}

/** The reader answered "do not load" for this origin in this conversation. Not
 *  a failure of anything - the feature working - so it says so in its own
 *  words rather than borrowing the route's. */
class ImageOriginDeclined extends Error {
  constructor(origin) {
    super("declined: " + origin);
    this.origin = origin;
  }
}

/** The reader closed the question for this origin without answering. */
class ImageOriginCancelled extends Error {
  constructor(origin) {
    super("cancelled: " + origin);
    this.origin = origin;
  }
}

/** One sentence saying why an image did not load, for the placeholder below. */
function proxyRefusalText(e) {
  if (e instanceof ImageOriginDeclined) {
    return t("common.imageProxy.declined", { origin: e.origin });
  }
  if (e instanceof ImageOriginCancelled) {
    return t("common.imageProxy.cancelled", { origin: e.origin });
  }
  if (e instanceof ImageProxyRefused) {
    if (e.detail) return e.detail;
    if (e.status === 403) return t("common.imageProxy.refused");
    return t("common.imageProxy.failed", { status: e.status });
  }
  return t("common.imageProxy.unreachable");
}

/** One attempt at the proxy route. *consented* adds the reader's per-origin
 *  answer for the `ask` state; it is ignored by every other state, and it can
 *  only ever reach what `on` would have reached anyway. */
function _requestProxiedImage(href, consented) {
  return fetch("/api/image-proxy?url=" + encodeURIComponent(href)
               + (consented ? "&consent=1" : ""),
               { headers: authHeaders() })
    .then(async (r) => {
      if (r.ok) return r.blob();
      // The route answers with a REASON, and each one is different work for
      // the user: the feature is off (and which setting turns it on), this site
      // has not been allowed in this conversation, the host is not on their own
      // net_allow list, the image is over the size cap, the response was not an
      // image. Read it here, because after this it is gone.
      let detail = "";
      try { detail = (await r.json()).detail || ""; } catch { /* no JSON body */ }
      return Promise.reject(new ImageProxyRefused(r.status, detail));
    });
}

/** Fetch one remote image through the proxy, asking the reader about its ORIGIN
 *  first if the route says the setting requires it.
 *
 *  Resolves to a blob: URL, or to `{failed, reason, declined, cancelled}` - it
 *  never rejects, because the caller renders the reason either way. `cancelled`
 *  means the reader closed the question without answering.
 *
 *  428 means the setting is `ask` and this origin has no answer yet, and it is
 *  raised BEFORE the route fetches anything, so nothing has reached the remote
 *  host at the point the dialog opens. */
function _proxyImage(href, origin, scope) {
  const consented = _imgOriginConsent.get(_consentKey(scope, origin)) === true;
  return _requestProxiedImage(href, consented)
    .catch((e) => {
      if (!(e instanceof ImageProxyRefused) || e.status !== 428) throw e;
      return requestOriginConsent(scope, origin).then((ok) => {
        if (ok === null) throw new ImageOriginCancelled(origin);
        if (!ok) throw new ImageOriginDeclined(origin);
        return _requestProxiedImage(href, true);
      });
    })
    .then((blob) => {
      const objUrl = URL.createObjectURL(blob);
      _rememberProxiedImage(href, objUrl);
      return objUrl;
    })
    .catch((e) => {
      const declined = e instanceof ImageOriginDeclined;
      const cancelled = e instanceof ImageOriginCancelled;
      // Forget it so a later render may retry, except after a "Do not load" or
      // a closed question: those stay cached for this URL, so a streamed
      // re-render does not ask again. A closed question is asked again from its
      // placeholder's "Ask again" button, or by another image from that origin.
      if (!declined && !cancelled) _imgProxyCache.delete(href);
      return { failed: true, declined, cancelled, reason: proxyRefusalText(e) };
    });
}

/** Replace a remote image that did not load with a visible note saying so.
 *
 *  Builds the node with createElement/textContent and never assigns markup, so
 *  it stays outside the sanitize-then-modify hazard the surrounding function is
 *  careful about. The model's alt text is carried along as TEXT.
 *  See "a refused image says why" in tests-js/image-proxy-rewrite.test.mjs. */
function showBlockedImage(img, reason, retry) {
  const note = el("span", "img-blocked");
  note.dataset.lmProxySrc = img.dataset.lmProxySrc || "";
  note.dataset.lmProxyFailed = "1";
  note.title = reason;
  const alt = (img.getAttribute("alt") || "").trim();
  note.appendChild(el("span", "img-blocked-label",
                      alt ? t("common.image.notShownWithAlt", { alt }) : t("common.image.notShown")));
  note.appendChild(el("span", "img-blocked-why", reason));
  if (retry) {
    const again = el("button", "btn-secondary img-blocked-retry", t("common.imageConsent.askAgain"));
    again.type = "button";
    again.onclick = () => { again.disabled = true; retry(note); };
    note.appendChild(again);
  }
  if (img.parentNode) img.parentNode.replaceChild(note, img);
}

function proxyRemoteImages(root, scope) {
  // srcset FIRST, and it is not optional tidying. DOMPurify's default allowlist
  // passes `srcset`, `picture` and `source` (verified against the vendored
  // build), and when an <img> carries both, the browser picks a srcset candidate
  // and IGNORES src - so proxying src alone leaves the element still pointing at
  // the remote host, and with the feature ON the image would not render at all.
  // There is no cheap way to proxy each candidate (they are per-descriptor
  // alternatives), so the remote ones are dropped and the proxied src becomes the
  // single source. A <source> inside <picture> is emptied for the same reason,
  // which makes the browser fall through to the <img> this function does proxy.
  root.querySelectorAll("img[srcset], source[srcset]").forEach((node) => {
    const set = node.getAttribute("srcset") || "";
    if (/(^|[\s,])https?:\/\//i.test(set)) node.removeAttribute("srcset");
  });
  root.querySelectorAll("img[src]").forEach((img) => {
    const raw = img.getAttribute("src") || "";
    if (!/^https?:\/\//i.test(raw)) return;          // data:/blob:/relative: already fine
    let u;
    try { u = new URL(raw, window.location.href); } catch { return; }
    if (u.origin === window.location.origin) return; // our own bytes, no detour
    img.dataset.lmProxySrc = u.href;                 // what the model asked for
    // Drop the remote src so no broken load stays pending. The browser has not
    // reached that host regardless - `img-src 'self' data: blob:` refused it the
    // moment innerHTML created the element, which is what actually guarantees the
    // privacy property here. If a future change ever adds a remote origin to
    // img-src, that guarantee moves to this line's timing and becomes a race.
    img.removeAttribute("src");

    // The "Ask again" button of a closed question: ask for this URL once more
    // and put the image, or the note for the new outcome, in place of the note.
    const retry = (note) => {
      _imgProxyCache.delete(u.href);
      const again = _proxyImage(u.href, u.origin, scope);
      _imgProxyCache.set(u.href, again);
      again.then((o) => {
        if (!note.parentNode) return;
        note.parentNode.replaceChild(img, note);
        settle(o);
      });
    };
    const settle = (o) => {
      if (typeof o === "string") img.src = o;
      else if (o && o.failed) showBlockedImage(img, o.reason, o.cancelled ? retry : null);
    };

    const cached = _imgProxyCache.get(u.href);
    if (typeof cached === "string") { img.src = cached; return; }
    // In flight, or a settled refusal held on purpose (a declined origin). The
    // handler is `settle`, NOT a bare `if (o) img.src = o` - a failure resolves
    // to an OBJECT, which is truthy, so that shape set src to "[object Object]"
    // and the element got no note at all. Reached whenever a second render
    // arrives before the first fetch answers, which streaming does constantly.
    if (cached) { cached.then(settle); return; }

    // MUST be fetch(), not a bare src=. In open mode every GET under /api/ needs
    // the per-process shell token as a BEARER header, and an <img> element cannot
    // send a header - so pointing src straight at the proxy 403s on the default
    // keyless install and the feature silently never works. Measured end to end:
    // 403 without the token, 200 with it, on the same URL.
    const pending = _proxyImage(u.href, u.origin, scope);
    _imgProxyCache.set(u.href, pending);
    pending.then(settle);
  });
}

/** Every `<a href>` under *root* opens in a new tab/window instead of the
 *  current one. */
function secureExternalLinks(root) {
  root.querySelectorAll("a[href]").forEach((a) => {
    a.target = "_blank";
    a.rel = "noopener noreferrer";
  });
}

/** True if the main reply body rendered to something the user can actually see.
 *  A reply can be a non-empty STRING yet render to nothing: a tiny model that
 *  emits only an unterminated / empty ```code fence produces an empty <pre><code>
 *  (blank box) - text-content is whitespace and there is no media. Whitespace-only
 *  and empty code fences count as NOT visible; text, images, tables, rules, math
 *  source etc. count as visible. Runs BEFORE KaTeX, so math is caught via its
 *  source ($x$ has non-empty text) rather than a rendered .katex node. */
function mainHasVisibleContent(main) {
  if ((main.textContent || "").trim() !== "") return true;
  return main.querySelector("img, svg, canvas, video, audio, iframe, table, hr, input") !== null;
}

const _CODE_SPAN = /(```[\s\S]*?(?:```|$)|~~~[\s\S]*?(?:~~~|$)|`[^`\n]+`)/;
const _DISPLAY_LINE = String.raw`(?![ \t]*$)(?![ \t]*(?:[-*]|\d+[.)]|#{1,6})[ \t])[^\n]{0,2000}\n`;
const _MATH_SPAN = new RegExp([
  String.raw`(?<![\\($\w*~"'\[])\$\$(?![\s$])[^\n]{0,500}?(?<![\s$])\$\$(?!\$)`,
  // The line-start check follows the literal $$ so it runs only at candidate openers. See "protectMath stays linear on long runs of spaces and tabs".
  String.raw`\$\$(?<=^[ \t]*\$\$)(?:[ \t]*\n|(?=[^\s$]))(?:${_DISPLAY_LINE}){1,40}?(?:[ \t]*|[^\n]{0,2000}[^\s$])\$\$[ \t]*$`,
  String.raw`\\\[[\s\S]{1,4000}?\\\]`,
  String.raw`\\\([\s\S]{1,4000}?\\\)`,
  String.raw`(?<![\\$])\$(?![\s\d)\]},.;:!?])[^$\n]*[^$\s\n(\[{]\$(?!\d)`,
  String.raw`(?<![\\$\w])\$(?=\d)(?=[^$\n]*?(?:\\[A-Za-z]|[\^_=]))[^$\n]*[^$\s\n(\[{\\]\$(?!\d)`,
].join("|"), "gm");

const _LITERAL_DOLLAR = String.raw`\\\$|\${3,}|\$\$[ \t]+\$\$|(?<=["'(\[*~])\$\$(?=["')\]*~])|(?<!\$)\$(?!\$)`;
const _MATH_OR_DOLLAR = new RegExp(`${_MATH_SPAN.source}|(?<lit>${_LITERAL_DOLLAR})`, "gm");

/** Swap each math span of *text* that lies outside code for an inert token, so
 *  the markdown pass cannot consume its escapes (`\,`, `\\`, `\{`) or emphasis
 *  marks. Returns `{ text, restore, finish }`; `restore(root)` puts the original
 *  source back into the TEXT NODES of the sanitised, rendered *root*. A math
 *  token that ended up in an attribute (a link target, an image source) is left
 *  as the inert token, so math source never reaches an attribute after
 *  sanitising.
 *
 *  `$$` display math is protected in two shapes only, so a price marker such as
 *  `($$)`, `**$$**`, `$$$$` or `Price: $$ for A` never pairs across the text between
 *  two of them:
 *   - one line: `$$` not preceded by `(`, `*`, `~`, a quote, `[`, a word character or `$`, followed by a
 *     character that is neither whitespace nor `$`, closed on the same line (at
 *     most 500 characters later) by `$$` that follows neither whitespace nor `$`
 *     and is not followed by `$`;
 *   - several lines: `$$` opens a line (alone or followed at once by TeX) and a
 *     later line (at most 40 lines on) ends with `$$`; no line in between may be
 *     blank or start a markdown list item (`-`, `*`, `1.`) or heading (`#`).
 *  Any other pair of `$$` is left to the markdown pass and KaTeX's own auto-render.
 *
 *  `\[...\]` and `\(...\)` spans are protected up to 4000 characters long.
 *
 *  Inline `$...$` is math only when the opening `$` is followed by a character
 *  that is neither whitespace, a digit nor closing punctuation and the closing
 *  `$` follows a character that is neither whitespace nor an opening bracket and
 *  is not followed by a digit. An opening `$` followed by a digit (`$14 \times 2
 *  = 28$`) opens math only when it follows no word character, the text up to the
 *  next `$` holds a TeX command (`\` and a letter), `^`, `_` or `=`, and that
 *  next `$` follows neither whitespace, an opening bracket nor `\` and is not
 *  followed by a digit, so `$5 and $10` stays text. Every other dollar sign outside code (a lone `$`,
 *  a run of three or more, an empty `$$ $$`, a `$$` standing alone between
 *  brackets, quotes or `*`/`~` marks, an escaped `\$`) is swapped for an inert
 *  token so KaTeX's auto-render never pairs it. A leftover `$$ ... $$` pair that
 *  encloses such a dollar sign is prose, so its `$$` are swapped as well.
 *  `restore(root)` puts the math source back and the literal `$` into every
 *  attribute, and runs before the auto-render pass; `finish(root)` puts the
 *  literal `$` back into the text nodes (an escaped `\$` stays `\$` inside
 *  `pre` and `code`) and runs after it. */
export function protectMath(text) {
  const spans = [];
  const tag = "ZZLMATH" + Math.random().toString(36).slice(2, 8);
  const dollar = `${tag}DZZ`;
  const escaped = `${tag}EZZ`;
  const dollarizePricePairs = (part) => {
    let out = "";
    let from = 0;
    let open = part.indexOf("$$");
    while (open >= 0) {
      const close = part.indexOf("$$", open + 2);
      if (close < 0) break;
      const gap = part.slice(open + 2, close);
      if (gap.includes(dollar) || gap.includes(escaped)) {
        out += part.slice(from, open) + part.slice(open, close + 2).replace(/\$/g, dollar);
        from = close + 2;
        open = part.indexOf("$$", from);
      } else {
        open = close;
      }
    }
    return out + part.slice(from);
  };
  const protectedText = String(text || "").split(_CODE_SPAN).map((part, i) =>
    i % 2 === 1 ? part : dollarizePricePairs(part.replace(_MATH_OR_DOLLAR, (src, ...rest) => {
      if (rest[rest.length - 1].lit !== undefined) return src === "\\$" ? escaped : src.replace(/\$/g, dollar);
      spans.push(src);
      return `${tag}${spans.length - 1}ZZ`;
    }))).join("");
  const rewrite = (root, from, to) => {
    const walker = document.createTreeWalker(root, 4);
    const nodes = [];
    for (let n = walker.nextNode(); n; n = walker.nextNode()) nodes.push(n);
    for (const node of nodes) {
      if (node.nodeValue.includes(tag)) node.nodeValue = node.nodeValue.replace(from, to);
    }
  };
  const literalRe = new RegExp(`${dollar}|${escaped}`, "g");
  const restore = (root) => {
    if (spans.length) rewrite(root, new RegExp(`${tag}(\\d+)ZZ`, "g"), (_m, i) => spans[Number(i)]);
    for (const el of root.querySelectorAll("*")) {
      for (const attr of el.attributes) {
        if (attr.value.includes(tag)) attr.value = attr.value.replace(literalRe, () => "$");
      }
    }
  };
  const finish = (root) => {
    const walker = document.createTreeWalker(root, 4);
    const nodes = [];
    for (let n = walker.nextNode(); n; n = walker.nextNode()) nodes.push(n);
    for (const node of nodes) {
      if (!node.nodeValue.includes(tag)) continue;
      const inCode = !!(node.parentElement && node.parentElement.closest("pre, code"));
      node.nodeValue = node.nodeValue.replace(literalRe, (m) => (m === escaped && inCode ? "\\$" : "$"));
    }
  };
  return { text: protectedText, restore, finish };
}

/** A block of Markdown text holding more emphasis marks (`*`, `_`) than this,
 *  outside code, gets every mark escaped. A block ends at a blank line, a
 *  fenced code block, a thematic break and a line that opens a list item the
 *  way marked lets one interrupt a paragraph (`-`, `+`, `*`, `1.` or `1)`). */
export const EMPHASIS_MARKS_PER_BLOCK = 200;

// A backslash escape pair, or a run of eight or more `*`/`_` in any mix. Stays
// linear: each alternative is a fixed shape with no nested quantifier, and a
// failed run attempt reads at most seven characters. See the test
// "a 1 MB line of mixed marks is escaped in linear time".
const _MARK_RUN = /\\[\s\S]|[*_]{8,}/g;
// A backslash escape pair, or one `*`/`_`. Linear for the same reason.
const _MARK_ONE = /\\[\s\S]|[*_]/g;
// A line that opens a list item which can interrupt a paragraph in marked.
const _LIST_START = /^ {0,3}(?:[*+-]|1[.)])[ \t]+[^ \t\n]/;
// A bullet list marker that opens a line.
const _BULLET = /^ {0,3}[*+-][ \t]/;

// Whether *line* is a thematic break made of `*` or `_`: at most three spaces,
// then three or more of one of them with nothing else but spaces and tabs.
function _isMarkBreak(line) {
  if (!/^ {0,3}[*_]/.test(line)) return false;
  const bare = line.replace(/[ \t]/g, "");
  return bare.length >= 3 && (/^\*+$/.test(bare) || /^_+$/.test(bare));
}

// *line* with every match of *re* that is not an escape pair escaped. A
// thematic break is returned as is; a bullet marker that opens the line is kept
// when *atStart* (the line is the start of a Markdown line).
function _escapeMarksIn(line, re, atStart) {
  if (atStart && _isMarkBreak(line)) return line;
  const lead = atStart ? (_BULLET.exec(line) || [""])[0] : "";
  return lead + line.slice(lead.length).replace(re, (m) => (m[0] === "\\" ? m : m.replace(/[*_]/g, "\\$&")));
}

// The number of unescaped `*`/`_` in *line*, from *from* on.
function _countMarks(line, from) {
  let n = 0;
  for (let i = from; i < line.length; i += 1) {
    const c = line[i];
    if (c === "\\") i += 1;
    else if (c === "*" || c === "_") n += 1;
  }
  return n;
}

/** *text* with its emphasis marks bounded for marked, whose emphasis scan is
 *  quadratic in unmatched delimiters (markedjs/marked#4196). Outside code:
 *  every run of eight or more `*`/`_` in any mix is escaped (`\\*`) so it shows
 *  as plain text, and a block (see EMPHASIS_MARKS_PER_BLOCK) holding more than
 *  EMPHASIS_MARKS_PER_BLOCK marks gets every mark escaped. A thematic break
 *  and a bullet marker that opens a line are left alone. Linear in the length
 *  of *text*. See tests-js/markdown-degenerate-bound.test.mjs. */
export function escapeDelimiterRuns(text) {
  const parts = String(text || "").split(_CODE_SPAN);
  const counts = [0];
  const lineBlocks = [];
  for (let i = 0; i < parts.length; i += 1) {
    if (i % 2 === 1) {
      const prevLines = parts[i - 1];
      const fence = parts[i].startsWith("```") || parts[i].startsWith("~~~");
      if (fence && /^[ \t]*$/.test(prevLines[prevLines.length - 1])) counts.push(0);
      continue;
    }
    const lines = parts[i].split("\n");
    const blocks = new Array(lines.length);
    for (let k = 0; k < lines.length; k += 1) {
      const atStart = k > 0 || i === 0;
      const whole = atStart && (k < lines.length - 1 || i === parts.length - 1);
      let line = _escapeMarksIn(lines[k], _MARK_RUN, atStart);
      lines[k] = line;
      if (whole && /^[ \t]*$/.test(line)) {
        counts.push(0);
      } else if (atStart && (_isMarkBreak(line) || _LIST_START.test(line))) {
        counts.push(0);
        if (_isMarkBreak(line)) line = "";
      }
      blocks[k] = counts.length - 1;
      counts[counts.length - 1] += _countMarks(line, atStart ? (_BULLET.exec(line) || [""])[0].length : 0);
    }
    parts[i] = lines;
    lineBlocks[i] = blocks;
  }
  for (let i = 0; i < parts.length; i += 2) {
    const lines = parts[i];
    for (let k = 0; k < lines.length; k += 1) {
      if (counts[lineBlocks[i][k]] > EMPHASIS_MARKS_PER_BLOCK) {
        lines[k] = _escapeMarksIn(lines[k], _MARK_ONE, k > 0 || i === 0);
      }
    }
    parts[i] = lines.join("\n");
  }
  return parts.join("");
}

// Open or shut, for each reasoning text whose Thoughts box the person toggled,
// so a box rebuilt for the same reasoning keeps their choice. Oldest first.
const _thinkChoices = new Map();
const _THINK_CHOICES_MAX = 200;

// Record that the person left the Thoughts box *det* open (*open* true) or shut
// for the reasoning text *key*, dropping the entry for its previous text.
function _rememberThinkChoice(det, key, open) {
  if (det._thinkKey !== undefined && det._thinkKey !== key) _thinkChoices.delete(det._thinkKey);
  _thinkChoices.delete(key);
  _thinkChoices.set(key, open);
  if (_thinkChoices.size > _THINK_CHOICES_MAX) _thinkChoices.delete(_thinkChoices.keys().next().value);
}

// Whether DOMPurify drops the element *name* but keeps its text, which is what
// it does to a tag it does not know (`<id>`, `<T>`). Decided by sanitising
// probes, so the answer always matches the sanitiser. The HTML parser drops
// some elements outside their parent (`tr` outside a table, `option` outside a
// select), so the name is probed bare and inside each parent below; it counts
// as dropped only when no probe keeps the element. Elements the sanitiser
// removes together with their content (script, style) are not dropped-keeping-text.
const _PROBE_PARENTS = [
  ["", ""],
  ["<table>", "</table>"],
  ["<table><tbody>", "</tbody></table>"],
  ["<table><tbody><tr>", "</tr></tbody></table>"],
  ["<table><colgroup>", "</colgroup></table>"],
  ["<select>", "</select>"],
  ["<dl>", "</dl>"],
  ["<ruby>", "</ruby>"],
  ["<fieldset>", "</fieldset>"],
  ["<video>", "</video>"],
  ["<audio>", "</audio>"],
  ["<map>", "</map>"],
  ["<object>", "</object>"],
  ["<ul>", "</ul>"],
  ["<frameset>", "</frameset>"],
];
const _tagDroppedCache = new Map();
function _tagIsDroppedKeepingText(name) {
  const key = name.toLowerCase();
  let dropped = _tagDroppedCache.get(key);
  if (dropped === undefined) {
    const kept = new RegExp(`<${key}[\\s>/]`, "i");
    dropped = String(DOMPurify.sanitize(`<${key}>x</${key}>`)) === "x"
      && !_PROBE_PARENTS.some(([open, close]) => kept.test(String(DOMPurify.sanitize(`${open}<${key}>x</${key}>${close}`))));
    _tagDroppedCache.set(key, dropped);
  }
  return dropped;
}

const _HTML_TAG = /<(\/?)([A-Za-z][A-Za-z0-9-]*)((?:\s[^<>]*)?)>/g;

// A marked walkTokens step: inside an inline or block HTML token, each tag the
// sanitiser would drop is written as escaped text, so `List<T>` and
// `/habits/<id>/logs` keep their angle brackets. Tags it keeps are untouched.
// It only replaces `<` and `>` of a tag with entities; it never adds markup.
function _escapeUnknownTags(token) {
  if (token.type !== "html" || typeof token.text !== "string") return;
  token.text = token.text.replace(_HTML_TAG, (m, _slash, name) =>
    _tagIsDroppedKeepingText(name) ? m.replace(/</g, "&lt;").replace(/>/g, "&gt;") : m);
}

// What a reply or a document may not bring: a style element restyles the whole page, and a
// popover or a command button opens above it, outside the reply's box.
const _REPLY_HTML = {
  FORBID_TAGS: ["style"],
  FORBID_ATTR: ["popover", "popovertarget", "popovertargetaction", "command", "commandfor"],
};

/** Fill *box* with the sanitised HTML of the Markdown *source*. When marked or
 *  DOMPurify throws, *box* gets *source* as plain text instead, with a note on
 *  the console and in the Recent errors list. Never throws. */
function _renderMarkdownInto(box, source) {
  try {
    box.innerHTML = DOMPurify.sanitize(marked.parse(escapeDelimiterRuns(source), { walkTokens: _escapeUnknownTags }),
      _REPLY_HTML);
  } catch (e) {
    const why = String((e && e.message) || e);
    console.warn("localm: Markdown rendering failed, the text is shown unformatted:", e);
    recordGuiError(t("common.reply.unformatted", { error: why }), "render");
    box.replaceChildren(el("div", "md-plain", source));
  }
}

/** Render one model reply into *target*.
 *
 *  opts.final          this is a SETTLED render (a reload or a post-stream
 *                      rebuild), not a live streaming shell.
 *  opts.document       the text is a document (changelog, update notes), not a
 *                      model reply: no reasoning split, marker scrub or
 *                      tool-call rewriting.
 *  opts.imageScope     which conversation this render belongs to. Remote-image
 *                      consent is remembered per origin WITHIN this string, so
 *                      a caller that renders separate conversations must pass a
 *                      different one for each. Omitting it puts the render in
 *                      one shared unnamed scope - correct only where there is a
 *                      single stream of content per page session. */
export function renderMarkdown(target, text, opts = {}) {
  target._mdSource = text || "";
  const { think, open, rest } = opts.document
    ? { think: null, open: false, rest: text || "" }
    : (({ think, open, rest }) => ({ think, open, rest: formatToolCalls(rest) }))(splitThink(scrubMarkers(text)));

  // Think block: update IN PLACE rather than rebuild every token. Recreating the
  // <details> per chunk reset its open/closed state each tick, so the reasoning
  // bubble could not be toggled mid-stream; keeping the same element makes a
  // user toggle stick. Default: open while thinking, collapse once done - until
  // the user clicks it (data-userset), after which their choice is left alone,
  // also in a box rebuilt later for the same reasoning (_thinkChoices).
  let det = target.querySelector("details.think-block");
  let thinkFinish = null;
  if (think) {
    if (!det) {
      det = document.createElement("details");
      det.className = "think-block";
      const sum = document.createElement("summary");
      const block = det;
      sum.addEventListener("click", () => { block.dataset.userset = "1"; });
      block.addEventListener("toggle", () => {
        if (block.dataset.userset) _rememberThinkChoice(block, block._thinkKey, block.open);
      });
      det.appendChild(sum);
      const reasoning = document.createElement("div");
      reasoning.className = "md-think";
      det.appendChild(reasoning);
      target.insertBefore(det, target.firstChild);
      if (_thinkChoices.has(think)) {
        det.dataset.userset = "1";
        det.open = _thinkChoices.get(think);
      }
    } else if (det.dataset.userset) {
      _rememberThinkChoice(det, think, det.open);
    }
    det._thinkKey = think;
    det.querySelector("summary").textContent = open ? t("common.reasoning.thinking") : t("common.reasoning.thoughts");
    const thinkMath = protectMath(think);
    const thinkBody = det.querySelector("div");
    _renderMarkdownInto(thinkBody, thinkMath.text);
    thinkMath.restore(thinkBody);
    thinkFinish = () => thinkMath.finish(thinkBody);
    if (!det.dataset.userset) det.open = open;
  } else if (det) {
    det.remove();
  }

  // Main content lives in its own container so refreshing it never disturbs the
  // think block (and its toggle state) above it.
  let main = target.querySelector(".md-main");
  if (!main) {
    main = document.createElement("div");
    main.className = "md-main";
    target.appendChild(main);
  }
  const restMath = protectMath(rest || "");
  _renderMarkdownInto(main, restMath.text);
  restMath.restore(main);
  // On `target`, not `main`, so the think block's sink is covered by the same
  // call. Idempotent across a streaming re-render: an already-proxied src is
  // same-origin, so the second pass leaves it alone.
  secureExternalLinks(target);
  proxyRemoteImages(target, opts.imageScope);
  // Never leave a blank reply bubble. On a SETTLED render (opts.final - a reload
  // or post-stream renderChat, never a mid-stream shell) a body that rendered to
  // nothing visible gets a plain note instead of an empty box (real case: a 1B
  // model whose <think> works but whose answer is a bare empty ```code fence).
  // Gated on final so a slow model is never flashed a false "no reply" early.
  if (opts.final && !mainHasVisibleContent(main)) {
    main.replaceChildren(el("div", "md-empty", t("common.reply.empty")));
  }
  // LaTeX math: $...$, $$...$$, \(...\), \[...\]. KaTeX only rewrites text
  // nodes after sanitisation, so this stays XSS-safe.
  if (typeof renderMathInElement !== "undefined") {
    try {
      renderMathInElement(target, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "$", right: "$", display: false },
          { left: "\\(", right: "\\)", display: false },
          { left: "\\[", right: "\\]", display: true },
        ],
        throwOnError: false,
        // Pin trust:false explicitly (R41-D4): KaTeX's \htmlData / \href etc.
        // can emit raw HTML/URLs when trust is enabled; keep it off so the math
        // renderer cannot become an HTML-injection sink, independent of any
        // future KaTeX default change.
        trust: false,
        ignoredTags: ["script", "noscript", "style", "textarea", "pre", "code"],
      });
    } catch { /* malformed TeX mid-stream - final render fixes it */ }
  }
  restMath.finish(main);
  if (thinkFinish) thinkFinish();
  target.querySelectorAll("pre code").forEach((block) => {
    // Record the source language BEFORE hljs rewrites the class list, so the
    // artifact detector still knows this block was ```html / ```svg.
    const m = (block.className || "").match(/language-([\w-]+)/);
    if (m && block.dataset) block.dataset.lang = m[1];
    try { hljs.highlightElement(block); } catch { /* unknown lang */ }
  });
  target.querySelectorAll("pre").forEach(enhanceCodeBlock);
}

/* Artifacts canvas (A3): a self-contained HTML/SVG reply block rendered live in
 * a side pane, HARD-sandboxed - an <iframe sandbox="allow-scripts"> (NO
 * allow-same-origin, so no access to this app's origin/cookies/storage) whose
 * srcdoc carries a CSP that blocks ALL network. Interactive yet cannot phone
 * home or read the app (privacy contract / "do not hide problems"). */

/** The artifact language for a <code> element, or null if it is not a
 *  renderable self-contained block. Reads the captured data-lang first, then
 *  sniffs the content (so an unlabelled <svg>/<!doctype html> still works). */
export function artifactLang(codeEl) {
  if (!codeEl) return null;
  const cls = (codeEl.className || "").match(/language-([\w-]+)/);
  const lang = ((codeEl.dataset && codeEl.dataset.lang) || (cls && cls[1]) || "").toLowerCase();
  const text = codeEl.innerText || codeEl.textContent || "";
  if (lang === "svg" || /^\s*<svg[\s>]/i.test(text)) return "svg";
  if (lang === "html" || lang === "xhtml") return "html";
  if (lang === "xml" && /^\s*<svg[\s>]/i.test(text)) return "svg";
  if (!lang && /<!doctype\s+html|<html[\s>]/i.test(text)) return "html";
  return null;
}

/** Stamp this document's CSP nonce onto every <script> in artifact *code* that
 *  does not already carry one.
 *
 *  MEASURED, and it is why this exists: a srcdoc document INHERITS the embedding
 *  document's CSP, and its own <meta> CSP cannot loosen what the inherited
 *  policy forbids. Once the shell's policy enforces `script-src 'self'
 *  'nonce-X'`, an artifact's inline <script> is BLOCKED - proven against a real
 *  browser, with the same iframe carrying the parent nonce running fine, so the
 *  nonce is the only variable. Without this the artifacts canvas renders markup
 *  but nothing interactive ever runs.
 *
 *  This does not widen what an artifact may do. The frame is
 *  sandbox="allow-scripts" with NO allow-same-origin, so it is an opaque origin
 *  that cannot touch this app's origin, cookies or storage, and the meta CSP
 *  below still denies it all network. The sandbox is the boundary; the inherited
 *  policy was only ever collateral damage. Artifact scripts were always meant to
 *  execute - that is the whole feature.
 *
 *  A string rewrite of each <script> open tag; the markup is not re-parsed. */
function stampArtifactNonce(code) {
  const n = window.__LOCALM_CSP_NONCE__;
  if (!n) return code;                       // no enforcing policy in play
  return String(code).replace(
    /<script\b(?![^>]*\bnonce=)([^>]*)>/gi,
    '<script nonce="' + n + '"$1>');
}

/* Events whose handler attribute on <body> or <frameset> is attached to the
 * window rather than to the element. */
const ARTIFACT_WINDOW_EVENTS = new Set([
  "afterprint", "beforeprint", "beforeunload", "blur", "error", "focus",
  "hashchange", "languagechange", "load", "message", "messageerror", "offline",
  "online", "pagehide", "pageshow", "popstate", "rejectionhandled", "resize",
  "scroll", "storage", "unhandledrejection", "unload",
]);

/** The source of one classic script that attaches handler *code* for event
 *  *type* with addEventListener, to `window` when *onWindow* is true, otherwise
 *  to the element matching *selector*.
 *
 *  The code runs as the body of its own function with `this` bound to the
 *  listener's target, `event` as its only parameter, and the document, the
 *  element's form owner and the element itself on its scope chain, as an inline
 *  handler does. A return value of exactly false cancels the event's default
 *  action. Every "<script", "</script" and "<!--" in *code* has its "<" written
 *  as the "\x3C" escape, so the text cannot end or re-open the script element. */
function artifactHandlerScript(selector, type, onWindow, code) {
  const body = String(code).replace(/<(?=\/?script|!--)/gi, "\\x3C");
  const target = onWindow ? "window" : "document.querySelector('" + selector + "')";
  return "(function (h) {\n"
    + "  var t = " + target + ";\n"
    + "  if (t) t.addEventListener(" + JSON.stringify(type) + ", function (event) {\n"
    + "    if (h.call(this, event) === false) event.preventDefault();\n"
    + "  });\n"
    + "})(function (event) {\n"
    + "with (document) with ((this instanceof Element && this.form) || {}) with (this) {\n"
    + body
    + "\n}\n});\n";
}

/** Rewrite every inline event handler attribute (onclick="...", onsubmit="...",
 *  ...) in the artifact document *srcdoc* into a script that attaches the same
 *  code with addEventListener, and return the re-serialized document.
 *
 *  Each element that carried a handler loses the attribute and gains a
 *  `data-localm-on` marker; one script per handler is appended at the end of
 *  <body>, in document order. A handler on <body> or <frameset> for an event in
 *  ARTIFACT_WINDOW_EVENTS is attached to the window. Handlers inside <template>
 *  content are not rewritten.
 *
 *  Returns *srcdoc* unchanged when no shell nonce is set or no element carries
 *  a handler attribute. The generated scripts carry no nonce; the caller stamps
 *  them with stampArtifactNonce. */
function rewriteArtifactHandlers(srcdoc) {
  if (!window.__LOCALM_CSP_NONCE__) return srcdoc;
  if (!/\bon[a-z]+\s*=/i.test(srcdoc)) return srcdoc;
  const doc = new DOMParser().parseFromString(srcdoc, "text/html");
  const used = new Set();
  doc.querySelectorAll("[data-localm-on]").forEach((e) => used.add(e.getAttribute("data-localm-on")));
  let next = 0;
  const sources = [];
  for (const node of doc.querySelectorAll("*")) {
    const handlers = [...node.attributes]
      .map((a) => a.name)
      .filter((name) => /^on[a-z]+$/i.test(name) && name.toLowerCase() in node);
    if (!handlers.length) continue;
    let selector = null;
    const bodyLike = node === doc.body || node.localName === "frameset";
    for (const name of handlers) {
      const code = node.getAttribute(name);
      node.removeAttribute(name);
      const type = name.toLowerCase().slice(2);
      const onWindow = bodyLike && ARTIFACT_WINDOW_EVENTS.has(type);
      if (!onWindow && selector === null) {
        while (used.has(String(next))) next += 1;
        const id = String(next);
        used.add(id);
        node.setAttribute("data-localm-on", id);
        selector = '[data-localm-on="' + id + '"]';
      }
      sources.push(artifactHandlerScript(selector, type, onWindow, code));
    }
  }
  if (!sources.length) return srcdoc;
  const host = doc.body || doc.documentElement;
  for (const src of sources) {
    const s = doc.createElement("script");
    s.textContent = src;
    host.appendChild(s);
  }
  return (doc.doctype ? "<!doctype html>" : "") + doc.documentElement.outerHTML;
}

/** Build the iframe srcdoc for an artifact, injecting a strict CSP that blocks
 *  network access. Inline script/style are allowed (the artifact runs), data:
 *  images are allowed, everything else is denied. When a shell nonce is set,
 *  inline event handler attributes are rewritten into nonce-stamped scripts
 *  (rewriteArtifactHandlers) and every script is stamped (stampArtifactNonce). */
export function artifactSrcdoc(code, lang) {
  return stampArtifactNonce(rewriteArtifactHandlers(artifactShell(code, lang)));
}

/** The artifact *code* spliced into a document whose <head> starts with the
 *  network-blocking CSP meta, for the svg, full-document and fragment shapes. */
function artifactShell(code, lang) {
  // form-action 'none' is NOT redundant with default-src 'none', and leaving it
  // out made this function's own "blocks ALL network" claim untrue. form-action
  // is a NAVIGATION directive: it has no default-src fallback, so an unset
  // form-action allows submission to ANY origin. An artifact is model-authored
  // HTML, so <form action="https://elsewhere/"> was a way for the pane to send
  // whatever a user typed into it off the machine - no script, so the sandbox
  // and the nonce were never in that path. Measured on the shell's own policy
  // 2026-08-18 (same defect, fixed alongside in http_server.py's _CSP_SUFFIX).
  const csp = '<meta http-equiv="Content-Security-Policy" content="'
    + "default-src 'none'; img-src data: blob:; media-src data: blob:; "
    + "style-src 'unsafe-inline'; script-src 'unsafe-inline'; font-src data:; "
    + "form-action 'none';\">";
  if (lang === "svg" || /^\s*<svg[\s>]/i.test(code)) {
    return "<!doctype html><html><head><meta charset=\"utf-8\">" + csp
      + "<style>html,body{margin:0;height:100%}svg{max-width:100%;height:auto;display:block}</style>"
      + "</head><body>" + code + "</body></html>";
  }
  if (/<!doctype\s+html/i.test(code) || /<html[\s>]/i.test(code)) {
    // Full document: our own <head> carrying the CSP comes first in the string,
    // before any artifact markup, so it is parsed before any artifact node. The
    // artifact's <html>/<body> attributes merge onto ours and its head elements
    // join our head after the CSP. A doctype is emitted only when the artifact
    // has one, so a document without one keeps its rendering mode.
    const doctype = /<!doctype\s+html/i.test(code) ? "<!doctype html>" : "";
    return doctype + "<html><head><meta charset=\"utf-8\">" + csp + "</head>" + code;
  }
  // A fragment: wrap it in a minimal document.
  return "<!doctype html><html><head><meta charset=\"utf-8\">" + csp + "</head><body>"
    + code + "</body></html>";
}

/* Whether this caller is offered the canvas button. Starts true so the default
 * install renders it before /api/capabilities lands; the server's answer
 * overwrites it and refreshPreviewButtons() retracts buttons already drawn. */
let _previewAllowed = true;

/** Record whether the artifact canvas is offered to this caller. */
export function setPreviewAllowed(allowed) {
  _previewAllowed = allowed !== false;
}

/* Whether a canvas artifact may load another page in its frame
 * (canvas_allow_navigation). Starts false; /api/capabilities sets it. */
let _canvasNavigation = false;

/** Record whether a canvas artifact may load another page in its frame. */
export function setCanvasNavigationAllowed(allowed) {
  _canvasNavigation = allowed === true;
}

/** Whether the artifact canvas is currently offered to this caller. */
export function isPreviewAllowed() {
  return _previewAllowed;
}

/** Add or remove *pre*'s canvas button for the current preview permission. Only
 *  ever touches the canvas button, never the copy button: a <pre> with no <code>
 *  child (a job-log pane) is left completely alone. */
function applyCanvasButton(pre) {
  const codeEl = pre.querySelector("code");
  const lang = _previewAllowed ? artifactLang(codeEl) : null;
  const existing = pre.querySelector(".canvas-btn");
  if (!lang) {
    if (existing) existing.remove();
    return;
  }
  if (existing) return;
  const cbtn = document.createElement("button");
  cbtn.className = "canvas-btn";
  cbtn.textContent = t("common.codeBlock.canvas");
  cbtn.title = t("common.codeBlock.canvasTitle", { lang: lang.toUpperCase() });
  cbtn.onclick = () => openArtifact(codeEl?.innerText || codeEl?.textContent || "", lang);
  pre.appendChild(cbtn);
}

/** Re-apply the current preview permission to every rendered code block under
 *  *root* (default: the document): adds a missing canvas button when allowed,
 *  removes one when not. Closes an open pane when no longer allowed. */
export function refreshPreviewButtons(root) {
  (root || document).querySelectorAll("pre").forEach(applyCanvasButton);
  if (!_previewAllowed) closeArtifact();
}

/** Open the artifact pane and render *code* in the hard-sandboxed iframe. */
export function openArtifact(code, lang) {
  if (!_previewAllowed) return;
  const pane = document.getElementById("artifact-pane");
  if (!pane) return;
  const body = pane.querySelector(".artifact-body");
  body.replaceChildren();
  const frame = document.createElement("iframe");
  frame.className = "artifact-frame";
  frame.setAttribute("sandbox", "allow-scripts");   // NO allow-same-origin
  frame.setAttribute("referrerpolicy", "no-referrer");
  // A credentialless frame may load a page that sends no
  // Cross-Origin-Embedder-Policy header, which the isolated shell otherwise
  // refuses. See test "the frame is credentialless when navigation is allowed".
  if (_canvasNavigation) frame.setAttribute("credentialless", "");
  frame.srcdoc = artifactSrcdoc(code, lang);
  // The first load is the srcdoc; any later load means the artifact navigated
  // its frame, so the frame is torn down and the pane says why, unless
  // canvas_allow_navigation is on.
  let loads = 0;
  frame.addEventListener("load", () => {
    loads += 1;
    if (loads < 2 || !frame.isConnected || _canvasNavigation) return;
    const note = document.createElement("p");
    note.className = "artifact-navigated";
    note.textContent = t("common.artifact.navigated");
    body.replaceChildren(note);
  });
  body.appendChild(frame);
  const title = pane.querySelector(".artifact-title");
  if (title) title.textContent = t("common.artifact.title", { lang });
  pane.hidden = false;
  // Wire the controls lazily (idempotent): the GUI init does not run under the
  // test harness, and this keeps them working regardless of load order.
  const closeBtn = pane.querySelector("#artifact-close");
  if (closeBtn) closeBtn.onclick = closeArtifact;
  const refreshBtn = pane.querySelector("#artifact-refresh");
  if (refreshBtn) refreshBtn.onclick = () => openArtifact(code, lang);
}

/** Close the artifact pane and tear down the iframe (stops any running script). */
export function closeArtifact() {
  const pane = document.getElementById("artifact-pane");
  if (!pane) return;
  pane.hidden = true;
  const body = pane.querySelector(".artifact-body");
  if (body) body.replaceChildren();
}

/** Add the copy button (and, for a renderable block, an "open canvas" button)
 *  to a <pre>. Idempotent. */
export function enhanceCodeBlock(pre) {
  if (!pre.querySelector(".copy-btn")) {
    const btn = document.createElement("button");
    btn.className = "copy-btn";
    btn.textContent = t("common.codeBlock.copy");
    btn.onclick = () => copyTextWithFeedback(btn,
      pre.querySelector("code")?.innerText || pre.innerText,
      t("common.codeBlock.copy"), t("common.codeBlock.copied"));
    pre.appendChild(btn);
  }
  applyCanvasButton(pre);
}

/** How long a clipboard write may stay unanswered before it counts as failed. */
const COPY_WAIT_MS = 3000;

/** Settle to true when *promise* resolves within COPY_WAIT_MS, false when it
 *  rejects or stays pending. Never rejects. */
function resolvesInTime(promise) {
  return new Promise((resolve) => {
    const timer = setTimeout(() => resolve(false), COPY_WAIT_MS);
    Promise.resolve(promise).then(
      () => { clearTimeout(timer); resolve(true); },
      () => { clearTimeout(timer); resolve(false); });
  });
}

/** Copy *text* with document.execCommand("copy") through an off-screen
 *  textarea, then put the focus and the selection back. False when
 *  execCommand is missing, throws or reports failure. */
function copyWithExecCommand(text) {
  if (typeof document.execCommand !== "function") return false;
  const active = document.activeElement;
  const selection = document.getSelection ? document.getSelection() : null;
  const ranges = [];
  if (selection) for (let i = 0; i < selection.rangeCount; i++) ranges.push(selection.getRangeAt(i));
  const isField = !!active && (active.tagName === "INPUT" || active.tagName === "TEXTAREA");
  const field = isField
    ? { start: active.selectionStart, end: active.selectionEnd, dir: active.selectionDirection }
    : null;
  const box = document.createElement("textarea");
  box.value = text;
  box.readOnly = true;
  box.setAttribute("inputmode", "none");
  box.setAttribute("aria-hidden", "true");
  box.style.cssText = "position:fixed;top:0;left:-9999px;opacity:0;pointer-events:none";
  document.body.appendChild(box);
  let ok = false;
  try {
    box.focus({ preventScroll: true });
    box.setSelectionRange(0, text.length);
    ok = document.execCommand("copy") === true;
  } catch {
    ok = false;
  } finally {
    box.remove();
    if (active && typeof active.focus === "function") active.focus({ preventScroll: true });
    if (field && field.start !== null) {
      try { active.setSelectionRange(field.start, field.end, field.dir || undefined); } catch { /* a field without a selection range */ }
    }
    if (selection) {
      selection.removeAllRanges();
      for (const r of ranges) selection.addRange(r);
    }
  }
  return ok;
}

/** Put *text* on the clipboard. Resolves true when it was copied, false when it
 *  was not; never rejects.
 *
 *  The async clipboard API is used whenever the page has one; a refusal or an
 *  answer that does not come within a few seconds is a failure. Only a page
 *  with no async clipboard at all (plain http away from localhost) falls back
 *  to document.execCommand("copy"), the one copy call such a page may make.
 *  Call it straight from the click handler, before any await, so the click
 *  still counts as the user's gesture. copyText.lastPath names what ran:
 *  "api", "execCommand", or "failed:" plus that name. */
export async function copyText(text) {
  const clip = navigator.clipboard;
  let path = "execCommand";
  let ok;
  if (clip && typeof clip.writeText === "function") {
    path = "api";
    try { ok = await resolvesInTime(clip.writeText(text)); } catch { ok = false; }
  } else {
    ok = copyWithExecCommand(text);
  }
  copyText.lastPath = ok ? path : "failed:" + path;
  return ok;
}

/** Put the image *blob* on the clipboard. Resolves true when it was copied;
 *  false when the page has no ClipboardItem or async clipboard (plain http away
 *  from localhost: no way to copy an image there), the write is refused or does
 *  not answer in time. Never rejects. */
export async function copyImageBlob(blob) {
  try {
    const clip = navigator.clipboard;
    if (!blob || !window.ClipboardItem || !clip || typeof clip.write !== "function") return false;
    return await resolvesInTime(clip.write([new window.ClipboardItem({ [blob.type]: blob })]));
  } catch { return false; }
}

/** Write *text* to the clipboard for the copy button *btn*.
 *
 *  On success *btn* shows *copiedLabel* for 1.2 s, then *copyLabel* again, and
 *  the promise resolves true. When the copy fails *btn* keeps *copyLabel*, an
 *  error toast says the copy was blocked, and the promise resolves false.
 *  Never rejects. */
export async function copyTextWithFeedback(btn, text, copyLabel, copiedLabel) {
  const ok = await copyText(text);
  clearTimeout(btn._copyReset);
  if (!ok) {
    btn.textContent = copyLabel;
    toast(t("chat.copyBlocked"), true);
    return false;
  }
  btn.textContent = copiedLabel;
  btn._copyReset = setTimeout(() => (btn.textContent = copyLabel), 1200);
  return true;
}

/** Create an element with class and (safe) text content. */
export function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/** Matches settings_schema.py's _AVATAR_DATA_URI_RE (the mime alternation),
 * plus a base64-alphabet check on the payload the server does not need
 * (config.py never renders the value into markup). Returns the value
 * REBUILT from the captured mime and payload groups, never the original
 * string, so nothing reaches an <img src> that was not read back out of this
 * exact character set. Returns null for anything else - a glyph, an empty
 * value, or a near-miss like "data:text/html,...". See
 * test_safeAvatarImageSrc_rebuilds_from_validated_groups_or_returns_null. */
const AVATAR_DATA_URI_RE = /^data:image\/(png|jpeg|gif|webp);base64,([A-Za-z0-9+/]*={0,2})$/i;
export function safeAvatarImageSrc(value) {
  const m = typeof value === "string" ? value.match(AVATAR_DATA_URI_RE) : null;
  return m ? "data:image/" + m[1].toLowerCase() + ";base64," + m[2] : null;
}

/** Reads an image file client-side and resolves a data:image/png;base64,...
 * URI downscaled so its longest edge is at most maxSize - kept well under
 * settings_schema.py's _AVATAR_MAX_DATA_URI_LEN regardless of the source
 * file's size, and read entirely in-browser (no server round trip). */
export function fileToAvatarDataUri(file, maxSize = 128) {
  return new Promise((resolve, reject) => {
    if (!file.type || !file.type.startsWith("image/")) {
      reject(new Error(t("common.imageFile.chooseImage")));
      return;
    }
    const reader = new FileReader();
    reader.onerror = () => reject(new Error(t("common.imageFile.readFailed")));
    reader.onload = () => {
      const img = new Image();
      img.onerror = () => reject(new Error(t("common.imageFile.decodeFailed")));
      img.onload = () => {
        const scale = Math.min(1, maxSize / Math.max(img.width, img.height));
        const w = Math.max(1, Math.round(img.width * scale));
        const h = Math.max(1, Math.round(img.height * scale));
        const canvas = document.createElement("canvas");
        canvas.width = w;
        canvas.height = h;
        canvas.getContext("2d").drawImage(img, 0, 0, w, h);
        resolve(canvas.toDataURL("image/png"));
      };
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
  });
}

/** The longest chat_background value the server accepts; equal to
 *  settings_schema.py's _BACKGROUND_MAX_DATA_URI_LEN. */
export const CHAT_BACKGROUND_MAX_DATA_URI_LEN = 3_000_000;

/** True when any pixel of the w x h canvas behind *ctx* is not fully opaque,
 *  and also when the pixels cannot be read. */
function _canvasHasTransparency(ctx, w, h) {
  let data;
  try { data = ctx.getImageData(0, 0, w, h).data; } catch { return true; }
  for (let i = 3; i < data.length; i += 4) if (data[i] !== 255) return true;
  return false;
}

/** Reads an image file client-side and resolves a data URI downscaled so its
 * longest edge is at most maxSize, read entirely in-browser (no server round
 * trip). An image with no transparent pixel (and every JPEG) is encoded as
 * data:image/jpeg at the given quality. An image with transparency is encoded
 * as data:image/png so its transparent parts stay transparent, scaled down
 * further while the URI is longer than CHAT_BACKGROUND_MAX_DATA_URI_LEN (up to
 * eight times; a URI still too long is resolved as it is and the server refuses
 * it). Same shape as fileToAvatarDataUri, kept separate rather than
 * parameterized: the two pickers want different output formats and default
 * sizes. */
export function fileToBackgroundDataUri(file, maxSize = 1920, quality = 0.85) {
  return new Promise((resolve, reject) => {
    if (!file.type || !file.type.startsWith("image/")) {
      reject(new Error(t("common.imageFile.chooseImage")));
      return;
    }
    const reader = new FileReader();
    reader.onerror = () => reject(new Error(t("common.imageFile.readFailed")));
    reader.onload = () => {
      const img = new Image();
      img.onerror = () => reject(new Error(t("common.imageFile.decodeFailed")));
      img.onload = () => {
        const scale = Math.min(1, maxSize / Math.max(img.width, img.height));
        const w = Math.max(1, Math.round(img.width * scale));
        const h = Math.max(1, Math.round(img.height * scale));
        const canvas = document.createElement("canvas");
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext("2d");
        ctx.drawImage(img, 0, 0, w, h);
        if (file.type === "image/jpeg" || !_canvasHasTransparency(ctx, w, h)) {
          resolve(canvas.toDataURL("image/jpeg", quality));
          return;
        }
        let uri = canvas.toDataURL("image/png");
        let cw = w, ch = h;
        for (let i = 0; i < 8 && uri.length > CHAT_BACKGROUND_MAX_DATA_URI_LEN && cw > 1 && ch > 1; i++) {
          const shrink = Math.sqrt(CHAT_BACKGROUND_MAX_DATA_URI_LEN / uri.length) * 0.9;
          cw = Math.max(1, Math.round(cw * shrink));
          ch = Math.max(1, Math.round(ch * shrink));
          canvas.width = cw;
          canvas.height = ch;
          ctx.clearRect(0, 0, cw, ch);
          ctx.drawImage(img, 0, 0, cw, ch);
          uri = canvas.toDataURL("image/png");
        }
        resolve(uri);
      };
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
  });
}

/** Apply (or clear) the chat wallpaper: sets the --chat-bg-image custom
 * property #chat-messages reads (style.css). value is "" or a data:image/...
 * URI; anything safeAvatarImageSrc will not rebuild (an unset field, or a
 * near-miss value) clears the wallpaper rather than reaching a background-image
 * url(). */
export function applyChatBackground(value) {
  const src = safeAvatarImageSrc(value);
  document.documentElement.style.setProperty("--chat-bg-image", src ? `url("${src}")` : "none");
}

export function autoGrow(textarea) {
  textarea.style.height = "auto";
  textarea.style.height = Math.min(textarea.scrollHeight, 220) + "px";
}

/* ---------------- the "Advanced" disclosure (.adv-fold) ---------------- */
/* Chat's #params drawer and the three Studio forms fold their rarely-touched
   knobs into a <details class="adv-fold">. Folding creates one hazard that did
   not exist while everything was visible: a value can be SET and UNSEEN. These
   two helpers are the whole answer to it. */

/** Count the fields inside `fold` that currently hold a value. A checkbox or
 *  radio counts when it differs from how the page ships it; everything else when
 *  its trimmed value is non-empty, so a <select> resting on its blank "None"
 *  option does not count. */
function foldFilledCount(fold) {
  let n = 0;
  // A block with data-fold-count counts as that many, whatever its boxes hold.
  for (const block of fold.querySelectorAll("[data-fold-count]")) n += Number(block.dataset.foldCount);
  for (const f of fold.querySelectorAll("input, select, textarea")) {
    if (f.closest("[data-fold-count]")) continue;
    const set = (f.type === "checkbox" || f.type === "radio")
      ? f.checked !== f.defaultChecked : String(f.value ?? "").trim() !== "";
    if (set) n++;
  }
  return n;
}

/** Refresh one fold's "n set" badge and return that count. A collapsed fold
 *  holding live overrides would otherwise silently read as empty; the badge
 *  says so without opening it. */
export function updateAdvancedCount(fold) {
  const n = foldFilledCount(fold);
  const badge = fold.querySelector("summary .adv-fold-count");
  if (badge) {
    badge.textContent = n ? t("common.advancedFold.setCount", { n }) : "";
    badge.hidden = !n;
  }
  return n;
}

/** Open every `.adv-fold` under `root` that holds a value, and refresh all their
 *  badges. Returns how many folds were opened.
 *
 *  CALL THIS AFTER ANY PROGRAMMATIC WRITE INTO FORM FIELDS. Two flows restore
 *  values into fields that now live behind a fold - "reuse settings" on an image
 *  history entry, and applyPersona (also reached by /persona) - and both then
 *  report success. Without this they would report "Settings restored" while most
 *  of what they restored sits behind a closed triangle.
 *
 *  It keys on the VALUE rather than on a list of ids on purpose: a writer that
 *  later learns a new field is covered automatically, and a writer that set
 *  nothing (a persona carrying only a temperature, a history entry whose
 *  advanced values are all null) correctly leaves the fold shut. */
export function revealFilledAdvanced(root) {
  let opened = 0;
  for (const fold of (root || document).querySelectorAll("details.adv-fold")) {
    if (updateAdvancedCount(fold) && !fold.open) { fold.open = true; opened++; }
  }
  return opened;
}

// Typing into a folded field updates its badge, so collapsing afterwards still
// tells the truth. Delegated from the document rather than bound per fold: the
// folds are static markup in index.html, and this way a fold added later needs
// no wiring. Guarded because helpers.js is also loaded in non-DOM contexts.
if (typeof document !== "undefined" && document.addEventListener) {
  const onFieldEdit = (e) => {
    const fold = e.target && e.target.closest && e.target.closest("details.adv-fold");
    if (fold) updateAdvancedCount(fold);
  };
  document.addEventListener("input", onFieldEdit);
  document.addEventListener("change", onFieldEdit);
}

export function nearBottom(elm) {
  return elm.scrollHeight - elm.scrollTop - elm.clientHeight < 80;
}

/** Parse an SSE byte stream from fetch(), invoking onData per `data:` payload.
 *  onAnyFrame, when given, fires once per parsed frame (any blank-line-terminated
 *  block) regardless of whether it carries a `data:` payload - so a bare comment
 *  such as a keepalive still reaches it. */
export async function readSSE(response, onData, onAnyFrame) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buf.indexOf("\n\n")) !== -1) {
      const frame = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      if (onAnyFrame) onAnyFrame();
      for (const line of frame.split("\n")) {
        if (line.startsWith("data: ")) onData(line.slice(6));
      }
    }
  }
}

/** Stream a background job's events. onLine gets text lines, and as its
 *  second value each line as the server wrote it; the optional
 *  onProgress gets {downloaded,total,pct,phase} events and the optional
 *  onFrame gets live-preview frames ({data, mime, step, steps}). Resolves with
 *  end. */
// Ask the server to cancel a running job (model pull, media generation). The
// job's worker stops cooperatively (media gen interrupts ComfyUI mid-render),
// so streamJob's "end" event arrives with status "cancelled".
export async function cancelJob(jobId) {
  try {
    await fetch(`/api/jobs/${jobId}/cancel`,
                { method: "POST", headers: authHeaders() });
  } catch { /* best-effort - the stream will still end */ }
}

// Lines a job log keeps on screen; earlier ones are counted, not shown.
export const JOB_LOG_MAX_LINES = 500;

/** A job's log in the element *pre* that stays responsive however many lines a
 *  job sends: `line(text)` only buffers, the element is rewritten at most once
 *  per animation frame, only the last JOB_LOG_MAX_LINES lines are shown after
 *  a line counting the hidden ones, and `progress(ev)` (a streamJob progress
 *  event with done/total, and the unit it counts in) keeps one "N of M" line
 *  above them. The text *pre* holds when this is called stays at the top.
 *  `flush()` writes any buffered lines now; call it before writing to *pre*
 *  directly. */
export function createJobLog(pre, maxLines = JOB_LOG_MAX_LINES) {
  const head = pre.textContent;
  let lines = [];
  let hidden = 0;
  let status = "";
  let queued = false;
  const render = () => {
    queued = false;
    if (lines.length > maxLines) {
      hidden += lines.length - maxLines;
      lines = lines.slice(-maxLines);
    }
    pre.textContent = head
      + (status ? status + "\n" : "")
      + (hidden ? t("jobLog.hidden", { count: hidden }) + "\n" : "")
      + (lines.length ? lines.join("\n") + "\n" : "");
    pre.scrollTop = pre.scrollHeight;
  };
  const schedule = () => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { if (queued) render(); });
  };
  return {
    line(text) {
      lines.push(text);
      if (lines.length > 2 * maxLines) {
        hidden += lines.length - maxLines;
        lines = lines.slice(-maxLines);
      }
      schedule();
    },
    progress(ev) {
      if (!ev || ev.done == null || !ev.total) return;
      const params = { done: ev.done, total: ev.total,
                       pct: Math.floor((ev.done * 100) / ev.total) };
      status = ev.unit
        ? t("jobLog.progressUnit", { ...params, unit: tOr(`jobLog.unit.${ev.unit}`, ev.unit) })
        : t("jobLog.progress", params);
      schedule();
    },
    flush() { if (queued) render(); },
  };
}

/** streamJob(*jobId*) into the element *pre* through createJobLog, flushed
 *  when the job ends. *onEvent* gets each other event and the log's `line`. Resolves
 *  with streamJob's end event. */
export async function streamJobToLog(jobId, pre, onEvent) {
  const log = createJobLog(pre);
  try {
    return await streamJob(jobId, log.line, log.progress, null, onEvent && ((ev) => onEvent(ev, log.line)));
  } finally {
    log.flush();
  }
}

// Reconnect tuning for streamJob, below - overridable by a test so it does not
// have to wait out the real delay. Same 1500ms shape as coder.js's
// streamSession, the proven precedent for this exact reconnect pattern.
export let JOB_RECONNECT_DELAY_MS = 1500;
export let JOB_RECONNECT_MAX_ATTEMPTS = 20;   // ~30s of reconnect budget

export async function streamJob(jobId, onLine, onProgress, onFrame, onEvent) {
  // Reads GET /api/jobs/{id}/events until the job's "end" event. A stream that
  // ends without one (a dropped connection) is reopened after
  // JOB_RECONNECT_DELAY_MS, with ?after=<last seq received> when one was received, so the server
  // replays only later events. A connection whose first event is numbered at or
  // below the last seq is a job renumbered from 1 (rebuilt after a server
  // restart) and is read from that event on. Otherwise an event whose seq is not
  // above the last one is a repeat and is skipped, except "end". A jump in seq is
  // shown as a line saying how many lines were not kept. Returns the "end" event, or
  // {status: "disconnected"} after a 404 or JOB_RECONNECT_MAX_ATTEMPTS failed
  // attempts; never "failed", which only the job's own "end" event reports.
  let lastSeq = 0;
  for (let attempt = 0; attempt < JOB_RECONNECT_MAX_ATTEMPTS; attempt++) {
    let endEvent = null;
    try {
      const resume = lastSeq > 0 ? `?after=${lastSeq}` : "";
      const r = await fetch(`/api/jobs/${jobId}/events${resume}`, { headers: authHeaders() });
      if (r.status === 404) return { status: "disconnected", reason: "job not found" };
      if (!r.ok) throw new Error(r.statusText);
      let firstNumbered = true;
      await readSSE(r, (payload) => {
        let ev;
        try { ev = JSON.parse(payload); } catch { return; }
        if (ev.type === "frame") { if (onFrame) onFrame(ev); return; }
        if (Number.isInteger(ev.seq)) {
          if (firstNumbered && ev.seq <= lastSeq) lastSeq = ev.seq - 1;
          firstNumbered = false;
          if (ev.seq <= lastSeq && ev.type !== "end") return;
          const missed = ev.seq - lastSeq - 1;
          if (missed > 0 && onLine) onLine(t("jobLog.missed", { count: missed }));
          lastSeq = Math.max(lastSeq, ev.seq);
        }
        if (ev.type === "line" && onLine) onLine(pageText(ev.text), ev.text);
        if (ev.type === "progress" && onProgress) onProgress(ev);
        if (ev.type !== "line" && ev.type !== "progress" && ev.type !== "end" && onEvent) onEvent(ev);
        if (ev.type === "end") endEvent = ev;
      });
      if (endEvent) return endEvent;
      // Stream ended with no "end" frame - lost connection, not a job
      // outcome. Fall through to retry below.
    } catch {
      // Thrown network/abort error - the other shape of the same lost
      // connection. Same treatment: retry rather than claim failure.
    }
    if (attempt < JOB_RECONNECT_MAX_ATTEMPTS - 1) {
      await new Promise((res) => setTimeout(res, JOB_RECONNECT_DELAY_MS));
    }
  }
  return { status: "disconnected" };
}

/** The live preview of a generating media job, shown in the element with id
 *  *mountId*: `show(frame)` replaces the picture with a streamJob() frame and
 *  `clear()` removes it. */
export function createJobPreview(mountId) {
  const mount = document.getElementById(mountId);
  let img = null;
  let caption = null;
  return {
    show(frame) {
      if (!mount || !frame || typeof frame.data !== "string" || !frame.data) return;
      if (!img) {
        img = document.createElement("img");
        img.className = "job-preview-img";
        img.alt = t("mediaGallery.previewAlt");
        caption = el("div", "sub job-preview-caption");
        mount.replaceChildren(img, caption);
      }
      const mime = frame.mime === "image/jpeg" ? "image/jpeg" : "image/png";
      img.src = `data:${mime};base64,${frame.data}`;
      caption.textContent = t("mediaGallery.previewCaption",
        { step: frame.step ?? "?", steps: frame.steps ?? "?" });
      mount.hidden = false;
    },
    clear() {
      if (!mount) return;
      img = null;
      caption = null;
      mount.replaceChildren();
      mount.hidden = true;
    },
  };
}

/** Add *line* of a job's output to *tail*, its last six lines, which stand as the reason when
 *  the job fails. Left out: blank lines, the records of localm's own log and lines that only tell how far it is.
 *  "Sorry - " begins the message of an error that ends the command: what came before it goes. */
export function keepReason(tail, line) {
  if (!line || !line.trim() || /^(?:DEBUG|INFO|WARNING|ERROR|CRITICAL)\s+localm\b/.test(line) || isProgress(line)) return;
  if (line.startsWith("Sorry - ")) tail.length = 0;
  tail.push(line.trim());
  if (tail.length > 6) tail.shift();
}

/** A streamJob() end status, worded for dropping into a "<Operation> " +
 *  jobStatusWord(status) style message (images.js/music.js/video.js/
 *  knowledge.js/slash.js all build their non-"done" message this way).
 *  "cancelled"/"failed" already read naturally as the bare status word;
 *  "disconnected" (streamJob gave up reconnecting, or the job was already
 *  gone - never a job OUTCOME) does not - "Generation disconnected" reads
 *  as jargon and invites the same "so did it fail?" question the status is
 *  trying to avoid. "interrupted" drops into the same sentence shapes
 *  without claiming an outcome that was never observed. */
export function jobStatusWord(status) {
  const word = status === "disconnected" ? "interrupted" : status;
  return tOr(`jobLog.status.${word}`, word);
}

// Sizes are shown in binary units (GiB/MiB/KiB) but labelled GB/MB/KB - the
// GPU/LLM convention: matches the VRAM printed on the card, llama.cpp's logs,
// and HuggingFace quant tables. (The driver reports e.g. 16 GiB; showing
// decimal GB would read a confusing 17.2 for the same card.)
export const GIB = 1024 ** 3, MIB = 1024 ** 2, KIB = 1024;

export function fmtBytes(n) {
  if (n == null) return "";
  if (n >= GIB) return (n / GIB).toFixed(2) + " GB";
  if (n >= MIB) return (n / MIB).toFixed(1) + " MB";
  if (n >= KIB) return (n / KIB).toFixed(0) + " KB";
  return n + " B";
}

/** Smoothed download rate + ETA from a rolling window of {t, downloaded}
 *  samples (ms timestamps, oldest first). Averaging over the whole window
 *  (first..last) instead of the last chunk damps per-chunk jitter so the
 *  readout does not flicker. Returns {bytesPerSec, etaSec}; either is null when
 *  it cannot be computed - needs >=2 samples, a positive time span, and forward
 *  progress; etaSec also needs a known total >= the bytes so far. */
export function downloadRate(samples, total) {
  const out = { bytesPerSec: null, etaSec: null };
  if (!samples || samples.length < 2) return out;
  const first = samples[0], last = samples[samples.length - 1];
  const dt = (last.t - first.t) / 1000;
  const db = last.downloaded - first.downloaded;
  if (dt <= 0 || db <= 0) return out;
  out.bytesPerSec = db / dt;
  if (total != null && total >= last.downloaded) {
    out.etaSec = (total - last.downloaded) / out.bytesPerSec;
  }
  return out;
}

/** Seconds -> a compact ETA string: "1h 01m" / "1m 30s" / "45s". Empty for a
 *  missing / non-finite / negative value. */
export function fmtDuration(sec) {
  if (sec == null || !isFinite(sec) || sec < 0) return "";
  sec = Math.round(sec);
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  if (h) return `${h}h ${String(m).padStart(2, "0")}m`;
  if (m) return `${m}m ${String(s).padStart(2, "0")}s`;
  return `${s}s`;
}

/** The file name a server URL's path ends in, percent-decoded; "" when the
 *  path ends in none or *url* cannot be read. */
export function fileNameFromURL(url) {
  let last;
  try { last = new URL(url, location.origin).pathname.split("/").pop() || ""; }
  catch { return ""; }
  try { return decodeURIComponent(last); }
  catch { return last; }
}

/** Fetch an auth-protected image into an object URL. */
export async function fetchImageURL(path) {
  const r = await fetch(path, { headers: authHeaders() });
  if (!r.ok) throw new Error(r.statusText);
  return URL.createObjectURL(await r.blob());
}

/* ---- modal ---- */

// What closeModal runs in place of closing the open window, or null.
let modalBack = null;

/** Show the shared modal; *bodyBuilder(body)* fills it. With *back*, the x and
 *  Escape run it and leave the modal open; it stays in force until the next
 *  openModal. */
export function openModal(title, bodyBuilder, back = null) {
  modalBack = back;
  $("modal-title").textContent = title;
  const body = $("modal-body");
  body.innerHTML = "";
  $("modal").style.display = "flex";
  bodyBuilder(body);
}
/** Close the shared modal. A dialog waiting for an answer reads a close it did
 *  not make itself as a cancel. */
export function closeModal() {
  if (modalBack && $("modal").style.display !== "none") { modalBack(); return; }
  $("modal").style.display = "none";
}
$("modal-close").onclick = closeModal;
// A click outside the dialog does nothing: it neither cancels, dismisses nor
// accepts. Escape and the x cancel.
document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape" || e.defaultPrevented) return;
  if ($("modal").style.display === "none") return;
  e.preventDefault();
  closeModal();
});

/** Confirm a destructive action with the in-page modal. window.confirm() is
 *  suppressed in some mobile / PWA browsers (the NET-1 prompt() class of bug),
 *  so we render our own Cancel / <confirm> dialog. */
export function confirmDanger(title, message, confirmLabel, onConfirm) {
  openModal(title, (body) => {
    body.appendChild(el("p", "", message));
    const row = el("div", "actions");
    const cancel = el("button", "btn-secondary", t("common.modal.cancel"));
    cancel.onclick = () => ($("modal").style.display = "none");
    const ok = el("button", "btn-secondary btn-danger", confirmLabel);
    ok.onclick = () => { $("modal").style.display = "none"; onConfirm(); };
    row.appendChild(cancel);
    row.appendChild(ok);
    body.appendChild(row);
  });
}

/** Async, Promise-returning sibling of confirmDanger, for a caller that needs
 *  to `await` the outcome (e.g. only retrying a request with `force: true`
 *  once confirmed) instead of continuing inside a callback. Resolves true if
 *  confirmed, false if cancelled OR dismissed via the shared modal chrome
 *  (x / Escape) - same polling pattern as promptText above, since those
 *  handlers are not ours. */
export function confirmDangerAsync(title, message, confirmLabel, okClass = "btn-secondary btn-danger") {
  return new Promise((resolve) => {
    let settled = false;
    let watch = null;
    const finish = (value) => {
      if (settled) return;
      settled = true;
      if (watch) clearInterval(watch);
      $("modal").style.display = "none";
      resolve(value);
    };
    openModal(title, (body) => {
      body.appendChild(el("p", "modal-message", message));
      const row = el("div", "actions");
      const cancel = el("button", "btn-secondary", t("common.modal.cancel"));
      cancel.onclick = () => finish(false);
      const ok = el("button", okClass, confirmLabel);
      ok.onclick = () => finish(true);
      row.appendChild(cancel);
      row.appendChild(ok);
      body.appendChild(row);
    });
    watch = setInterval(() => {
      if ($("modal").style.display === "none") finish(false);
    }, 200);
  });
}

/** How often a page waiting for a file to be saved looks again, in ms. */
const SAVING_POLL_MS = 500;

/** How many looks in a row may go unanswered before a wait gives up. */
const SAVING_LOOKS_LOST = 60;

/** What localm's app window is writing: ``{count, failed, files?}``, read with
 *  *look*; null when the server cannot be asked. */
async function lookAtSaving(look) {
  try {
    const r = await look();
    if (!r.ok) return null;
    const d = await r.json();
    return { count: d.count || 0, failed: d.failed || 0, files: d.files };
  } catch { return null; }
}

/** The question's sentence for the files of the saving *state*. */
function stillSavingText(state) {
  const names = state.files || [];
  if (state.count === 1) {
    return names.length ? t("common.saving.one", { name: names[0] }) : t("common.saving.oneUnnamed");
  }
  return names.length
    ? t("common.saving.several", { names: names.join(", ") })
    : t("common.saving.count", { count: state.count });
}

/** Before stopping, restarting or updating localm: when its app window is
 *  writing files, ask whether to wait for them or to quit anyway, and resolve
 *  once nothing is being written any more. Resolves true to go on, false when
 *  a save failed (nothing quits then), the files could not be cancelled, or
 *  the server stops answering during the wait. Nothing being written, or a
 *  server that cannot be asked at the first look: true at once, without a
 *  question. Closing the question counts as waiting. *base* is where this server, or another
 *  instance through it, answers what it is writing. */
export async function okToQuit(base = "/v1/server/saving") {
  const look = () => fetch(base, { headers: authHeaders() });
  let state = await lookAtSaving(look);
  if (!state || !state.count) return true;
  const failedBefore = state.failed;
  let lost = 0;
  let choice;
  let asking = true;
  chooseAsync(t("common.saving.title"), stillSavingText(state),
    [{ key: "quit", label: t("common.saving.quit"), danger: true }],
    { cancelLabel: t("common.saving.wait") })
    .then((key) => { choice = key || "wait"; });
  for (;;) {
    await new Promise((resolve) => setTimeout(resolve, SAVING_POLL_MS));
    if (choice === "quit") {
      const r = await fetch(`${base}/cancel`, { method: "POST", headers: authHeaders() })
        .catch(() => null);
      const d = r && r.ok ? await r.json().catch(() => null) : null;
      if (d && !d.count) return true;
      toast(t("common.saving.cancelFailed"), true);
      return false;
    }
    if (choice === "wait" && asking) {
      asking = false;
      toast(t("common.saving.waiting"));
    }
    state = await lookAtSaving(look);
    if (!state) {
      lost += 1;
      if (lost < SAVING_LOOKS_LOST) continue;
      if (choice === undefined) closeModal();
      toast(t("common.saving.unreachable"), true);
      return false;
    }
    lost = 0;
    const failed = state.failed > failedBefore;
    if (failed || !state.count) {
      if (choice === undefined) closeModal();
      if (failed) toast(t("common.saving.failed"), true);
      return !failed;
    }
  }
}

/** Ask with the in-page modal and resolve to the key of the button chosen,
 *  or null when the dialog was cancelled or dismissed (x / Escape).
 *  *choices* are ``{key, label, danger}`` in display order; a Cancel button
 *  comes first, labelled *opts.cancelLabel* when given. */
export function chooseAsync(title, message, choices, opts = {}) {
  return new Promise((resolve) => {
    let settled = false;
    let watch = null;
    const finish = (value) => {
      if (settled) return;
      settled = true;
      if (watch) clearInterval(watch);
      $("modal").style.display = "none";
      resolve(value);
    };
    openModal(title, (body) => {
      body.appendChild(el("p", "modal-message", message));
      const row = el("div", "actions");
      const cancel = el("button", "btn-secondary", opts.cancelLabel || t("common.modal.cancel"));
      cancel.onclick = () => finish(null);
      row.appendChild(cancel);
      for (const choice of choices) {
        const btn = el("button", choice.danger ? "btn-secondary btn-danger" : "btn-secondary",
          choice.label);
        btn.onclick = () => finish(choice.key);
        row.appendChild(btn);
      }
      body.appendChild(row);
    });
    watch = setInterval(() => {
      if ($("modal").style.display === "none") finish(null);
    }, 200);
  });
}

/** What modules hold that a reload would lose: each function answers true while
 *  it holds something (app/handover.js). */
export const pageHolds = [];
/** A media page filled its fields from a gallery item: they are only in this tab. */
export function keepPage() { pageHolds.push(() => true); }

/** Reload the page. When Settings holds unsaved edits, first ask in the
 *  in-page dialog: save them and reload, discard them and reload, or stay
 *  (no reload). A save that leaves any edit unsaved keeps the page and says
 *  so. The reconnect and stale page overlays are hidden while the dialog is
 *  open and shown again when the page stays. Resolves true when the reload
 *  was started, false when the page stays. Never opens a native browser
 *  dialog. Every reload the GUI starts itself goes through here. With *keep*,
 *  the reload starts only when keep() then resolves true. *go* starts it in
 *  place of location.reload(). */
export async function reloadApp(keep, go) {
  const hidden = [];
  const stay = () => {
    for (const [ov, display] of hidden) ov.style.display = display;
    return false;
  };
  if (window.settingsDirty && window.settingsDirty()) {
    for (const id of ["reconnect-overlay", "shell-stale-overlay"]) {
      const ov = $(id);
      if (ov && ov.style.display !== "none") {
        hidden.push([ov, ov.style.display]);
        ov.style.display = "none";
      }
    }
    const pick = await chooseAsync(t("nav.leaveSettings.title"), t("settings.unsaved.reloadBody"), [
      { key: "discard", label: t("settings.unsaved.discard"), danger: true },
      { key: "save", label: t("settings.unsaved.save") },
    ], { cancelLabel: t("settings.unsaved.stay") });
    if (pick === null) return stay();
    if (pick === "save") {
      const saved = window.saveDirtySettings ? await window.saveDirtySettings() : false;
      if (!saved) {
        toast(t("settings.unsaved.notSaved"), true);
        return stay();
      }
    } else if (window.discardSettingsDraft) {
      window.discardSettingsDraft();
    }
  }
  if (keep && !(await keep())) return stay();
  if (go) go();
  else location.reload();
  return true;
}

/** In-page text-input equivalent of confirmDanger, for the free-text half of
 *  the same NET-1 class: window.prompt() is suppressed in the same mobile/PWA
 *  browsers confirmDanger's own comment names, so a raw prompt() call goes
 *  silent with no error and no toast (indistinguishable from the user
 *  cancelling). Resolves to the entered text (untrimmed, exactly like
 *  prompt()'s own return value - callers already trim/validate the same way
 *  they did with prompt()), or null if cancelled. Cancelling and submitting an
 *  emptied field resolve differently on purpose: some callers (e.g. the
 *  conversation folder prompt) treat an empty submit as "clear the value" but
 *  a cancel as "leave it alone". */
export function promptText(title, defaultValue) {
  return new Promise((resolve) => {
    let settled = false;
    let watch = null;
    let input;
    const finish = (value) => {
      if (settled) return;
      settled = true;
      if (watch) clearInterval(watch);
      $("modal").style.display = "none";
      resolve(value);
    };
    openModal(title, (body) => {
      input = el("input");
      input.type = "text";
      input.value = defaultValue || "";
      body.appendChild(input);
      const row = el("div", "actions");
      const cancel = el("button", "btn-secondary", t("common.modal.cancel"));
      cancel.onclick = () => finish(null);
      const ok = el("button", "btn-secondary", t("common.modal.ok"));
      ok.onclick = () => finish(input.value);
      row.appendChild(cancel);
      row.appendChild(ok);
      body.appendChild(row);
      input.onkeydown = (e) => {
        if (e.key === "Enter") { e.preventDefault(); finish(input.value); }
        else if (e.key === "Escape") { e.preventDefault(); finish(null); }
      };
    });
    input.focus();
    input.select();
    // Dismissing via the shared modal chrome (x / Escape) sets display:none;
    // poll for it and treat as cancel - those handlers are not ours (same
    // pattern _offerModelDownload's missing-model modal uses below, for the
    // same reason).
    watch = setInterval(() => {
      if ($("modal").style.display === "none") finish(null);
    }, 200);
  });
}

/** The note under a download's "Source:" line saying where *source* came from:
 *  found on Hugging Face by its file name, or named by an imported workflow file
 *  (with or without a sha256 to check it against). Null for a source from
 *  localm's own catalog. */
function _downloadOriginText(source) {
  if (!source) return null;
  if (source.origin === "huggingface") return t("common.modelDownload.foundOnHf");
  if (source.origin === "workflow") {
    return t(source.sha256 ? "common.modelDownload.fromWorkflow" : "common.modelDownload.fromWorkflowNoSha");
  }
  return null;
}

/** Toast that the download of *filename* ended with the streamJob() end status
 *  *status* (anything but "done"). "cancelled" (stopped, with the data saved so
 *  far kept by the server) is an info toast saying it is paused; "disconnected"
 *  says the connection was lost and it may still run; "failed" says it failed;
 *  any other status is named through jobStatusWord(). All but "cancelled" are
 *  error toasts. */
function _toastDownloadEnded(status, filename) {
  if (status === "cancelled") {
    toast(t("common.modelDownload.paused", { filename }));
  } else if (status === "disconnected") {
    toast(t("common.modelDownload.interrupted", { filename }), true);
  } else if (status === "failed") {
    toast(t("common.modelDownload.endedFailed", { filename }), true);
  } else {
    toast(t("common.modelDownload.ended", { status: jobStatusWord(status), filename }), true);
  }
}

/** Ask the server what is to be asked before a download for the person's own ComfyUI:
 *  *about* is {spec, legacy_formats} for CivitAI, {filename, class_type, input_name, plugin}
 *  for a file of a workflow. Resolves what chooseComfyPlace() shows, or null when nothing is
 *  asked. Throws when the server refuses or cannot be reached. */
export async function comfyPlace(about) {
  const r = await fetch("/api/models/comfy-place", {
    method: "POST", headers: authHeaders(), body: JSON.stringify(about),
  });
  const place = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(place.detail || r.statusText);
  return place.ask ? place : null;
}

/** Ask where the download of *place* (comfyPlace()) goes. A link or the ComfyUI itself is
 *  saved as the setting "comfy_downloads". Resolves true to go on with the download (a file
 *  that is there is not fetched again), false when the person cancelled or closed the box.
 *  Throws when the setting was not saved. */
export async function chooseComfyPlace(place) {
  const { filename, exists, ways } = place;
  const size = place.size_bytes ? fmtBytes(place.size_bytes) : "";
  const ours = { folder: place.localm_dir }, theirs = { folder: place.comfyui_dir, size };
  const says = exists ? {
    title: t("common.comfyPlace.thereTitle", { filename }),
    body: t("common.comfyPlace.thereBody"),
    link: t("common.comfyPlace.thereLinkWhat"),
    comfyui: t(size ? "common.comfyPlace.thereComfyuiWhat" : "common.comfyPlace.thereComfyuiWhatNoSize", theirs),
  } : {
    title: t("common.comfyPlace.title", { filename }),
    body: size ? t("common.comfyPlace.body", { size }) : t("common.comfyPlace.bodyNoSize"),
    link: t("common.comfyPlace.linkWhat", ours),
    comfyui: t("common.comfyPlace.comfyuiWhat", theirs),
    localm: ours.folder ? t("common.comfyPlace.localmWhat", ours) : t("common.comfyPlace.localmWhatNoFolder"),
  };
  const pick = await new Promise((resolve) => {
    let watch = null;
    const finish = (value) => {
      clearInterval(watch);
      $("modal").style.display = "none";
      resolve(value);
    };
    openModal(says.title, (body) => {
      body.appendChild(el("p", "", says.body));
      const list = el("ul");
      const row = el("div", "actions");
      const cancel = el("button", "btn-secondary", t("common.modal.cancel"));
      cancel.onclick = () => finish(null);
      row.appendChild(cancel);
      for (const way of ways) {
        const name = t(`common.comfyPlace.${way}`);
        const item = el("li");
        item.appendChild(el("strong", "", name));
        item.appendChild(el("div", "sub", says[way]));
        list.appendChild(item);
        const btn = el("button", "btn-secondary", name);
        btn.onclick = () => finish(way);
        row.appendChild(btn);
      }
      body.appendChild(list);
      if (!ways.includes("comfyui")) body.appendChild(el("p", "sub", t("common.comfyPlace.ownerSetting")));
      body.appendChild(row);
    });
    watch = setInterval(() => {
      if ($("modal").style.display === "none") finish(null);
    }, 200);
  });
  if (!pick || pick === "localm") return !!pick;
  const r = await fetch("/v1/config", {
    method: "PATCH", headers: authHeaders(), body: JSON.stringify({ comfy_downloads: pick }),
  });
  const saved = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(pageText(saved.detail || r.statusText));
  sayComfyLink(saved);
  return true;
}

/** Say what a save, answered with *saved*, did to the link in the person's ComfyUI: that it
 *  was added, and what could not be done. */
export function sayComfyLink(saved) {
  if (saved.comfy_link_added) toast(t("said.comfyLinkAdded"));
  for (const warning of saved.warnings || []) toast(warning, true);
}

/** Offer to download ONE curated missing model (repo/file/size shown in full,
 *  a real Download button - never a silent auto-pull). Resolves true whether
 *  the user downloads or skips (either way the caller proceeds to its real
 *  preflight-gated generate call, which is the authoritative check); resolves
 *  false only if the download itself failed after the user asked for it, so
 *  the caller can decide whether to keep going.  *log*, when given, gets the
 *  download's streamed progress lines appended (same log panel the page
 *  already uses for the generation job itself).  *plugin* ("image"/"music"/
 *  "video"), when given, tells the server which plugin's own ComfyUI folder
 *  to download into (NEW-COMFY-DOWNLOAD-DEST-IGNORES-PLUGIN-WORKDIR) - without
 *  it the server falls back to the legacy shared comfy_workdir only. */
function _offerModelDownload(missingModel, log, plugin) {
  const { filename, source } = missingModel;
  return new Promise((resolve) => {
    let settled = false;
    let watch = null;
    const finish = (value) => {
      if (settled) return;
      settled = true;
      if (watch) clearInterval(watch);
      $("modal").style.display = "none";
      resolve(value);
    };
    openModal(t("common.modelDownload.title", { filename }), (body) => {
      const native = missingModel.native ? "Native" : "";
      body.appendChild(el("p", "", source.size_bytes
        ? t(`common.modelDownload.body${native}`, { filename, size: fmtBytes(source.size_bytes) })
        : t(`common.modelDownload.body${native}NoSize`, { filename })));
      body.appendChild(el("p", "",
        t("common.modelDownload.source", { repo: source.repo, file: source.file })));
      const originNote = _downloadOriginText(source);
      if (originNote) body.appendChild(el("p", "sub", originNote));
      const row = el("div", "actions");
      const skip = el("button", "btn-secondary", t("common.modelDownload.notNow"));
      skip.onclick = () => finish(true);
      const dl = el("button", "btn-secondary", t("common.modelDownload.download"));
      dl.onclick = async () => {
        dl.disabled = true; skip.disabled = true; dl.textContent = t("common.modelDownload.starting");
        try {
          const place = missingModel.native ? null : await comfyPlace({
            filename, plugin: plugin || null,
            class_type: missingModel.class_type || "", input_name: missingModel.input_name || "",
          });
          if (settled) return;
          if (place) {
            settled = true;
            clearInterval(watch);
            if (!await chooseComfyPlace(place)) { resolve(true); return; }
          }
          const r = missingModel.native
            ? await fetch("/api/models/pull", {
              method: "POST", headers: authHeaders(),
              body: JSON.stringify({
                spec: source.spec, name: source.name || null,
                sha256: source.sha256 || null, model_type: source.model_type,
                type_is_hint: true,
              }),
            })
            : await fetch("/api/models/pull-comfy-source", {
              method: "POST", headers: authHeaders(),
              body: JSON.stringify({
                filename, plugin: plugin || null,
                class_type: missingModel.class_type || null,
                input_name: missingModel.input_name || null,
                repo: source.repo, file: source.file,
              }),
            });
          const data = await r.json();
          if (!r.ok) throw new Error(data.detail || r.statusText);
          if (watch) clearInterval(watch);
          $("modal").style.display = "none";
          if (log) {
            log.style.display = "block";
            log.textContent += t("common.modelDownload.progress", { filename, repo: source.repo }) + "\n";
          }
          const end = await streamJob(data.job_id, (line) => {
            if (log) { log.textContent += line + "\n"; log.scrollTop = log.scrollHeight; }
          });
          if (end.status !== "done") _toastDownloadEnded(end.status, filename);
          resolve(end.status === "done" ? "done" : true);
        } catch (e) {
          toast(t("common.modelDownload.failed", { message: e.message }), true);
          resolve(false);
        }
      };
      row.appendChild(skip);
      row.appendChild(dl);
      body.appendChild(row);
    });
    // Dismissing via the shared modal chrome (x / Escape) sets display:none;
    // poll for it and treat as "not now" - those handlers are not ours (same
    // pattern as picker.js's pickPath, for the same reason).
    watch = setInterval(() => {
      if ($("modal").style.display === "none") finish(true);
    }, 200);
  });
}

/** Offer, in ONE box, to download every file of *parts* (entries with
 *  native: true and a source, as the preflight and a job's "missing_model"
 *  event list them). One confirmation starts every download in turn, and
 *  *log*, when given, gets each file's progress lines. Resolves "done" when
 *  every file downloaded, "declined" when the person chose Not now or closed the
 *  box (nothing was downloaded), "failed" when a download did not finish, and
 *  "blocked" (with the reason shown, and no box offered) when the network
 *  policy refuses model downloads. */
export async function offerNativeDownloads(parts, log) {
  const names = parts.map((m) => m.filename).join(", ");
  const say = (msg, isError) => {
    if (isError || !log) toast(msg, !!isError);
    if (log) {
      log.style.display = "block";
      log.textContent += msg + "\n";
      log.scrollTop = log.scrollHeight;
    }
  };
  if (parts.some((m) => m.blocked)) {
    say(t("common.modelDownload.blockedOff", { names }), true);
    return "blocked";
  }
  const outcome = await new Promise((resolve) => {
    let settled = false;
    let watch = null;
    const close = () => {
      if (watch) clearInterval(watch);
      watch = null;
      $("modal").style.display = "none";
    };
    const finish = (value) => {
      if (settled) return;
      settled = true;
      close();
      resolve(value);
    };
    const single = parts.length === 1;
    const total = parts.reduce((n, m) => n + (m.source.size_bytes || 0), 0);
    const title = single
      ? t("common.modelDownload.title", { filename: parts[0].filename })
      : t("common.modelDownload.titleMany", { count: parts.length });
    openModal(title, (body) => {
      if (single) {
        const { filename, source } = parts[0];
        body.appendChild(el("p", "", source.size_bytes
          ? t("common.modelDownload.bodyNative", { filename, size: fmtBytes(source.size_bytes) })
          : t("common.modelDownload.bodyNativeNoSize", { filename })));
        body.appendChild(el("p", "",
          t("common.modelDownload.source", { repo: source.repo, file: source.file })));
        const originNote = _downloadOriginText(source);
        if (originNote) body.appendChild(el("p", "sub", originNote));
      } else {
        body.appendChild(el("p", "", total
          ? t("common.modelDownload.bodyNativeMany",
            { count: parts.length, size: fmtBytes(total) })
          : t("common.modelDownload.bodyNativeManyNoSize", { count: parts.length })));
        const list = el("ul", "");
        for (const { filename, source } of parts) {
          const item = el("li", "", source.size_bytes
            ? t("common.modelDownload.partItem", { filename, size: fmtBytes(source.size_bytes) })
            : filename);
          item.appendChild(el("div", "sub",
            t("common.modelDownload.source", { repo: source.repo, file: source.file })));
          const originNote = _downloadOriginText(source);
          if (originNote) item.appendChild(el("div", "sub", originNote));
          list.appendChild(item);
        }
        body.appendChild(list);
      }
      const row = el("div", "actions");
      const skip = el("button", "btn-secondary", t("common.modelDownload.notNow"));
      skip.onclick = () => finish("declined");
      const dl = el("button", "btn-secondary", t("common.modelDownload.download"));
      dl.onclick = async () => {
        dl.disabled = true; skip.disabled = true; dl.textContent = t("common.modelDownload.starting");
        let closed = false;
        try {
          for (let i = 0; i < parts.length; i++) {
            const { filename, source } = parts[i];
            const r = await fetch("/api/models/pull", {
              method: "POST", headers: authHeaders(),
              body: JSON.stringify({
                spec: source.spec, name: source.name || null,
                sha256: source.sha256 || null, model_type: source.model_type,
                type_is_hint: true,
              }),
            });
            const data = await r.json();
            if (!r.ok) throw new Error(data.detail || r.statusText);
            if (!closed) { closed = true; settled = true; close(); }
            say(single
              ? t("common.modelDownload.progress", { filename, repo: source.repo })
              : t("common.modelDownload.progressItem",
                { index: i + 1, count: parts.length, filename, repo: source.repo }));
            const end = await streamJob(data.job_id, (line) => {
              if (log) { log.textContent += line + "\n"; log.scrollTop = log.scrollHeight; }
            });
            if (end.status !== "done") {
              _toastDownloadEnded(end.status, filename);
              resolve("failed");
              return;
            }
          }
          resolve("done");
        } catch (e) {
          if (!closed) { settled = true; close(); }
          toast(t("common.modelDownload.failed", { message: e.message }), true);
          resolve("failed");
        }
      };
      row.appendChild(skip);
      row.appendChild(dl);
      body.appendChild(row);
    });
    watch = setInterval(() => {
      if ($("modal").style.display === "none") finish("declined");
    }, 200);
  });
  if (outcome === "declined") say(t("common.modelDownload.declined", { names }));
  else if (outcome === "done") say(t("common.modelDownload.allDone", { names }));
  return outcome;
}

/** The handlers for a media job's stream that keep a "missing_model" event
 *  (a native model that is not downloaded) apart from the text line that
 *  repeats it, which names a command: `onEvent` goes to streamJob's last
 *  argument, `show(line)` says whether a line belongs in the log, and
 *  `offer()` after the job ended offers the download in the usual box and
 *  resolves its outcome ("done", "declined", "failed", "blocked"), or null when
 *  the job named nothing missing. A "done" outcome tells the person to press
 *  Generate again. A ComfyUI job names the files only: offer() then repeats the check
 *  before Generate once and names what is still needed, in the log or through *say*. */
export function createMissingModelOffer(log, say = null) {
  let pending = null;
  let hidden = null;
  let comfy = null;
  return {
    onEvent(ev) {
      if (ev && ev.type === "missing_model" && ev.comfy) {
        comfy = ev;
        hidden = ev.text;
      } else if (ev && ev.type === "missing_model" && Array.isArray(ev.missing)) {
        const parts = ev.missing.filter((m) => m && m.native && m.source);
        if (!parts.length) return;
        pending = parts;
        hidden = typeof ev.text === "string" ? ev.text : null;
      }
    },
    show(line) {
      return hidden === null || line !== hidden;
    },
    async offer() {
      if (comfy) {
        const { comfy: kind, ask, files, text } = comfy;
        comfy = null;
        const found = { names: [] };
        await checkModelsBeforeGenerate(kind, log, ask, found);
        const names = files.filter((name) => !found.names.includes(name)).join(", ");
        const words = found.downloaded ? text : t("common.modelDownload.declined", { names });
        if (!names) { if (found.downloaded) toast(t("common.modelDownload.pressGenerate")); }
        else if (say) say(words);
        else if (log) log.textContent += words + "\n";
        else toast(words, true);
        return found.downloaded ? "done" : null;
      }
      if (!pending) return null;
      const parts = pending;
      pending = null;
      const outcome = await offerNativeDownloads(parts, log);
      if (outcome === "done") toast(t("common.modelDownload.pressGenerate"));
      return outcome;
    },
  };
}

/** Report ONE missing model localm cannot download: a toast and a log line
 *  naming the file and the workflow input that needs it. *status* is the
 *  source lookup's outcome ("not_found", "offline", "failed") when a search
 *  ran; when it is absent or "unsupported", missingModel.reason ("format",
 *  "folder", "name", "path") picks the message. An entry with no class_type or
 *  input_name (a native workflow model) gets a message that names no node
 *  wherever the picked one would. Never blocks: the real generate call's own
 *  preflight_models() gate remains authoritative. */
function _reportUncuratedMiss(missingModel, log, status) {
  const { filename, class_type, input_name, reason } = missingModel;
  let key = {
    format: "common.modelDownload.unsupportedFormat",
    folder: "common.modelDownload.unknownFolder",
    name: "common.modelDownload.genericName",
    path: "common.modelDownload.unusableName",
    not_found: "common.modelDownload.notFoundOnHf",
    offline: "common.modelDownload.searchOffline",
    failed: "common.modelDownload.searchFailed",
  }[status && status !== "unsupported" ? status : reason]
    || "common.modelDownload.uncuratedMissing";
  if ((!class_type || !input_name) && String(I18N_EN[key] || "").includes("{class_type}")) {
    key = "common.modelDownload.missingNoSource";
  }
  const msg = t(key, { filename, class_type, input_name });
  toast(msg, true);
  if (log) {
    log.style.display = "block";
    log.textContent += msg + "\n";
  }
}

/** Offer to search HuggingFace for ONE missing model that has no known source
 *  yet (preflight said it is "searchable"). Nothing is sent until the user
 *  clicks Search. A found file is then offered through _offerModelDownload,
 *  which shows its repository and asks again before downloading; any other
 *  outcome is reported through _reportUncuratedMiss. Resolves like
 *  _offerModelDownload: true to proceed, false only when a requested download
 *  failed. */
function _offerModelSearch(missingModel, log, plugin) {
  const { filename, class_type, input_name } = missingModel;
  return new Promise((resolve) => {
    let settled = false;
    let watch = null;
    const close = () => {
      if (watch) clearInterval(watch);
      watch = null;
      $("modal").style.display = "none";
    };
    const finish = (value) => {
      if (settled) return;
      settled = true;
      close();
      resolve(value);
    };
    openModal(t("common.modelDownload.title", { filename }), (body) => {
      body.appendChild(el("p", "",
        t("common.modelDownload.searchBody", { filename, class_type, input_name })));
      const row = el("div", "actions");
      const skip = el("button", "btn-secondary", t("common.modelDownload.notNow"));
      skip.onclick = () => finish(true);
      const search = el("button", "btn-secondary", t("common.modelDownload.search"));
      search.onclick = async () => {
        search.disabled = true; skip.disabled = true;
        search.textContent = t("common.modelDownload.searching");
        let data;
        try {
          const r = await fetch("/api/models/comfy-source/lookup", {
            method: "POST", headers: authHeaders(),
            body: JSON.stringify({ filename, class_type, input_name, plugin: plugin || null }),
          });
          data = await r.json();
          if (!r.ok) throw new Error(data.detail || r.statusText);
        } catch (e) {
          if (settled) return;
          toast(t("common.modelDownload.searchError", { message: e.message }), true);
          finish(true);
          return;
        }
        // The dialog was closed while the search ran; its caller has moved on.
        if (settled) return;
        if (data.status === "found" && data.source) {
          settled = true;
          close();
          const source = missingModel.native
            ? { ...data.source, spec: `${data.source.repo}:${data.source.file}`,
              name: missingModel.source_name || null, sha256: data.source.sha256 || null }
            : data.source;
          resolve(await _offerModelDownload(
            { ...missingModel, source, dest_dir: data.dest_dir }, log, plugin));
          return;
        }
        _reportUncuratedMiss({ ...missingModel, reason: data.reason }, log, data.status);
        finish(true);
      };
      row.appendChild(skip);
      row.appendChild(search);
      body.appendChild(row);
    });
    watch = setInterval(() => {
      if ($("modal").style.display === "none") finish(true);
    }, 200);
  });
}

/** Report that the pre-check itself could not run (the server's
 *  status came back "unavailable", e.g. its workflow template failed to
 *  build): a distinct, honest state instead of silently reading as "nothing
 *  missing". Never blocks: the real generate call's own preflight_models()
 *  gate remains authoritative regardless of whether this pre-check ran. */
function _reportPreflightUnavailable(log) {
  const msg = t("common.modelDownload.preflightUnavailable");
  toast(msg, true);
  if (log) {
    log.style.display = "block";
    log.textContent += msg + "\n";
  }
}

/** Pre-generate model-existence check: calls the read-only preflight endpoint
 *  for *kind* ("image" | "video" | "music"). A missing model with a known
 *  download source is offered via _offerModelDownload; one the server can
 *  search for is offered via _offerModelSearch; any other gets
 *  _reportUncuratedMiss - the user learns what's missing and where to put it
 *  before submitting, not only from the real generate call's later
 *  preflight_models() failure. When the server reports
 *  status "unavailable" (the check itself could not run), that is reported
 *  too via _reportPreflightUnavailable rather than read as "nothing missing".
 *  The files a native backend still has to download are offered together in
 *  one box (offerNativeDownloads); the result is false when they were not all
 *  downloaded (declined, failed or refused by the network policy), so the
 *  caller does not start a generation that would only stop on the missing file.
 *  Every other path resolves true (proceed) - none blocks generation on its own
 *  account. Best-effort: any failure to reach the pre-check itself also
 *  resolves true. *found* gets the ``names`` of the ComfyUI files that were downloaded or
 *  reported in *log*, and ``downloaded`` when one of them came. */
export async function checkModelsBeforeGenerate(kind, log, overrides = {}, found = { names: [] }) {
  let data;
  try {
    const r = await fetch(`/api/media/${kind}/preflight`, {
      method: "POST", headers: authHeaders(), body: JSON.stringify(overrides),
    });
    if (!r.ok) return true;
    data = await r.json();
  } catch {
    return true;
  }
  if (data && data.status === "unavailable") {
    _reportPreflightUnavailable(log);
    return true;
  }
  const missing = (data && data.missing) || [];
  const natives = missing.filter((m) => m.native && m.source);
  for (const m of missing) {
    if (m.native && m.source) continue;
    let settled = Boolean(log);
    if (m.source || m.searchable) {
      settled = await (m.source ? _offerModelDownload : _offerModelSearch)(m, log, kind) === "done";
      if (settled) found.downloaded = true;
    } else _reportUncuratedMiss(m, log);
    if (settled) found.names.push(m.filename);
  }
  if (natives.length) return (await offerNativeDownloads(natives, log)) === "done";
  return true;
}

/** Ask how to convert *model*, whose weight format llama.cpp cannot read, run
 *  the job (*onPercent* gets how far it is) and return the name of the model to
 *  load, or null when the user cancels or it fails. */
export async function askAndConvert(model, detail, onPercent) {
  const mode = await chooseAsync(t("models.convert.title", { model }), detail, [
    { key: "copy", label: t("models.convert.copy") },
    { key: "in_place", label: t("models.convert.inPlace"), danger: true },
  ]);
  if (!mode) return null;
  const r = await fetch("/api/models/convert", {
    method: "POST", headers: authHeaders(), body: JSON.stringify({ model, mode }),
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) { toast(data.detail || t("models.convert.failed"), true); return null; }
  let lastLine = "", ready = null;
  const end = await streamJob(data.job_id, (line) => { lastLine = line; }, (ev) => {
    if (ev.phase === "done") ready = ev.name;
    else if (ev.total && onPercent) onPercent(Math.floor(ev.done / ev.total * 100));
  });
  if (end.status !== "done") { toast(lastLine || t("models.convert.failed"), true); return null; }
  return ready;
}
