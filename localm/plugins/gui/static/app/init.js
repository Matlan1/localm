// SPDX-License-Identifier: AGPL-3.0-or-later
/* localm GUI - init (split from app.js). Classic script: it
   shares the one global lexical environment with the other app/* and
   pages/* scripts, so every cross-section reference resolves by bare
   name exactly as before. */
"use strict";

// --- ES module imports (auto-generated boundary; bodies unchanged) ---
import { chat, clearSignedOutChats, dropSignedOut, connectStore, convUI, ingestSharedFiles, refreshCtxLimit, renderChat, renderConvList, syncConversations } from "./chat.js";
import { populateSetupModels, reattachSessions } from "./coder.js";
import { $, SHELL_TOKEN, authHeaders, confirmDangerAsync, el, instanceCacheTrusted, refreshCsrf, reloadApp, safeStorageGet, sentPreviousShellToken, sentShellToken, setShellToken, toast } from "./helpers.js";
import { onLanguageReload, setLanguageReloadOpen, syncLanguageFromConfig, t } from "./i18n.js";
import { keyCannotText, mayDo, mayRead } from "./remedies.js";
import { syncLogoStyleFromConfig } from "./logo.js";
import { reloadKeeping, restoreHandover } from "./handover.js";
import { addRevealToggle, applyInstallGateUI, dismissInstallGate, isIOSSafari, reattachActivity, refreshModels, shouldShowInstallGate, showInstallGate, showKeyGate, startHwStats, startQrScan, stopQrScan, submitKeyGate } from "./models-sidebar.js";
import { capsLoaded, capsReady, keyLacks, loadClientPlugins, onVoicePick, pluginState, populateVoicePicker, clearKbSelect, refreshKbSelect, refreshMemory, refreshPersonas, refreshPluginCommands, refreshVoiceStatus, setupPerfCard, voice } from "./settings-perf.js";
import { CORE_VIEWS, VIEWS, showView } from "./tabs.js";
import { boundedFetch } from "./watch.js";

// CSRF self-heal: a cookie-authed write can 403 if the in-memory CSRF token went
// stale (server restart rotated the per-process secret; or a POST fired before
// the boot token fetch resolved). On such a 403, refresh from /api/session and
// retry the write ONCE. Safe: a 403 is rejected before the handler runs, so
// nothing is duplicated. Same-origin only, and only when WE sent an X-CSRF-Token
// (our own write). Installed before any fetch so it covers boot too. This, plus
// deriving the token from the session (never a separate cookie), is what makes
// "missing CSRF token" unreachable.

// The auth layer marks a 403 that rejected the shell token with this header; a
// route's own 403 (a network-policy refusal, a feature switched off) lacks it.
const SHELL_REJECTED_HEADER = "X-Localm-Shell-Rejected";

function _shellTokenRejectedBy(res) {
  try { return !!(res.headers && res.headers.get(SHELL_REJECTED_HEADER)); }
  catch { return false; }
}

/** The URL a fetch *input* (string, URL or Request) names; "" when it names none. */
function _requestUrl(input) {
  if (typeof input === "string") return input;
  if (input instanceof URL) return input.href;
  return (input && typeof input.url === "string") ? input.url : "";
}

/** True when *url* is non-empty and resolves, against this page, to this page's origin. */
function _sameOriginUrl(url) {
  if (!url) return false;
  try { return new URL(url, location.href).origin === location.origin; }
  catch { return false; }
}

/** True for the sign-in and sign-out routes, whose 401 is a wrong key, not an ended sign-in. */
function _isSessionLogin(url) {
  try { return new URL(url, location.href).pathname.startsWith("/api/session"); }
  catch { return false; }
}

/** What the server would answer to a read this key has no right to; null for every other
 *  request, which is sent. */
function _refusedUnsent(input, init) {
  const url = _requestUrl(input);
  const method = (init && init.method) || (input && input.method) || "GET";
  if (method.toUpperCase() !== "GET" || !_sameOriginUrl(url)
      || mayRead(new URL(url, location.href).pathname)) return null;
  const said = { detail: "Not asked: this key has no right to it." };
  return { ok: false, status: 403, statusText: "Forbidden", headers: new Headers(), url,
    json: async () => said, text: async () => JSON.stringify(said) };
}

const _rawFetch = boundedFetch(window.fetch.bind(window));
window.__localmRawFetch = _rawFetch;
window.fetch = async function (input, init) {
  const refused = _refusedUnsent(input, init);
  if (refused) return refused;
  const res = await _rawFetch(input, init);
  try {
    // A server whose restart could not start yet: the reconnect overlay says so.
    if (res.status === 503 && !window.__localmLocked && _sameOriginUrl(_requestUrl(input))) {
      _seeRestartWaiting(res.clone());
    }
    const hdrs = init && init.headers;
    const sent = hdrs instanceof Headers ? hdrs.get("X-CSRF-Token")
               : (hdrs && typeof hdrs === "object") ? hdrs["X-CSRF-Token"] : null;
    if (res.status === 403 && sent) {
      const url = _requestUrl(input);
      if (_sameOriginUrl(url)) {
        const fresh = await refreshCsrf();
        if (fresh && fresh !== sent) {
          const h2 = hdrs instanceof Headers ? new Headers(hdrs) : { ...hdrs };
          if (h2 instanceof Headers) h2.set("X-CSRF-Token", fresh);
          else h2["X-CSRF-Token"] = fresh;
          return await _rawFetch(input, { ...init, headers: h2 });
        }
        // Signed in before, and the server has no key any more: load the page anew.
        if (!fresh && _shellTokenRejectedBy(res)) onShellTokenRejected();
      }
    }
    // Open-mode counterpart (NEW-RESTART-DEAD-BUTTONS). The self-heal above can
    // NEVER fire in open (keyless loopback) mode: it is gated on `sent`, the
    // X-CSRF-Token WE sent, and open mode has no CSRF token at all -
    // routes/session.py returns csrf="" while no key is configured, so
    // authHeaders() sends the shell-token bearer instead. That left the one
    // credential open mode actually uses with no recovery path of any kind.
    else if (res.status === 403 && _shellTokenRejectedBy(res)
             && (sentShellToken(hdrs) || sentPreviousShellToken(hdrs))) {
      const url = _requestUrl(input);
      if (_sameOriginUrl(url)) {
        const sentToken = String(hdrs instanceof Headers ? hdrs.get("Authorization")
          : hdrs["Authorization"]).slice(7);
        const fresh = await renewShellToken(sentToken);
        if (!fresh) {
          onShellTokenRejected();
        } else if (typeof input === "string" && !(typeof ReadableStream !== "undefined"
                                                   && init.body instanceof ReadableStream)) {
          const h2 = hdrs instanceof Headers ? new Headers(hdrs) : { ...hdrs };
          if (h2 instanceof Headers) h2.set("Authorization", "Bearer " + fresh);
          else h2["Authorization"] = "Bearer " + fresh;
          return await _rawFetch(input, { ...init, headers: h2 });
        }
      }
    }
    if (res.status === 401 && window.__localmLocked === false) {
      const url = _requestUrl(input);
      if (_sameOriginUrl(url) && !_isSessionLogin(url)) {
        dropSignedOut();
        lockUI(sentShellToken(hdrs) ? "keygate.keyCreated" : "keygate.sessionEnded");
      }
    }
  } catch { /* fall through with the original response */ }
  return res;
};

// AUD-INSTANCEID (see helpers.js reconcileInstanceId): whether this origin
// already confirmed the backend's id on an earlier boot. Only then are the
// instance-scoped localStorage reads below (all run BEFORE this load's /v1/config
// round trip resolves) trusted for the FIRST paint; a brand-new pairing must not
// flash foreign data. refreshCtxLimit()/initServerConversations() then correct
// everything once their round trip lands.
const _instanceTrusted = instanceCacheTrusted();

$("setup-cwd").value = _instanceTrusted ? (safeStorageGet("localm.coderCwd") || "") : "";
// API-key gate wiring (shown by showKeyGate on a 401 boot, e.g. a network bind).
if ($("key-gate-submit")) $("key-gate-submit").onclick = submitKeyGate;
if ($("key-gate-scan")) $("key-gate-scan").onclick = startQrScan;
if ($("qr-scan-cancel")) $("qr-scan-cancel").onclick = stopQrScan;
if ($("key-gate-input")) {
  $("key-gate-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); submitKeyGate(); }
  });
}
// Onboarding install gate (mobile): Continue enters the app; Install fires the
// captured beforeinstallprompt (Android/desktop Chrome).
if ($("install-gate-continue")) $("install-gate-continue").onclick = dismissInstallGate;
if ($("install-gate-install")) $("install-gate-install").onclick = () => {
  const d = window.__deferredInstall;
  if (!d) return;
  d.prompt();
  d.userChoice.finally(() => {
    window.__deferredInstall = null;
    applyInstallGateUI({ ios: isIOSSafari(), canPrompt: false });
  });
};

// Hard auth gate (NET-1): when the server REQUIRES a key and this browser has
// none that works, show ONLY the onboarding - do NOT reveal the app shell or
// load any /api data behind an unsatisfied gate. window.__localmLocked lets late
// boot steps (deep-link restore, pages.js) bail too.
// *key* names the sentence the gate shows (showKeyGate).
export function lockUI(key = "keygate.required") {
  window.__localmLocked = true;
  setLanguageReloadOpen(false);
  const app = $("app");
  if (app) app.style.display = "none";          // nothing of localm behind the gate
  showKeyGate(key);
}
export function unlockUI() {
  window.__localmLocked = false;
  const gate = $("key-gate");
  if (gate) gate.style.display = "none";
  hideReconnectOverlay();
  const app = $("app");
  if (app) app.style.display = "";
}

// Recovery (AUTH-1b): when auth is WEDGED - logged in successfully but the page
// still boots 401 - the cause is a stale service-worker shell (or a cached
// navigation that bypassed the loopback cookie re-seed), NOT the key. Do
// automatically what the user otherwise does by hand (clear site data):
// unregister the SW, drop its caches, reload once. A sessionStorage guard bounds
// it to one attempt so it can never loop. Do NOT touch SameSite (the cookie IS
// sent same-origin; that misdiagnosis would only open CSRF).
export async function resetServiceWorkerAndCaches() {
  try {
    if ("serviceWorker" in navigator) {
      const regs = await navigator.serviceWorker.getRegistrations();
      await Promise.all(regs.map((r) => r.unregister()));
    }
  } catch { /* best-effort; the reload still fetches a fresh shell */ }
  try {
    if (window.caches) {
      const keys = await caches.keys();
      await Promise.all(keys.map((k) => caches.delete(k)));
    }
  } catch { /* best-effort */ }
}
window.resetServiceWorkerAndCaches = resetServiceWorkerAndCaches;

/** Sign this browser out: POST /api/session/logout with the session's CSRF
 *  token (read from GET /api/session first when the page has none).
 *  Once the cookie is cleared, the conversations and drafts this browser kept for
 *  the key are removed. Returns {ok: true} when the server cleared the session
 *  cookie and ended the session; otherwise {ok: false} with one of: *unreachable* true (the request
 *  did not complete), *status* and *detail* (the server refused; the cookie is
 *  kept), or *cookieCleared* true with *warnings* (the cookie is cleared but the
 *  server could not end the session). Never throws. */
export async function signOutSession() {
  if (!window.__LOCALM_CSRF__) await refreshCsrf();
  let r;
  try {
    r = await fetch("/api/session/logout", { method: "POST", headers: authHeaders(), cache: "no-store" });
  } catch {
    return { ok: false, unreachable: true };
  }
  if (!r.ok) {
    const body = await r.json().catch(() => ({}));
    const detail = body && typeof body.detail === "string" ? body.detail : "";
    return { ok: false, status: r.status, detail };
  }
  const body = await r.json().catch(() => ({}));
  const warnings = Array.isArray(body && body.warnings) ? body.warnings.map(String) : [];
  await clearSignedOutChats();
  if (warnings.length) return { ok: false, cookieCleared: true, warnings };
  return { ok: true };
}

/** Clear the page-session flags, the readable cookies, the service worker and
 *  its caches. Preferences in localStorage are kept. */
async function _clearClientSession() {
  try {
    document.cookie.split(";").forEach((c) => {
      const n = c.split("=")[0].trim();
      if (n) document.cookie = n + "=; expires=Thu, 01 Jan 1970 00:00:00 GMT; path=/";
    });
  } catch { /* ignore */ }
  try { sessionStorage.clear(); } catch { /* ignore */ }
  if (window.discardSettingsDraft) window.discardSettingsDraft();
  try { await resetServiceWorkerAndCaches(); } catch { /* ignore */ }
}

/** "Reset and re-enter key": sign this browser out on the server, clear the
 *  page-session state and reload, so the key gate asks for the key again.
 *  When the sign-out fails nothing is cleared and nothing reloads: the reason is
 *  written into *note* (an element), or shown as an error toast without one.
 *  When the cookie was cleared but the server kept the session, the client
 *  state is cleared, the reason is shown, and *button* (when given) becomes a
 *  Reload button. Returns true when the page reloads. */
export async function resetClientState(note, button) {
  const out = await signOutSession();
  const say = (text) => {
    if (note) note.textContent = text;
    else toast(text, true);
  };
  if (out.ok) {
    await _clearClientSession();
    return await reloadApp();
  }
  if (out.unreachable) { say(t("reconnect.resetUnreachable")); return false; }
  if (!out.cookieCleared) {
    say(t("reconnect.resetFailed", { reason: out.detail || "HTTP " + out.status }));
    return false;
  }
  await _clearClientSession();
  say(t("reconnect.resetServerKept", { reason: out.warnings.join("; ") }));
  if (button) {
    button.textContent = t("reconnect.reload");
    button.onclick = () => reloadApp();
  }
  return false;
}
window.resetClientState = resetClientState;

// --- open-mode shell-token recovery (NEW-RESTART-DEAD-BUTTONS) -------------
// In open (keyless loopback) mode the GUI's ONLY management credential is the
// per-process shell token: http_server.py mints it with secrets.token_urlsafe
// at startup ("per-process so it dies on restart") and web.py bakes THAT
// process's value into the index.html it serves. helpers.js reads it into a
// module-scope const at load, so it can only ever change by loading a new
// document. A page that outlives the process which served it therefore holds a
// dead credential and has no way to refresh it in place.
//
// This is not a write-only problem. The open-mode gate in http_server.py
// requires that bearer for every unsafe method AND every /api|/v1 metadata GET
// (everything except /api/session and /v1/models*), so a stale token 403s
// essentially the whole shell at once - which is what "every button is dead
// after a restart" actually is. Two known ways to end up holding one:
//   - the reconnect poll reloads on the first HTTP answer it gets, and the OLD
//     process keeps answering for the whole unload + wait_for_vram_release
//     window before it re-execs, so that reload can be served by the process
//     that is about to disappear (see onServerUnreachable below, which now
//     waits to observe a down first);
//   - sw.js falls a navigation back to the PRECACHED "/" whenever the network
//     throws, which is exactly the case during the re-exec gap - and that
//     cached copy carries whatever token was live when the worker installed.
//
// The only source of a live token is a fresh document from the CURRENT process,
// so the recovery is: drop the service worker and its caches (otherwise the
// reload can be served the same stale shell straight back out of the cache),
// then reload. A one-shot sessionStorage guard bounds it exactly like the
// AUTH-1b self-heal above, so it can never loop: if a freshly served document
// still has its token rejected then staleness is not the cause, and we SAY so
// rather than reload again or - as before this fix - unlock a shell whose every
// call fails, with nothing on screen to explain it.
export function showShellStaleOverlay() {
  let ov = $("shell-stale-overlay");
  if (!ov) {
    ov = el("div", "reconnect-overlay");
    ov.id = "shell-stale-overlay";
    const panel = el("div", "reconnect-panel");
    panel.appendChild(el("div", "reconnect-msg", t("reconnect.stalePage")));
    const again = el("button", "reconnect-reset", t("reconnect.reload"));
    again.type = "button";
    again.onclick = () => reloadApp();
    panel.appendChild(again);
    ov.appendChild(panel);
    document.body.appendChild(ov);
  }
  ov.style.display = "flex";
}
window.showShellStaleOverlay = showShellStaleOverlay;

window.reloadApp = reloadApp;

// Matches the door the server writes into the page shell (localm/local_door.py).
const _DOOR_RE = /window\.__LOCALM_DOOR__=(\{[^<]*?\});/;
// How long the door may take to answer, in ms.
const _DOOR_WAIT_MS = 3000;

/** True when this page's own address is this computer (localhost, *.localhost,
 *  127.x.x.x, ::1). */
function _onLoopback() {
  const h = location.hostname;
  return h === "localhost" || h.endsWith(".localhost") || h === "[::1]" || /^127(\.\d+){3}$/.test(h);
}

/** Ask *door* ({port, value}) on this computer for the open-mode shell token.
 *  Resolves the token, or "" when the page is not on a loopback address (then
 *  nothing is sent), the door is unknown, refuses or does not answer. Never
 *  rejects. */
async function _askDoor(door) {
  if (!door || !door.port || !_onLoopback()) return "";
  try {
    const r = await _rawFetch(`http://127.0.0.1:${door.port}/`, {
      method: "POST", body: door.value, credentials: "omit", cache: "no-store",
      signal: AbortSignal.timeout(_DOOR_WAIT_MS),
    });
    return r.ok ? await r.text() : "";
  } catch {
    return "";
  }
}

/** Read the door from a fresh copy of the page shell (GET / with cache
 *  "no-store", which the service worker passes to the network) and ask it for the
 *  open-mode shell token. Resolves the token, or "" when the server did not
 *  answer, named no door, or the door gave none. Never rejects. */
async function _readShellToken() {
  if (!_onLoopback()) return "";
  try {
    const r = await _rawFetch("/", { cache: "no-store", credentials: "same-origin" });
    if (!r.ok) return "";
    const m = _DOOR_RE.exec(await r.text());
    return m ? await _askDoor(JSON.parse(m[1])) : "";
  } catch {
    return "";
  }
}

/** Get this page's first shell token on a server without an API key: from the door
 *  it was served with (window.__LOCALM_DOOR__), else from the one a fresh copy
 *  names. */
async function _firstShellToken() {
  if (SHELL_TOKEN) return;
  setShellToken(await _askDoor(window.__LOCALM_DOOR__) || await _readShellToken());
}

// Refused shell token -> the promise of the token read after that refusal.
// A read that brought no new token is dropped from the map when it settles.
const _shellRenewals = new Map();
// Refused shell token -> Date.now() of its last read that brought no new token.
const _shellRenewalMisses = new Map();
// After a read brought no new token, no new read for the same token starts
// within this many ms.
const _SHELL_RENEW_RETRY_MS = 5000;

/** The live open-mode shell token after the server refused *sent*.
 *  When *sent* is not the token this page now holds (an earlier one), the
 *  current token is the answer and nothing is read. Otherwise the page shell is
 *  read, once for all the requests refused with *sent* while that read runs,
 *  and the token it carries becomes the one authHeaders() sends. A read that
 *  brings no new token is not repeated for *sent* within 5 s. Resolves the new
 *  token, or "" when no token different from *sent* could be read. Never
 *  rejects. */
export function renewShellToken(sent) {
  if (sent && SHELL_TOKEN && sent !== SHELL_TOKEN) return Promise.resolve(SHELL_TOKEN);
  if (_shellRenewals.has(sent)) return _shellRenewals.get(sent);
  const missed = _shellRenewalMisses.get(sent);
  if (missed !== undefined && Date.now() - missed < _SHELL_RENEW_RETRY_MS) return Promise.resolve("");
  const read = _readShellToken().then((tok) => {
    if (tok && tok !== sent) {
      setShellToken(tok);
      return tok;
    }
    _shellRenewals.delete(sent);
    _shellRenewalMisses.set(sent, Date.now());
    return "";
  });
  _shellRenewals.set(sent, read);
  return read;
}
window.renewShellToken = renewShellToken;

/** True when this tab already reloaded once for a refused shell token. */
function _shellResetTried() {
  try { return sessionStorage.getItem("localm.shellReset") === "1"; }
  catch { return false; /* sessionStorage unavailable in some private modes */ }
}

export let _shellRecoveryStarted = false;
export async function onShellTokenRejected() {
  // A stale token 403s many in-flight calls at once; recover for the first.
  if (_shellRecoveryStarted) return;
  _shellRecoveryStarted = true;
  if (_shellResetTried()) { showShellStaleOverlay(); return; }
  // A 403 proves the server ANSWERED, but during a restart the process that
  // answered may be on its way out. Confirm it is still reachable before
  // reloading, so a reload aimed into the re-exec gap lands on our own
  // reconnect overlay (which retries) instead of the browser's error page.
  if (!(await serverReachable())) { onServerUnreachable({ sawDown: true }); return; }
  try { sessionStorage.setItem("localm.shellReset", "1"); } catch { /* ignore */ }
  await resetServiceWorkerAndCaches();
  if (!(await reloadApp())) _shellRecoveryStarted = false;
}
window.onShellTokenRejected = onShellTokenRejected;

// Server-unreachable lock (AUTH-1b): the server is DOWN, NOT an auth failure.
// Show a distinct "reconnecting" overlay and auto-retry instead of the key gate,
// so a dead server is not mistaken for a bad key and re-entered in a loop. When
// it answers again, reload for a clean boot (which handles 200 vs 401 freshly).
export let _reconnectTimer = null;
// Set once a shut down of the server was requested from this page; the overlay
// then stays in its "shutdown" form.
let _shutdownRequested = false;
// The sentences for what is known about the restart the overlay waits for:
// [pending work or "", changed address].
let _knownOfRestart = [];
// The step the server last said the restart is at, or null.
let _restartStep = null;
// The page only heard of the restart over the live channel: it comes back as it
// was, without a reload.
let _onlyHeard = false;

const _STEP_SENTENCES = {
  unloading: "reconnect.stepUnloading", card: "reconnect.stepCard",
  repair: "reconnect.stepRepair", parts: "reconnect.stepParts",
  rollback: "reconnect.stepRollback", restart: "reconnect.stepRestart",
  update: "reconnect.stepUpdate", stopping: "reconnect.stepStopping",
};
// The steps whose sentence says the pending work itself.
const _STEPS_SAY_WORK = new Set(["card", "repair", "parts", "rollback", "update"]);
// The steps that carry the pending work out: once one is said, the work sentence
// is not said again.
const _STEPS_DO_WORK = new Set(["card", "repair", "parts", "rollback"]);

/** Show the full-page overlay for a server that does not answer.
 *  *mode* "reconnecting" (default): a spinner, the unreachable text and the
 *  "Reset and re-enter key" button. *mode* "shutdown": the shut down text and a
 *  Reload button that, once the server answers again, reloads through
 *  reloadApp or, when the person stays, shows the page again. The panel is
 *  rebuilt only when the mode changes, so a note written into it stays. */
export function showReconnectOverlay(mode = "reconnecting") {
  let ov = $("reconnect-overlay");
  if (!ov) {
    ov = el("div", "reconnect-overlay");
    ov.id = "reconnect-overlay";
    document.body.appendChild(ov);
  }
  if (ov.dataset.mode !== mode) {
    const panel = el("div", "reconnect-panel");
    const note = el("div", "reconnect-msg reconnect-note");
    note.setAttribute("role", "status");
    if (mode === "shutdown") {
      panel.appendChild(el("div", "reconnect-msg", t("reconnect.shutDown")));
      const again = el("button", "reconnect-reset", t("reconnect.reload"));
      again.type = "button";
      again.onclick = async () => {
        if (await serverReachable()) _serverBack();
        else note.textContent = t("reconnect.stillDown");
      };
      panel.appendChild(again);
      panel.appendChild(note);
    } else {
      panel.appendChild(el("div", "reconnect-spinner"));
      panel.appendChild(el("div", "reconnect-msg", t("reconnect.unreachable")));
      panel.appendChild(note);              // what is going on stands above the button
      const reset = el("button", "reconnect-reset", t("reconnect.reset"));
      reset.type = "button";
      reset.onclick = async () => {
        reset.disabled = true;
        try { await resetClientState(note, reset); }
        finally { reset.disabled = false; }
      };
      panel.appendChild(reset);
    }
    ov.replaceChildren(panel);
    ov.dataset.mode = mode;
  }
  ov.style.display = "flex";
}
export function hideReconnectOverlay() {
  const ov = $("reconnect-overlay");
  if (ov) ov.style.display = "none";
}

// R25: first-load progress. Shown immediately at boot so the cold-start wait
// (the first /api/models can block many seconds while the model loads) reads as
// in-progress, not a blank shell. Distinct in copy from the reconnect overlay
// (server DOWN). Hidden once the model list resolves or fails, so it never stacks
// over the gate or the app.
export function showStartupOverlay() {
  let ov = $("startup-overlay");
  if (!ov) {
    ov = el("div", "reconnect-overlay startup-overlay");
    ov.id = "startup-overlay";
    const panel = el("div", "reconnect-panel");
    panel.appendChild(el("div", "reconnect-spinner"));
    panel.appendChild(el("div", "reconnect-msg", t("reconnect.starting")));
    ov.appendChild(panel);
    document.body.appendChild(ov);
  }
  ov.style.display = "flex";
}
export function hideStartupOverlay() {
  const ov = $("startup-overlay");
  if (ov) ov.style.display = "none";
}
window.showStartupOverlay = showStartupOverlay;
window.hideStartupOverlay = hideStartupOverlay;

// Reachability probe carrying NO auth headers, so it can NEVER fail for a
// client-side reason (a bad cookie/header that makes authHeaders throw). ANY HTTP
// response - even 401 - proves the server is reachable; only a thrown fetch means
// it is genuinely down. Makes the "server unreachable" verdict actually mean it.
export async function serverReachable() {
  try {
    await _rawFetch("/api/models", { cache: "no-store" });
    return true;
  } catch {
    return false;
  }
}
window.serverReachable = serverReachable;

// Identity probe carrying NO auth headers, same as serverReachable: returns the
// /whoami payload, or null if the server did not answer or the body did not parse.
export async function fetchWhoami() {
  try {
    const r = await fetch("/whoami", { cache: "no-store" });
    if (!r.ok) return null;
    return await r.json();
  } catch {
    return null;
  }
}
window.fetchWhoami = fetchWhoami;

// How many consecutive REACHABLE polls to accept as "the server came back" when
// there is no per-process id to compare against (the sawDown path, or a /whoami
// answer with no instance_id).
const _UP_POLLS_WITHOUT_DOWN = 3;   // ~9s at the 3s poll interval
const _RESTART_OVERDUE_MS = 120000; // without any answer: the overlay says so

// What answers at the server's address: {who} is LocaLM's /whoami answer (null:
// nothing answers, or a proxy's 5xx), {redirected} the address leads elsewhere,
// {other} another program answers.
async function _probeServer() {
  try {
    // no-store: a browser keeps a permanent redirect and would repeat it from its cache.
    const r = await fetch("/whoami", { redirect: "manual", cache: "no-store" });
    if (r.type === "opaqueredirect" || (r.status >= 300 && r.status < 400)) {
      return { redirected: true };
    }
    // A refusal (400, 401, 403) or a proxy's 5xx says nothing about who answers.
    if (r.status >= 500 || [400, 401, 403].includes(r.status)) return { who: null };
    if (!r.ok) return { other: true };
    const who = await r.json();
    if (!who || (who.app && who.app !== "localm")) return { other: true };
    return { who };
  } catch (e) {
    return e instanceof SyntaxError ? { other: true } : { who: null };
  }
}

// The line of the overlay that says nothing answers.
const _headline = () => document.querySelector("#reconnect-overlay .reconnect-msg:not(.reconnect-note)");
// Whether the page knows what LocaLM does: an update or a stop under way, or named
// work still to come. The headline is not shown then.
const _doingKnown = () => _restartStep === "update" || _restartStep === "stopping"
  || !!_knownOfRestart[0];

// The overlay's note: *first*, then what is known about the restart, a line each.
function _sayNote(first) {
  const note = document.querySelector("#reconnect-overlay .reconnect-note");
  if (_STEPS_DO_WORK.has(_restartStep)) _knownOfRestart = ["", _knownOfRestart[1]];
  if (_doingKnown() && _headline()) _headline().hidden = true;
  const [work, address] = _knownOfRestart;
  const workSaid = _STEPS_SAY_WORK.has(_restartStep) && first === t(_STEP_SENTENCES[_restartStep]);
  const text = [first, workSaid ? "" : work, address].filter(Boolean).join("\n");
  if (note && note.textContent !== text) note.textContent = text;
  // While LocaLM says its step or what it does is known, the key is not the reason
  // for the wait.
  const reset = document.querySelector("#reconnect-overlay .reconnect-reset:not(.reconnect-reload)");
  if (reset) reset.hidden = (!!_restartStep || _doingKnown()) && first !== t("reconnect.notBack");
}

// The sentences for what the restart route said is known (its `wait`).
function _knownSentences(wait) {
  if (!wait) return [];
  const work = { card: "reconnect.workCard", update: "reconnect.workUpdate",
    repair: "reconnect.workRepair" }[wait.work];
  const said = [work ? t(work) : ""];
  const to = wait.address;
  if (to) {
    const host = to.host || location.hostname;
    const url = `${to.scheme}://${host.includes(":") && !host.startsWith("[") ? `[${host}]` : host}`
      + `:${location.port || (location.protocol === "https:" ? "443" : "80")}`;
    said.push(t(to.local_only ? "reconnect.onlyLocal" : "reconnect.newAddress", { url }));
  }
  return said;
}

function _offerReload() {
  const panel = document.querySelector("#reconnect-overlay .reconnect-panel");
  if (!panel || panel.querySelector(".reconnect-reload")) return;
  const again = el("button", "reconnect-reset reconnect-reload", t("reconnect.reload"));
  again.type = "button";
  again.onclick = () => reloadApp();
  panel.appendChild(again);
}

async function _seeRestartWaiting(res) {
  try {
    if (!(await res.json()).restart_waiting) return;
  } catch {
    return;                                                 // some other 503
  }
  const who = await fetchWhoami();
  onServerUnreachable(who && who.instance_id ? { priorInstanceId: who.instance_id }
    : { sawDown: true });
}

// *sawDown* records whether the caller has already OBSERVED the server
// unreachable. bootAuthProbe has (a thrown fetch is why it calls this), so it
// passes true and keeps the original behaviour: reload on the first poll that
// answers.
//
// *priorInstanceId*, when given, is the /whoami instance_id captured right
// before a restart was requested. Every poll then compares against it instead
// of guessing from a bounded up-poll count: the OLD process keeps answering
// through its own unload-and-wait sequence before it re-execs, so "still
// reachable" does not mean "the new process is up" - only a DIFFERENT
// instance_id does. Passed only by the Settings "Restart server" button.
//
// *wait* is what the restart route said is known about this restart (its pending
// work and a changed address); the overlay says it while it waits. A call with a
// *wait* key is the one that asked for the restart: its page reloads afterwards.
//
// *step* and *heard* come from a restart frame of the live channel: the overlay
// says the step, and a page that only heard of the restart comes back without a
// reload, also when the server gives the restart up.
//
// *reason* "shutdown" says the server was shut down on request: the overlay
// says so, offers no key reset and does not poll; every later call on this page
// keeps that overlay.
let _versionBefore = null;   // the version of the server that restarts

export function onServerUnreachable(opts) {
  window.__localmLocked = true;
  setLanguageReloadOpen(false);
  const app = $("app");
  if (app) app.style.display = "none";
  if (opts && opts.version) _versionBefore = opts.version;
  const gate = $("key-gate");
  if (gate) gate.style.display = "none";   // a connectivity problem, not a key one
  if (opts && opts.reason === "shutdown") _shutdownRequested = true;
  if (_shutdownRequested) {
    if (_reconnectTimer) {
      clearInterval(_reconnectTimer);
      _reconnectTimer = null;
    }
    showReconnectOverlay("shutdown");
    return;
  }
  showReconnectOverlay();
  if (_reconnectTimer) {
    if (opts && "wait" in opts) _onlyHeard = false;
    if (opts && opts.wait) _knownOfRestart = _knownSentences(opts.wait);
    if (opts && opts.step) _restartStep = opts.step;
    if (opts && (opts.wait || opts.step)) _sayNote(_runningSentence());
    return;
  }
  let downSeen = !!(opts && opts.sawDown);
  const priorInstanceId = opts && opts.priorInstanceId;
  let upPolls = 0;
  let idlePolls = 0;          // answers of the old server with no restart under way
  _knownOfRestart = _knownSentences(opts && opts.wait);
  _restartStep = (opts && opts.step) || null;
  _onlyHeard = !!(opts && opts.heard);
  _versionBefore = (opts && opts.version) || null;
  let newVersion = null;
  let silentSince = 0;
  _sayNote(_restartStep ? _runningSentence() : "");
  const done = () => {
    clearInterval(_reconnectTimer);
    _reconnectTimer = null;
    const changed = !!(_versionBefore && newVersion && newVersion !== _versionBefore);
    if (!_onlyHeard) _serverBack(changed);     // back up -> clean boot handles 200/401
    else if (changed) _loadNewVersion();
    else _showPageAgain();
  };
  // Asked for by this page, the server answered just now: no headline until a probe says.
  if (priorInstanceId && _headline()) _headline().hidden = true;
  const silent = () => {
    silentSince = silentSince || Date.now();
    if (_restartStep === "stopping") {       // nothing is expected to answer
      _sayNote(t(_STEP_SENTENCES.stopping));
      return;
    }
    const overdue = Date.now() - silentSince >= _RESTART_OVERDUE_MS;
    if (overdue && _headline()) _headline().hidden = true;   // the 2-minute sentence says it
    // An update's restart goes on while nothing answers.
    const during = _restartStep === "update" ? t(_STEP_SENTENCES.update) : "";
    _sayNote(overdue ? t("reconnect.notBack") : during);
  };
  _reconnectTimer = setInterval(async () => {
    const probe = await _probeServer();
    // The headline says that nothing answers: not shown while something does, nor
    // while what LocaLM does is known.
    const head = _headline();
    if (head) head.hidden = !!(probe.who || probe.redirected || probe.other) || _doingKnown();
    if (probe.redirected) {
      silentSince = 0;
      _sayNote(t("reconnect.redirected"));
      _offerReload();
      return;
    }
    document.querySelector("#reconnect-overlay .reconnect-reload")?.remove();
    if (probe.other) { silentSince = 0; _sayNote(t("reconnect.otherProgram")); return; }
    if (priorInstanceId) {
      const who = probe.who;
      if (!who) { silent(); return; }                      // still down - keep waiting
      silentSince = 0;
      if (who.instance_id) {
        if (who.instance_id === priorInstanceId) {          // still the OLD process - keep waiting
          _versionBefore = _versionBefore || who.version;
          if (who.restart_waiting) {
            idlePolls = 0;
            _restartStep = null;
            _sayNote(t("reconnect.restartWaiting", { reason: who.restart_waiting }));
            return;
          }
          if (who.restart_step) { _restartStep = who.restart_step; idlePolls = 0; }
          else if (_onlyHeard && ++idlePolls >= _UP_POLLS_WITHOUT_DOWN) { done(); return; }
          _sayNote(_runningSentence());
          return;
        }
        // a different instance_id: this IS the new process
        newVersion = who.version;
      } else if (++upPolls < _UP_POLLS_WITHOUT_DOWN) {
        return;                                             // no id to compare - bounded fallback
      }
      done();
      return;
    }
    if (!(await serverReachable())) { downSeen = true; silent(); return; }   // still down
    silentSince = 0;
    if (!downSeen && ++upPolls < _UP_POLLS_WITHOUT_DOWN) return;    // may be the OLD process
    done();
  }, 3000);
}
window.onServerUnreachable = onServerUnreachable;

// What is said while the old server still answers: the step it said, else that it
// is getting ready.
function _runningSentence() {
  return t(_STEP_SENTENCES[_restartStep] || "reconnect.stillRunning");
}

/** A `restart` frame of the live channel: {step, instance_id, version}. A page that
 *  asked for a restart itself (window.__localmAskedRestart) takes it only once its
 *  own overlay is up. */
export function onRestartStep(ev) {
  if (window.__localmAskedRestart && !_reconnectTimer) return;
  onServerUnreachable({ priorInstanceId: ev.instance_id, step: ev.step, heard: true,
    version: ev.version });
}
window.onRestartStep = onRestartStep;

/** The server answers again and this page only heard of its restart: the page is
 *  shown as it was, with a renewed shell token in open mode and the models read
 *  again. */
async function _showPageAgain() {
  if (SHELL_TOKEN) await renewShellToken(SHELL_TOKEN);
  unlockUI();
  setLanguageReloadOpen(true);
  refreshModels();
}

// A page that only heard of a restart into another version loads that version, or
// stays as it is when that would lose something.
async function _loadNewVersion() {
  if (!(await reloadKeeping({ fresh: true }))) await _showPageAgain();
}

let _pageVersion = null;   // the version of the server this page came from

/** A hidden tab hears of no restart. At its start, and when shown again, the page
 *  reads the server's version; another one than it came from loads anew, keeping
 *  what only the tab holds, or leaves the page as it is. */
export async function checkPageVersion() {
  if (window.__localmLocked || _reconnectTimer) return;
  const version = (await _probeServer()).who?.version;
  if (!version) return;
  _pageVersion = _pageVersion || version;
  if (version !== _pageVersion) await reloadKeeping({ fresh: true });
}
document.addEventListener("visibilitychange", () => { if (!document.hidden) checkPageVersion(); });

/** The server answers again after the reconnect overlay: reload through
 *  reloadKeeping. When the page stays (something it holds cannot be kept, or
 *  unsaved Settings edits), the
 *  page is shown again, with a renewed shell token in open mode. */
async function _serverBack(fresh = false) {
  if (await reloadKeeping({ fresh })) return;
  _shutdownRequested = false;
  window.__localmAskedRestart = false;
  if (SHELL_TOKEN) await renewShellToken(SHELL_TOKEN);
  unlockUI();
  setLanguageReloadOpen(true);
}

/** Grey the chat microphone: this key may not dictate, or the voice plugin is not installed. */
function markVoiceNotInstalled() {
  voice.available = false;
  voice.reason = keyLacks("voice") ? keyCannotText(t("voice.dictation")) : t("voice.notInstalledReason");
  voice.canDownload = false;
  const mic = $("chat-mic");
  if (mic) { mic.classList.add("unavailable"); mic.title = voice.reason; }
}

/** The page-load reads of plugin routes: *run* reads the plugin's route, *absent*
 *  (optional) sets the page state for a plugin that is not active. Every page-load
 *  read of a plugin route is listed here and run through runPluginProbes. */
export const PLUGIN_BOOT_PROBES = Object.freeze([
  Object.freeze({ plugin: "chat", run: refreshPersonas }),
  Object.freeze({ plugin: "rag", run: refreshKbSelect, absent: clearKbSelect }),
  Object.freeze({ plugin: "memory", run: refreshMemory }),
  Object.freeze({ plugin: "voice", run: refreshVoiceStatus, absent: markVoiceNotInstalled }),
  Object.freeze({ plugin: "coder", run: reattachSessions }),
]);

// The pluginState array before any /api/capabilities answer; an answer replaces it.
const _pluginStateUnanswered = pluginState;

/** True when the /api/capabilities answer lists plugin *name* as installed and
 *  enabled for this key. False before that answer arrives and when it failed. */
export function pluginActive(name) {
  return pluginState.some((p) => p && p.name === name && p.active === true);
}

// The number of the newest runPluginProbes round.
let _probeRound = 0;

/** Wait for the first /api/capabilities load, then run each probe's *run* for
 *  an active plugin and its *absent* for any other. When that load got no
 *  answer, every probe's *run* runs. Each *run* gets a function that is true
 *  while its round is the newest, so a read of an earlier round that finishes
 *  later writes nothing. Resolves when every started read has settled; never
 *  rejects. */
export async function runPluginProbes(probes = PLUGIN_BOOT_PROBES) {
  await capsReady;
  const round = ++_probeRound;
  const isCurrent = () => round === _probeRound;
  const answered = pluginState !== _pluginStateUnanswered;
  const started = [];
  for (const probe of probes) {
    if (!answered || pluginActive(probe.plugin)) started.push(probe.run(isCurrent));
    else if (probe.absent) probe.absent();
  }
  await Promise.allSettled(started);
}

const RIGHTS_WAIT_MS = 2000;

// Boot auth probe (AUTH-1b refactor). Returns true when authed (the caller then
// loads the app). status 0 / unreachable -> reconnect overlay (NOT the gate);
// 401 -> key gate, OR a one-shot stale-shell self-heal if a prior login should
// already have authed; 200 -> unlock.
export async function bootAuthProbe() {
  // On every other server the first request goes out at once.
  if (window.__LOCALM_DOOR__) await _firstShellToken();
  let status;
  let configUnreadable = false;
  try {
    const r = await fetch("/api/models", { headers: authHeaders() });
    status = r.status;
    configUnreadable = r.headers && r.headers.get("X-Localm-Config-Unreadable") === "1";
  } catch {
    // The authed request could not complete. Before declaring the server
    // unreachable (a dead-end overlay), confirm with a header-free probe: if the
    // server answers at all it is UP and the failure was client-side, so treat it
    // as "needs auth" (the recoverable key gate), NOT a dead server.
    status = (await serverReachable()) ? 401 : 0;
  }
  if (status === 0) { onServerUnreachable({ sawDown: true }); return false; }
  // A 403 on the boot probe is the open-mode stale-shell-token case
  // (NEW-RESTART-DEAD-BUTTONS): in open mode the gate in http_server.py demands
  // the per-process shell bearer for this very GET, so a page served by an
  // earlier process fails it. This used to fall through to unlockUI() below and
  // reveal a shell whose every subsequent call 403s, with nothing on screen
  // saying why - the dead-buttons report. Recover instead, and never report
  // authed. Scoped to the case we can actually diagnose: only when we HAVE a
  // shell token, i.e. we really are the open-mode client this describes. A 403
  // without one is some other condition and keeps its existing handling rather
  // than being swept into this recovery.
  if (status === 403 && sentShellToken(authHeaders())) {
    await onShellTokenRejected();
    return false;
  }
  // No token on a server without a key. A page on a loopback address reloads once;
  // after that it offers Reload when the server named no door port. Every other page
  // is told to set a key.
  if (status === 403 && window.__LOCALM_DOOR__) {
    if (_onLoopback() && !(_shellResetTried() && window.__LOCALM_DOOR__.port)) {
      await onShellTokenRejected();
    } else lockUI("keygate.otherComputer");
    return false;
  }
  if (status === 401) {
    // A SUCCESSFUL login (marker set by submitKeyGate / the Settings key save)
    // that still boots 401 means the cached shell, not the key, is wedged ->
    // reset it once and reload, so the user never has to clear site data.
    if (sessionStorage.getItem("localm.loginOk") === "1"
        && sessionStorage.getItem("localm.swReset") !== "1") {
      sessionStorage.removeItem("localm.loginOk");
      sessionStorage.setItem("localm.swReset", "1");   // one-shot guard - no loop
      await resetServiceWorkerAndCaches();
      await reloadApp();
      return false;
    }
    lockUI(configUnreadable ? "keygate.configUnreadable" : undefined);
    return false;
  }
  // Authed (or open / loopback mode): clear recovery flags and reveal the app.
  try {
    sessionStorage.removeItem("localm.loginOk");
    sessionStorage.removeItem("localm.swReset");
    // Same for the shell-token guard: this boot's credential works, so a LATER
    // restart in the same tab must get its own recovery attempt. Leaving it set
    // would make the second restart of a session skip straight to the "reload
    // by hand" overlay having never retried.
    sessionStorage.removeItem("localm.shellReset");
  } catch { /* sessionStorage may be unavailable in some private modes */ }
  unlockUI();
  return true;
}
window.bootAuthProbe = bootAuthProbe;

(async () => {
  showStartupOverlay();   // R25: immediate first-load feedback (cold start is slow)
  // Probe auth before loading any app data or revealing the shell.
  const authed = await bootAuthProbe();
  if (!authed) { hideStartupOverlay(); return; }   // gate / reconnect overlay takes over
  // Stash the session's CSRF token (derived server-side, in lockstep with the
  // session) before any state-changing request can fire, so the first write never
  // has to rely on the 403 self-heal, and learn what this key may read. Awaited so
  // both are ready before the app loads.
  await refreshCsrf();
  // On a phone not yet installed, show the one-time install landing first; the
  // app still loads behind it and is revealed by "Continue". Desktop / installed
  // / returning visits fall straight through.
  if (shouldShowInstallGate()) showInstallGate();
  // Authenticated (or open/loopback mode): load the app.
  syncLogoStyleFromConfig();   // reconcile the wordmark with the shared config
  // R25: hide the startup overlay once the model list resolves (the app is usable)
  // or fails - never leave it stuck over the shell.
  const modelsReady = refreshModels().then(() => populateSetupModels());
  window.__localmModelsReady = modelsReady;   // tests await the startup model refresh
  // Server persistence depends on knowing the privacy state first.
  const convReady = refreshCtxLimit().then(connectStore);
  convReady.then(restoreHandover);
  checkPageVersion();
  // AUD-INSTANCEID (see helpers.js reconcileInstanceId): the startup overlay is
  // position:fixed/inset:0/opaque, fully covering #app and the conversation
  // sidebar. A browser confirmed for a DIFFERENT prior backend (instanceCacheTrusted
  // true but WRONG id) paints that backend's cached conv list synchronously at boot
  // (fast path below this IIFE). So wait on BOTH modelsReady AND convReady (whose
  // refreshCtxLimit runs the instance-id reconciliation) before hiding the overlay,
  // not refreshModels alone - otherwise the foreign list can flash before the
  // mismatch is detected and the DOM corrected.
  Promise.allSettled([modelsReady, convReady]).finally(hideStartupOverlay);

  // P1a: everything below talks to an authenticated /api endpoint (or starts a
  // timer that will), so none of it may run until bootAuthProbe() above has
  // actually confirmed this client is authed (or in open/loopback mode). These
  // used to sit at the top level, past the end of this IIFE - but an async IIFE
  // that is never awaited does not block the module body that follows it: the
  // module's synchronous execution reached these calls and fired them before
  // bootAuthProbe()'s own `await fetch(...)` had a chance to resolve, so a
  // keyless client (a 401 boot) fired every one of them before the key gate
  // ever showed. Moving them here - behind the `authed` check above - is a
  // SEQUENCING fix, not a flag check: a `window.__localmLocked` guard on each
  // function would have been a structural no-op for this exact race, since the
  // flag itself is not set until lockUI()/unlockUI() run, which is further
  // down this same async chain.
  runPluginProbes();
  // Kept (not fired and forgotten) because the `?view=` deep link below has to
  // wait for the plugin tabs' view sections to exist before it can land on one.
  const clientPluginsReady = loadClientPlugins();
  refreshPluginCommands();
  capsReady.then(() => { if (window.__localmLocked === false) setLanguageReloadOpen(true); });
  // Once the rights are known, or after RIGHTS_WAIT_MS without them.
  Promise.race([capsReady, new Promise((r) => setTimeout(r, RIGHTS_WAIT_MS))]).then(() => {
    if (mayDo("settings")) syncLanguageFromConfig();   // showLanguageList does it for the others
    startHwStats();   // live CPU/RAM/VRAM/GPU readout in the status bar
    setupPerfCard();  // Settings: GPU-layers/context sliders + live VRAM estimate
  });
  setInterval(refreshModels, 30000);
  // A tab brought back to the front re-reads the model at once: a model loaded
  // or unloaded from another tab or the API is shown without waiting for the poll.
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") { refreshModels(); syncConversations(); }
  });
  window.addEventListener("focus", syncConversations);
  // Another tab of this browser saved or deleted a conversation.
  window.addEventListener("storage", (e) => {
    if (e.key === "localm.conversations") syncConversations();
    if (e.key === "localm.signedOut" && e.newValue) dropSignedOut({ clear: true });
  });
  // The resolved ctx ceiling only exists once a model has loaded - keep the
  // compaction threshold in sync as models load or switch.
  setInterval(refreshCtxLimit, 30000);
  reattachActivity();  // ADR-0008 U4: cross-session/cross-tab background operations

  // Deep links + restore (P1a, second half). Every branch below ends in
  // showView(), and tabs.js's showView calls window.onViewShown(name) ->
  // pages/dispatch.js, which fires authenticated /api and /v1 reads for
  // whichever page it lands on (models -> refreshModelsPage; settings ->
  // refreshSettingsPage + refreshUploadsList + refreshPerfEstimate; images/
  // music/video -> warmComfyStatus + history). The `?shared=` branch fetches
  // /api/share/pending and the `?pull=` branch POSTs the redeem endpoint
  // directly.
  //
  // This block used to sit at the TOP LEVEL, below this IIFE, each branch
  // wrapped in `setTimeout(..., 0)` and guarded on `window.__localmLocked`.
  // Both halves of that were ineffective, in the same way the first half of
  // P1a was: a 0 ms timer is a MACROTASK queued during module evaluation, so
  // it runs BEFORE bootAuthProbe()'s `await fetch(...)` resolves - at which
  // point the flag is still `undefined`, because it is only ever assigned by
  // lockUI()/unlockUI()/onServerUnreachable() further down this same async
  // chain. `undefined` fails OPEN in BOTH polarities that were used
  // (`if (window.__localmLocked) return;` did not return; `if
  // (!window.__localmLocked) showView(...)` proceeded), so a keyless (401)
  // client fired the whole page's authenticated reads before the key gate
  // ever showed. No prior state was needed: `/?view=models` alone reached it,
  // from any link or hidden iframe pointing at the local server - the same
  // threat model SEC-PULL-CONFIRM names below.
  //
  // Running here instead is a SEQUENCING fix: `authed` above is a resolved
  // network answer, not a flag that may not be set yet. A bare `=== false`
  // flip would NOT have worked - the timer still precedes unlockUI(), so it
  // would have dropped the restore on every healthy authed boot instead.
  // The guards are gone rather than kept as defence in depth: reaching this
  // line already proves bootAuthProbe() returned true and unlockUI() ran, so
  // a re-check here would be provably dead code implying a protection this
  // block no longer needs. The `setTimeout(..., 0)` wrappers are gone with
  // them - they existed only to let pages/*.js install window.onViewShown and
  // the #pull-start handler first, and awaiting the boot probe's round trip
  // already orders this after the entire module graph has evaluated.
  const params = new URLSearchParams(location.search);
  const pullSpec = params.get("pull");      // from `localm gui --pull SPEC`
  const pullToken = params.get("pull_token");  // spec-bound one-time grant, see below
  const viewParam = params.get("view");
  const sharedTo = params.get("shared");    // from the PWA share target (phone)
  window.__localmOpenedWith = "";           // read: index.html may not open it again
  if (sharedTo) {
    // A phone shared image(s) into localm: land on chat and ingest them.
    history.replaceState(null, "", location.pathname);
    showView("chat");
    ingestSharedFiles();
  } else if (pullSpec || viewParam) {
    // Strip the query so a reload doesn't restart the download.
    history.replaceState(null, "", location.pathname);
    // A plugin tab (coder/images/music/video/knowledge/jobs) is NOT in VIEWS at
    // module-eval time: tabs.js seeds VIEWS with CORE_VIEWS alone, and
    // rebuildViews() appends the plugin tabs only once /api/capabilities has
    // been read. Deciding before that lands makes a perfectly valid tab fail the
    // includes() test below and silently become "models" - and the line above
    // has already stripped the query, so nothing can retry it. `localm gui`
    // prints /?view=models, a CORE view, which is why this never showed up in
    // normal use.
    //
    // So wait for the ANSWER instead of deciding from an absence, exactly as
    // pages/settings.js waits on capsReady before reading caps.fsAccess. BOTH
    // signals are needed and they are not the same one: capsLoaded covers VIEWS
    // (refreshPluginCommands -> renderNav -> rebuildViews, all inside the try
    // whose `finally` resolves it), while #view-jobs is built by the jobs client
    // entry itself and is reached only through loadClientPlugins()'s dynamic
    // imports - without that second wait showView() finds no #view-jobs and
    // falls back to chat. Neither promise can reject, and capsLoaded resolves in
    // a `finally` on every exit path, so an unreachable server degrades to the
    // "models" fallback below rather than hanging here.
    //
    // convReady is the THIRD signal and it is about precedence, not readiness.
    // Every browser that has never paired with this backend reconciles as
    // "mismatched" (helpers.js reconcileInstanceId - a brand-new origin counts,
    // not just a genuinely foreign one), and chat.js answers that by calling
    // showView("chat") to drop a saved view restored from another install. That
    // correction lands whenever /v1/config resolves, so without waiting for it
    // the deep link and the correction race: MEASURED here as a real
    // intermittent, ?view=knowledge landing on view-chat in one run of three
    // while passing in the other two. Waiting makes the explicit url win
    // deterministically instead of usually. It does not weaken the correction -
    // every instance-scoped wipe it performs still happens, and a `?view=` in
    // THIS url is not the foreign-install leftover that branch exists to clear.
    //
    // Gated on viewParam so a bare `?pull=` keeps its current timing. A core view
    // is in VIEWS from the start and waits for convReady alone; a plugin view
    // waits for the whole plugin-list load (capsLoaded, retries included).
    if (viewParam) {
      await Promise.allSettled(CORE_VIEWS.includes(viewParam)
        ? [convReady] : [capsLoaded, clientPluginsReady, convReady]);
    }
    // A `?view=` naming no page here (a typo, or a plugin that is off) says so
    // and opens Chat; a bare `?pull=` opens Models.
    if (viewParam && !VIEWS.includes(viewParam)) {
      toast(t("nav.unknownView", { view: viewParam }), true);
      showView("chat");
    } else {
      showView(viewParam || "models");
    }
    if (pullSpec) {
      const specInput = $("pull-spec");
      if (specInput) {
        specInput.value = pullSpec;
        // SEC-PULL-CONFIRM: a `?pull=` query param can be put on ANY link, or
        // in a hidden iframe on any site the user visits while localm is
        // running locally - the page has no way to tell that apart from
        // `localm gui --pull` opening its own tab. Never start a real
        // download from a URL alone.
        //
        // `localm gui --pull` mints a single-use, spec-bound secret
        // server-side (mint_pull_grant, web.py) and passes it as
        // `pull_token` so ITS OWN deep link can redeem it here and
        // auto-start with zero clicks - unattended launches keep working.
        // A forged link cannot know that secret, so the redeem call below
        // 403s and the person confirms in the in-page dialog instead. The
        // shell cannot be framed, so that dialog never shows inside another
        // site's frame. See test_csp_enforcing_and_locked_down.
        let authorized = false;
        if (pullToken) {
          try {
            const r = await fetch("/api/models/pull-token/redeem", {
              method: "POST", headers: authHeaders(),
              body: JSON.stringify({ spec: pullSpec, token: pullToken }),
            });
            authorized = r.ok;
          } catch { authorized = false; }
        }
        if (authorized || await confirmDangerAsync(t("init.pullTitle"),
          t("init.pullConfirm", { spec: pullSpec }), t("common.modelDownload.download"))) {
          $("pull-start").click();   // kick off the pull with progress
        }
      }
    }
  } else {
    // Restore the last active page (set in non-privacy mode only). Gated on
    // _instanceTrusted (AUD-INSTANCEID, see helpers.js instanceCacheTrusted) -
    // which is a PRESENCE check only (some instance id was confirmed for this
    // origin at some point), not yet a confirmed match with the backend THIS
    // load is talking to; that confirmation is an async round trip
    // (refreshCtxLimit -> reconcileInstanceId, chat.js) that may not have
    // resolved yet. So this restore is optimistic: correct for the common
    // case (the same backend as last time), and self-corrects via chat.js's
    // mismatch branch (showView("chat")) once the round trip confirms
    // otherwise - never trust this read as a real per-backend confirmation on
    // its own.
    //
    // NOT deferred the way the `?view=` branch above is, and that asymmetry is
    // deliberate. chat.js's confirmed-mismatch correction (showView("chat"),
    // AUD-INSTANCEID residual 1) is written on the premise that nothing
    // re-asserts the view after it runs. Awaiting the plugin set here would let
    // this restore land AFTER that correction and put a foreign install's
    // last-open page back on screen - reintroducing the exact leftover that
    // branch exists to clear. A `?view=` deep link carries no such residue: it
    // is an explicit request in THIS url, not cached state from another backend.
    const savedView = _instanceTrusted ? safeStorageGet("localm.activeView") : null;
    if (savedView && savedView !== "chat") showView(savedView);
  }
})();
// Reveal toggles on the API-key inputs (AUTH-2): the in-page gate and the
// Settings key field, so the user can confirm the key they typed. Pure DOM
// wiring (no fetch) - stays outside the authed gate above so the key gate's
// own input is usable while still locked.
addRevealToggle($("key-gate-input"));
addRevealToggle($("gui-api-key"));
// Voice picker + client-side plugins (the tts plugin installs a neural voice).
// populateVoicePicker() itself only reads local browser APIs (speechSynthesis /
// the not-yet-installed ttsProvider) - no fetch, so it is safe before auth is
// confirmed too.
if (window.speechSynthesis) speechSynthesis.onvoiceschanged = populateVoicePicker;
if ($("p-voice")) $("p-voice").onchange = onVoicePick;
populateVoicePicker();
// Re-sync plugin command hints when the window regains focus, so a plugin
// toggled in another terminal/tab while sitting on the chat view is reflected
// without a reload (the view-switch path in pages.js covers navigation).
// Registering the listener is harmless while locked; P1a is about the fetch
// each callback fires. `=== false` requires bootAuthProbe to have EXPLICITLY
// unlocked (unlockUI sets it false) - undefined (never resolved yet) and true
// (locked) both correctly fall through and skip the call. A real focus/
// storage/visibility event needs a user already looking at the page, well
// after bootAuthProbe's one network round trip has settled in practice, but
// the guard costs nothing and closes the same class of gap this fix exists for.
window.addEventListener("focus", () => {
  if (window.__localmLocked === false) refreshPluginCommands();
});
// The set of active plugins changed (Plugins page, another tab, the CLI): re-run
// the page-load plugin reads so the chat drawer's collections and the mic follow.
window.addEventListener("localm:plugins-changed", () => {
  if (window.__localmLocked === false) runPluginProbes();
});
onLanguageReload(() => { if (keyLacks("voice")) markVoiceNotInstalled(); });
// R50: a plugin toggled in ANOTHER tab bumps a shared localStorage rev; the
// storage event fires in every OTHER same-origin tab, so we re-sync nav/commands
// promptly. A tab parked on the now-disabled plugin's page is redirected to chat
// by reconcileActiveView instead of erroring on its unmounted routes.
// visibilitychange covers a tab becoming visible without a focus event.
window.addEventListener("storage", (e) => {
  if (e.key === "localm.pluginsRev" && window.__localmLocked === false) refreshPluginCommands();
});
document.addEventListener("visibilitychange", () => {
  if (!document.hidden && window.__localmLocked === false) refreshPluginCommands();
});
// AUD-INSTANCEID (see helpers.js reconcileInstanceId): never paint the raw,
// unverified localStorage cache before a same-instance confirmation exists for
// this origin (see _instanceTrusted above). A brand-new pairing starts from an
// empty list; the async refreshCtxLimit()/initServerConversations() chain below
// populates it for real once its round trip lands, so the first visible frame
// never shows another install's conversations.
if (!_instanceTrusted) {
  chat.conversations = [];
  chat.activeId = null;
  convUI.collapsed = new Set();
}
renderConvList();
if (chat.conversations.length) {
  chat.activeId = chat.conversations[0].id;
  renderConvList();
}
renderChat();

