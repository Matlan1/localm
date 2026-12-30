// SPDX-License-Identifier: AGPL-3.0-or-later
/* localm GUI - loading the page anew without losing what only this tab holds.
 *
 * Chats no store keeps and what is typed are given to the server, which holds
 * them in memory (POST /api/handover), and are taken back after the reload.
 * sessionStorage holds only the id they are kept under. A tab that holds
 * something else (a chosen file, a reference image, a changed media setting,
 * other typed text) keeps its page.
 */
"use strict";

// --- ES module imports ---
import { chat, flushDrafts, restoreTabChatState, tabChatState } from "./chat.js";
import { $, SHELL_TOKEN, authHeaders, pageHolds, reloadApp } from "./helpers.js";

export const HANDOVER_KEY = "localm.handover";
// Message boxes handed over by their id; the chat's own box goes with the chat.
const _BOXES = ["coder-input", "img-prompt", "img-negative", "music-tags", "music-lyrics",
  "video-prompt", "video-negative"];
// Typed text on the Settings page that saving the settings does not cover.
const _UNSAVED_BOXES = ["bug-desc", "bug-expected", "bug-happened", "feedback-text",
  "feedback-preview", "suggestion-text", "suggestion-preview"];
const _MEDIA_VIEWS = "#view-images, #view-music, #view-video";
const _TEXT_FIELDS = "textarea, input:not([type]), input[type=text], input[type=password], "
  + "input[type=number], input[type=url], input[type=email], input[type=file]";
const _RETRY_MS = 2000;
const _KEPT_MS = 5 * 60 * 1000;      // how long the server keeps an entry

// Fields outside the settings, the chat and the boxes that the person filled.
const _typed = new Set();
let _mediaTouched = false;

// Only what the person did counts, not events the page sends itself.
function _noteChange(e) {
  const node = e.target;
  if (!e.isTrusted || !node.matches || !node.matches("input, textarea, select")) return;
  if (node.id === "chat-input" || _BOXES.includes(node.id) || /search|filter|query|cmdk|^key-gate/i.test(node.id)) return;
  if (node.closest(_MEDIA_VIEWS)) { _mediaTouched = true; return; }
  if (node.closest("#view-settings, #params")) return;
  if (node.matches(_TEXT_FIELDS)) _typed.add(node);
}
document.addEventListener("input", _noteChange, true);
document.addEventListener("change", _noteChange, true);

/** Whether this tab holds something a reload would lose and no hand-over carries. */
export function wouldLose() {
  if (pageHolds.some((holds) => holds())) return true;
  if (_mediaTouched) return true;
  if (_UNSAVED_BOXES.some((id) => $(id) && $(id).value.trim())) return true;
  for (const node of _typed) {
    if (!node.isConnected) continue;
    if (node.closest("#modal") && $("modal").style.display === "none") continue;
    if (node.type === "file") {
      if (node.files && node.files.length) return true;
    } else if (node.value && node.value !== node.defaultValue) return true;
  }
  return false;
}

/** Give the server what only this tab holds. True when a reload now loses
 *  nothing: the server has confirmed it, or there was nothing to lose. */
async function _handOver() {
  let holds = true;
  try {
    // An earlier hand-over this page has not taken back yet keeps its id.
    if (sessionStorage.getItem(HANDOVER_KEY)) return false;
    const held = tabChatState(await flushDrafts());
    const boxes = {};
    for (const id of _BOXES) if ($(id) && $(id).value) boxes[id] = $(id).value;
    if (!held && !Object.keys(boxes).length) return true;
    holds = !!(held?.holds || Object.keys(boxes).length);
    if (SHELL_TOKEN && window.renewShellToken) await window.renewShellToken(SHELL_TOKEN);
    const r = await fetch("/api/handover", {
      method: "POST", headers: authHeaders(), body: JSON.stringify({ chat: held, boxes }),
    });
    if (!r.ok) return !holds;
    sessionStorage.setItem(HANDOVER_KEY, (await r.json()).id);
    return true;
  } catch {
    return !holds;
  }
}

let _restoring = null;
let _reloading = null;

/** Load the page anew, keeping what only this tab holds. Resolves false when the
 *  page stays as it is: it holds something that cannot be kept, the server did
 *  not take it, or the person stays with unsaved settings. *fresh* drops the
 *  offline cache and its worker first, for another version of LocaLM; *go*
 *  starts the reload in place of location.reload(). */
export function reloadKeeping({ fresh = false, go } = {}) {
  if (!_reloading) {
    const leave = async () => {
      await _restoring;
      if (wouldLose()) return false;
      return reloadApp(async () => {
        if (!(await _handOver())) return false;
        // The new page, not the old cache: no second reload follows.
        if (fresh) await window.resetServiceWorkerAndCaches?.();
        return true;
      }, go);
    };
    _reloading = leave().then((gone) => { if (!gone) _reloading = null; return gone; });
  }
  return _reloading;
}
window.reloadKeeping = reloadKeeping;     // index.html: a new service worker took over

function _apply(held) {
  const state = held && held.chat;
  if (state) restoreTabChatState(state);
  const boxes = (held && held.boxes) || {};
  for (const [id, text] of Object.entries(boxes)) {
    const box = $(id);
    if (!box) continue;
    const since = box.value !== text && box.value;     // typed since the reload: kept after it
    box.value = since ? `${text}${box.tagName === "TEXTAREA" ? "\n" : ", "}${since}` : text;
    box.dispatchEvent(new window.Event("input", { bubbles: true }));
  }
  return Object.entries(boxes).every(([id, text]) => $(id) && $(id).value.startsWith(text))
    && (state?.conversations || []).every((c) => chat.conversations.some((x) => x.id === c.id));
}

/** Take back what a reload handed over. The server forgets it only after this
 *  page has all of it; an answer that does not arrive whole is asked again for
 *  as long as the server keeps it. */
export function restoreHandover() {
  _restoring = _restore();
  return _restoring;
}

async function _restore() {
  let id = null;
  try { id = sessionStorage.getItem(HANDOVER_KEY); } catch { return; }
  if (!id) return;
  const url = `/api/handover/${encodeURIComponent(id)}`;
  let held;
  for (const until = Date.now() + _KEPT_MS; held === undefined && Date.now() < until;) {
    try {
      const r = await fetch(url, { method: "POST", headers: authHeaders() });
      if (r.status === 404) break;
      if (r.ok) held = await r.json();
    } catch { /* the answer did not arrive whole: asked again */ }
    if (held === undefined) await new Promise((resolve) => setTimeout(resolve, _RETRY_MS));
  }
  if (held !== undefined) {
    try {
      // Not all of it arrived: the server and the id keep it for another load.
      if (!_apply(held)) return;
      await fetch(url, { method: "DELETE", headers: authHeaders() });
    } catch (e) {
      console.warn("localm: what was handed over could not be restored:", e && e.name);
      return;
    }
  }
  try { sessionStorage.removeItem(HANDOVER_KEY); } catch { /* it names nothing by now */ }
}
