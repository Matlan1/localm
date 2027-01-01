// SPDX-License-Identifier: AGPL-3.0-or-later
/* localm GUI - coder - multi-session (split from app.js). Classic script: it
   shares the one global lexical environment with the other app/* and
   pages/* scripts, so every cross-section reference resolves by bare
   name exactly as before. */
"use strict";

// --- ES module imports (auto-generated boundary; bodies unchanged) ---
import { addMessageRow, chat, isWarnStatus, lsSetScoped, statusLabel } from "./chat.js";
import { initCoderLanguages, languageRequestFields, refreshLanguages } from "./coder-languages.js";
import { $, authHeaders, autoGrow, chooseAsync, closeModal, confirmDanger, confirmDangerAsync, el, liveThinkText, nearBottom, openModal, readSSE, renderMarkdown, toast, pageHolds } from "./helpers.js";
import { currentLanguage, hasKey, t, tn } from "./i18n.js";
import { keepFolderAnswer, scheduleQuestion, showFolderAnswer } from "./schedule-answers.js";
import { TOOLS, argRow, diffFiles, drawStep, foldSteps, newAnswer, newStep, newSteps, renderDiff, restOn, seen, slimArgs, stepWords, warnStep } from "./coder-steps.js";
import { emptyState, iconEl } from "./icons.js";
import { confirmLoadLoop, confirmLoadText, isPeerSelected, maybeRoutePeer, modelCache, modelOptionText, refreshModels, warnOnModelPick } from "./models-sidebar.js";
import { pickDirectory } from "./picker.js";
import { mayDo, pageText } from "./remedies.js";
import { appendSearchOffer, openServicesWindow, searchTrouble, searchWordsLines } from "./search-services.js";
import { composerEnterToSend, refuseWithoutModel, saveTextFile, webServicesKnown } from "./settings-perf.js";
import { execCoderCommand, handleSlashSubmit } from "./slash.js";
import { followWhenHidden } from "./watch.js";

/* ================================================================ */
/*  Coder - multi-session                                            */
/* ================================================================ */

export const coder = {
  sessions: new Map(),   // id → {info, feedEl, busy, liveBody, liveText, pendingCards, gen}
  activeId: null,
  lastActiveId: null,    // session to return to when leaving setup mode
  docs: [],              // file attachments: {name, text, chars, truncated}
};
// Attached files are only in this tab (app/handover.js).
pageHolds.push(() => coder.docs.length > 0 ||
  [...coder.sessions.values()].some((s) => s.docs && s.docs.length > 0));

export function activeSession() {
  return coder.activeId ? coder.sessions.get(coder.activeId) : null;
}

export function sessionLabel(info) {
  const dir = info.cwd.split(/[\\/]/).filter(Boolean).pop() || info.cwd;
  return `${dir} (${info.id.slice(0, 6)})`;
}

// docs/gui-design.md rule 6: state renders as a .job-state pill. "working"
// maps to st-running, "idle" to st-pending (existing neutral variant), "error"
// to st-error; the empty string (setup mode, no active session) gets no
// variant, matching the base pill's dim/no-background look. The key is kept
// on the node's dataset so a later language change can redraw the same state.
const CODER_STATE = {
  working: { key: "coder.state.working", cls: "st-running" },
  idle: { key: "coder.state.idle", cls: "st-pending" },
  error: { key: "coder.state.error", cls: "st-error" },
  "": { key: "", cls: "" },
};
function setCoderState(stateKey) {
  const node = $("coder-state");
  const spec = CODER_STATE[stateKey] || CODER_STATE[""];
  node.dataset.stateKey = stateKey;
  node.textContent = spec.key ? t(spec.key) : "";
  node.className = "job-state" + (spec.cls ? " " + spec.cls : "");
}

const CODER_STALL_SECS = 30;

export function formatCoderElapsed(totalSecs) {
  const n = Math.max(0, Math.floor(totalSecs));
  if (n < 60) return n + "s";
  const m = Math.floor(n / 60);
  const sec = String(n % 60).padStart(2, "0");
  if (m < 60) return m + "m " + sec + "s";
  return Math.floor(m / 60) + "h " + String(m % 60).padStart(2, "0") + "m";
}

// A card that still needs the user's answer: a confirm card not yet marked
// answered (resolveConfirmCard keeps answered entries in the map).
export function pendingConfirms(s) {
  const out = [];
  if (!s.confirmCards) return out;
  for (const entry of s.confirmCards.values()) {
    if (!entry.card.classList.contains("answered")) out.push(entry);
  }
  return out;
}

function waitingText(waiting, now) {
  const oldest = Math.min(...waiting.map((e) => e.at || now));
  const time = formatCoderElapsed((now - oldest) / 1000);
  if (waiting.length === 1) {
    if (waiting[0].kind === "links") return tn("coder.state.waitingMany", 1, { time });
    return waiting[0].kind === "plan"
      ? t("coder.state.waitingPlan", { time })
      : waiting[0].kind === "checks" ? t("coder.checks.waiting", { time })
        : t("coder.state.waitingTool", { tool: waiting[0].tool, time });
  }
  return tn("coder.state.waitingMany", waiting.length, { time });
}

// While an answer is wanted the pill is also a button: a click brings the
// oldest pending card into view.
function setWaitingAffordance(node, on) {
  node.classList.toggle("waiting-approval", on);
  if (on) {
    node.setAttribute("role", "button");
    node.tabIndex = 0;
  } else {
    node.removeAttribute("role");
    node.removeAttribute("tabindex");
  }
}

let _baseTitle = "";
let _shownPrefix = "";
let _waitingShown = "";

/** Whether session *s* waits for an answer. */
const asksUser = (s) => !s.closed && pendingConfirms(s).length > 0;

// A background tab shows that an answer is wanted, from any session, and the
// lists of sessions show which one asks.
export function syncCoderTitle() {
  const waiting = [...coder.sessions.values()].filter(asksUser).map((s) => s.info.id).join();
  if (waiting !== _waitingShown) {
    _waitingShown = waiting;
    renderSessionSelect();
  }
  const current = document.title;
  if (_shownPrefix && current.startsWith(_shownPrefix)) {
    _baseTitle = current.slice(_shownPrefix.length);
  } else {
    _baseTitle = current;
  }
  _shownPrefix = waiting ? t("coder.title.waiting") + " - " : "";
  const want = _shownPrefix + _baseTitle;
  if (current !== want) document.title = want;
}

// How long the buttons of a card are off after the card came or moved, and how
// close in time and place a second press is the rest of a double click.
const CARD_HOLD_MS = 500;
const SAME_SPOT_PX = 40;

/** Switch the buttons of *card* off for CARD_HOLD_MS. */
function holdCard(card) {
  card.classList.add("held");
  clearTimeout(card.holdTimer);
  card.holdTimer = setTimeout(() => card.classList.remove("held"), CARD_HOLD_MS);
}

function holdCards(s) {
  for (const { card } of pendingConfirms(s)) holdCard(card);
}

window.addEventListener("focus", () => {
  const s = activeSession();
  if (s) holdCards(s);
});

// What answers on a card.
const CARD_BUTTONS = ":is(.confirm-card, .notice) :is(.buttons, .actions) :is(button, .always-allow)";

// A press by mouse or finger on a button of a card counts only when it began on
// a card that is not held, in a window that had the keyboard, and not as the rest
// of a double click. A press by keyboard has detail 0 and always counts.
let _lastPress = null;
let _strayPress = false;
document.addEventListener("pointerdown", (e) => {
  const before = _lastPress;
  _lastPress = { at: Date.now(), x: e.clientX, y: e.clientY };
  _strayPress = !document.hasFocus()
    || !!(e.target.closest && e.target.closest(".held"))
    || (!!before && _lastPress.at - before.at < CARD_HOLD_MS
        && Math.hypot(e.clientX - before.x, e.clientY - before.y) <= SAME_SPOT_PX);
}, true);
// A stray press does not leave the keyboard on the button either.
for (const type of ["mousedown", "click"]) {
  document.addEventListener(type, (e) => {
    if (!e.detail || !_strayPress || !e.target.closest) return;
    if (!e.target.closest(CARD_BUTTONS)) return;
    e.preventDefault();
    e.stopImmediatePropagation();
  }, true);
}

/** Scroll a pending card into view. The keyboard goes to the card itself, never
 *  to a button, and only when nothing else on the page has it or with `force`
 *  (the pill or Ctrl+K asked for the card). A user typing into another card's
 *  feedback box is left alone without `force`. */
export function revealConfirmCard(s, card, force = false) {
  if (!card || card.classList.contains("answered")) return;
  const at = document.activeElement;
  const free = !at || at === document.body || !!at.rests;
  if (!force && !free && s.feedEl.contains(at) && /^(TEXTAREA|INPUT)$/.test(at.tagName)) return;
  if (typeof card.scrollIntoView === "function") {
    card.scrollIntoView({ block: "nearest" });
  }
  s.feedShownAt = s.feedEl.scrollTop;
  holdCards(s);
  if (force || free) card.focus({ preventScroll: true });
}

/** Say *text* in the page's hidden status line; "" empties it. */
function announce(text) {
  const line = $("coder-announce");
  if (line) line.replaceChildren(...(text ? [el("span", "", text)] : []));
}

function questionLabel(title) {
  return `${t("coder.title.waiting")}: ${title}`;
}

/** The question that waits, of the session on screen before any other: its
 *  `label` and `show()`, which goes to its card in the coder view; null when
 *  none waits. */
export function waitingQuestion() {
  const sessions = [...coder.sessions.values()].filter((s) => !s.closed && pendingConfirms(s).length)
    .sort((a, b) => (b.info.id === coder.activeId) - (a.info.id === coder.activeId));
  if (!sessions.length) return null;
  const s = sessions[0];
  const { card, title } = pendingConfirms(s)[0];
  return {
    label: questionLabel(title.textContent),
    show: () => {
      activateSession(s.info.id);
      revealConfirmCard(s, card, true);
    },
  };
}

/** Bring the oldest waiting question of the session on screen into view, with
 *  the keyboard on its card when `force` is set or nothing else has it. */
export function revealOldestPending(force = true) {
  const s = activeSession();
  const waiting = s ? pendingConfirms(s) : [];
  if (waiting.length > 0) revealConfirmCard(s, waiting[0].card, force);
}

document.addEventListener("click", (e) => {
  if (e.target.closest && e.target.closest("#coder-state.waiting-approval")) revealOldestPending();
});
document.addEventListener("keydown", (e) => {
  if (e.key !== "Enter" && e.key !== " ") return;
  if (e.target.closest && e.target.closest("#coder-state.waiting-approval")) {
    e.preventDefault();
    revealOldestPending();
  }
});

// Updates the busy pill with the time since the active session's current
// phase began (the busy state, or the model's latest status such as loading
// the model or processing the prompt). Keepalive comments do not touch it.
// Once no real event (token, tool event, status) has arrived for
// CODER_STALL_SECS, a "no output for" readout is appended. No-op unless the
// active session is busy and its pill is currently showing the running state.
export function tickCoderBusyIndicator() {
  syncCoderTitle();
  const s = activeSession();
  if (!s || !s.busy || typeof s.phaseStartedAt !== "number") return;
  const node = $("coder-state");
  if (!node.classList.contains("st-running")) return;
  const now = Date.now();
  const waiting = pendingConfirms(s);
  setWaitingAffordance(node, waiting.length > 0);
  if (waiting.length > 0) {
    node.textContent = waitingText(waiting, now);
    node.classList.add("st-warn");
    return;
  }
  const time = formatCoderElapsed((now - s.phaseStartedAt) / 1000);
  let text = s.statusText
    ? t("coder.state.workingStatus", { status: s.statusText, time })
    : t("coder.state.workingElapsed", { time });
  if (typeof s.lastEventAt === "number") {
    const quiet = (now - s.lastEventAt) / 1000;
    if (quiet >= CODER_STALL_SECS) {
      text += t("coder.state.noOutput", { time: formatCoderElapsed(quiet) });
    }
  }
  node.textContent = text;
  node.classList.toggle("st-warn", !!s.statusWarn);
}
setInterval(tickCoderBusyIndicator, 1000);

export function renderSessionSelect() {
  const sel = $("session-select");
  sel.replaceChildren();
  // In setup mode (no active session) a placeholder holds the selection, so
  // picking any real session fires onchange - even when only one exists.
  if (!coder.activeId && coder.sessions.size) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = t("coder.session.newOption");
    opt.selected = true;
    sel.appendChild(opt);
  }
  for (const [id, s] of coder.sessions) {
    const opt = document.createElement("option");
    opt.value = id;
    opt.textContent = sessionLabel(s.info) + (asksUser(s) ? ` - ${t("coder.ask.waiting")}` : s.busy ? " ⏳" : "");
    if (id === coder.activeId) opt.selected = true;
    sel.appendChild(opt);
  }
  // Where the list of sessions has no room, a button leads to the one that asks.
  const other = [...coder.sessions.values()].find((s) => asksUser(s) && s.info.id !== coder.activeId);
  const lead = $("coder-elsewhere");
  lead.hidden = !other;
  lead.textContent = other ? `${sessionLabel(other.info)}: ${t("coder.ask.waiting")}` : "";
  lead.onclick = other ? () => activateSession(other.info.id) : null;
  renderCoderSessionList();   // R17: keep the right-side rail in lockstep with the dropdown
}

// R17: the coder's right-side open-sessions rail (mirrors the chat conversation
// list). The #session-select dropdown stays as the mobile fallback.
/** Put the session rail on the configured side.
 *
 * Drives a `data-rail` attribute rather than toggling a class per side: one
 * attribute with one value cannot end up in the both-classes state that two
 * independent toggles can reach, and CSS reads it directly.
 *
 * An unknown or absent value is left alone deliberately - the CSS default is the
 * right-hand rail, so an older server, a partial config payload or a typo lays the
 * page out correctly instead of producing a rail on neither side.
 */
export function applyCoderRailSide(side) {
  const view = $("view-coder");
  if (!view) return;
  if (side === "left") view.dataset.rail = "left";
  else delete view.dataset.rail;
}

// Past sessions, grouped by project, as the server last reported them. Kept
// separate from coder.sessions (which is LIVE, in-memory, authoritative) so a
// failed or slow dormant fetch can never blank the list of sessions the user
// currently has open.
export const dormant = { projects: [], note: "", loaded: false };

function _when(iso) {
  if (!iso) return "";
  const ts = Date.parse(iso);
  if (Number.isNaN(ts)) return "";
  const mins = Math.floor((Date.now() - ts) / 60000);
  if (mins < 1) return t("coder.session.justNow");
  if (mins < 60) return t("coder.session.minsAgo", { mins });
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return t("coder.session.hoursAgo", { hrs });
  return t("coder.session.daysAgo", { days: Math.floor(hrs / 24) });
}

// A hidden-until-hover delete button for a rail row or group. The click is
// stopped here so it never reaches the row's resume or the group's toggle.
function _railDeleteButton(label, onDelete) {
  const btn = el("button", "coder-rail-del");
  btn.type = "button";
  btn.title = label;
  btn.setAttribute("aria-label", label);
  btn.appendChild(iconEl("trash", "ic"));
  btn.onclick = (e) => {
    e.preventDefault();
    e.stopPropagation();
    onDelete();
  };
  return btn;
}

// The server's error detail when it is a string, else the HTTP status text.
async function _errorDetail(r) {
  const data = await r.json().catch(() => ({}));
  return typeof data.detail === "string" && data.detail ? data.detail : r.statusText;
}

/** Delete one past session's saved conversation, after a confirmation. On
 *  success the row leaves the rail at once and the listing is re-fetched. */
export function deleteDormantSession(projectPath, sess) {
  const title = sess.title || t("coder.session.untitled");
  confirmDanger(
    t("coder.session.deleteConfirmTitle"),
    t("coder.session.deleteConfirmBody", { title }),
    t("coder.session.deleteConfirmLabel"),
    async () => {
      try {
        const r = await fetch("/api/coder/checkpoints", {
          method: "DELETE", headers: authHeaders(),
          body: JSON.stringify({ cwd: projectPath, checkpoint_id: sess.id }),
        });
        if (!r.ok) throw new Error(await _errorDetail(r));
      } catch (e) {
        toast(t("coder.session.deleteFailed") + e.message, true);
        return;
      }
      for (const p of dormant.projects) {
        if (p.path === projectPath) p.sessions = p.sessions.filter((s) => s.id !== sess.id);
      }
      renderCoderSessionList();
      toast(t("coder.session.deleted"));
      await refreshDormant();
    });
}

/** Forget one project and delete its saved sessions, after a confirmation.
 *  The project folder on disk is not touched. */
export function removeDormantProject(proj) {
  confirmDanger(
    t("coder.rail.removeProjectConfirmTitle"),
    t("coder.rail.removeProjectConfirmBody", { name: proj.name, path: proj.path }),
    t("coder.rail.removeProjectConfirmLabel"),
    async () => {
      try {
        const r = await fetch("/api/coder/projects", {
          method: "DELETE", headers: authHeaders(),
          body: JSON.stringify({ path: proj.path }),
        });
        if (!r.ok) throw new Error(await _errorDetail(r));
      } catch (e) {
        toast(t("coder.rail.removeProjectFailed") + e.message, true);
        return;
      }
      dormant.projects = dormant.projects.filter((p) => p.path !== proj.path);
      renderCoderSessionList();
      toast(t("coder.rail.projectRemoved"));
      await refreshDormant();
    });
}

function _dormantRow(projectPath, sess, available) {
  const item = el("div", "coder-session-item dormant");
  item.appendChild(el("span", "title", sess.title || t("coder.session.untitled")));
  const kind = sess.state === "finished" || sess.state === "interrupted"
    ? t("coder.session.kind." + sess.state) : "";
  const meta = [kind, _when(sess.interrupted_at), tn("coder.session.turnsCount", sess.turns || 0)]
    .filter(Boolean).join(" · ");
  item.appendChild(el("span", "coder-session-meta", meta));
  item.appendChild(_railDeleteButton(t("coder.session.deleteTitle"),
    () => deleteDormantSession(projectPath, sess)));
  if (available) {
    item.title = t("coder.session.continueTitle");
    item.onclick = () => startCoderSession(
      { resume: true, cwd: projectPath, checkpointId: sess.id });
  } else {
    // The conversation is still here, the FOLDER is not. Offering a click that
    // then fails at the server is worse than saying so up front.
    item.classList.add("unavailable");
    item.title = t("coder.session.unavailableTitle");
  }
  return item;
}

export function renderCoderSessionList() {
  const list = $("coder-session-list");
  if (!list) return;
  list.replaceChildren();

  // 1. LIVE. Always from memory, always first: these are running right now.
  if (coder.sessions.size) {
    list.appendChild(el("div", "coder-rail-head", t("coder.rail.open")));
    for (const [id, s] of coder.sessions) {
      const item = el("div", "coder-session-item" + (id === coder.activeId ? " active" : ""));
      item.appendChild(el("span", "title", sessionLabel(s.info)));
      if (asksUser(s)) item.appendChild(el("span", "job-state on", t("coder.ask.waiting")));
      else if (s.busy) {
        const badge = el("span", "badge");
        badge.appendChild(iconEl("clock", "ic"));
        badge.title = t("coder.session.busyTitle");
        item.appendChild(badge);
      }
      item.onclick = () => activateSession(id);
      list.appendChild(item);
    }
  }

  // A session is checkpointed after every completed task, not only at close, so
  // a session that is open right now also has a saved checkpoint on disk and the
  // dormant listing returns it. Rows whose checkpoint is live are dropped here;
  // it is listed under "Open" above instead. The checkpoint id is unique per
  // conversation and moves with its file, so it identifies a row on its own.
  const liveCheckpointIds = new Set();
  for (const s of coder.sessions.values()) {
    if (s.info.checkpoint_id) liveCheckpointIds.add(s.info.checkpoint_id);
  }
  const pastOnly = (proj) =>
    proj.sessions.filter((sess) => !liveCheckpointIds.has(sess.id));

  // 2. PAST, for the project the form is pointing at.
  const current = dormant.projects.find((p) => p.current);
  const currentPast = current ? pastOnly(current) : [];
  if (currentPast.length) {
    const head = el("div", "coder-rail-head with-action");
    head.appendChild(el("span", "title", t("coder.rail.pastHere")));
    head.appendChild(_railDeleteButton(
      t("coder.rail.removeProjectTitle"), () => removeDormantProject(current)));
    list.appendChild(head);
    for (const sess of currentPast) {
      list.appendChild(_dormantRow(current.path, sess, current.available));
    }
  }

  // 3. OTHER PROJECTS, collapsed. This is the half that did not exist: a past
  // session is reachable without first typing its project path into the form.
  const others = dormant.projects
    .filter((p) => !p.current)
    .map((proj) => ({ proj, sessions: pastOnly(proj) }))
    .filter((o) => o.sessions.length);
  if (others.length) {
    list.appendChild(el("div", "coder-rail-head", t("coder.rail.otherProjects")));
    for (const { proj, sessions } of others) {
      const group = el("details", "coder-rail-project");
      const sum = el("summary");
      sum.appendChild(el("span", "title", proj.name));
      sum.appendChild(el("span", "coder-session-meta",
        sessions.length + (proj.available ? "" : t("coder.rail.folderMissingSuffix"))));
      sum.appendChild(_railDeleteButton(
        t("coder.rail.removeProjectTitle"), () => removeDormantProject(proj)));
      group.appendChild(sum);
      for (const sess of sessions) {
        group.appendChild(_dormantRow(proj.path, sess, proj.available));
      }
      list.appendChild(group);
    }
  }

  if (!list.childNodes.length) {
    list.appendChild(el("div", "coder-session-empty", t("coder.rail.empty")));
  }

  // The note stays whether or not there are sessions.
  const note = $("coder-rail-note");
  if (note) note.textContent = dormant.loaded && dormant.note ? t("coder.rail.privacyNote") : "";
}

// Past sessions across every remembered project. Never throws and never clears
// what is already shown: a listing that blanks on a transient error looks
// exactly like "you have no past work".
export async function refreshDormant() {
  const cwdEl = $("setup-cwd");
  const cwd = cwdEl ? cwdEl.value.trim() : "";
  try {
    const r = await fetch("/api/coder/dormant?cwd=" + encodeURIComponent(cwd),
                          { headers: authHeaders() });
    if (!r.ok) return;
    const d = await r.json();
    if (!d || !Array.isArray(d.projects)) return;
    dormant.projects = d.projects;
    dormant.note = d.privacy_note || "";
    dormant.loaded = true;
  } catch {
    return;
  }
  renderCoderSessionList();
}

export function showCoderUI(hasSession) {
  $("coder-setup").style.display = hasSession ? "none" : "block";
  $("coder-composer").style.display = hasSession ? "block" : "none";
  // Keep the bar while other sessions exist so they stay reachable
  $("coder-bar").classList.toggle("open", hasSession || coder.sessions.size > 0);
  if (!hasSession) {
    // Setup mode: park every session feed and clear the session labels -
    // the form must not render on top of a previous session's transcript.
    // Remember where we came from so "back to session" can return there.
    if (coder.activeId && coder.sessions.has(coder.activeId)) {
      coder.lastActiveId = coder.activeId;
    }
    for (const [, s] of coder.sessions) s.feedEl.classList.remove("active");
    coder.activeId = null;
    $("coder-cwd").textContent = "";
    setCoderState("");
    $("coder-usage").textContent = "";
    renderSessionSelect();
    refreshResumable();   // reveal "Continue last session" if the cwd has one (CODER-2)
    refreshDormant();     // and list past sessions across every remembered project
    refreshLanguages();   // and what the folder's language and toolchain are
  }
  $("setup-cancel").style.display =
    !hasSession && coder.sessions.size > 0 ? "" : "none";
}

/** Read the cards of scheduled jobs of the session on screen again. */
export function readScheduleCards() {
  for (const card of activeSession()?.scheduleCards?.values() || []) card.read();
}

export function activateSession(id) {
  const previousId = coder.activeId;
  coder.activeId = id;
  for (const [sid, s] of coder.sessions) {
    s.feedEl.classList.toggle("active", sid === id);
  }
  foldShownRuns();
  // The inline browser mirror only streams for the session on screen: a
  // session with several coder sessions open must not hold N live
  // screencasts running for the N-1 nobody is looking at.
  if (previousId && previousId !== id) {
    const prev = coder.sessions.get(previousId);
    if (prev) stopInlineBrowserStream(prev);
  }
  const s = coder.sessions.get(id);
  // Attached files belong to the session they were attached in.
  if (previousId !== id) {
    const prev = previousId ? coder.sessions.get(previousId) : null;
    if (prev) prev.docs = coder.docs;
    coder.docs = (s && s.docs) || (prev ? [] : coder.docs);
    if ($("coder-attach-chips")) renderCoderAttachChips();
  }
  if (s) {
    paintLiveBlock(s);
    $("coder-cwd").textContent = s.info.cwd;
    setCoderState(s.busy ? "working" : "idle");
    tickCoderBusyIndicator();
    if (previousId !== id) {
      const waiting = pendingConfirms(s);
      if (waiting.length > 0) setTimeout(() => revealConfirmCard(s, waiting[0].card), 0);
    }
    $("coder-usage").textContent = s.info.total_tokens
      ? t("coder.usage.tokTurn", { tokens: s.info.total_tokens, turn: s.info.turns }) : "";
    if (s.inlineBrowser) startInlineBrowserStream(s);
    readScheduleCards();
    syncComposerSwitches(s);
    const modelBtn = $("coder-model");
    if (modelBtn) {
      modelBtn.textContent = s.info.model || "";
      modelBtn.style.display = s.info.model ? "" : "none";
    }
  } else {
    const modelBtn = $("coder-model");
    if (modelBtn) modelBtn.style.display = "none";
  }
  // "patch" only exists for a patch-mode session: in any other session the
  // writes went to disk, so the button would download an empty file and read
  // as "the agent changed nothing".
  $("coder-patch").style.display = s && s.info.patch_mode ? "" : "none";
  // A session whose model is not on this machine says so for as long as it
  // exists. The setup hint is consent at the moment of choosing; this is the
  // reminder while you are typing into it, which is the half that a hint shown
  // once cannot cover. Driven off the SERVER's descriptor, never off the form -
  // the form is what was asked for, this is what was actually built.
  const bi = s && s.info.backend_info;
  const remote = $("coder-remote");
  if (bi && bi.leaves_machine) {
    // The HOST, not the whole URL. The session bar already carries eleven
    // controls, and a full "https://api.anthropic.com/v1" pushed the End button
    // off the right edge at an ordinary window width - a badge that hides a
    // control is a worse trade than a badge that abbreviates. The full target
    // stays in the tooltip and in session.info(), so nothing is lost.
    let where = bi.target;
    try { where = new URL(bi.target).host || bi.target; } catch { /* keep raw */ }
    remote.textContent = t("coder.remote.badge", { host: where });
    remote.title = t("coder.remote.tooltip", { target: bi.target });
    remote.style.display = "";
  } else {
    remote.style.display = "none";
  }
  renderSessionSelect();
  showCoderUI(!!s);
}

export function registerSession(info, { replay }) {
  const feedEl = el("div", "coder-feed");
  $("coder-feeds").appendChild(feedEl);
  const s = {
    info,
    feedEl,
    busy: info.busy || false,
    lastEventAt: null,   // last real event (token, tool, status); keepalive comments excluded
    phaseStartedAt: info.busy ? Date.now() : null,   // start of the current busy phase
    phaseKey: "",
    liveBody: null,
    liveText: "",
    liveReasoning: "",   // H4: thinking model's reasoning, streamed via "reasoning" events
    pendingCards: [],          // steps without a result yet, oldest first
    steps: null,               // the run of steps the next step belongs to
    runs: [],                  // runs of steps not folded yet
    follows: true,             // whether the feed stood at its end when last scrolled
    confirmCards: new Map(),   // confirm_id → {card, title, buttons, tool}
    closed: false,
    inlineBrowserAttempted: false,
    inlineBrowser: null,       // {mod, img, status, abort, jobId} once attached
  };
  s.streamReplay = !!replay;   // the next connection asks for the whole history
  s.lastSeq = 0;               // the number of the newest event shown
  feedEl.addEventListener("scroll", () => { if (feedEl.clientHeight) s.follows = nearBottom(feedEl); });
  coder.sessions.set(info.id, s);
  streamSession(s);
  return s;
}

/* per-session feed helpers */

/** Whether the feed of *s* follows its newest line: it stands at its end, or a
 *  session is being played back. It stands still while a question waits. */
function feedFollows(s) {
  return (s.replaying || nearBottom(s.feedEl)) && pendingConfirms(s).length === 0;
}

/** Append *node* to the feed. It ends the current run of steps. */
export function feedAppend(s, node) {
  s.steps = null;
  _appendTo(s, s.feedEl, node);
}

function _appendTo(s, parent, node) {
  const stick = feedFollows(s);
  parent.appendChild(node);
  if (stick) s.feedEl.scrollTop = s.feedEl.scrollHeight;
}

/** Put *node* into the current run of steps, a new one when none is open. */
function runAppend(s, node) {
  if (!s.steps) {
    const run = newSteps();
    feedAppend(s, run);
    s.steps = run;
    (s.runs = s.runs || []).push(run);
    foldRuns(s);
  }
  _appendTo(s, s.steps.lastChild, node);
}

/** Fold the runs of steps of *s* that are over: all but the current one, or
 *  with *over*, when the task has ended, that one too. What the user reads
 *  keeps its place: a run above it folds and the feed moves up by as much
 *  (less what the browser has moved it already), one
 *  in sight stays as it is, and so do all while the feed is not on screen and
 *  was left somewhere above its end. The next call takes up what stayed. */
export function foldRuns(s, over = false) {
  const feed = s.feedEl;
  const shown = feed.clientHeight > 0;
  const atEnd = shown ? feedFollows(s) : s.follows && !pendingConfirms(s).length;
  if (over) s.steps = null;
  s.runs = (s.runs || []).filter((run) => {
    if (run === s.steps) return true;
    if (!atEnd && (!shown || run.getBoundingClientRect().bottom > feed.getBoundingClientRect().top)) return true;
    const last = feed.lastElementChild;
    const before = last.getBoundingClientRect().bottom;
    foldSteps(run);
    if (shown && !atEnd) feed.scrollTop += last.getBoundingClientRect().bottom - before;
    return run.classList.contains("running") && run.lastChild.children.length > 1;
  });
  if (shown && atEnd) feed.scrollTop = feed.scrollHeight;
}

/** The task of *s* is over: a step without a result says so, and every run of
 *  steps folds. */
function endRuns(s) {
  for (const step of (s.pendingCards || []).splice(0)) drawStep(step, null, true);
  foldRuns(s, true);
}

/** Fold what stayed open while the coder was not on screen. */
export function foldShownRuns() {
  const s = activeSession();
  if (!s) return;
  if (s.follows && !pendingConfirms(s).length) s.feedEl.scrollTop = s.feedEl.scrollHeight;
  foldRuns(s);
}

/* -------------------------------------------------------------------- */
/*  Opt-in inline mirror of the browser the coding agent drives          */
/*  (browser_inline_live_view, off by default). Loads the browser         */
/*  plugin's own client_entry at runtime, the same pattern               */
/*  loadClientPlugins() uses for every optional plugin - this module      */
/*  must keep loading cleanly on an install with no browser plugin at    */
/*  all, so it never imports that module at the top of this file.        */
/* -------------------------------------------------------------------- */

const BROWSER_PLUGIN_URL = "/plugins/browser/browser.js";

/** Reassignable so a test can substitute a fake module without a real
 *  dynamic import. Exported for the same reason. */
export let loadBrowserPluginModule = () => import(BROWSER_PLUGIN_URL);

/** Attach the inline panel the first time a session's transcript shows a
 *  browser_* tool call, if the setting allows it. Guarded by the caller
 *  (s.inlineBrowserAttempted) so this only ever runs once per session; also
 *  checks s.inlineBrowser itself so two overlapping calls cannot build two
 *  panels. */
export async function maybeAttachInlineBrowser(s) {
  // Its place is below the current run of steps, whenever the picture comes.
  const place = el("div");
  _appendTo(s, s.feedEl, place);
  let enabled = false;
  try {
    const r = await fetch("/api/browser/state", { headers: authHeaders() });
    const data = await r.json().catch(() => ({}));
    enabled = data.inlineLiveView === true;
  } catch { /* server unreachable; nothing to show */ }
  if (!enabled || s.closed || s.inlineBrowser) return;
  let mod;
  try {
    mod = await loadBrowserPluginModule();
  } catch {
    return;                            // the browser plugin is not installed
  }
  if (s.closed || s.inlineBrowser) return;   // the session moved on while this awaited

  const panel = el("div", "inline-browser-panel");
  const img = el("img", "inline-browser-frame");
  img.alt = t("coder.browser.liveViewAlt");
  img.hidden = true;
  const status = el("div", "inline-browser-status", "");
  panel.append(img, status);
  place.replaceWith(panel);
  s.inlineBrowser = { mod, img, status, abort: null, jobId: null };
  if (coder.activeId === s.info.id) startInlineBrowserStream(s);
}

/** Start (or resume) streaming this session's already-attached panel.
 *  A no-op when there is no panel yet, or one is already streaming. */
export function startInlineBrowserStream(s) {
  const ib = s.inlineBrowser;
  if (!ib || ib.abort || s.closed) return;
  const abort = new AbortController();
  ib.abort = abort;
  fetch("/api/browser/agent", {
    method: "POST", headers: authHeaders(),
    body: JSON.stringify({ coder_session_id: s.info.id }),
    signal: abort.signal,
  }).then(async (r) => {
    if (abort.signal.aborted || s.inlineBrowser !== ib) return;
    if (!r.ok) return;      // no agent browser to watch yet; stays quiet
    const data = await r.json().catch(() => ({}));
    if (!data.job_id) return;
    ib.jobId = data.job_id;
    await ib.mod.watchFrames(data.job_id, {
      authHeaders,
      signal: abort.signal,
      onFrame: (frame) => {
        const src = ib.mod.frameSrc(frame);
        if (src) { ib.img.src = src; ib.img.hidden = false; }
      },
      onLine: (text) => { ib.status.textContent = text; },
    });
  }).catch(() => { /* aborted, or the server dropped the connection */ });
}

/** Stop streaming (abort the fetch) and tell the server to end the viewer
 *  job, so a session nobody is looking at does not keep a screencast
 *  running. The agent's own browsing is untouched - watch_agent_browser
 *  only ever turns the VIEWER off. A no-op when nothing is streaming. */
export function stopInlineBrowserStream(s) {
  const ib = s.inlineBrowser;
  if (!ib || !ib.abort) return;
  ib.abort.abort();
  ib.abort = null;
  if (ib.jobId) {
    const jobId = ib.jobId;
    ib.jobId = null;
    fetch(`/api/jobs/${encodeURIComponent(jobId)}/cancel`,
         { method: "POST", headers: authHeaders() }).catch(() => {});
  }
}

export function startAssistantBlock(s) {
  if (s.liveBody) return;
  const { body } = addMessageRow(s.feedEl, "assistant", "", { label: t("coder.step.speaker") });
  s.liveBody = body;
  s.liveText = "";
  s.liveReasoning = "";
}

// H4: rebuild <think>reasoning</think>content from the two separately-streamed
// accumulators and hand it to renderMarkdown, which already knows how to split
// that back into a collapsible .think-block + the main body (same trick the
// regular chat GUI uses in settings-perf.js's runCompletion). Both the "token"
// and "reasoning" event handlers call this so a mid-stream re-render of one
// channel never clobbers the other.
// The session on screen is drawn once per picture of the screen, the others when
// they are shown or their text is complete.
function renderLiveBlock(s) {
  s.liveStale = true;
  if (s.info.id === coder.activeId && !s.livePaint) {
    s.livePaint = requestAnimationFrame(() => { s.livePaint = 0; paintLiveBlock(s); });
  }
}

function paintLiveBlock(s) {
  if (!s.liveStale || !s.liveBody) return;
  s.liveStale = false;
  const stick = feedFollows(s);
  // imageScope: a coder session is its own conversation, so a "load images
  // from this site" answer given in one must not carry into another.
  renderMarkdown(s.liveBody,
    liveThinkText(s.liveReasoning, s.liveText),
    { imageScope: "coder:" + s.info.id });
  if (stick) s.feedEl.scrollTop = s.feedEl.scrollHeight;
}

// The lines the harness appends to a run's final text: the bracketed ones and the one about changed tests and checks.
const FINAL_NOTE_RE =
  /(?<=^|\n)(?:\[(?:max_turns=\d+ reached|turn limit: [^\]]*|stopped by user at the turn limit [^\]]*|(?:session record|unverified code|refused, not run|tests fail|not finished|tool use not achieved|not checked|the tests did not finish|failed and is no longer there|your check|the reviewer only saw|cut off)[: ][^\n]*|the answer (?:is cut off|was held back|broke off)[^\]]*|there is no final answer|refused edits were never made[^\n]*|a name that was taken away still stands at[^\n]*|no scheduled job was set up|stopped before all tests had run|While [^\n]* ran, files changed: [^\n]*|no file changed, although the task asks for a change)\]|This session changed files a passing check cannot vouch for[^\n]*(?:\n +[^\n]*)*)$/;
// What an info event says: the page's sentence for its code, or its own text where the page has none.
const infoText = (ev, key = `coder.info.${ev.code}`) => ev.code === "child_unasked_step"
  ? t(key, { name: seen(ev.name), step: stepLine(ev, { ok: true }) }) : hasKey(`${key}.other`) ? tn(key, ev.count, ev) : hasKey(key) ? t(key, ev) : pageText(ev.text);

/** The final text without the harness's trailing bracketed lines
 *  ("[max_turns=40 reached]", "[session record: ...]"), and those lines apart. */
export function splitFinalNotes(text) {
  let body = String(text || "").trim();
  const notes = [];
  for (;;) {
    const m = FINAL_NOTE_RE.exec(body);
    if (!m) break;
    notes.unshift(m[0]);
    body = body.slice(0, m.index).trim();
  }
  return { body, notes };
}

/** The *notes* of a run apart: those the last line says too, from what *tests* holds, with the
 *  session record, and the others. */
function notesApart(notes, tests = {}) {
  const said = [[/^\[tests fail: /, tests.red?.length], [/^\[the tests did not finish/, tests.cut], [/^\[failed and is no longer there/, tests.gone?.length],
    [/^\[stopped before all tests/, tests.halted], [/^\[refused edits were never made/, tests.left?.length], [/^\[no scheduled job/, tests.no_job],
    [/^\[a name that was taken away/, tests.named?.length], [/^\[not checked: /, tests.not_checked?.length], [/^\[session record: /, true]];
  const known = (n) => said.some(([start, held]) => held && start.test(n));
  return [notes.filter(known), notes.filter((n) => !known(n))];
}

/** Up to three *names*, each at most 80 characters with its mark behind it, and how many more there are. */
function fewNames(names, marks = []) {
  const shown = names.slice(0, 3).map((n, i) => (n.length > 80 ? n.slice(0, 79) + "…" : n) + (marks[i] || "")).join(", ");
  return names.length > 3 ? t("coder.final.more", { names: shown, count: names.length - 3 }) : shown;
}

/** The last line of a task from its *final* event: the name of its icon (or ""), how it
 *  ended and what about the tests, and the details. */
export function finalLine(ev) {
  const { red = [], cut, gone = [], weaker = [], taken = [], touched = [], passed, unnamed, why, answer, left = [], named = [], no_job: noJob, unneeded = [], by_check: byCheck = [], not_built: notBuilt, not_checked: notChecked = [], repeating, of_change: ofChange = [], others = 0, every = 0, halted } = ev.tests || {};
  const parts = [];
  if (red.length) {
    const marks = red.flatMap((r) => {
      const mark = [r.old && t("coder.final.old"), r.stale && t("coder.final.stale")].filter(Boolean).join(", ");
      return r.tests.map(() => (mark ? ` (${mark})` : ""));
    });
    parts.push(t("coder.final.testsFail", { tests: fewNames(red.flatMap((r) => r.tests), marks) }));
  }
  if (cut) parts.push(t("coder.final.cut"));
  if (halted) parts.push(t("coder.final.halted"));
  if (gone.length) parts.push(t("coder.final.gone", { files: fewNames(gone) }));
  if (ev.ok && !parts.length && (passed || why)) {
    const key = `coder.why.${why?.group}`;
    parts.push(passed && every && !unnamed ? tn("coder.final.allPass", every, { count: every })
      : !passed && why.group === "off" ? t("coder.why.off")
      : passed && ofChange.length ? t(unnamed ? "coder.final.changeNoneFailed" : "coder.final.changePass", { files: fewNames(ofChange.map((f) => f.split("/").pop())) })
      : passed ? t(unnamed ? "coder.final.noneFailed" : "coder.final.testsPass") : t("coder.final.notTested", {
      why: hasKey(key) ? t(key, { names: fewNames(why.names || []) }) : why.text }));
  }
  if (ev.ok && !parts.length && taken.length) parts.push(t("coder.final.takenAlone", { files: fewNames(taken) }));
  else if (ev.ok && parts.length && (weaker.length || taken.length)) {
    const said = [parts.pop(), ...(taken.length ? [t("coder.final.taken", { files: fewNames(taken) })] : []), ...(weaker.length ? [
      tn("coder.final.weaker", weaker.length, { files: weaker.length > 3 ? fewNames(weaker) : new Intl.ListFormat(currentLanguage()).format(weaker) })] : [])].join(", ");
    parts.push(touched.length ? t("coder.final.checkChanges", { said, files: fewNames(touched) }) : said);
  } else if (ev.ok && parts.length && touched.length) parts.push(t("coder.final.touched", { files: fewNames(touched) }));
  if (notBuilt) parts.push(t("coder.final.notBuilt"));
  if (left.length) parts.push(t("coder.final.left", { places: fewNames(left) }));
  if (noJob) parts.push(t("coder.final.noJob"));
  if (named.length) parts.push(t("coder.final.named", { places: fewNames(named) }));
  if (byCheck.length) parts.push(t("coder.final.byCheck", { files: fewNames(byCheck) }));
  if (notChecked.length) parts.push(t("coder.final.notChecked", { what: fewNames(notChecked) }));
  if (repeating) parts.push(t("coder.final.repeating"));
  if (answer) parts.push(t(answer === "empty" ? "coder.final.noAnswer" : "coder.final.answerBroke"));
  if (ev.end !== "tests fail" || !parts.length) parts.unshift(t(ev.ok ? "coder.final.taskFinished" : "coder.final.taskEnded"));
  const title = parts.join(", ");
  const details = [tn("coder.final.turnsTokens", ev.turns, { turns: ev.turns, tokens: ev.total_tokens })];
  if (ev.changed_files?.length) details.unshift(t("coder.final.changed", { files: fewNames(ev.changed_files) }));
  if (ev.ok && passed && ofChange.length && others) details.unshift(tn("coder.final.others", others, { count: others }));
  if (unneeded.length) details.splice(-1, 0, t("coder.final.unneeded", { files: fewNames(unneeded) }));
  const unsure = !ev.ok || cut || answer || left.length || named.length || noJob || byCheck.length || gone.length || weaker.length || taken.length || (why && !passed && why.group !== "off");
  return { icon: red.length ? "close" : unsure ? "warning" : passed ? "check" : "",
           title: title[0].toUpperCase() + title.slice(1), details: details.join(" · ") };
}

/** The element of that line: its icon, how the task ended, the details. */
function finalLineEl(ev) {
  const { icon, title, details } = finalLine(ev);
  const line = el("div", "feed-final");
  if (icon) line.appendChild(iconEl(icon)).setAttribute("aria-hidden", "true");
  line.append(el("b", "", title), " ", el("span", "", details));
  return line;
}

/** Show, renew or take away the line about the tools *names* that went missing from the
 *  project's always_confirm and still ask, at the end of the conversation. */
function showKeptAsks(s, names) {
  s.feedEl.querySelector(".asks-kept")?.remove();
  s.info.asks_kept = names || [];
  if (!s.info.asks_kept.length) return;
  const line = el("div", "feed-final asks-kept");
  line.appendChild(iconEl("warning")).setAttribute("aria-hidden", "true");
  line.append(el("span", "", t("coder.asksKept.line", { tools: s.info.asks_kept.map(seen).join(", ") })));
  for (const [key, putBack] of [["coder.asksKept.putBack", true], ["coder.asksKept.stop", false]]) {
    const btn = el("button", "btn-secondary", t(key));
    btn.onclick = async () => {
      const all = [...line.querySelectorAll("button")];
      all.forEach((b) => { b.disabled = true; });
      try {
        const r = await fetch(`/api/coder/sessions/${s.info.id}/kept-asks`, {
          method: "POST", headers: authHeaders(), body: JSON.stringify({ put_back: putBack, names }) });
        const d = await r.json();
        if (!r.ok) throw new Error(d.detail || r.statusText);
        showKeptAsks(s, d.asks_kept);
      } catch (e) {
        all.forEach((b) => { b.disabled = false; });
        toast(t("coder.confirm.answerFailed") + pageText(e.message), true);
      }
    };
    line.append(" ", btn);
  }
  feedAppend(s, line);
}

/** Show or take away the button that goes on with the last task until its tests
 *  pass, as the server's event *ev* says: its id starts one run. */
function showKeepFixing(s, ev) {
  s.feedEl.querySelector(".feed-final:not(.asks-kept) button")?.remove();
  const line = [...s.feedEl.querySelectorAll(".feed-final:not(.asks-kept)")].pop();
  if (!ev.id || !line) return;
  const btn = el("button", "btn-secondary", t(ev.all ? "coder.final.runAll" : ev.tests ? "coder.final.runTests" : "coder.final.keepFixing"));
  _appendTo(s, line, btn);
  btn.onclick = async () => {
    btn.disabled = true;
    try {
      const r = await fetch(`/api/coder/sessions/${s.info.id}/keep-fixing`, {
        method: "POST", headers: authHeaders(), body: JSON.stringify({ id: ev.id }) });
      if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
    } catch (e) {
      btn.disabled = false;
      toast(t("coder.task.sendFailed") + e.message, true);
    }
  };
}

/** Whether the info text *text* was already shown to the user since the last
 *  user message. */
export function infoShown(s, text) {
  const key = String(text || "").trim();
  return !!key && !!s.shownInfo && s.shownInfo.has(key);
}

/** Append one `feed-info` line and remember its text. Returns false, and
 *  appends nothing, when the same text was already shown since the last user
 *  message. */
export function feedInfoOnce(s, text) {
  const key = String(text || "").trim();
  if (!key || infoShown(s, key)) return false;
  (s.shownInfo = s.shownInfo || new Set()).add(key);
  feedAppend(s, el("div", "feed-info", key));
  return true;
}

/** Put the *command* that the line *line* is about, or other text, behind it, folded away. */
function foldCommand(line, command) {
  const fold = el("details", "info-command");
  fold.append(el("summary", "", line.textContent), el("code", "", command));
  line.replaceChildren(fold);
}

/** *text* without each already-shown info text that stands as its own lines in
 *  it (a harness notice the run's final text repeats after it was emitted as an
 *  info event). */
export function withoutShownInfo(s, text) {
  let out = String(text || "");
  for (const shown of s.shownInfo || []) {
    let at = 0;
    for (;;) {
      const i = out.indexOf(shown, at);
      if (i < 0) break;
      const end = i + shown.length;
      const startOk = i === 0 || out[i - 1] === "\n";
      const endOk = end === out.length || out[end] === "\n";
      if (startOk && endOk) { out = out.slice(0, i) + out.slice(end); at = i; }
      else at = i + 1;
    }
  }
  return out.replace(/\n{3,}/g, "\n\n").trim();
}

export function flushAssistantBlock(s) {
  paintLiveBlock(s);
  // CODER-EMPTY-MODEL: when the assistant turn produced no VISIBLE text (it emitted
  // only a tool call, or its text scrubbed to nothing), drop the empty "Model" row
  // instead of leaving a blank bubble stacked above the tool card.
  const row = s.liveBody && s.liveBody.closest(".msg-row");
  if (row && !s.liveBody.textContent.trim()) row.remove();
  if (s.liveText && s.liveText.trim()) s.lastAssistantText = s.liveText;
  // A turn that reasoned and then went straight to a tool call or another event
  // never got answer text, so its reasoning block was never closed and would
  // read "Thinking..." for good. Closing it here is what a finished turn is.
  if (s.liveBody && s.liveReasoning && !(s.liveText || "").trim()) {
    renderMarkdown(s.liveBody, liveThinkText(s.liveReasoning, "", true),
                   { imageScope: "coder:" + s.info.id });
    // Thoughts without a text belong to the steps around them.
    const thoughts = s.liveBody.querySelector("details.think-block");
    if (row && thoughts) { row.remove(); runAppend(s, thoughts); }
  } else if (row && row.isConnected) s.steps = null;
  s.liveBody = null;
  s.liveText = "";
  s.liveReasoning = "";
}

/** Remove and return the pending tool card a result belongs to: the card with
 *  the same call id when the event carries one (undefined when no card has
 *  it), else the oldest pending card. */
export function takePendingCard(s, callId) {
  if (callId) {
    const at = s.pendingCards.findIndex(c => c.dataset && c.dataset.callId === callId);
    return at >= 0 ? s.pendingCards.splice(at, 1)[0] : undefined;
  }
  return s.pendingCards.shift();
}

/** What came of a question, as {text, tone}. */
function answerSaid(entry, approved, timedOut, verdict, extendBy) {
  const { kind } = entry;
  if (kind === "turnLimit") {
    if (timedOut) return { text: t("coder.turnLimit.timedOut"), tone: "warn" };
    if (!approved) return { text: t("coder.turnLimit.stopped"), tone: "" };
    return { text: extendBy === 0 ? t("coder.turnLimit.unlimited")
      : t("coder.turnLimit.extended", { turns: extendBy }), tone: "" };
  }
  if (kind === "checks") {
    return { text: t(timedOut ? "coder.checks.noAnswer" : approved ? "coder.checks.willRun"
      : "coder.checks.willNotRun"), tone: timedOut ? "warn" : "" };
  }
  if (kind === "plan") {
    if (timedOut) return { text: t("coder.plan.timedOut"), tone: "warn" };
    if (!approved) return { text: t("coder.plan.revised"), tone: "" };
    return { text: t(verdict === "autorun" ? "coder.plan.approvedAutorun" : "coder.plan.approved"), tone: "" };
  }
  if (timedOut) return { text: t("coder.stepWhy.no_answer"), tone: "bad" };
  return approved ? { text: t("coder.ask.allowed"), tone: "" } : { text: t("coder.stepWhy.declined"), tone: "bad" };
}

/** Take the box of an answered question away. Its step's line comes back and
 *  holds, when opened, what the question said; a question without a step
 *  leaves a line of its own. Idempotent - fed both by the local button click
 *  and by the confirm_resolved event from the server (which is also what
 *  replay sends for already-answered confirmations). */
export function resolveConfirmCard(s, confirmId, approved, timedOut, verdict, extendBy) {
  const entry = s.confirmCards.get(confirmId);
  if (!entry || entry.card.classList.contains("answered")) return;
  const { card } = entry;
  const hadKeyboard = card.contains(document.activeElement);
  const left = s.feedFollowed && s.feedEl.scrollTop === s.feedShownAt;
  card.classList.add("answered");
  askSizes?.unobserve(card);
  const step = entry.callId
    && [...s.feedEl.querySelectorAll(".step")].find((n) => n.dataset.callId === entry.callId);
  const said = answerSaid(entry, approved, timedOut, verdict, extendBy);
  let line = step;
  if (step) {
    step.asked = entry.said;
    if (approved && verdict === "autorun") step.told = said;
    step.hidden = false;
    drawStep(step, step.step.end, step.step.over);
    card.remove();
  } else {
    line = newAnswer(entry.line, said, entry.shown);
    card.replaceWith(line);
  }
  tickCoderBusyIndicator();
  const next = pendingConfirms(s)[0];
  if (next) {
    holdCards(s);
    if (s.info.id === coder.activeId) revealConfirmCard(s, next.card, hadKeyboard);
    return;
  }
  announce("");
  if (hadKeyboard) restOn(line.firstElementChild);
  // The feed follows again, unless the user moved it while the question waited.
  if (left) s.feedEl.scrollTop = s.feedEl.scrollHeight;
}

/** POST the user's answer to a pending confirmation. Resolves true when the
 *  server took it; else the page says why, resolves false and the question
 *  stays. One that is no longer open (answered in another tab, timed out) gets
 *  its real outcome from the confirm_resolved event. */
async function postConfirmAnswer(s, confirmId, payload) {
  const card = s.confirmCards.get(confirmId)?.card;
  const controls = card ? card.querySelectorAll(".buttons button, .buttons input") : [];
  if (card && card.contains(document.activeElement)) card.focus({ preventScroll: true });
  for (const c of controls) c.disabled = true;
  const taken = await _sendConfirmAnswer(s, confirmId, payload);
  if (!taken) for (const c of controls) c.disabled = false;
  return taken;
}

// How long an answer waits for its reply. The request is ended before the buttons
// come back, so that it cannot arrive after a second answer.
const ANSWER_WAIT_MS = 8000;

async function _sendConfirmAnswer(s, confirmId, payload) {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), ANSWER_WAIT_MS);
  try {
    const r = await fetch(`/api/coder/sessions/${s.info.id}/confirm`, {
      method: "POST",
      headers: authHeaders(),
      signal: ctl.signal,
      body: JSON.stringify({ confirm_id: confirmId, ...payload }),
    });
    if (r.ok) return true;
    const { detail } = await r.json().catch(() => ({}));
    if (r.status === 409) toast(t("coder.confirm.noLongerPending"), true);
    else if (r.status === 403) toast(pageText(detail) || r.statusText, true);
    else if (r.status === 404) _sessionEndedElsewhere(s);
    // The page asks for the key itself after a 401.
    else if (r.status !== 401) toast(t("coder.confirm.answerFailed") + (pageText(detail) || r.statusText), true);
    return false;
  } catch (e) {
    // The question was answered elsewhere, or its session ended, meanwhile.
    if (s.closed || !pendingConfirms(s).some((entry) => entry === s.confirmCards.get(confirmId))) return false;
    toast(ctl.signal.aborted ? t("coder.confirm.noReply") : t("coder.confirm.answerFailed") + e.message, true);
    return false;
  } finally {
    clearTimeout(timer);
  }
}

/** Write into *box* who gets the search words, for *offer* (the confirm_request
 *  event's search_offer, or the answer of webServices): the sentences of the chat
 *  window. */
function sayCoderSearchOffer(box, offer) {
  const lines = offer.own_server ? [t("web.services.ownOnly")]
    : [...searchWordsLines(offer.services, offer.wikipedia), t("web.services.kept")];
  box.replaceChildren(...lines.filter(Boolean).map((line) => el("p", "web-ask-say", line)));
}

// How much of a text stands in a question that is not drawn yet.
const BAND_LINES = 17;
const BAND_CHARS = 600;

const cutOff = (box) => (box.clientHeight ? box.scrollHeight > box.clientHeight + 1
  : box.textContent.split("\n").length > BAND_LINES || box.textContent.length > BAND_CHARS);

/** Offer to show the question in *card* whole when a part of it is cut off at
 *  the size it is drawn in, and let the keyboard scroll that part. */
function fitAsk(card) {
  if (card.classList.contains("whole")) return;
  const cut = [...card.querySelectorAll("pre.diff, .ask-args dd, .plan-body")].filter(cutOff);
  for (const box of cut) box.tabIndex = 0;
  const lines = cut.reduce((sum, box) => sum + Math.ceil((box.scrollHeight - box.clientHeight)
    / (parseFloat(getComputedStyle(box).lineHeight) || 18)), 0);
  const all = card.querySelector(".ask-all");
  all.hidden = !cut.length;
  all.textContent = tn("coder.ask.showAll", Math.max(1, lines));
}

const askSizes = typeof ResizeObserver === "function"
  ? new ResizeObserver((changes) => { for (const { target } of changes) fitAsk(target); }) : null;

/** What a question is about, as text or as a unified diff. */
const askBand = (text, isDiff) => (isDiff ? renderDiff(text) : el("pre", "diff", seen(text)));

/** The arguments *args* of a call of *tool* as names and values, null without any. */
function askArgs(tool, args) {
  const rows = Object.entries(args);
  if (!rows.length) return null;
  const list = el("dl", "ask-args");
  for (const [name, value] of rows) {
    const [label, text] = argRow(tool, name, value);
    list.append(el("dt", "", label), el("dd", "", text));
  }
  return list;
}

const RUN = ["coder.ask.run", "coder.ask.dontRun"];
/** Tool -> [title, the argument that is shown as the band, [yes, no]]. */
const ASKS = {
  run_shell: ["coder.ask.command", "command", RUN, "coder.ask.alwaysCommand"],
  run_shell_background: ["coder.ask.background", "command", RUN, "coder.ask.alwaysBackground"],
  run_hook: ["coder.ask.hook", "command", RUN],
  web_search: ["coder.ask.search", "query", ["web.ask.allow", "web.ask.deny"]],
};

const seenArgs = (args) => Object.fromEntries(Object.entries(args || {}).map(([k, v]) => [k, seen(v)]));

/** What the *box* of a question with reasons of its own covers (asks.py Box), in words. */
function boxLabel(box) {
  const what = box.code === "tool" ? "coder.ask.always" : `coder.askBox.${box.code}`;
  return t(what, seenArgs(box.args)) + [...new Set((box.also || []).map((code) => t(`coder.askAlso.${code}`)))].join("");
}

/** What the question *ev* about a tool says: its `title`, the `band` or null, the
 *  `rest` of the arguments and the labels of its two buttons. */
function askWords(ev) {
  const args = ev.args && typeof ev.args === "object" ? ev.args : {};
  const without = (...names) => Object.fromEntries(Object.entries(args).filter(([k]) => !names.includes(k)));
  const [title, about, labels] = ASKS[ev.tool] || [];
  const job = (ev.reasons || []).find((r) => r.args?.job);
  if (job) {
    return { title: t("coder.ask.stopJob", seenArgs(job.args)), band: null, rest: args,
      labels: ["coder.confirm.approveBtn", "coder.confirm.rejectBtn"] };
  }
  if (title) {
    const hook = ev.tool === "run_hook";
    return { title: t(ev.box?.code === "check" ? "coder.ask.check" : title), band: args[about] ? askBand(args[about]) : null, labels,
      rest: without(args[about] ? about : "", hook ? "note" : ""), note: hook ? args.note : "" };
  }
  if ((TOOLS[ev.tool] || [])[0] === "change") {
    const files = ev.diff ? diffFiles(ev.diff) : [args.path].filter(Boolean);
    const rest = ev.diff ? slimArgs(args) : { ...args };
    if (files.length === 1 && files[0] === args.path) delete rest.path;
    return { title: files.length > 1 ? t("coder.ask.changeMany", { count: files.length })
      : files.length ? t("coder.ask.change", { file: seen(files[0]) }) : t("coder.ask.other", { tool: ev.tool }),
    band: ev.diff ? askBand(ev.diff, true) : null, rest, labels: ["coder.ask.apply", "coder.confirm.rejectBtn"] };
  }
  return { title: t("coder.ask.other", { tool: seen(ev.tool) }), band: ev.diff ? askBand(ev.diff, true) : null,
    rest: ev.diff ? slimArgs(args) : args, labels: ["coder.confirm.approveBtn", "coder.confirm.rejectBtn"] };
}

/** The box of the question *ev*, the only box of a conversation: *title*, that
 *  it waits, *shown* (what it is about) and *buttons*. It can take the keyboard
 *  itself and is a group named by its title. *entry* is kept with it: `kind`,
 *  `said`, the nodes an opened step does not show by itself, and `line`, the
 *  words of the line it leaves when it belongs to no step. */
function askCard(s, ev, cls, title, shown, buttons, entry = {}) {
  const card = el("div", `confirm-card ask ${cls}`.trim());
  const inner = el("div", "inner"), head = el("div", "ask-head");
  const name = el("div", "title", title);
  name.id = `confirm-title-${ev.confirm_id}`;
  head.append(name, el("span", "job-state st-running", t("coder.ask.waiting")));
  const all = askButton("ask-all", "", () => {
    card.classList.add("whole");
    if (document.activeElement === all) (card.querySelector("[tabindex='0']") || card).focus({ preventScroll: true });
    all.remove();
  });
  inner.append(head, ...shown, all, buttons);
  card.append(inner);
  fitAsk(card);
  askSizes?.observe(card);
  card.tabIndex = -1;
  card.setAttribute("role", "group");
  card.setAttribute("aria-labelledby", name.id);
  s.confirmCards.set(ev.confirm_id, { said: [], ...entry, card, title: name, shown, tool: ev.tool,
    callId: ev.call_id || "", at: Date.now() });
  return card;
}

/** Send *payload* as the answer to *ev*; when the server took it, the box goes. */
async function giveAnswer(s, ev, payload) {
  const ok = await postConfirmAnswer(s, ev.confirm_id, payload);
  if (ok) resolveConfirmCard(s, ev.confirm_id, payload.approved, false, payload.verdict, payload.extend_by);
  return ok;
}

function askButton(cls, label, onclick, sub) {
  const button = el("button", cls, label);
  button.type = "button";
  button.onclick = onclick;
  if (sub) button.append(el("span", "bsub", sub));
  return button;
}

function askBox(label, checked) {
  const box = document.createElement("input");
  box.type = "checkbox";
  box.checked = checked;
  const line = el("label", "always-allow");
  line.append(box, ` ${label}`);
  return [box, line];
}

/** The question about a plan (the agent's exit_plan_mode call): the plan as
 *  rendered markdown, approve, approve with auto-run, or send it back with an
 *  optional note. */
export function buildPlanCard(s, ev) {
  const body = el("div", "plan-body");
  const plan = ev.args && typeof ev.args.plan === "string" ? ev.args.plan : "";
  renderMarkdown(body, seen(plan), { document: true, imageScope: "coder:" + s.info.id });
  const feedback = document.createElement("textarea");
  feedback.className = "plan-feedback";
  feedback.placeholder = t("coder.plan.feedbackPlaceholder");
  feedback.maxLength = 4000;
  const answer = (approved, verdict) => giveAnswer(s, ev,
    { approved, verdict, feedback: approved ? "" : feedback.value.trim() });
  const buttons = el("div", "buttons plan-actions");
  const autorun = askButton("btn-secondary", t("coder.plan.autorunBtn"), () => answer(true, "autorun"));
  autorun.title = t("coder.plan.autorunTitle");
  buttons.append(feedback, askButton("btn-primary", t("coder.plan.approveBtn"), () => answer(true, "approve")),
    autorun, askButton("btn-secondary", t("coder.plan.reviseBtn"), () => answer(false, "revise")));
  return askCard(s, ev, "plan-card", t("coder.plan.cardTitle"), [body], buttons,
    { kind: "plan", said: [body] });
}

/** The question of a task at its turn limit: give it more turns (a number, 0
 *  for no limit) or stop it. Approved with extend_by, or rejected to stop. */
export function buildTurnLimitCard(s, ev) {
  const args = ev.args || {};
  const input = document.createElement("input");
  Object.assign(input, { type: "number", min: "0", max: "100000", step: "1", className: "turn-limit-input",
    value: String(Number.isInteger(args.extend_by) ? args.extend_by : 40) });
  const label = el("label", "turn-limit-label", t("coder.turnLimit.moreLabel"));
  label.append(input);
  const extend = () => {
    const raw = String(input.value).trim();
    const turns = Number(raw);
    if (raw === "" || !Number.isInteger(turns) || turns < 0 || turns > 100000) {
      toast(t("coder.turnLimit.badNumber"), true);
      return;
    }
    giveAnswer(s, ev, { approved: true, extend_by: turns });
  };
  const buttons = el("div", "buttons turn-limit-actions");
  buttons.append(label, askButton("btn-primary", t("coder.turnLimit.extendBtn"), extend),
    askButton("btn-secondary", t("coder.turnLimit.unlimitedBtn"), () => giveAnswer(s, ev, { approved: true, extend_by: 0 })),
    askButton("btn-secondary", t("coder.turnLimit.stopBtn"), () => giveAnswer(s, ev, { approved: false })));
  const body = el("p", "ask-say turn-limit-body",
    t("coder.turnLimit.body", { turns: args.turns, max_turns: args.max_turns }));
  return askCard(s, ev, "turn-limit-card", t("coder.turnLimit.cardTitle"), [body], buttons, { kind: "turnLimit" });
}

/** The question whether the project's own checks (args.checks) may run. The box
 *  that keeps the answer is offered only where it can be kept
 *  (args.can_remember). */
export function buildChecksCard(s, ev) {
  const args = ev.args || {};
  const [keep, keepLine] = askBox(t("coder.checks.remember"), !!args.can_remember);
  const answer = (approved) => giveAnswer(s, ev, { approved, remember: keep.checked });
  const buttons = el("div", "buttons");
  buttons.append(askButton("btn-primary", t("coder.checks.run"), () => answer(true)),
    askButton("btn-secondary", t("coder.checks.dontRun"), () => answer(false)));
  if (args.can_remember) buttons.append(keepLine);
  return askCard(s, ev, "checks-card", t("coder.checks.title"),
    [askBand((args.checks || []).join(", ")), ...(args.downloads || []).map((d) => el("p", "ask-say",
      t(d.own_sources ? "coder.checks.downloadOwn" : "coder.checks.download", { sdks: seen(d.sdks) }))),
      el("p", "ask-say", t("coder.checks.body")),
      el("p", "ask-say", t("coder.checks.trust"))], buttons, { kind: "checks" });
}

/** The question whether files may be read from another computer: links of the
 *  project (args.first, and args.more others) or, with args.include, an include
 *  in the file args.first, leading to args.shares. The box that keeps the answer
 *  is offered only where it can be kept (args.can_remember) and starts unticked. */
export function buildLinksCard(s, ev) {
  const args = ev.args || {};
  const [keep, keepLine] = askBox(t("coder.checks.remember"), false);
  const answer = (approved) => giveAnswer(s, ev, { approved, remember: keep.checked });
  const buttons = el("div", "buttons");
  buttons.append(askButton("btn-primary", t("coder.links.read"), () => answer(true)),
    askButton("btn-secondary", t("coder.links.dontRead"), () => answer(false)));
  const first = seen(args.first || "");
  const sentence = args.include ? t("coder.links.include", { file: first })
    : args.more ? tn("coder.links.many", args.more, { first }) : t("coder.links.one", { first });
  const title = t("coder.links.title");
  const box = el("div", "ask-say");
  box.append(keepLine);
  return askCard(s, ev, "links-card", title,
    [el("p", "ask-say", sentence), ...(args.shares || []).map((share) => el("p", "ask-say ask-share", seen(share))),
      el("p", "ask-say", t("coder.links.body")), ...(args.can_remember ? [box] : [])],
    buttons, { kind: "links", line: title });
}

/** What the call *ev* does, or did with its *end*, in a few words. */
function stepLine(ev, end = null) {
  const { key, what } = stepWords({ call: { tool: ev.tool, args: ev.args, diff: ev.diff }, end });
  return key ? t(key, { what }) : `${seen(ev.tool)} ${what}`.trim();
}

/** The words of the line that the question *ev* leaves when it belongs to no
 *  step: a project hook, or a call of a sub-agent. */
function askLine(ev) {
  if (ev.tool === "run_hook") return t("coder.ask.hookLine", { hook: seen(ev.args?.hook || "") });
  const line = stepLine(ev);
  return ev.agent ? `${seen(ev.agent)}: ${line}` : line;
}

/** The box of any question *ev*. The answers go through the same /confirm route. */
export function buildConfirmCard(s, ev) {
  if (ev.tool === "exit_plan_mode") return buildPlanCard(s, ev);
  if (ev.tool === "turn_limit") return buildTurnLimitCard(s, ev);
  if (ev.tool === "project_checks") return buildChecksCard(s, ev);
  if (ev.tool === "project_links") return buildLinksCard(s, ev);
  const { title, band, rest, labels, note } = askWords(ev);
  // What only the question says: who asks, a warning, who gets the search words.
  const said = [];
  if (ev.agent) {
    const who = el("div", "asker", t("coder.confirm.askerPrefix"));
    who.append(el("span", "name", seen(ev.agent)), t("coder.confirm.askerSuffix"));
    said.push(who);
  }
  // `exact_reason` and `note` come only from sessions kept by an older version.
  const why = (ev.reasons || []).map((r) => t(`coder.askWhy.${r.code}`, seenArgs(r.args)));
  if (!why.length && (ev.exact_reason || ev.note || note)) why.push(seen(ev.exact_reason || ev.note || note));
  if (why.length) {
    const banner = el("div", "modal-warn exact-banner");
    banner.append(...why.map((line) => el("div", "", line)));
    said.push(banner);
  }
  if (ev.names_off?.length) {
    said.push(el("div", "modal-warn exact-banner",
      t("coder.confirm.namesOff", { tools: ev.names_off.map(seen).join(", ") })));
  }
  const offer = ev.search_offer;
  const offered = el("div", "ask-offer");
  if (offer) sayCoderSearchOffer(offered, offer);
  const list = askArgs(ev.tool, rest);
  const [allow, allowLine] = askBox(ev.box ? boxLabel(ev.box)
    : t((ASKS[ev.tool] || [])[3] || "coder.ask.always", { tool: seen(ev.tool) }), false);
  const answer = async (approved, extra = {}) => {
    const always = approved && allow.checked;
    if (await giveAnswer(s, ev, { approved, always_allow: always, ...extra }) && always && !ev.box) {
      toast(t("coder.confirm.autoApprovedToast", { tool: ev.tool }));
    }
  };
  const buttons = el("div", offer ? "buttons web-ask-actions" : "buttons");
  const yes = askButton("btn-primary", t(labels[0]), () => answer(true, offer ? { search_choice: "all" } : {}),
    offer && t("web.services.allowSub"));
  const no = askButton("btn-secondary", t(labels[1]), () => answer(false), offer && t("web.services.denySub"));
  let card = null;
  if (offer) {
    // Saves the list, then approves; the server keeps a choice that is saved.
    const choose = () => openServicesWindow({
      first: [...offer.services.map((x) => x.id), ...(offer.wikipedia ? ["wikipedia"] : [])],
      wanted: () => !card.classList.contains("answered"),
      saved: async () => {
        const now = await webServicesKnown();
        if (now) sayCoderSearchOffer(offered, now);
        await answer(true, { search_choice: "all" });
      },
    });
    buttons.append(askButton("btn-secondary svc-text", t("web.services.choose"), choose), no,
      askButton("btn-secondary", t("web.services.wikipedia"), () => answer(true, { search_choice: "wikipedia" }),
        t("web.services.wikipediaSub")), yes);
  } else buttons.append(yes, no);
  // No box for a tool the person's own list asks about each time.
  if (!ev.exact || ev.box) buttons.append(allowLine);
  if (offer) said.push(offered);
  card = askCard(s, ev, "", title, [...said, band, list].filter(Boolean), buttons, { said, line: askLine(ev) });
  return card;
}

export function handleCoderEvent(s, ev) {
  const now = Date.now();
  const phaseKey = ev.type === "status" ? (ev.phase || ev.code || ev.text || "") : "";
  if (!s.busy || phaseKey !== (s.phaseKey || "")) s.phaseStartedAt = now;
  s.phaseKey = phaseKey;
  s.lastEventAt = now;
  // Keep a light event log (no token/reasoning spam) so "export" can rebuild
  // the session as markdown without another server round-trip.
  if (ev.type !== "token" && ev.type !== "reasoning" && ev.type !== "status") {
    (s.eventLog = s.eventLog || []).push(ev);
  }
  if (ev.type !== "status") { s.statusText = null; s.statusWarn = false; }
  switch (ev.type) {
    case "status": {
      // What the model is doing before it answers; shown in the busy pill
      // until the next event.
      if (!s.busy) break;
      s.statusText = statusLabel(ev.text || "", ev.code || null, ev.args || null);
      // A line about work in progress has a phase and is never a warning.
      s.statusWarn = !ev.phase && isWarnStatus(ev.text || "", ev.code || null);
      // The pill is transient; a warning stays in the feed once per text.
      if (s.statusWarn && s.statusText) {
        flushAssistantBlock(s);
        feedInfoOnce(s, s.statusText);
      }
      if (s.info.id === coder.activeId) tickCoderBusyIndicator();
      break;
    }
    case "token": {
      startAssistantBlock(s);
      s.liveText += ev.text;
      renderLiveBlock(s);
      break;
    }
    case "reasoning": {
      // H4: a thinking model's reasoning (AUD-HIGH-17-3), kept in its own
      // collapsible block via renderLiveBlock - never mixed into the answer.
      startAssistantBlock(s);
      s.liveReasoning += ev.text;
      renderLiveBlock(s);
      break;
    }
    case "assistant_text": {
      // Authoritative fix-up, sent once the harness knows which spans of the
      // just-streamed response were REAL tool calls (loop.py, right before
      // dispatching them): replaces whatever streamed live with the actual
      // leftover text, so a call written in a shape the live "token" stream
      // does not know how to hide (e.g. a ```json fence) does not linger in
      // the bubble as visible raw JSON once it has been executed. Usually a
      // no-op - the live stream already got the common <tool_call> shape
      // right, so this just re-sends the same text the bubble already shows.
      if (ev.kept) flushAssistantBlock(s);
      if (!s.liveBody && !ev.text) break;   // nothing streamed, nothing to fix
      if (!s.liveBody) startAssistantBlock(s);
      s.liveText = ev.text || "";
      renderLiveBlock(s);
      break;
    }
    case "turn": {
      flushAssistantBlock(s);
      s.busy = true;
      s.info.turns = ev.turn;
      s.info.total_tokens = ev.total_tokens;
      if (s.info.id === coder.activeId) {
        setCoderState("working");
        const ctx = ev.ctx_ratio ? t("coder.usage.ctx", { pct: Math.round(ev.ctx_ratio * 100) }) : "";
        if (ev.total_tokens) {
          $("coder-usage").textContent =
            t("coder.usage.tokTurn", { tokens: ev.total_tokens, turn: ev.turn }) + ctx;
        }
      }
      break;
    }
    case "tool_call": {
      flushAssistantBlock(s);
      const step = newStep({ ...ev, cwd: s.info.cwd });
      runAppend(s, step);
      s.pendingCards.push(step);
      if (ev.call_id) step.dataset.callId = ev.call_id;
      if (!ev.kept && !s.inlineBrowserAttempted && String(ev.tool || "").startsWith("browser_")) {
        s.inlineBrowserAttempted = true;
        maybeAttachInlineBrowser(s);
      }
      break;
    }
    case "tool_result": {
      let step = takePendingCard(s, ev.call_id);
      if (!step) {
        flushAssistantBlock(s);
        step = newStep({ tool: ev.tool, args: {} });
        runAppend(s, step);
      }
      drawStep(step, ev);
      if (ev.tool === "web_search" && !ev.kept) {
        const trouble = !!searchTrouble(ev.notice || {});
        const ran = !["declined", "not_run"].includes(ev.outcome);
        if (!ran && !trouble) break;
        // Help with a search that had trouble stands below the run of steps
        // without ending it; who answered a good one stands in the opened step.
        const offer = el("div", "feed-offer");
        appendSearchOffer(offer, { tool: "search", status: ev.ok ? "done" : "failed", notice: ev.notice });
        _appendTo(s, !ev.ok || trouble ? s.feedEl : step.lastChild, offer);
      }
      break;
    }
    case "confirm_request": {
      flushAssistantBlock(s);
      const first = pendingConfirms(s).length === 0;
      if (first) s.feedFollowed = s.feedEl.clientHeight > 0 && nearBottom(s.feedEl);
      if (!s.steps) foldRuns(s);
      const card = buildConfirmCard(s, ev);
      // The question stands in for the line of its step while it waits.
      const about = ev.call_id && s.pendingCards.find((step) => step.dataset.callId === ev.call_id);
      if (about) {
        about.hidden = true;
        // The preview of a change to several files comes with the question only.
        if (ev.diff && !about.step.call.diff) about.step.call.diff = ev.diff;
      }
      // A question stands in the run of steps it interrupts, and does not end it.
      if (s.steps) _appendTo(s, s.steps.lastChild, card);
      else feedAppend(s, card);
      // The line that went may have moved the boxes that were there before.
      holdCards(s);
      tickCoderBusyIndicator();
      setTimeout(() => {
        if (card.classList.contains("answered")) return;
        announce(questionLabel(card.querySelector(".title").textContent));
        if (first && s.info.id === coder.activeId) revealConfirmCard(s, card);
      }, 0);
      break;
    }
    case "confirm_resolved": {
      resolveConfirmCard(s, ev.confirm_id, ev.approved, ev.timed_out, ev.verdict, ev.extend_by);
      break;
    }
    case "job_port": {
      // A background job of this session opened a port or closed one: a line that
      // does not block the run, to keep it running or stop it.
      const shown = s.jobPortCards?.get(ev.job_id);
      if (shown) shown.read();
      if (shown || !ev.open || !ev.job_id) break;
      s.jobPortCards = s.jobPortCards || new Map();
      flushAssistantBlock(s);
      const card = buildJobPortCard(s, ev);
      s.jobPortCards.set(ev.job_id, card);
      feedAppend(s, card);
      holdCard(card);
      break;
    }
    case "job_changed": {
      s.jobPortCards?.get(ev.job_id)?.read(ev);
      break;
    }
    case "coder_schedule": {
      // The coder set up a scheduled job, which waits on its card.
      if (!ev.job_id) break;
      // It may have taken the place of an earlier one, whose card then says so.
      s.scheduleCards = s.scheduleCards || new Map();
      for (const card of s.scheduleCards.values()) card.read();
      if (s.scheduleCards.has(ev.job_id)) break;
      const card = buildScheduleCard(s, ev);
      s.scheduleCards.set(ev.job_id, card);
      flushAssistantBlock(s);
      feedAppend(s, card);
      holdCard(card);
      break;
    }
    case "plan_mode":
    case "run_nothing": {
      s.info[ev.type] = !!ev.on;
      syncComposerSwitches(s);
      break;
    }
    case "user": {
      // replayed user message (emitted client-side on send; replay rebuilds it)
      flushAssistantBlock(s);
      s.shownInfo = new Set();
      s.steps = null;
      const stick = feedFollows(s);
      addMessageRow(s.feedEl, "user", ev.keep_fixing ? t(ev.run_all ? "coder.final.runAll" : ev.run_tests ? "coder.final.runTests" : "coder.final.keepFixing") : ev.text,
        ev.queued ? { cls: "web-note", label: t("coder.task.queuedLabel") } : {});
      if (stick) s.feedEl.scrollTop = s.feedEl.scrollHeight;
      break;
    }
    case "info": {
      flushAssistantBlock(s);
      if (ev.code === "run_end") break;     // the last line and what stands above it say it
      if (ev.code === "asks_kept") {
        if (!s.replaying) s.asksGone = ev.names;
        (s.shownInfo = s.shownInfo || new Set()).add(`[${ev.text}]`);
      } else if (ev.code === "checks_declined") feedInfoOnce(s, t("coder.checks.declined"));
      else if (ev.code === "notes_given") {
        feedAppend(s, el("div", "feed-info", t("coder.notes.given", { file: ev.file })));
      } else if (ev.code === "notes_info") {
        feedAppend(s, el("div", "feed-info", t("coder.notes.info", { file: ev.file })));
      } else if (ev.code === "model_changed") {
        feedAppend(s, el("div", "feed-info", t("coder.controls.modelSwitched", { model: ev.model })));
        if (!s.replaying) {
          s.info.model = ev.model;
          if (s.info.id === coder.activeId) _renderModelBar(s.info, ev.model);
        }
      } else if (ev.code === "changed_by_build" || ev.code === "changed_by_check") {
        feedInfoOnce(s, t(ev.code === "changed_by_build" ? "coder.checks.byBuild" : "coder.checks.bySettings", { name: ev.name, files: ev.file }));
      } else if (ev.text && feedInfoOnce(s, infoText(ev))) {
        s.shownInfo.add(ev.text.trim());
        if (ev.command && /^(?:check|tests)_/.test(ev.code)) foldCommand(s.feedEl.lastElementChild, ev.command);
      }
      break;
    }
    case "episodes_recalled": {
      // Which past lessons this run pulled in, with the id `localcoder
      // --forget-episode <id>` takes. Recall used to be invisible, so a lesson
      // that steered a run badly could not be traced back or removed.
      const eps = ev.episodes || [];
      if (!eps.length) break;
      flushAssistantBlock(s);
      const label = tn("coder.episodes.recalled", eps.length) +
        eps.map((e) => `${e.lesson || ""} (${e.id})`).join(" · ");
      feedAppend(s, el("div", "feed-info", label));
      break;
    }
    case "estimate": {
      // A plan that was never executed (the CLI's --estimate). Rendered as an
      // assistant row because it is multi-paragraph prose, but labelled, so it
      // cannot be mistaken on replay for a turn that actually ran.
      flushAssistantBlock(s);
      feedAppend(s, el("div", "feed-info", t("coder.estimate.forLabel", { task: ev.task || "" })));
      addMessageRow(s.feedEl, "assistant", ev.text || "");
      if (ev.total_tokens) {
        feedAppend(s, el("div", "feed-info",
          t("coder.estimate.usage",
            { tokens: ev.total_tokens, prompt: ev.prompt_tokens ?? "?" })));
      }
      break;
    }
    case "history": {
      // A recap row replayed when a past session is resumed (CODER-2): plain,
      // role-styled text, no streaming.
      flushAssistantBlock(s);
      s.steps = null;
      if (ev.role === "assistant") addMessageRow(s.feedEl, "assistant", ev.text || "", { label: t("coder.step.speaker") });
      else addMessageRow(s.feedEl, "user", ev.keep_fixing ? t(ev.run_all ? "coder.final.runAll" : ev.run_tests ? "coder.final.runTests" : "coder.final.keepFixing") : ev.text || "");
      break;
    }
    case "asked": {
      // A question of a resumed conversation with its answer: its line only.
      flushAssistantBlock(s);
      const id = `kept-${s.eventLog.length}`;
      if (!s.steps) foldRuns(s);
      const card = buildConfirmCard(s, { ...ev, confirm_id: id });
      const about = ev.call_id && s.pendingCards.find((step) => step.dataset.callId === ev.call_id);
      if (about && ev.diff && !about.step.call.diff) about.step.call.diff = ev.diff;
      if (s.steps) _appendTo(s, s.steps.lastChild, card);
      else feedAppend(s, card);
      resolveConfirmCard(s, id, ev.approved, ev.timed_out, ev.verdict, ev.extend_by);
      break;
    }
    case "undone": {
      const step = [...s.feedEl.querySelectorAll(".step")].find((n) => ev.call_id && n.dataset.callId === ev.call_id);
      if (step) warnStep(step, ev.why);
      flushAssistantBlock(s);
      feedAppend(s, el("div", "feed-info", pageText(ev.text)));
      break;
    }
    case "earlier": {
      flushAssistantBlock(s);
      s.steps = null;
      feedAppend(s, el("div", "feed-info", t("coder.kept.from")));
      break;
    }
    case "kept_end": {
      flushAssistantBlock(s);
      endRuns(s);
      break;
    }
    case "replay_done": {
      flushAssistantBlock(s);
      s.replaying = false;
      showKeptAsks(s, ev.asks_kept || s.info.asks_kept);
      const [waiting] = pendingConfirms(s);
      if (!waiting) s.feedEl.scrollTop = s.feedEl.scrollHeight;
      else if (s.info.id === coder.activeId) revealConfirmCard(s, waiting.card);
      break;
    }
    case "final": {
      flushAssistantBlock(s);
      endRuns(s);
      if (!ev.kept) {
        s.busy = false;
        _applyPendingModel(s);
        s.info.turns = ev.turns;
        s.info.total_tokens = ev.total_tokens;
        if (s.info.id === coder.activeId) setCoderState("idle");
        renderSessionSelect();
      }
      // A run that ended without finishing says why when the reason was not
      // already shown as the model's reply (for example "[max_turns=5 reached]").
      if (!ev.ok) {
        const { body: reason, notes } = splitFinalNotes(withoutShownInfo(s, ev.text));
        if (reason && reason !== splitFinalNotes(s.lastAssistantText).body) {
          feedInfoOnce(s, reason);
        }
        // The line of the end names the files that changed while a check ran.
        const fresh = notes.filter((n) => !infoShown(s, n) && !/^\[While .* ran, files changed: /.test(n));
        const [folded, open] = notesApart(fresh, ev.tests);
        if (open.length) {
          feedInfoOnce(s, open.join(" · "));
          for (const n of open) s.shownInfo.add(n);
        }
        if (folded.length) {
          const record = el("div", "feed-info", t("coder.final.record"));
          foldCommand(record, folded.join("\n"));
          feedAppend(s, record);
        }
      }
      const line = finalLineEl(ev);
      feedAppend(s, line);
      if (s.asksGone) showKeptAsks(s, s.asksGone);
      s.asksGone = null;
      if (!ev.kept && !s.replaying && s.info.id === coder.activeId) announce(line.textContent);
      break;
    }
    case "asks_settled":
      if (!s.replaying) showKeptAsks(s, ev.names);
      break;
    case "keep_fixing": {
      showKeepFixing(s, ev);
      if (!ev.started) break;
      handleCoderEvent(s, { type: "user", keep_fixing: true, run_tests: ev.tests, run_all: ev.all,
                            text: t(ev.all ? "coder.final.runAll" : ev.tests ? "coder.final.runTests" : "coder.final.keepFixing") });
      s.busy = true;
      if (s.info.id === coder.activeId) setCoderState("working");
      renderSessionSelect();
      break;
    }
    case "error": {
      flushAssistantBlock(s);
      endRuns(s);
      if (!ev.kept) {
        s.busy = false;
        _applyPendingModel(s);
        if (s.info.id === coder.activeId) setCoderState("error");
      }
      feedAppend(s, el("div", "feed-final feed-error", t("coder.event.agentError") + pageText(ev.text)));
      if (!ev.kept) toast(t("coder.event.agentError") + ev.text, true);
      break;
    }
    case "closed": {
      flushAssistantBlock(s);
      endRuns(s);
      s.busy = false;
      stopInlineBrowserStream(s);
      s.closed = true;
      _sessionEndedElsewhere(s);
      break;
    }
  }
}

export async function streamSession(s, replay) {
  if (replay) s.streamReplay = true;
  const ctl = new AbortController();
  s.streamCtl = ctl;
  try {
    await _streamSessionLoop(s, ctl);
  } finally {
    if (s.streamCtl === ctl) s.streamCtl = null;
  }
}

/* Every event has a number (seq). A connection carries on after the newest one
 * shown; the server answers with "reset" and the whole history when it cannot.
 * A history that broke off before its end is asked for again from the start. */
async function _streamSessionLoop(s, ctl) {
  const live = () => coder.sessions.has(s.info.id) && !s.closed && s.streamCtl === ctl;
  while (live()) {
    try {
      if (s.replaying) {
        _resetSessionView(s);
        s.replaying = false;
        s.streamReplay = true;
      }
      const r = await fetch(
        `/api/coder/sessions/${s.info.id}/events?${s.streamReplay ? "replay=true" : "after=" + (s.lastSeq || 0)}`,
        { headers: authHeaders(), signal: ctl.signal });
      if (r.status === 404) {
        stopInlineBrowserStream(s);
        s.closed = true;
        _sessionEndedElsewhere(s);
        break;
      }
      if (!r.ok) throw new Error(r.statusText);
      s.replaying = s.streamReplay;
      s.streamReplay = false;
      await readSSE(r, (payload) => {
        let ev;
        try { ev = JSON.parse(payload); } catch { return; }
        if (!coder.sessions.has(s.info.id) || s.streamCtl !== ctl) return;
        if (ev.type === "reset") {
          _resetSessionView(s);
          s.replaying = true;
          return;
        }
        if (Number.isInteger(ev.seq)) {
          if (ev.seq <= s.lastSeq && ev.type !== "closed" && ev.type !== "replay_done") return;
          s.lastSeq = ev.seq;
        }
        handleCoderEvent(s, ev);
      });
    } catch {
      if (!live()) return;
      await new Promise((res) => setTimeout(res, 1500));
    }
  }
}

function _closeStream(s) {
  const ctl = s.streamCtl;
  s.streamCtl = null;
  if (ctl) ctl.abort();
}

function _resetSessionView(s) {
  stopInlineBrowserStream(s);
  s.feedEl.replaceChildren();
  s.liveBody = null;
  s.liveText = "";
  s.liveReasoning = "";
  s.pendingCards = [];
  s.steps = null;
  s.runs = [];
  s.follows = true;
  s.eventLog = [];
  s.shownInfo = new Set();
  s.lastAssistantText = "";
  s.confirmCards.clear();
  s.jobPortCards?.clear();
  s.scheduleCards?.clear();
  s.phaseKey = "";
  s.inlineBrowser = null;
  s.inlineBrowserAttempted = false;
}

// A hidden window hears at once while a session works or waits for an answer.
followWhenHidden(() => [...coder.sessions.values()].some((s) => !s.closed && (s.busy || s.confirmCards.size > 0)));

// The live picture of the coder's browser ends with the page that is left, and
// comes back when the Back button shows it again.
window.addEventListener("pagehide", () => {
  for (const s of coder.sessions.values()) stopInlineBrowserStream(s);
});
window.addEventListener("pageshow", (e) => {
  const s = activeSession();
  if (e.persisted && s) startInlineBrowserStream(s);
});

/* session lifecycle */

/** The setup form's first model option: the loaded model, or "none loaded". */
function _activeModelLabel() {
  return modelCache.active
    ? t("coder.setup.activeModelOption", { name: modelCache.active })
    : t("coder.setup.noActiveModelOption");
}

export function populateSetupModels() {
  const sel = $("setup-model");
  sel.innerHTML = "";
  const current = document.createElement("option");
  current.value = "";
  current.textContent = _activeModelLabel();
  sel.appendChild(current);
  for (const m of modelCache.models || []) {
    if (m.active) continue;
    const opt = document.createElement("option");
    opt.value = m.name;
    opt.textContent = modelOptionText(m);
    sel.appendChild(opt);
  }
  sel.onchange = () => warnOnModelPick(sel.value, null, sel);
}

// A resume (a "Past sessions here" row, or "Continue last session") for a cwd
// that already has a LIVE entry must never open a second one: each live
// session holds its own open events stream for as long as it exists, and a
// dormant row stays clickable after being resumed (the list is a snapshot,
// not live), so nothing stops a second, third, ... click from starting yet
// another one - each accumulating an open connection nothing ever tears
// down. Resuming twice is also two agents free to edit the same directory
// at once, which is its own hazard independent of the connection leak.
function _liveSessionForCwd(cwd) {
  for (const s of coder.sessions.values()) {
    if (s.info.cwd === cwd) return s;
  }
  return null;
}

// Whether the live session for a folder holds the SAME saved conversation the
// caller asked for. True when no id was asked for, and true when the live
// session reports no checkpoint id: unknown resolves toward joining, never
// toward offering to end a session.
function _sameCheckpoint(live, wantedId) {
  if (!wantedId) return true;
  const held = live.info.checkpoint_id;
  if (!held) return true;
  return held === wantedId;
}

// A folder runs one session at a time, so continuing a DIFFERENT saved
// conversation for a folder that already has one open means ending the open one
// first. Asks before doing both steps.
function _offerCheckpointSwap(live, opts) {
  if (live.busy) {
    toast(t("coder.session.busyCannotSwap"), true);
    return;
  }
  confirmDanger(
    t("coder.session.alreadyOpenTitle"),
    t("coder.session.alreadyOpenBody", { label: sessionLabel(live.info) }),
    t("coder.session.endAndContinue"),
    async () => {
      await closeCoderSession(live);
      startCoderSession(opts);
    });
}

// _liveSessionForCwd alone still races on a rapid double-click: the second
// click can run before the first POST has resolved and registerSession() has
// added the new entry, so it would see no live session yet and fire its own
// POST. This closes that window - a resume for a cwd already mid-request is
// refused outright rather than queued, so a second click is a no-op, not a
// second session started slightly later.
const _cwdResumeInFlight = new Set();

// True for a 409 whose detail is {status: "confirm_required"}: the model load
// the request needs is waiting for the user's go-ahead.
function _needsModelConfirm(r, data) {
  const d = data && data.detail;
  return r.status === 409 && !!d && typeof d === "object" && d.status === "confirm_required";
}

// Asks with the same dialog the sidebar model picker uses. Resolves to the
// fields a retry adds: {force: true} to go ahead, {keep_others: true} to load
// beside the other models (an "unload_choice" answer), {ram_ok: true} to load
// although the weights the CPU reads do not fit the free RAM (a "ram_short"
// answer; it does not let the switch unload other models), {} when the user
// chose to use the copy another localm instance already has loaded (the retry
// then loads nothing), or null to stop.
async function _confirmModelLoad(detail) {
  if (detail && detail.reason === "unload_choice") {
    const names = (Array.isArray(detail.unloaded) ? detail.unloaded : [])
      .map((n) => `'${n}'`).join(", ");
    const choice = await chooseAsync(t("models.switch.confirmTitle"), confirmLoadText(detail), [
      { key: "beside", label: t("models.switch.loadBeside") },
      { key: "unload", label: t("models.switch.unloadForThis", { names }), danger: true },
    ]);
    if (!choice) return null;
    return choice === "beside" ? { keep_others: true } : { force: true };
  }
  const unloadAsk = detail && detail.reason === "unload_ask";
  const ramShort = detail && detail.reason === "ram_short";
  if ((unloadAsk || ramShort) && detail.model && Array.isArray(detail.peers) && detail.peers.length) {
    const peer = await maybeRoutePeer(detail.model);
    if (peer.cancelled) return null;
    if (peer.routed) return {};
  }
  const ok = await confirmDangerAsync(
    t(unloadAsk ? "models.switch.unloadAskTitle" : "models.switch.confirmTitle"),
    confirmLoadText(detail),
    t(unloadAsk ? "models.switch.unloadAskLabel" : "models.switch.confirmLabel"));
  if (!ok) return null;
  return ramShort ? { ram_ok: true } : { force: true };
}

// Posts *body* with *post* through the model picker's confirm loop
// (confirmLoadLoop): while the server answers confirm_required, asks
// (_confirmModelLoad) and posts again with the answers added to *body*.
// Resolves to {r, data} of the last answer, or null when the user stopped; a
// reason answered twice throws the server's text.
async function _postConfirmingModelLoad(post, body) {
  const done = await confirmLoadLoop({
    post: async (answers) => {
      const r = await post({ ...body, ...answers });
      return { r, data: await r.json().catch(() => ({})) };
    },
    question: ({ r, data }) => (_needsModelConfirm(r, data) ? data.detail : null),
    ask: (detail) => _confirmModelLoad(detail),
    repeatError: (detail, { r, data }) => _detailText(data) || r.statusText,
  });
  return done ? done.resp : null;
}

// The server's error text, whether detail is a string, a {detail} object, or
// a validation list of {loc, msg} entries (each named by its field).
export function _detailText(data) {
  const d = data && data.detail;
  if (typeof d === "string") return d;
  if (Array.isArray(d)) {
    return d.map((item) => {
      if (!item || typeof item.msg !== "string") return "";
      const loc = Array.isArray(item.loc) ? item.loc.filter((p) => p !== "body") : [];
      return loc.length ? `${loc.join(".")}: ${item.msg}` : item.msg;
    }).filter(Boolean).join("; ");
  }
  return d && typeof d.detail === "string" ? d.detail : "";
}

export async function startCoderSession(opts = {}) {
  const resume = !!opts.resume;
  // A rail row names its OWN project, which is usually not the one in the form -
  // that is the whole point of listing other projects. Taking the form's value
  // there would start a session in the wrong folder while looking correct.
  if (opts.cwd) $("setup-cwd").value = opts.cwd;
  const cwd = $("setup-cwd").value.trim();
  if (!cwd) { toast(t("coder.setup.enterDirectory"), true); return; }
  if (resume) {
    const already = _liveSessionForCwd(cwd);
    if (already) {
      keepFolderAnswer(cwd);
      if (_sameCheckpoint(already, opts.checkpointId)) {
        const wantedModel = opts.model || $("setup-model").value.trim() || null;
        if (wantedModel && already.info.model && already.info.model !== wantedModel) {
          _applySessionModel(already, wantedModel, true).then((updated) => {
            if (!updated) return;
            const mb = $("coder-model");
            if (mb) { mb.textContent = updated.model || wantedModel; mb.style.display = ""; }
          }).catch((e) => {
            toast(t("coder.controls.modelSwitchFailed") + e.message, true);
          });
        }
        activateSession(already.info.id);
        toast(t("coder.session.alreadyOpenSwitched"));
        return;
      }
      _offerCheckpointSwap(already, opts);
      return;
    }
    if (_cwdResumeInFlight.has(cwd)) return;
    _cwdResumeInFlight.add(cwd);
  }
  const startBtn = $("setup-start");
  const startLabel = startBtn.textContent;
  startBtn.disabled = true;
  startBtn.textContent = t("coder.setup.starting");
  await keepFolderAnswer(cwd);
  try {
    const body = {
      cwd,
      auto_approve: $("setup-auto").checked,
      dry_run: $("setup-dry").checked,
      // Writes become a unified diff instead of landing on disk (the CLI's
      // --patch-mode); download it from the "patch" button in the session bar.
      patch_mode: $("setup-patch").checked,
      // Only meaningful WITH auto-approve, which is exactly what it carves an
      // exception out of - sent unconditionally anyway so the session reports
      // back what it was actually given rather than what we guessed it meant.
      interactive_confirm: $("setup-interactive-confirm").checked,
      // The CLI's --native-tools. The server reports back whether it could
      // actually be honoured - see info.notes below - rather than us guessing
      // here, so this stays a plain request.
      native_tools: $("setup-native-tools").checked,
      mode: $("setup-mode").value,
      resume,
      // WHICH past conversation, when the rail offered a specific one. Absent
      // for the plain "continue last session" button, which still means "the
      // most recent here".
      resume_checkpoint_id: opts.checkpointId || null,
      ...languageRequestFields(),
    };
    // Blank = the server's own default (sessions.py), matching temperature two
    // lines below - a hardcoded "|| 40" here duplicated that default instead
    // of leaving it the single source of truth (NEW-DEFAULT-VALUE-PLACEHOLDER).
    const maxTurns = $("setup-max-turns").value.trim();
    if (maxTurns !== "") body.max_turns = Number(maxTurns);
    const model = opts.model || $("setup-model").value;
    if (model) {
      body.model = model;
      startBtn.textContent = t("coder.setup.loadingModel", { model });
    }
    // The server knows its own active model, not that another LocaLM answers with
    // the one this tab chose.
    if (!model && isPeerSelected() && $("setup-backend").value === "local") {
      body.model = modelCache.active;
      body.pin = false;
    }
    const temp = $("setup-temperature").value.trim();
    if (temp !== "") body.temperature = Number(temp);
    // Blank = no seed at all (a fresh random one per run), which is NOT the same
    // as seed 0 - a real and reproducible value. Omit rather than coerce.
    const seed = $("setup-seed").value.trim();
    if (seed !== "") body.seed = Number(seed);
    // WHICH model server answers this session (the CLI's --online/--anthropic/
    // --url). Sent only when it is not the default, so an unchanged form posts
    // exactly the body it always did.
    const backend = $("setup-backend").value;
    if (backend && backend !== "local") {
      body.backend = backend;
      const burl = $("setup-backend-url").value.trim();
      if (burl) body.backend_url = burl;
      const bmodel = $("setup-backend-model").value.trim();
      if (bmodel) body.backend_model = bmodel;
      // Never stored, never put in localStorage, and cleared from the field
      // below once the session is created: this only has to survive the POST.
      const bkey = $("setup-backend-key").value;
      if (bkey) body.backend_api_key = bkey;
    }
    const scope = $("setup-scope").value.trim();
    if (scope) body.scope = scope;
    const system = $("setup-system").value.trim();
    if (system) body.custom_instructions = system;
    // The exit-code oracle (the CLI's --until / --verify / --no-verify). Blank
    // + auto_verify = the project's detected check; "skip verification" is the
    // --no-verify half, and it wins over a typed command the same way the CLI's
    // flag does.
    const verify = $("setup-verify").value.trim();
    if ($("setup-no-verify").checked) body.auto_verify = false;
    else if (verify) body.verify = verify;
    const verifyRetries = $("setup-verify-retries").value.trim();
    if (verifyRetries !== "") body.verify_max_retries = Number(verifyRetries);

    const post = (sent) => fetch("/api/coder/sessions", {
      method: "POST",
      headers: authHeaders(),
      body: JSON.stringify(sent),
    });
    // Loading the chosen model needs the user's go-ahead: ask, then re-post
    // with the answer. Declining leaves no session and no model change.
    const posted = await _postConfirmingModelLoad(post, body);
    if (!posted) return;
    const { r, data } = posted;
    // The server refuses a resume naming a checkpoint other than the one this
    // folder already has open. Reached when this tab holds the live session but
    // its rail is out of date: a stale tab, or a second window.
    if (r.status === 409 && resume && opts.checkpointId) {
      const live = _liveSessionForCwd(cwd);
      if (live) { _offerCheckpointSwap(live, opts); return; }
    }
    if (!r.ok) throw new Error(_detailText(data) || r.statusText);
    const info = data;
    // The key has done its one job. Drop it out of the DOM rather than leaving
    // it sitting in a field for the rest of the page's life, where a later
    // screenshot, a shared screen or a stray autofill can pick it up.
    $("setup-backend-key").value = "";
    forgetProviderModels();
    lsSetScoped("localm.coderCwd", cwd);
    // The server itself refuses a second concurrent session for a cwd that
    // already has one (defense in depth for the client-side check above - a
    // stale tab, a second window, or a race the check above did not close in
    // time): its id is one this tab may already have registered. Re-running
    // registerSession() on an id already in coder.sessions would open a
    // SECOND concurrent stream for the same session, the exact leak this is
    // meant to prevent - so only register when it is genuinely new here.
    if (!coder.sessions.has(info.id)) {
      // A resumed session replays its restored recap from the server; a fresh
      // one has no history to replay (CODER-2).
      registerSession(info, { replay: !!info.resumed });
    }
    activateSession(info.id);
    // An option the server could not honour is SAID, not silently swallowed -
    // otherwise a ticked box and an ignored one look identical. The server
    // decides; this only relays.
    // A note is information about a session that started: a plain toast, and
    // a line in the session's feed so it stays readable.
    const started = coder.sessions.get(info.id);
    for (const note of info.notes || []) {
      toast(note);
      if (started) feedAppend(started, el("div", "feed-info", pageText(note)));
    }
    if (started && !info.resumed) showKeptAsks(started, info.asks_kept);
    if (info.resumed) toast(t("coder.session.resumedToast"));
    else if (resume) toast(t("coder.session.noSavedResume"));
    refreshModels();
  } catch (e) {
    toast(t("coder.session.startFailed") + pageText(e.message), true);
  } finally {
    startBtn.disabled = false;
    startBtn.textContent = startLabel;
    if (resume) _cwdResumeInFlight.delete(cwd);
  }
}

/* Resume (CODER-2): a dynamically-created "Continue last session" button in the
 * setup panel, revealed when the chosen directory has a saved conversation. Built
 * in JS so it needs no index.html change. */
export let _coderContinueBtn = null;
export function coderContinueButton() {
  if (_coderContinueBtn) return _coderContinueBtn;
  const btn = el("button", "btn-secondary coder-continue", t("coder.session.continueLast"));
  btn.style.display = "none";
  btn.onclick = () => startCoderSession({ resume: true });
  const start = $("setup-start");
  if (start && start.parentNode) start.parentNode.insertBefore(btn, start.nextSibling);
  _coderContinueBtn = btn;
  return btn;
}

export async function refreshResumable() {
  const btn = coderContinueButton();
  const cwd = ($("setup-cwd")?.value || "").trim();
  showFolderAnswer(cwd);
  if (!cwd) { btn.style.display = "none"; return; }
  try {
    const r = await fetch("/api/coder/resumable?cwd=" + encodeURIComponent(cwd),
                          { headers: authHeaders() });
    const d = await r.json();
    if (r.ok && d.resumable) {
      const when = d.interrupted_at
        ? new Date(d.interrupted_at).toLocaleString() : t("coder.session.earlier");
      const labelKey = d.state === "finished" ? "coder.session.continueLastFinished"
        : d.state === "interrupted" ? "coder.session.continueLastInterrupted"
        : "coder.session.continueLastDetail";
      btn.textContent = tn(labelKey, Number(d.turns) || 0, { turns: d.turns, when });
      const alt = d.alternative;
      btn.title = alt ? t("coder.session.continueLastAlt", {
        kind: t("coder.session.kind." + alt.state), turns: alt.turns,
      }) : "";
      btn.style.display = "";
    } else {
      if (r.ok && d.unreadable) {
        toast(t("coder.session.foundButUnreadable"));
      }
      btn.style.display = "none";
    }
  } catch { btn.style.display = "none"; }
}

/** Register the coder sessions /api/coder/sessions lists and open the newest
 *  when none is active. *isCurrent* is checked after each read; once it returns
 *  false nothing is registered. */
export async function reattachSessions(isCurrent = () => true) {
  try {
    const r = await fetch("/api/coder/sessions", { headers: authHeaders() });
    if (!r.ok || !isCurrent()) return;
    const data = await r.json();
    if (!isCurrent()) return;
    for (const info of data.sessions) {
      if (!coder.sessions.has(info.id)) registerSession(info, { replay: true });
    }
    if (!coder.activeId && data.sessions.length) {
      activateSession(data.sessions[data.sessions.length - 1].id);
      toast(t("coder.session.reattached"));
    } else {
      // Sessions may exist without one being activated (e.g. the host did not
      // auto-open a session). Still surface them in the selector + bar so the
      // host sees the same session list the mobile view does, without having to
      // enter a session first (CODER-3).
      renderSessionSelect();
      if (coder.sessions.size > 0) $("coder-bar").classList.add("open");
    }
  } catch { /* server unreachable; startup poller will retry models anyway */ }
}

/* coder file attachments - extracted to text server-side (same in-memory
 * /api/chat/extract path as chat docs) and prepended to the task message,
 * so the agent sees the content without needing the file inside cwd. */

export function renderCoderAttachChips() {
  const box = $("coder-attach-chips");
  box.replaceChildren();
  coder.docs.forEach((doc, i) => {
    const chip = el("span", "chip");
    chip.appendChild(iconEl("file", "ic"));
    const trimmedPart = doc.truncated ? t("coder.attach.trimmedSuffix") : "";
    chip.appendChild(el("span", "", doc.name +
      t("coder.attach.sizeSuffix", { kb: (doc.chars / 1000).toFixed(1), trimmed: trimmedPart })));
    const rm = el("button", "", "×");
    rm.onclick = () => { coder.docs.splice(i, 1); renderCoderAttachChips(); };
    chip.appendChild(rm);
    box.appendChild(chip);
  });
}

const CODER_IMAGE_SUFFIX = /\.(png|jpe?g|gif|webp)$/i;
// The most text one attachment adds to a task; the server's own cap.
const CODER_ATTACH_MAX_CHARS = 200000;

export async function attachCoderDocument(file) {
  if ((file.type || "").startsWith("image/") || CODER_IMAGE_SUFFIX.test(file.name)) {
    throw new Error(t("coder.attach.noImages"));
  }
  const b64 = await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",", 2)[1] || "");
    reader.onerror = () => reject(new Error(t("coder.attach.readError")));
    reader.readAsDataURL(file);
  });
  const r = await fetch("/api/chat/extract", {
    method: "POST", headers: authHeaders(),
    body: JSON.stringify({ filename: file.name, content_b64: b64,
                           max_chars: CODER_ATTACH_MAX_CHARS }),
  });
  const data = await r.json();
  if (!r.ok) throw new Error(data.detail || r.statusText);
  coder.docs.push({ name: data.filename, text: data.text,
                    chars: data.chars, truncated: data.truncated });
  renderCoderAttachChips();
}

$("coder-attach").onclick = () => $("coder-file").click();
$("coder-file").addEventListener("change", (e) => {
  for (const file of e.target.files) {
    attachCoderDocument(file).catch((err) =>
      toast(`${file.name}: ${err.message}`, true));
  }
  e.target.value = "";
});

/** True, after a toast, when *s* is answered by this LocaLM's active model and
 *  there is none. False for a key that may not see which model is loaded. */
function _refuseWithoutActiveModel(s) {
  return (chat.allowed || mayDo("readModels")) && isLocalEngineSession(s.info) && !s.info.model
    && refuseWithoutModel({ waits: false });
}

export async function sendCoderTask() {
  const s = activeSession();
  const input = $("coder-input");
  const text = input.value.trim();
  if ((!text && coder.docs.length === 0) || !s) return;

  if (text.startsWith("/")) {
    input.value = "";
    autoGrow(input);
    handleSlashSubmit(text, (c, a) => execCoderCommand(c, a), input);
    return;
  }

  if (_refuseWithoutActiveModel(s)) return;

  // Attached file contents go first so the agent reads them before the task
  let payload = text || "Read the attached file(s).";
  if (coder.docs.length) {
    const blocks = coder.docs.map((d) =>
      `[Attached file: ${d.name}${d.truncated ? " (truncated)" : ""}]\n${d.text}`);
    payload = blocks.join("\n\n") + "\n\n" + payload;
  }

  try {
    const r = await fetch(`/api/coder/sessions/${s.info.id}/message`, {
      method: "POST",
      headers: authHeaders(),
      body: JSON.stringify({ text: payload, typed: text }),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || r.statusText);
    if (data.status === "queued") {
      // Mid-task steering: the agent reads it at the next turn boundary
      toast(t("coder.task.queuedToast"));
    } else {
      s.busy = true;
      s.phaseStartedAt = s.lastEventAt = Date.now();
      s.phaseKey = "";
      setCoderState("working");
      renderSessionSelect();
    }
    // The user message arrives back through the event stream (so replay
    // works after a page reload) - no client-side row here.
    input.value = "";
    autoGrow(input);
    coder.docs = [];
    renderCoderAttachChips();
  } catch (e) {
    toast(t("coder.task.sendFailed") + e.message, true);
  }
}

export async function endCoderSession() {
  await closeCoderSession(activeSession());
}

// End ONE named session. endCoderSession() always means the active one.
export async function closeCoderSession(s) {
  if (!s) return;
  s.ending = true;
  try {
    const r = await fetch(`/api/coder/sessions/${s.info.id}`, {
      method: "DELETE", headers: authHeaders() });
    const reason = (await r.json()).transcript_error;
    if (reason) toast(t("coder.session.transcriptNotWritten", { reason }), true);
  } catch { /* server may already be gone */ }
  dropCoderSession(s);
}

/** Remove *s* from this page (picker, rail, feed) without asking the server,
 *  and activate the most recent remaining session. */
export function dropCoderSession(s) {
  stopInlineBrowserStream(s);
  s.closed = true;
  _closeStream(s);
  _closeModalOf(s);
  s.feedEl.remove();
  if (!coder.sessions.has(s.info.id)) return;
  coder.sessions.delete(s.info.id);
  if (coder.activeId === s.info.id || !coder.sessions.has(coder.activeId)) {
    const remaining = [...coder.sessions.keys()];
    coder.activeId = remaining[remaining.length - 1] || null;
  }
  activateSession(coder.activeId);
}

/** Mark the shared modal's content as belonging to session *s*. The marker is
 *  a child of the modal body, so it survives a picker opened over the dialog
 *  and is gone as soon as any other dialog replaces it. */
function _bindModalToSession(body, s) {
  const mark = el("span", "");
  mark.hidden = true;
  mark.dataset.coderSession = s.info.id;
  _boundMarks.add(mark);
  body.appendChild(mark);
}
const _boundMarks = new Set();

/** Close the shared modal when it is a dialog opened for *s*: a dialog must
 *  never outlive its session and act on whichever one is active next. */
function _closeModalOf(s) {
  let shown = false;
  for (const m of [..._boundMarks]) {
    if (m.dataset.coderSession !== s.info.id) continue;
    // A dialog set aside under a picker is not on screen: marking it dead
    // keeps the picker from putting it back.
    m.dataset.dead = "1";
    _boundMarks.delete(m);
    if (m.isConnected && $("modal").style.display !== "none") shown = true;
  }
  if (shown) closeModal();
}

/** A session that ended somewhere else (another tab, the API, the server):
 *  said once, then removed from this page. */
function _sessionEndedElsewhere(s) {
  if (s.ending || !coder.sessions.has(s.info.id)) return;
  toast(t("coder.session.endedElsewhere", { label: sessionLabel(s.info) }));
  dropCoderSession(s);
}

/* coder bar buttons */

$("session-select").onchange = () => activateSession($("session-select").value);
$("session-new").onclick = () => {
  populateSetupModels();
  showCoderUI(false);
};
// R17: the open-sessions rail's "+" mirrors the bar's "+ new".
if ($("coder-new-session")) $("coder-new-session").onclick = () => $("session-new").click();
renderCoderSessionList();   // R17: show the empty-state rail on first load

const _railFlip = $("coder-rail-flip");
if (_railFlip) _railFlip.onclick = async () => {
  const view = $("view-coder");
  const next = view && view.dataset.rail === "left" ? "right" : "left";
  applyCoderRailSide(next);            // instant, so the click never feels lost
  try {
    const r = await fetch("/v1/config", {
      method: "PATCH", headers: authHeaders(),
      body: JSON.stringify({ coder_rail_side: next }),
    });
    if (!r.ok) throw new Error("save failed");
  } catch {
    // Put it back rather than leaving the screen disagreeing with what was
    // saved - a side that silently reverts on the next load is worse than one
    // that refuses now and says why.
    applyCoderRailSide(next === "left" ? "right" : "left");
    toast(t("coder.rail.saveSideFailed"), true);
  }
};
// Arrow wrapper: a bare `.onclick = startCoderSession` would pass the click
// Event as opts, making opts.resume truthy and always resuming (CODER-2).
/* Reveal only the fields the chosen model server actually needs, and state the
   consequence of the choice where it cannot be missed.

   The privacy line here is a CONVENIENCE, not the gate. The server refuses an
   off-machine model in privacy mode on its own (localm/remotegate.py), the same
   way memory and the coder reviewer already do. Telling the user before they
   press the button just saves them a round trip; it never decides anything. */
function syncCoderBackendFields() {
  const mode = $("setup-backend").value;
  const remote = mode === "openai" || mode === "anthropic";
  forgetProviderModels();
  if (remote) refreshOwnKeys();
  else renderOwnKey();
  const hint = $("setup-backend-hint");
  $("setup-backend-url-wrap").style.display = mode === "url" ? "" : "none";
  $("setup-backend-key-wrap").style.display = mode === "local" ? "none" : "";
  $("setup-backend-model-wrap").style.display = mode === "local" ? "none" : "";

  if (mode === "local") {
    hint.style.display = "none";
    hint.textContent = "";
    return;
  }
  let text;
  if (mode === "url") {
    // Deliberately does NOT try to classify the URL as local or remote. The
    // server already does that with the canonical classifier, and a second
    // one here would diverge exactly on the awkward input the first exists for.
    text = t("coder.backend.hint.url");
  } else {
    const who = mode === "openai" ? "OpenAI" : "Anthropic";
    text = t("coder.backend.hint.provider", { who });
  }
  // Grammar-constrained tool calls are a localm-server capability, so every
  // other option loses them. Said here rather than discovered later.
  text += t("coder.backend.hint.noGrammar");
  if ($("setup-mode").value === "privacy") {
    text += remote
      ? t("coder.backend.hint.privacyRemote")
      : t("coder.backend.hint.privacyUrl");
  }
  hint.textContent = text;
  hint.style.display = "";
}

$("setup-backend").addEventListener("change", () => {
  $("setup-backend-key").value = "";
  $("setup-backend-model").value = "";
  syncCoderBackendFields();
});

let _ownKeys = null;          // GET /api/coder/provider-keys

function renderOwnKey() {
  const name = $("setup-backend").value;
  const saved = _ownKeys && _ownKeys.holder && _ownKeys.providers
    && _ownKeys.providers[name];
  $("setup-own-key").style.display = saved ? "" : "none";
  const label = document.querySelector('label[for="setup-backend-key"]');
  label.textContent = t(saved ? "coder.setup.ownKey.label" : "coder.setup.backendKeyLabel");
  label.title = t(saved ? "coder.setup.ownKey.title" : "coder.setup.backendKeyTitle");
  if (!saved) return;
  const who = name === "openai" ? "OpenAI" : "Anthropic";
  $("setup-own-key-line").textContent = saved.own
    ? t("coder.setup.ownKey.saved", { who }) : "";
  $("setup-own-key-remove").style.display = saved.own ? "" : "none";
}

async function refreshOwnKeys() {
  let data = null;
  try {
    const r = await fetch("/api/coder/provider-keys", { headers: authHeaders() });
    if (r.ok) data = await r.json();
  } catch (e) {
    console.warn("saved keys not read", e);
  }
  _ownKeys = data;
  renderOwnKey();
}

async function putOwnKey(value) {
  const name = $("setup-backend").value;
  try {
    const r = await fetch(`/api/coder/provider-keys/${name}`, {
      method: "PUT", headers: authHeaders(), body: JSON.stringify({ api_key: value }),
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) { toast(_detailText(data) || r.statusText, true); return; }
    for (const warning of data.warnings || []) toast(warning, true);
    if (value) $("setup-backend-key").value = "";
  } catch (e) {
    toast(e.message, true);
    return;
  }
  forgetProviderModels();
  await refreshOwnKeys();
}

$("setup-own-key-save").onclick = () => {
  const value = $("setup-backend-key").value.trim();
  if (value) putOwnKey(value);
  else $("setup-backend-key").focus();
};
$("setup-own-key-remove").onclick = () => putOwnKey("");

/** Offer *server*'s models in *list*, once until forgotten; a problem goes to *note*. */
async function offerProviderModels(list, note, server, body) {
  if (list._asked) return;
  const asked = list._asked = {};
  let data = null;
  let ok = false;
  try {
    const r = await fetch(`/api/coder/providers/${server}/models`, {
      method: "POST", headers: authHeaders(), body: JSON.stringify(body),
    });
    data = await r.json();
    ok = r.ok;
  } catch (e) {
    console.warn("model list not read", e);
  }
  if (list._asked !== asked) return;
  if (!ok || data.problem) list._asked = null;
  list.replaceChildren(...((ok && data.models) || []).map((id) => {
    const option = document.createElement("option");
    option.value = id;
    return option;
  }));
  note.textContent = (ok ? data && data.problem : data && _detailText(data)) || "";
  note.style.display = note.textContent ? "" : "none";
}

function forgetProviderModels() {
  const list = $("setup-backend-models");
  list._asked = null;
  list.replaceChildren();
  $("setup-backend-models-note").style.display = "none";
}

$("setup-backend-model").addEventListener("focus", () => {
  const server = $("setup-backend").value;
  if (server === "local") return;
  const body = { mode: $("setup-mode").value };
  const key = $("setup-backend-key").value.trim();
  if (key) body.backend_api_key = key;
  if (server === "url") {
    body.backend_url = $("setup-backend-url").value.trim();
    if (!body.backend_url) return;
  }
  offerProviderModels($("setup-backend-models"), $("setup-backend-models-note"),
                      server, body);
});
$("setup-backend-key").addEventListener("input", forgetProviderModels);
$("setup-backend-url").addEventListener("input", forgetProviderModels);
// The persistence choice changes whether the backend choice is even allowed,
// so it has to re-run the hint too.
$("setup-mode").addEventListener("change", syncCoderBackendFields);

$("setup-start").onclick = () => startCoderSession();
// Probe for a resumable checkpoint as the directory changes (debounced).
export let _resumeProbeTimer = null;
$("setup-cwd").addEventListener("input", () => {
  clearTimeout(_resumeProbeTimer);
  _resumeProbeTimer = setTimeout(() => {
    refreshResumable(); refreshDormant(); refreshLanguages();
  }, 350);
});
initCoderLanguages();
$("setup-cancel").onclick = () => {
  // Return to the session we left (or any remaining one) without starting
  const id = coder.sessions.has(coder.lastActiveId)
    ? coder.lastActiveId
    : [...coder.sessions.keys()].pop();
  if (id) activateSession(id);
};

/* ---- directory picker (browse… on the setup form) ----
   pickDirectory / pickFile / pickPath now live in app/picker.js; the coder setup
   form imports pickDirectory from there. */

$("setup-browse").onclick = async () => {
  const dir = await pickDirectory(t("coder.setup.pickDirectoryTitle"),
                                  $("setup-cwd").value.trim());
  if (dir) {
    $("setup-cwd").value = dir;
    // Gate on privacy like the other coderCwd write (REC-CODER-CWD-LEAK): do not
    // persist the absolute project path to localStorage in privacy mode.
    lsSetScoped("localm.coderCwd", dir);
    refreshResumable();   // setting .value does not fire 'input' (CODER-2)
    refreshDormant();
    refreshLanguages();
  }
};
$("coder-send").onclick = sendCoderTask;
$("coder-input").addEventListener("keydown", (e) => composerEnterToSend(e, sendCoderTask));
$("coder-input").addEventListener("input", (e) => autoGrow(e.target));

/** POST to one of the active session's action routes. Returns
 *  ``{ s, r, data }``, or null (after a toast) when there is no session or
 *  the server could not be reached. */
async function _sessionAction(action) {
  const s = activeSession();
  if (!s) return null;
  try {
    const r = await fetch(`/api/coder/sessions/${s.info.id}/${action}`, {
      method: "POST", headers: authHeaders() });
    const data = await r.json().catch(() => ({}));
    return { s, r, data };
  } catch (e) {
    toast(t("coder.session.requestFailed") + e.message, true);
    return null;
  }
}

$("coder-stop").onclick = async () => {
  const res = await _sessionAction("stop");
  if (!res) return;
  if (res.r.ok) toast(t("coder.session.stopRequested"));
  else toast(_detailText(res.data) || res.r.statusText, true);
};
$("coder-end").onclick = endCoderSession;

$("coder-undo").onclick = async () => {
  const res = await _sessionAction("undo");
  if (!res) return;
  const { s, r, data } = res;
  if (r.ok) {
    toast(data.summary);
  } else if (r.status === 409) {
    toast(t(s.busy ? "coder.undo.busy" : "coder.undo.nothing"), true);
  } else {
    toast(_detailText(data) || r.statusText, true);
  }
};

$("coder-compact").onclick = async () => {
  const res = await _sessionAction("compact");
  if (!res) return;
  const { s, r, data } = res;
  if (r.ok) {
    toast(t("coder.compact.done"));
    feedAppend(s, el("div", "feed-info", t("coder.compact.feedNote")));
  } else if (r.status === 409) {
    toast(t(s.busy ? "coder.compact.busy" : "coder.compact.nothing"), true);
  } else {
    toast(_detailText(data) || r.statusText, true);
  }
};

// Redraws the active session's state pill, usage line, remote badge, and
// both session listings for the new language.
function repaintCoderI18n() {
  renderSessionSelect();
  const activeOption = $("setup-model")?.options[0];
  if (activeOption && activeOption.value === "") {
    activeOption.textContent = _activeModelLabel();
  }
  const node = $("coder-state");
  setCoderState(node.dataset.stateKey || "");
  const s = activeSession();
  if (!s) return;
  $("coder-usage").textContent = s.info.total_tokens
    ? t("coder.usage.tokTurn", { tokens: s.info.total_tokens, turn: s.info.turns }) : "";
  const bi = s.info.backend_info;
  if (bi && bi.leaves_machine) {
    let where = bi.target;
    try { where = new URL(bi.target).host || bi.target; } catch { /* keep raw */ }
    const remote = $("coder-remote");
    remote.textContent = t("coder.remote.badge", { host: where });
    remote.title = t("coder.remote.tooltip", { target: bi.target });
  }
}
document.addEventListener("localm:language", repaintCoderI18n);

/** Audit-entry modal shared by the live-session log and past-session history.
 *  A filter box narrows entries by substring (type, turn, or payload). */
export function showAuditModal(title, data) {
  openModal(title, (body) => {
    body.appendChild(el("div", "sub", data.path));
    const filter = document.createElement("input");
    filter.type = "text";
    filter.placeholder = t("coder.log.filterPlaceholder");
    filter.className = "log-filter";
    filter.spellcheck = false;
    body.appendChild(filter);
    const rows = [];
    for (const entry of data.entries) {
      const row = el("div", "log-entry");
      const ts = new Date(entry.t).toLocaleTimeString();
      const label = `${ts} #${entry.turn} ${entry.type}`;
      const payload = JSON.stringify(entry.data);
      row.appendChild(el("span", "t", label));
      row.appendChild(document.createTextNode(payload));
      body.appendChild(row);
      rows.push({ row, text: (label + " " + payload).toLowerCase() });
    }
    filter.addEventListener("input", () => {
      const q = filter.value.trim().toLowerCase();
      for (const r of rows) {
        r.row.style.display = !q || r.text.includes(q) ? "" : "none";
      }
    });
    if (!data.entries.length) {
      body.appendChild(emptyState("clock", t("coder.log.emptyTitle"),
        t("coder.log.emptyHint")));
    }
  });
}

/** Files the agent changed this session, with per-file and full-session diffs. */
export async function openFilesModal() {
  const s = activeSession();
  if (!s) return;
  let data;
  try {
    const r = await fetch(`/api/coder/sessions/${s.info.id}/files`,
                          { headers: authHeaders() });
    data = await r.json();
    if (!r.ok) throw new Error(data.detail || r.statusText);
  } catch (e) {
    toast(t("coder.files.loadFailed") + e.message, true);
    return;
  }
  openModal(t("coder.files.modalTitle", { label: sessionLabel(s.info) }), (body) => {
    if (!data.files.length) {
      body.appendChild(emptyState("file", t("coder.files.emptyTitle"),
        t("coder.files.emptyHint")));
      return;
    }
    const diffBox = el("div", "files-diff");
    const showDiff = async (path) => {
      diffBox.replaceChildren(el("div", "sub", t("coder.files.loadingDiff")));
      try {
        const r = await fetch(
          `/api/coder/sessions/${s.info.id}/files/diff?path=` +
          encodeURIComponent(path || ""), { headers: authHeaders() });
        const d = await r.json();
        if (!r.ok) throw new Error(d.detail || r.statusText);
        diffBox.replaceChildren(
          d.diff ? renderDiff(d.diff) : el("div", "sub", t("coder.files.noDifference")));
      } catch (e) {
        diffBox.replaceChildren(el("div", "sub", t("coder.files.diffFailed") + e.message));
      }
    };
    for (const f of data.files) {
      const row = el("div", "log-entry clickable");
      row.appendChild(el("span", "t", t(f.created ? "coder.files.tagNew" : "coder.files.tagEdit")));
      row.appendChild(document.createTextNode(
        `${f.path}` + tn("coder.files.writeCount", f.writes)
        + (f.exists ? "" : t("coder.files.deletedSince"))));
      row.onclick = () => showDiff(f.path);
      // Download the file itself (pull coder output onto this device / phone).
      // Only for files that still exist on disk.
      if (f.exists) {
        const dl = el("button", "btn-secondary file-dl", t("coder.files.downloadBtn"));
        dl.title = t("coder.files.downloadTitle");
        dl.onclick = (ev) => { ev.stopPropagation(); downloadCoderFile(s, f.path); };
        row.appendChild(dl);
      }
      body.appendChild(row);
    }
    const all = el("button", "btn-secondary", t("coder.files.fullDiff"));
    all.onclick = () => showDiff("");
    body.appendChild(all);
    body.appendChild(diffBox);
  });
}

/** Download one coder-created/changed file to this device (a phone, say). Fetched
 *  with auth so it works behind a key; saved via a blob so the OS "save file"
 *  flow runs. The server confines the download to tracked, in-root files. */
export async function downloadCoderFile(s, path) {
  try {
    const r = await fetch(
      `/api/coder/sessions/${s.info.id}/files/download?path=` +
      encodeURIComponent(path), { headers: authHeaders() });
    if (!r.ok) {
      const e = await r.json().catch(() => ({}));
      throw new Error(e.detail || r.statusText);
    }
    const blob = await r.blob();
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = path.split(/[\\/]/).pop() || "file";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(a.href);
  } catch (e) {
    toast(t("coder.files.downloadFailed") + e.message, true);
  }
}

/** Markdown for a coder event log. A tool_result carrying a call id is listed
 *  under the tool_call with the same id, whatever order the events arrived in. */
export function coderLogToMarkdown(log, header) {
  const lines = [header, ""];
  const resultsById = new Map();
  const calledIds = new Set();
  for (const ev of log) {
    if (ev.type === "tool_result" && ev.call_id) resultsById.set(ev.call_id, ev);
    if (ev.type === "tool_call" && ev.call_id) calledIds.add(ev.call_id);
  }
  const resultLine = ev => `  - ${ev.ok ? t("coder.export.ok") : t("coder.export.failed")}` +
    (ev.summary ? `: ${ev.summary}` : "") + (ev.unasked ? ` (${t("coder.step.unasked")})` : "");
  for (const ev of log) {
    if (ev.type === "user") {
      lines.push(`**${t("coder.export.you")}${ev.queued ? t("coder.export.queuedSuffix") : ""}**: ${ev.text}`, "");
    } else if (ev.type === "tool_call") {
      lines.push(`- \`${ev.tool}\` ` +
        JSON.stringify(slimArgs(ev.args)).slice(0, 200));
      const paired = ev.call_id && resultsById.get(ev.call_id);
      if (paired) lines.push(resultLine(paired));
    } else if (ev.type === "tool_result") {
      if (!ev.call_id || !calledIds.has(ev.call_id)) lines.push(resultLine(ev));
    } else if (ev.type === "assistant_text") {
      if ((ev.text || "").trim()) lines.push("", ev.text.trim(), "");
    } else if (ev.type === "info") {
      lines.push(`> ${infoText(ev)}`, "");
    } else if (ev.type === "estimate") {
      lines.push("", `${t("coder.export.estimateLabel")}${ev.task || ""}`, "",
        ev.text || "", "");
    } else if (ev.type === "final") {
      lines.push("", `${t("coder.export.agentLabel")}${ev.text}`, "");
    }
  }
  return lines.join("\n");
}

/** Save the active session's feed as markdown through saveTextFile (explicit
 *  user action - works in privacy mode too, same contract as chat /export). */
export function exportCoderSession() {
  const s = activeSession();
  const log = s?.eventLog || [];
  if (!log.length) { toast(t("coder.export.nothingYet"), true); return; }
  const text = coderLogToMarkdown(log, t("coder.export.mdHeader", { label: sessionLabel(s.info) }));
  return saveTextFile(`coder-session-${s.info.id}.md`, text, "text/markdown");
}

/** The last finished task as JSON: the web form of the CLI's
 *  `--output-format json`. Fetched from the server rather than rebuilt from the
 *  client's event log, so a tab that joined late (or reconnected mid-task, and
 *  therefore never saw the final event) still gets the real result instead of
 *  an empty object that looks like a task which produced nothing. */
export async function exportCoderResultJson() {
  const s = activeSession();
  if (!s) { toast(t("coder.session.none"), true); return; }
  try {
    const r = await fetch(`/api/coder/sessions/${s.info.id}/result`,
                          { headers: authHeaders() });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || r.statusText);
    await saveTextFile(`coder-result-${s.info.id}.json`, JSON.stringify(data, null, 2),
                       "application/json");
  } catch (e) {
    toast(t("coder.export.resultFailed") + e.message, true);
  }
}

/** Save the patch a patch-mode session captured instead of writing - the web
 *  form of `--patch-mode FILE` - through saveTextFile: in a folder picked in the
 *  app with host filesystem access, otherwise as a download on this device.
 *  Reading it server-side does not consume it, so this can be pressed as often
 *  as you like. */
export async function downloadCoderPatch() {
  const s = activeSession();
  if (!s) { toast(t("coder.session.none"), true); return; }
  try {
    const r = await fetch(`/api/coder/sessions/${s.info.id}/patch/download`,
                          { headers: authHeaders() });
    if (!r.ok) {
      const e = await r.json().catch(() => ({}));
      throw new Error(e.detail || r.statusText);
    }
    await saveTextFile(`coder-session-${s.info.id}.patch`, await r.text(), "text/x-diff");
  } catch (e) {
    toast(t("coder.export.patchFailed") + e.message, true);
  }
}

/** The episodic-memory lessons stored for the project in the setup form - the
 *  web form of `localcoder --episodes`. Read-only: forgetting and restoring a
 *  lesson stay CLI flags with their own destructive semantics. The id is shown
 *  because it is what `--forget-episode` / `--restore-episode` address. */
/** POST/DELETE helper for the episode write routes. Every one of them is
 *  owner-only and state-changing, so they are unsafe methods carrying the cwd in
 *  the body rather than a URL a user could be walked into following. */
async function episodeOp(method, path, cwd, more = {}) {
  const r = await fetch(path, {
    method,
    headers: authHeaders(),
    body: JSON.stringify({ cwd, ...more }),
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || r.statusText);
  return data;
}

/** Manage the episodic-memory lessons stored for the project in the setup form:
 *  the web form of `localcoder --episodes` and its write siblings
 *  (`--episodes-archive`, `--forget-episode`, `--restore-episode`,
 *  `--forget-episodes`, `--consolidate-episodes`).
 *
 *  Ids are shown because they are what the CLI flags address, so what you read
 *  here stays actionable from a terminal. */
export async function openEpisodesModal(view = "live") {
  const cwd = ($("setup-cwd")?.value || "").trim();
  if (!cwd) { toast(t("coder.episodes.enterDirectoryFirst"), true); return; }
  const url = view === "archive"
    ? "/api/coder/episodes/archive?cwd=" : "/api/coder/episodes?cwd=";
  try {
    const r = await fetch(url + encodeURIComponent(cwd), { headers: authHeaders() });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || r.statusText);
    const rows = (view === "archive" ? data.archived : data.episodes) || [];
    openModal(t(view === "archive" ? "coder.episodes.droppedTitle" : "coder.episodes.storedTitle"), (body) => {
      if (data.authorized === false) {
        body.appendChild(el("div", "sub", t("coder.episodes.ownerOnly")));
        return;
      }
      const tabs = el("div", "actions");
      const liveBtn = el("button", "btn-secondary", t("coder.episodes.storedTab"));
      liveBtn.onclick = () => openEpisodesModal("live");
      const arcBtn = el("button", "btn-secondary", t("coder.episodes.droppedTab"));
      arcBtn.onclick = () => openEpisodesModal("archive");
      (view === "archive" ? arcBtn : liveBtn).classList.add("active");
      tabs.appendChild(liveBtn);
      tabs.appendChild(arcBtn);
      body.appendChild(tabs);

      if (!rows.length) {
        body.appendChild(view === "archive"
          ? emptyState("book", t("coder.episodes.emptyDroppedTitle"), t("coder.episodes.emptyDroppedHint"))
          : emptyState("book", t("coder.episodes.emptyStoredTitle"), t("coder.episodes.emptyStoredHint")));
      } else {
        body.appendChild(el("p", "sub",
          tn("coder.episodes.countForProject", rows.length, { cwd: data.cwd })));
        for (const ep of rows) {
          const card = el("div", "card");
          card.appendChild(el("div", "row",
            `${ep.lesson || ep.summary || ep.task || t("coder.episodes.noLessonText")}`));
          const meta = view === "archive"
            ? `${ep.id} ${t("coder.episodes.droppedReason", { reason: ep.reason || "?" })}`
            : `${ep.id} · ${ep.outcome} · ${tn("coder.episodes.turnsCount", ep.turns)}`
              + (ep.merged ? t("coder.episodes.mergedInto", { merged: ep.merged }) : "");
          card.appendChild(el("div", "sub", meta));
          const act = el("div", "actions");
          if (view === "archive") {
            const b = el("button", "btn-secondary", t("coder.episodes.restoreBtn"));
            b.onclick = async () => {
              try {
                const out = await episodeOp(
                  "POST", `/api/coder/episodes/${encodeURIComponent(ep.id)}/restore`, cwd);
                // The caveats are surfaced, not swallowed: both describe a
                // restore that SUCCEEDED and is still not what you pictured.
                for (const n of out.notes || []) toast(n, true);
                if (!(out.notes || []).length) toast(t("coder.episodes.restored"));
                openEpisodesModal("archive");
              } catch (e) { toast(t("coder.episodes.restoreFailed") + e.message, true); }
            };
            act.appendChild(b);
          } else {
            const b = el("button", "btn-secondary", t("coder.episodes.forgetBtn"));
            b.title = t("coder.episodes.forgetTitle");
            b.onclick = async () => {
              try {
                const out = await episodeOp(
                  "POST", `/api/coder/episodes/${encodeURIComponent(ep.id)}/forget`, cwd);
                if (out.warning) toast(out.warning, true);
                else toast(t("coder.episodes.forgotten"));
                openEpisodesModal("live");
              } catch (e) { toast(t("coder.episodes.forgetFailed") + e.message, true); }
            };
            act.appendChild(b);
          }
          card.appendChild(act);
          body.appendChild(card);
        }
      }

      const foot = el("div", "actions");
      const cons = el("button", "btn-secondary", t("coder.episodes.consolidateBtn"));
      cons.title = t("coder.episodes.consolidateTitle");
      cons.onclick = async () => {
        if (refuseWithoutModel({ waits: false })) return;
        cons.disabled = true;
        try {
          const rep = await episodeOp("POST", "/api/coder/episodes/consolidate", cwd,
            isPeerSelected() ? { model: modelCache.active } : {});
          if (!rep.groups) toast(t("coder.episodes.nothingToConsolidate"));
          else {
            toast(t("coder.episodes.consolidated",
              { groups: rep.groups, replaced: rep.replaced, merged: rep.merged, archived: rep.archived }));
            // A group the model returned nothing usable for is COUNTED, not
            // hidden - it was left untouched rather than dropped.
            const unanswered = rep.unanswered || 0;
            if (unanswered) {
              toast(t("coder.episodes.unanswered", { skipped: unanswered, reason: pageText(rep.reason) }), true);
            }
            if (rep.skipped > unanswered) {
              toast(t("coder.episodes.skipped", { skipped: rep.skipped - unanswered }), true);
            }
          }
          if (rep.warning) toast(rep.warning, true);
          openEpisodesModal("live");
        } catch (e) {
          toast(t("coder.episodes.consolidateFailed") + e.message, true);
        } finally { cons.disabled = false; }
      };
      foot.appendChild(cons);

      const wipe = el("button", "btn-secondary btn-danger", t("coder.episodes.eraseAllBtn"));
      wipe.title = t("coder.episodes.eraseAllTitle");
      wipe.onclick = () => confirmDanger(
        t("coder.episodes.eraseConfirmTitle"),
        t("coder.episodes.eraseConfirmBody"),
        t("coder.episodes.eraseConfirmBtn"),
        async () => {
          try {
            const out = await episodeOp("DELETE", "/api/coder/episodes", cwd);
            toast(t("coder.episodes.erased", { erased: out.erased, erasedArchived: out.erased_archived }));
            openEpisodesModal("live");
          } catch (e) { toast(t("coder.episodes.eraseFailed") + e.message, true); }
        });
      foot.appendChild(wipe);
      body.appendChild(foot);
    });
  } catch (e) {
    toast(t("coder.episodes.readFailed") + e.message, true);
  }
}

/** The project's tool hooks and MCP servers and whether they are trusted, with
 *  buttons to trust or stop trusting them: the web form of the REPL's `/hooks`,
 *  `/hooks trust` and `/hooks forget`. Trusting sends back the digest of what
 *  was shown, so a config that changed after it was shown is refused rather
 *  than trusted. */
export async function openHooksModal() {
  const cwd = ($("setup-cwd")?.value || "").trim();
  if (!cwd) { toast(t("coder.episodes.enterDirectoryFirst"), true); return; }
  try {
    const r = await fetch("/api/coder/hooks?cwd=" + encodeURIComponent(cwd), { headers: authHeaders() });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || r.statusText);
    const mcpTitle = (data.mcp_servers || []).length > 0;
    openModal(t(mcpTitle ? "coder.hooks.titleMcp" : "coder.hooks.title"), (body) => {
      if (data.authorized === false) {
        body.appendChild(el("div", "sub", t("coder.hooks.ownerOnly")));
        return;
      }
      for (const w of data.warnings || []) body.appendChild(el("p", "sub", w));
      if (!data.configured) {
        body.appendChild(emptyState("book", t("coder.hooks.emptyTitle"), t("coder.hooks.emptyHint")));
        return;
      }
      if (data.config_path) body.appendChild(el("p", "sub", t("coder.hooks.declaredIn", { path: data.config_path })));
      for (const h of data.hooks || []) {
        const card = el("div", "card");
        card.appendChild(el("div", "row", h.command ? `${h.label}: ${h.command}` : h.label));
        card.appendChild(el("div", "sub", h.error
          ? t("coder.hooks.invalid", { error: h.error })
          : t("coder.hooks.meta", { matcher: h.matcher, timeout: h.timeout })));
        body.appendChild(card);
      }
      const servers = data.mcp_servers || [];
      for (const m of servers) {
        const card = el("div", "card");
        card.appendChild(el("div", "row", m.line));
        if (m.trusted_calls) card.appendChild(el("div", "sub", t("coder.hooks.mcpTrustedCalls")));        body.appendChild(card);
      }
      const own = data.own || [], waiting = data.waiting || [], rest = data.rest !== false;
      const includes = data.includes || [];
      const untrusted = rest && !data.trusted;
      const addCards = (lines) => {
        for (const line of lines) {
          const card = el("div", "card");
          card.appendChild(el("div", "row", pageText(line)));
          body.appendChild(card);
        }
      };
      addCards([...(data.project || []), ...own, ...(untrusted ? waiting : [])]);
      for (const inc of includes) {
        const card = el("div", "card");
        card.appendChild(el("div", "row", t(inc.read ? "coder.hooks.includeRead" : "coder.hooks.includeNotRead",
          { share: inc.share })));
        body.appendChild(card);
      }
      const mcp = servers.length > 0;
      if (rest) {
        body.appendChild(el("p", "sub", data.trusted
          ? t(mcp ? "coder.hooks.trustedMcp" : "coder.hooks.trusted")
          : t(mcp ? "coder.hooks.untrustedMcp" : "coder.hooks.untrusted")));
      } else if (own.length) body.appendChild(el("p", "sub", t("coder.hooks.trustedToastMcp")));
      if (waiting.length && !untrusted) {
        body.appendChild(el("p", "sub", t("coder.hooks.waiting")));
        addCards(waiting);
      }
      const foot = el("div", "actions");
      if (waiting.length || untrusted) {
        if (untrusted) body.appendChild(el("p", "sub", t(mcp ? "coder.hooks.trustWarningMcp" : "coder.hooks.trustWarning")));
        const trust = el("button", "btn-primary", t(mcp || waiting.length ? "coder.hooks.trustBtnMcp" : "coder.hooks.trustBtn"));
        trust.onclick = async () => {
          trust.disabled = true;
          try {
            const tr = await fetch("/api/coder/hooks/trust", {
              method: "POST",
              headers: authHeaders(),
              body: JSON.stringify({ cwd, digest: data.digest }),
            });
            const out = await tr.json().catch(() => ({}));
            if (!tr.ok) throw new Error(out.detail || tr.statusText);
            toast(t(mcp || waiting.length ? "coder.hooks.trustedToastMcp" : "coder.hooks.trustedToast"));
            openHooksModal();
          } catch (e) {
            toast(t("coder.hooks.trustFailed") + e.message, true);
            trust.disabled = false;
          }
        };
        foot.appendChild(trust);
      }
      const trusts = (rest && data.trusted) || own.length > 0;
      if (trusts || includes.length) {
        const forget = el("button", "btn-secondary", t(trusts ? "coder.hooks.forgetBtn" : "coder.hooks.askAgain"));
        forget.onclick = async () => {
          forget.disabled = true;
          try {
            await episodeOp("POST", "/api/coder/hooks/forget", cwd);
            toast(t(!trusts ? "coder.hooks.askedAgain"
              : mcp ? "coder.hooks.forgottenToastMcp" : "coder.hooks.forgottenToast"));
            openHooksModal();
          } catch (e) {
            toast(t("coder.hooks.forgetFailed") + e.message, true);
            forget.disabled = false;
          }
        };
        foot.appendChild(forget);
      }
      body.appendChild(foot);
    });
  } catch (e) {
    toast(t("coder.hooks.readFailed") + e.message, true);
  }
}

/** Plan the composer's task without running it (the CLI's `--estimate`): one
 *  turn, no tools, nothing written. The plan arrives on the event stream, so
 *  every open tab sees it; this only has to fire the request. */
export async function estimateCoderTask() {
  const s = activeSession();
  if (!s) { toast(t("coder.session.none"), true); return; }
  const text = $("coder-input").value.trim();
  if (!text) { toast(t("coder.estimate.needText"), true); return; }
  if (_refuseWithoutActiveModel(s)) return;
  const btn = $("coder-estimate");
  btn.disabled = true;
  try {
    const r = await fetch(`/api/coder/sessions/${s.info.id}/estimate`, {
      method: "POST",
      headers: authHeaders(),
      body: JSON.stringify({ text }),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || r.statusText);
    // The task stays in the composer: an estimate is a pre-flight, and the
    // usual next action is to send the very same text for real.
  } catch (e) {
    toast(t("coder.estimate.failed") + e.message, true);
  } finally {
    btn.disabled = false;
  }
}

/** Show on the composer's switches whether *s* is in plan mode and whether it runs
 *  nothing. Only the session on screen drives them. */
export function syncComposerSwitches(s = activeSession()) {
  if (!s || s.info.id !== coder.activeId) return;
  for (const [id, on] of [["coder-plan", s.info.plan_mode], ["coder-run-nothing", s.info.run_nothing]]) {
    $(id)?.classList.toggle("active", !!on);
    $(id)?.setAttribute("aria-pressed", on ? "true" : "false");
  }
}

/** Switch "run nothing" of the active session (the REPL's `/run-nothing`). */
export async function toggleCoderRunNothing() {
  const s = activeSession();
  if (!s) { toast(t("coder.session.none"), true); return; }
  const btn = $("coder-run-nothing");
  btn.disabled = true;
  try {
    const d = await postSessionSettings({ run_nothing: !s.info.run_nothing }, s);
    syncComposerSwitches(s);
    const still = d.run_nothing && d.commands_running;
    toast(t(d.run_nothing ? "coder.runNothing.on" : "coder.runNothing.off")
      + (still ? ". " + tn("coder.runNothing.still", still, { button: t("coder.bar.bgBtn") }) : ""));
  } catch (e) {
    toast(t("coder.runNothing.toggleFailed") + e.message, true);
  } finally {
    btn.disabled = false;
  }
}

/** Switch the active session's plan mode (the REPL's `/plan`). */
export async function toggleCoderPlanMode() {
  const s = activeSession();
  if (!s) { toast(t("coder.session.none"), true); return; }
  const btn = $("coder-plan");
  btn.disabled = true;
  try {
    const d = await postSessionSettings({ plan_mode: !s.info.plan_mode }, s);
    syncComposerSwitches(s);
    toast(t(d.plan_mode ? "coder.plan.on" : "coder.plan.off"));
  } catch (e) {
    toast(t("coder.plan.toggleFailed") + e.message, true);
  } finally {
    btn.disabled = false;
  }
}

$("coder-files").onclick = openFilesModal;
$("coder-plan").onclick = toggleCoderPlanMode;
$("coder-run-nothing").onclick = toggleCoderRunNothing;
$("coder-patch").onclick = downloadCoderPatch;
$("coder-estimate").onclick = estimateCoderTask;
$("setup-episodes").onclick = openEpisodesModal;
$("setup-hooks").onclick = openHooksModal;
$("coder-export").onclick = () => openModal(t("coder.export.modalTitle"), (body) => {
  body.appendChild(el("p", "sub", t("coder.export.modalHint")));
  const row = el("div", "actions");
  const md = el("button", "btn-secondary", t("coder.export.markdownBtn"));
  md.onclick = () => { $("modal").style.display = "none"; exportCoderSession(); };
  const js = el("button", "btn-secondary", t("coder.export.jsonBtn"));
  js.onclick = () => { $("modal").style.display = "none"; exportCoderResultJson(); };
  row.appendChild(md);
  row.appendChild(js);
  body.appendChild(row);
});

$("coder-log").onclick = async () => {
  const s = activeSession();
  if (!s) return;
  let r, data;
  try {
    r = await fetch(`/api/coder/sessions/${s.info.id}/log`, { headers: authHeaders() });
    data = await r.json().catch(() => ({}));
  } catch (e) {
    toast(t("coder.session.requestFailed") + e.message, true);
    return;
  }
  if (r.status === 404 && s.info.mode) {
    toast(t(s.info.mode === "privacy" ? "coder.log.privacyMode" : "coder.log.missing"), true);
    return;
  }
  if (!r.ok) { toast(_detailText(data) || t("coder.log.noLogAvailable"), true); return; }
  showAuditModal(t("coder.log.modalTitle", { label: sessionLabel(s.info) }), data);
};

/** Past coder sessions: audit logs left behind by log/full-mode sessions,
 *  including ones from before a server restart. */
export async function openSessionHistory() {
  let data = null;
  try {
    const r = await fetch("/api/coder/history", { headers: authHeaders() });
    if (r.ok) data = await r.json();
  } catch { /* handled below */ }
  if (!data) { toast(t("coder.history.loadFailed"), true); return; }
  openModal(t("coder.history.modalTitle"), (body) => {
    if (data.authorized === false) {
      body.appendChild(el("div", "sub", t("coder.history.ownerOnly")));
      return;
    }
    if (!data.enabled) {
      body.appendChild(el("div", "sub", t("coder.history.privacyDefaultNote")));
    }
    if (!data.logs.length) {
      body.appendChild(emptyState("book", t("coder.history.emptyTitle"),
        t("coder.history.emptyHint")));
      return;
    }
    for (const item of data.logs) {
      const row = el("div", "log-entry clickable");
      const when = new Date(item.mtime * 1000).toLocaleString();
      const kb = (item.size_bytes / 1024).toFixed(1);
      row.appendChild(el("span", "t", when));
      row.appendChild(document.createTextNode(t("coder.history.sizeKb", { name: item.name, kb })));
      row.onclick = async () => {
        try {
          const r = await fetch(
            "/api/coder/history/" + encodeURIComponent(item.name),
            { headers: authHeaders() });
          const entries = await r.json();
          if (!r.ok) throw new Error(entries.detail || r.statusText);
          showAuditModal(t("coder.history.sessionModalTitle", { name: item.name }), entries);
        } catch (e) {
          toast(t("coder.history.openFailed") + e.message, true);
        }
      };
      body.appendChild(row);
    }
  });
}

$("coder-history").onclick = openSessionHistory;
$("setup-history").onclick = openSessionHistory;

/* ================================================================ */
/*  Live session controls - the REPL's /approve /scope /verify /cd,   */
/*  /memory /remember /forget, /bg, and /sessions + /resume <id>.     */
/*  None of these had a web form: the workaround on record (start     */
/*  over with resume) needs a checkpoint, and privacy mode - the      */
/*  DEFAULT on both surfaces - never writes one.                      */
/* ================================================================ */

/** POST a live settings change and refresh the cached session info.
 *  Only the keys PRESENT in *body* are touched server-side, so a caller
 *  changing one control cannot silently restate (and clobber) the others. */
export async function postSessionSettings(body, s = activeSession()) {
  if (!s) throw new Error(t("coder.session.none"));
  const r = await fetch(`/api/coder/sessions/${s.info.id}/settings`, {
    method: "POST", headers: authHeaders(), body: JSON.stringify(body),
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || r.statusText);
  s.info = data;                    // the EFFECTIVE state, not what we asked for
  return data;
}

/** POST a model switch for a session and return the updated session info, or
 *  null when loading the model needed confirmation and the user declined.
 *  *pin* false makes *model* the session's preferred model, not its pin. */
export async function postSessionModel(sessionId, model, pin = true) {
  const post = (body) => fetch(`/api/coder/sessions/${sessionId}/model`, {
    method: "POST", headers: authHeaders(), body: JSON.stringify(body),
  });
  const posted = await _postConfirmingModelLoad(post, { model, pin });
  if (!posted) return null;
  const { r, data } = posted;
  if (!r.ok) throw new Error(_detailText(data) || r.statusText);
  return data;
}

/** True when the session runs on the shared localm engine (no backend_info, or
 *  backend "local"); any other backend keeps its own model namespace. */
export function isLocalEngineSession(info) {
  return !info || !info.backend_info || info.backend_info.backend === "local";
}

/** POST a model switch for *s* and store the effective info. Refreshes the
 *  model sidebar when the session is on the shared engine. Returns the updated
 *  info, or null when the user declined a load confirmation. */
async function _applySessionModel(s, model, pin) {
  const updated = await postSessionModel(s.info.id, model, pin);
  if (!updated) return null;
  s.info = updated;
  if (isLocalEngineSession(updated)) refreshModels();
  return updated;
}

function _renderModelBar(updated, model) {
  const modelBtn = $("coder-model");
  if (modelBtn) {
    modelBtn.textContent = updated.model || model;
    modelBtn.style.display = updated.model ? "" : "none";
  }
  const bi = updated.backend_info;
  const remote = $("coder-remote");
  if (remote) {
    if (bi && bi.leaves_machine) {
      let where = bi.target;
      try { where = new URL(bi.target).host || bi.target; } catch { /* keep raw */ }
      remote.textContent = t("coder.remote.badge", { host: where });
      remote.title = t("coder.remote.tooltip", { target: bi.target });
      remote.style.display = "";
    } else {
      remote.style.display = "none";
    }
  }
}

/** Switch the active session's model, updating bar and indicators. *pin*
 *  false makes it the session's preferred model rather than its pin. */
export async function switchActiveSessionModel(model, pin = true) {
  return switchSessionModel(activeSession(), model, pin);
}

/** Switch *s*'s model (the session a dialog was opened for, which is not
 *  necessarily the active one by the time the button is pressed). */
export async function switchSessionModel(s, model, pin = true) {
  if (!s) { toast(t("coder.session.none"), true); return; }
  if (s.busy) {
    toast(t("coder.controls.busyError"), true);
    return;
  }
  try {
    const updated = await _applySessionModel(s, model, pin);
    if (!updated) return;
    if (pin) s.pendingModel = null;
    if (s.info.id === coder.activeId) _renderModelBar(updated, model);
    toast(t("coder.controls.modelSwitched", { model: updated.model || model }));
  } catch (e) {
    toast(t("coder.controls.modelSwitchFailed") + e.message, true);
  }
}

const _PENDING_MODEL_RETRIES = 5;
const _PENDING_MODEL_RETRY_MS = 300;

/** Follow the sidebar model on a local, unpinned session: now when idle, or
 *  once its running task ends. */
function _followSidebarModel(s, model, attempt = 0) {
  if (s.closed || !isLocalEngineSession(s.info) || s.info.model_pinned) {
    s.pendingModel = null;
    return Promise.resolve();
  }
  if (modelCache.active && modelCache.active !== model) {
    s.pendingModel = null;
    return Promise.resolve();
  }
  if (s.info.model === model) {
    s.pendingModel = null;
    return Promise.resolve();
  }
  if (s.busy) {
    s.pendingModel = model;
    return Promise.resolve();
  }
  s.pendingModel = null;
  return _applySessionModel(s, model, false).then((updated) => {
    if (updated && s.info.id === coder.activeId) _renderModelBar(updated, model);
  }).catch((e) => {
    if (/busy/i.test(e.message) && attempt < _PENDING_MODEL_RETRIES) {
      return new Promise((r) => setTimeout(r, _PENDING_MODEL_RETRY_MS))
        .then(() => _followSidebarModel(s, model, attempt + 1));
    }
    toast(t("coder.controls.modelSwitchFailed") + e.message, true);
  });
}

function _applyPendingModel(s) {
  if (s.pendingModel) _followSidebarModel(s, s.pendingModel);
}

/** The card with the two choices of the tests that run for the project of the session *s*, *chosen* as its info has them. */
function testsCard(s, chosen) {
  const card = el("div", "card");
  card.append(el("b", "", t("coder.controls.testsTitle")), el("div", "sub", `${t("coder.controls.testsHint")} ${t("coder.controls.testsNow")}`), ...[["working", "coderTestsWhileWorking", ["changed", "all"]], ["end", "coderTestsAtEnd", ["changed", "all", "none"]]].flatMap(([when, field, values]) => {
    const word = (value) => t(`settings.field.${field}.option.${value}`);
    const label = el("label", "", t(`settings.field.${field}.label`)), pick = document.createElement("select");
    pick.id = `ctl-tests-${when}`;
    label.htmlFor = pick.id;
    pick.append(new Option(t("coder.controls.testsAsSet", { choice: word(chosen[when].settings) }), ""), ...values.map((value) => new Option(word(value), value)));
    pick.value = chosen[when].own || "";
    pick.onchange = async () => {
      pick.disabled = true;
      try {
        pick.value = (await postSessionSettings({ [`tests_${when}`]: pick.value || null }, s)).which_tests[when].own || "";
      } catch (e) {
        pick.value = s.info.which_tests?.[when].own || "";
        toast(t("coder.controls.testsFailed") + e.message, true);
      } finally { pick.disabled = false; }
    };
    return [label, pick];
  }));
  return card;
}

/** The running session's behaviour knobs. Reads back what the server actually
 *  applied rather than assuming the request took - a re-detect that found no
 *  check must not look like a check was set. */
export function openSessionControls() {
  const s = activeSession();
  if (!s) { toast(t("coder.session.startFirst"), true); return; }
  openModal(t("coder.controls.modalTitle", { label: sessionLabel(s.info) }), (body) => {
    const info = s.info || {};
    _bindModalToSession(body, s);

    body.appendChild(el("p", "sub", t("coder.controls.intro")));

    /* --- model (switch running session model) --- */
    const modelCard = el("div", "card");
    modelCard.appendChild(el("label", "", t("coder.controls.modelLabel")));
    const modelRow = el("div", "row");
    const isRemote = !isLocalEngineSession(info);
    let modelInput;
    if (isRemote) {
      modelInput = document.createElement("input");
      modelInput.type = "text";
      modelInput.id = "ctl-model";
      modelInput.value = info.model || "";
      modelInput.placeholder = info.model || "";
      modelInput.spellcheck = false;
    } else {
      modelInput = document.createElement("select");
      modelInput.id = "ctl-model";
      const curModel = info.model || "";
      let foundCur = false;
      for (const m of (modelCache.models || [])) {
        const opt = document.createElement("option");
        opt.value = m.name;
        opt.textContent = modelOptionText(m, m.active ? ` (${t("models.tag.active")})` : "");
        if (m.name === curModel) {
          opt.selected = true;
          foundCur = true;
        }
        modelInput.appendChild(opt);
      }
      if (curModel && !foundCur) {
        const opt = document.createElement("option");
        opt.value = curModel;
        opt.textContent = curModel;
        opt.selected = true;
        modelInput.appendChild(opt);
      }
    }
    modelInput.onchange = () => warnOnModelPick(modelInput.value, null, modelInput);
    const modelBtn = el("button", "btn-secondary", t("coder.controls.switchModelBtn"));
    modelBtn.onclick = async () => {
      const chosen = modelInput.value.trim();
      if (!chosen || chosen === s.info.model) return;
      modelBtn.disabled = true;
      try {
        await switchSessionModel(s, chosen);
      } finally {
        modelBtn.disabled = false;
      }
    };
    modelRow.appendChild(modelInput);
    modelRow.appendChild(modelBtn);
    modelCard.appendChild(modelRow);
    if (isRemote) {
      const list = document.createElement("datalist");
      list.id = "ctl-models";
      const note = el("div", "sub");
      note.style.display = "none";
      modelInput.setAttribute("list", list.id);
      // A datalist suggests only what matches, so the box is emptied while open.
      modelInput.onfocus = async () => {
        await offerProviderModels(
          list, note, info.backend_info.backend, { session_id: info.id });
        if (list.children.length && modelInput.value === (s.info.model || "")) {
          modelInput.value = "";
        }
      };
      modelInput.onblur = () => {
        if (!modelInput.value.trim()) modelInput.value = s.info.model || "";
      };
      modelCard.appendChild(list);
      modelCard.appendChild(note);
    }
    modelCard.appendChild(el("div", "sub", t("coder.controls.modelHint")));
    body.appendChild(modelCard);

    /* --- auto-approve (the REPL's /approve) --- */
    const appRow = el("div", "card");
    const appLbl = el("label", "", "");
    const appBox = document.createElement("input");
    appBox.type = "checkbox";
    appBox.id = "ctl-auto-approve";
    appBox.checked = !!info.auto_approve;
    appLbl.appendChild(appBox);
    appLbl.appendChild(document.createTextNode(" " + t("coder.controls.autoApproveLabel")));
    appRow.appendChild(appLbl);
    appRow.appendChild(el("div", "sub", t("coder.controls.autoApproveHint")));
    appBox.onchange = async () => {
      appBox.disabled = true;
      try {
        const d = await postSessionSettings({ auto_approve: appBox.checked }, s);
        appBox.checked = !!d.auto_approve;
        toast(t(d.auto_approve ? "coder.controls.autoApproveOn" : "coder.controls.autoApproveRevoked"));
      } catch (e) {
        appBox.checked = !appBox.checked;
        toast(t("coder.controls.autoApproveFailed") + e.message, true);
      } finally { appBox.disabled = false; }
    };
    body.appendChild(appRow);

    /* --- scope (the REPL's /scope) --- */
    const scopeCard = el("div", "card");
    scopeCard.appendChild(el("label", "", t("coder.controls.scopeLabel")));
    const scopeRow = el("div", "row");
    const scopeIn = document.createElement("input");
    scopeIn.type = "text";
    scopeIn.id = "ctl-scope";
    scopeIn.placeholder = "src/**/*.py";
    scopeIn.spellcheck = false;
    scopeIn.value = info.scope || "";
    const scopeBtn = el("button", "btn-secondary", t("coder.controls.applyBtn"));
    scopeBtn.onclick = async () => {
      scopeBtn.disabled = true;
      try {
        // "" is sent as null, which CLEARS - the server distinguishes an absent
        // field (leave alone) from an explicit null (clear).
        const v = scopeIn.value.trim();
        const d = await postSessionSettings({ scope: v || null }, s);
        toast(d.scope ? t("coder.controls.scopeSet", { scope: d.scope }) : t("coder.controls.scopeCleared"));
      } catch (e) { toast(t("coder.controls.scopeSetFailed") + e.message, true); }
      finally { scopeBtn.disabled = false; }
    };
    scopeRow.appendChild(scopeIn);
    scopeRow.appendChild(scopeBtn);
    scopeCard.appendChild(scopeRow);
    scopeCard.appendChild(el("div", "sub", t("coder.controls.scopeHint")));
    body.appendChild(scopeCard);

    /* --- verification (the REPL's /verify) --- */
    const vCard = el("div", "card");
    vCard.appendChild(el("label", "", t("coder.controls.verifyLabel")));
    if (info.restricted) {
      vCard.appendChild(el("div", "modal-warn", t("coder.controls.verifyRestrictedWarn")));
    }
    const vRow = el("div", "row");
    const vIn = document.createElement("input");
    vIn.type = "text";
    vIn.id = "ctl-verify";
    vIn.placeholder = t("coder.controls.verifyOffPlaceholder");
    vIn.spellcheck = false;
    vIn.value = info.verify || "";
    const vReason = el("div", "sub");
    const showVerifyReason = (d) => {
      const reason = d && !d.verify ? d.verify_reason : "";
      vReason.textContent = reason ? t("coder.controls.verifyNoCheckReason", { reason }) : "";
      vReason.hidden = !reason;
    };
    showVerifyReason(info);
    const vDeclined = el("div", "sub");
    const vAgain = el("button", "btn-secondary", t("coder.checks.askAgain"));
    const showChecksAnswer = (d) => {
      vDeclined.textContent = d.checks_declined ? t("coder.checks.declined") : "";
      vDeclined.hidden = !d.checks_declined;
      vAgain.hidden = !d.checks_ask_again;
    };
    showChecksAnswer(info);
    // The answer may have come from a card or another session since.
    fetch("/api/coder/sessions", { headers: authHeaders() }).then((r) => r.json())
      .then((d) => (d.sessions || []).filter((x) => x.id === info.id).forEach(showChecksAnswer))
      .catch((e) => console.warn("coder: the checks answer was not refreshed", e));
    vAgain.onclick = async () => {
      vAgain.disabled = true;
      try {
        showChecksAnswer(await postSessionSettings({ checks_ask_again: true }, s));
        toast(t("coder.checks.again"));
      } catch (e) { toast(e.message, true); }
      finally { vAgain.disabled = false; }
    };
    const vSet = el("button", "btn-secondary", t("coder.controls.setBtn"));
    vSet.onclick = async () => {
      vSet.disabled = true;
      try {
        const v = vIn.value.trim();
        const d = await postSessionSettings({ verify: v || null }, s);
        vIn.value = d.verify || "";
        showVerifyReason(d);
        showFound(d);
        toast(d.verify_declined && d.verify ? t("coder.checks.declined")
          : d.verify ? t("coder.controls.verificationIs", { verify: d.verify }) : t("coder.controls.verificationOff"));
      } catch (e) { toast(t("coder.controls.verifySetFailed") + e.message, true); }
      finally { vSet.disabled = false; }
    };
    const vAuto = el("button", "btn-secondary", t("coder.controls.redetectBtn"));
    vAuto.title = t("coder.controls.redetectTitle");
    vAuto.onclick = async () => {
      vAuto.disabled = true;
      try {
        const d = await postSessionSettings({ auto_verify: true }, s);
        vIn.value = d.verify || "";
        showVerifyReason(d);
        showFound(d);
        // A re-detect that found nothing is SAID, not left looking like a set.
        toast(d.verify_declined && d.verify ? t("coder.checks.declined")
          : d.verify ? t("coder.controls.verificationIs", { verify: d.verify })
            : t("coder.controls.noCheckFound"), !d.verify);
      } catch (e) { toast(t("coder.controls.redetectFailed") + e.message, true); }
      finally { vAuto.disabled = false; }
    };
    if (info.restricted) {
      vIn.disabled = true;
      vSet.disabled = true;
      vAuto.disabled = true;
    }
    vRow.appendChild(vIn);
    vRow.appendChild(vSet);
    vRow.appendChild(vAuto);
    vCard.appendChild(vRow);
    vCard.appendChild(vReason);
    vCard.appendChild(vDeclined);
    vCard.appendChild(vAgain);
    const vFound = el("div", "sub", t("coder.controls.verifyFound", { row: t("settings.field.coderTestsAtEnd.label") }));
    const showFound = (d) => { vFound.hidden = !(d.verify && d.verify_found && d.which_tests); };
    showFound(info);
    vCard.appendChild(vFound);
    body.appendChild(vCard);
    let tCard = info.which_tests ? testsCard(s, info.which_tests) : null;
    if (tCard) body.appendChild(tCard);

    /* --- working directory (the REPL's /cd) --- */
    const cdCard = el("div", "card");
    cdCard.appendChild(el("label", "", t("coder.controls.cwdLabel")));
    const cdRow = el("div", "row");
    const cdIn = document.createElement("input");
    cdIn.type = "text";
    cdIn.id = "ctl-cwd";
    cdIn.spellcheck = false;
    cdIn.value = info.cwd || "";
    const cdBrowse = el("button", "btn-secondary", t("coder.setup.browseBtn"));
    cdBrowse.onclick = async () => {
      const picked = await pickDirectory(t("coder.controls.pickDirectoryTitle"), cdIn.value);
      if (picked) cdIn.value = picked;
    };
    const cdBtn = el("button", "btn-secondary", t("coder.controls.moveBtn"));
    cdBtn.onclick = async () => {
      cdBtn.disabled = true;
      try {
        const r = await fetch(`/api/coder/sessions/${s.info.id}/cwd`, {
          method: "POST", headers: authHeaders(),
          body: JSON.stringify({ cwd: cdIn.value.trim() }),
        });
        const d = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(d.detail || r.statusText);
        s.info = d;
        vIn.value = d.verify || "";
        showVerifyReason(d);
        showFound(d);
        showChecksAnswer(d);
        if (tCard && d.which_tests) {
          const now = testsCard(s, d.which_tests);
          tCard.replaceWith(now);
          tCard = now;
        }
        if (s.info.id === coder.activeId) $("coder-cwd").textContent = d.cwd;
        renderSessionSelect();
        toast(t("coder.controls.cwdSetToast") + d.cwd);
      } catch (e) { toast(t("coder.controls.cwdSetFailed") + e.message, true); }
      finally { cdBtn.disabled = false; }
    };
    cdRow.appendChild(cdIn);
    cdRow.appendChild(cdBrowse);
    cdRow.appendChild(cdBtn);
    cdCard.appendChild(cdRow);
    cdCard.appendChild(el("div", "sub", t("coder.controls.cwdHint")));
    // Said up front rather than discovered by collecting a 403: a shared-key
    // session is confined to the project root by design, and that is worth
    // explaining once instead of looking like a failure each time.
    if (info.restricted) {
      cdIn.disabled = true;
      cdBrowse.disabled = true;
      cdBtn.disabled = true;
      cdCard.appendChild(el("div", "modal-warn", t("coder.controls.cwdRestrictedWarn")));
    }
    body.appendChild(cdCard);
  });
}

/** The project-memory file (LOCALCODER.md): what the agent is reading, and the
 *  two ways to change it. Editing the file by asking the agent does NOT reach
 *  the running session; these routes reload it, which is the whole point.
 *
 *  NAMED openCoderMemoryModal, not openMemoryModal, and it must stay that way:
 *  memory-window.js already exports openMemoryModal for the CHAT memory (facts
 *  remembered about the user), and these scripts share ONE global lexical
 *  environment - so the shorter name silently shadowed it and the chat memory
 *  chip stopped opening anything. Two different memories, two different names. */
export async function openCoderMemoryModal(s = activeSession()) {
  if (!s) { toast(t("coder.session.startFirst"), true); return; }
  let data;
  try {
    const r = await fetch(`/api/coder/sessions/${s.info.id}/memory`,
                          { headers: authHeaders() });
    data = await r.json();
    if (!r.ok) throw new Error(data.detail || r.statusText);
  } catch (e) { toast(t("coder.memory.readFailed") + e.message, true); return; }
  if (s.closed) return;

  openModal(t("coder.memory.modalTitle", { label: sessionLabel(s.info) }), (body) => {
    _bindModalToSession(body, s);
    if (data.warning) body.appendChild(el("div", "modal-warn", data.warning));
    if (!data.exists) {
      body.appendChild(emptyState("book", t("coder.memory.emptyTitle"),
        t("coder.memory.emptyHint")));
    } else {
      body.appendChild(el("p", "sub", data.path));
      const pre = el("pre", "job-log");
      // textContent, never innerHTML: this is user/project file content.
      pre.textContent = data.text || t("coder.memory.emptyFileContent");
      body.appendChild(pre);
    }

    const addCard = el("div", "card");
    addCard.appendChild(el("label", "", t("coder.memory.addLabel")));
    const addRow = el("div", "row");
    const addIn = document.createElement("input");
    addIn.type = "text";
    addIn.id = "mem-add";
    addIn.placeholder = t("coder.memory.addPlaceholder");
    const addBtn = el("button", "btn-secondary", t("coder.memory.addBtn"));
    addBtn.onclick = async () => {
      const text = addIn.value.trim();
      if (!text) { toast(t("coder.memory.needText"), true); return; }
      addBtn.disabled = true;
      try {
        const r = await fetch(`/api/coder/sessions/${s.info.id}/memory`, {
          method: "POST", headers: authHeaders(), body: JSON.stringify({ text }),
        });
        const d = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(d.detail || r.statusText);
        toast(t(d.added === false ? "coder.memory.alreadyRemembered" : "coder.memory.remembered"));
        openCoderMemoryModal(s);
      } catch (e) { toast(t("coder.memory.addFailed") + e.message, true); }
      finally { addBtn.disabled = false; }
    };
    addRow.appendChild(addIn);
    addRow.appendChild(addBtn);
    addCard.appendChild(addRow);
    body.appendChild(addCard);

    const dropCard = el("div", "card");
    dropCard.appendChild(el("label", "", t("coder.memory.forgetLabel")));
    const dropRow = el("div", "row");
    const dropIn = document.createElement("input");
    dropIn.type = "text";
    dropIn.id = "mem-forget";
    dropIn.placeholder = t("coder.memory.forgetPlaceholder");
    const dropBtn = el("button", "btn-secondary", t("coder.memory.forgetBtn"));
    dropBtn.onclick = async () => {
      const pattern = dropIn.value.trim();
      if (!pattern) { toast(t("coder.memory.forgetNeedText"), true); return; }
      dropBtn.disabled = true;
      try {
        const r = await fetch(`/api/coder/sessions/${s.info.id}/memory/forget`, {
          method: "POST", headers: authHeaders(),
          body: JSON.stringify({ pattern }),
        });
        const d = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(d.detail || r.statusText);
        // "no memory file" and "nothing matched" are different situations and
        // are reported as such, not both as a bare "removed 0".
        if (!d.had_file) toast(t("coder.memory.noFile"), true);
        else if (!d.removed) toast(t("coder.memory.noMatch", { pattern }), true);
        else toast(tn("coder.memory.removed", d.removed));
        openCoderMemoryModal(s);
      } catch (e) { toast(t("coder.memory.forgetFailed") + e.message, true); }
      finally { dropBtn.disabled = false; }
    };
    dropRow.appendChild(dropIn);
    dropRow.appendChild(dropBtn);
    dropCard.appendChild(dropRow);
    body.appendChild(dropCard);
  });
}

/* ---- Notices: a line of text in the conversation, with small buttons ---- */

/** A notice: an icon, a title, facts beside it, small buttons in the line, and what
 *  unfolds below them. It has no frame and never folds away. */
function newNotice(cls) {
  const line = el("div", `notice ${cls}`);
  line.tabIndex = -1;
  const icon = el("span");
  icon.setAttribute("aria-hidden", "true");
  const text = el("div", "notice-text");
  const title = el("b");
  title.setAttribute("aria-live", "polite");
  const facts = el("span", "notice-facts");
  const buttons = el("span", "buttons");
  const row = el("div", "notice-row");
  row.append(title, facts, buttons);
  text.appendChild(row);
  line.append(icon, text);
  return { line, text, row, title, facts, buttons,
           show: (name, tone) => icon.replaceChildren(iconEl(name, `ic ${tone}`)) };
}

const fact = (text) => el("span", "", text);

/** Draw the buttons `[action, label, run, danger]` of the notice *n* again. The keyboard
 *  stays on the button it was on; when that is gone, it goes to the line itself. Other
 *  buttons than before are held, so that a second click does not press what took the place. */
function drawButtons(n, list) {
  const at = document.activeElement;
  const held = n.buttons.contains(at) ? at.dataset.action : at === document.body && n.pressed;
  n.pressed = null;
  const before = [...n.buttons.children].map((b) => b.dataset.action).join();
  if (before && before !== list.map(([action]) => action).join()) holdCard(n.line);
  n.buttons.replaceChildren(...list.map(([action, label, run, danger]) => {
    const b = el("button", danger ? "btn-secondary btn-danger" : "btn-secondary", label);
    b.dataset.action = action;
    b.onclick = () => run(action);
    return b;
  }));
  if (held) (n.buttons.querySelector(`[data-action="${held}"]`) || n.line).focus({ preventScroll: true });
}

/** Switch the buttons of the notice *n* off while the answer *action* is on its way. */
function sendingNotice(n, action) {
  n.pressed = n.buttons.contains(document.activeElement) ? action : null;
  for (const b of n.buttons.querySelectorAll("button")) b.disabled = true;
}

/* ---- Coder background shell jobs: keep, let go, stop (/api/coder/jobs) ---- */

/** POST one action on the background shell job `id`: "stop", "keep" (until
 *  localm stops) or "unkeep" (stop with its run). `scope` is how far the answer
 *  reaches: "job" (default), "session" (its later jobs) or "project" (always in
 *  this project). Resolves to the route's answer; throws an Error carrying the
 *  route's detail and `status`. */
export async function coderJobAction(id, action, scope = "job") {
  const base = `/api/coder/jobs/${encodeURIComponent(id)}`;
  const opts = { method: "POST", headers: authHeaders({ "Content-Type": "application/json" }) };
  const reach = scope === "session" || scope === "project" ? { scope } : {};
  let url = `${base}/stop`;
  if (action !== "stop") {
    url = `${base}/disposition`;
    opts.body = JSON.stringify({ disposition: action === "keep" ? "keep" : "with_run", ...reach });
  } else if (reach.scope) {
    opts.body = JSON.stringify(reach);
  }
  const r = await fetch(url, opts);
  let data = {};
  try { data = await r.json(); } catch { /* the status says enough */ }
  if (!r.ok) {
    const err = new Error((data && data.detail) || r.statusText || String(r.status));
    err.status = r.status;
    throw err;
  }
  return data;
}

/** Whether the command of a job runs, or a program it started before it ended. */
const jobRuns = (job) => job.state === "running" || (job.state === "done" && job.left > 0);

/** The addresses a job listens on, as links. Only http(s) URLs are linked. */
function jobAddresses(job) {
  const box = el("span", "job-addresses");
  for (const p of job.ports || []) {
    const url = p && typeof p.url === "string" ? p.url : "";
    if (!url) continue;
    if (box.childNodes.length) box.appendChild(document.createTextNode(", "));
    if (/^https?:\/\//i.test(url)) {
      const a = el("a", "", url.replace(/^http:\/\//i, ""));
      a.href = url;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      box.appendChild(a);
    } else {
      box.appendChild(document.createTextNode(url));
    }
  }
  return box;
}

/** What an answer reaches: this job, later ones of the session or of the project. */
function scopePicker() {
  const select = el("select", "job-scope-select");
  select.setAttribute("aria-label", t("coder.jobs.scopeLabel"));
  for (const [value, key] of [["job", "coder.jobs.scopeJob"],
                              ["session", "coder.jobs.scopeSession"],
                              ["project", "coder.jobs.scopeProject"]]) {
    const o = el("option", "", t(key));
    o.value = value;
    select.appendChild(o);
  }
  return select;
}

/** The line of one background job: what it is and how it stands, where it listens, how
 *  long it runs, and its buttons. With *ev*, the event that told of it, the title says how
 *  the server stands and the answers can reach further than this job; without it, as in the
 *  window "Background", the title is the command. `onDone` runs after an answer. The line's
 *  `read` asks the server for the job again. */
function jobNotice(job, { ev = null, onDone = null, closed = () => false } = {}) {
  const n = newNotice(ev ? "coder-job job-port-card" : "coder-job");
  n.line.dataset.jobId = job.id;
  const pick = ev && scopePicker();
  const level = ev && (["session", "project"].includes(ev.level) ? ev.level : "settings");
  let choice = ev && ev.decided;
  let remembered = "";
  let refused = false;
  let turn = 0;
  let sending = false;
  let reading = false;
  let again = false;

  const draw = () => {
    const running = jobRuns(job);
    const kept = running && job.disposition === "keep";
    const left = running || job.left === undefined ? 0 : job.left;
    const agent = job.kind === "agent";
    const stopped = job.state === "killed" || (job.state === "failed" && !agent);
    const state = running ? (refused ? "refused" : kept ? "kept" : "running")
      : left || (stopped && left === null) ? "left" : stopped ? "stopped" : "ended";
    const chosen = running && choice === (kept ? "keep" : "stop");
    const res = job.result || {};
    const facts = [];
    const addresses = jobAddresses(job);
    if (running && addresses.childNodes.length) facts.push(addresses);
    if (ev && job.label) facts.push(el("code", "", job.label));
    if (!ev) {
      if (agent) facts.push(t("coder.bg.agent"));
      facts.push(job.id);
      if (!running) facts.push(`${Math.round(job.elapsed)} s`);
      if (state === "stopped") facts.push(t("coder.bg.stopped"));
      else if (job.state === "failed" && agent) facts.push(t("coder.bg.failed"));
    }
    if (refused && running) facts.push(t("coder.jobs.noRight"));
    else if (chosen && kept) facts.push(t(`coder.jobs.choice.${level}`));
    else if (kept) facts.push(t("coder.jobs.untilStop"));
    else if (running) facts.push(t("coder.jobs.withSession"));
    if (chosen && !kept) facts.push(t(`coder.jobs.choice.${level}`));
    if (left === null) facts.push(t("coder.jobs.leftUnknown"));
    else if (state === "left") facts.push(tn("coder.jobs.left", left));
    if (state === "ended" && res.exit_code) facts.push(t("coder.bg.exitCode", { code: res.exit_code }));
    if (remembered) facts.push(remembered);
    if (agent) {
      if (res.turns !== undefined) facts.push(tn("coder.bg.turnsCount", res.turns));
      if (res.branch) facts.push(t("coder.bg.branch", { branch: res.branch }));
    }
    if (!ev && job.error) facts.push(job.error);
    if (pick && running && !refused && !chosen && !remembered) facts.push(pick);
    const title = ev ? t(`coder.jobs.title.${state}`) : job.label || job.id;
    if (n.title.textContent !== title) n.title.textContent = title;
    const at = n.facts.contains(document.activeElement) && document.activeElement;
    n.facts.replaceChildren(...facts.map((f) => (typeof f === "string" ? fact(f) : f)));
    if (at) {
      (n.facts.contains(at) ? at : [...n.facts.querySelectorAll("a")].find((a) => a.href === at.href)
        || n.line).focus({ preventScroll: true });
    }
    const trouble = state === "left" || state === "refused";
    n.show(trouble ? "warning" : !running ? "stop" : ev || addresses.childNodes.length ? "web" : "play",
           trouble ? "warn" : running ? "on" : "");
    n.line.classList.toggle("answered", !running && !left);
    drawButtons(n, refused || agent ? [] : [
      ...(running ? [kept ? ["unkeep", t("coder.jobs.unkeepBtn"), press]
                          : ["keep", t("coder.jobs.keepBtn"), press]] : []),
      ...(running || left ? [["stop", t("coder.jobs.stopBtn"), press, true]] : []),
    ]);
  };
  const press = async (action) => {
    turn += 1;
    sending = true;
    sendingNotice(n, action);
    let done = false;
    try {
      const { answer, ...now } = await coderJobAction(job.id, action,
        pick && pick.isConnected ? pick.value : "job");
      job = { ...job, ...now };
      choice = null;
      remembered = answer && answer.remembered ? t(answer.scope === "project"
        ? "coder.jobs.rememberedProject" : "coder.jobs.rememberedSession") : "";
      if (answer && answer.note && !remembered) {
        toast(t("coder.jobs.notRemembered", { note: answer.note }), true);
      }
      done = true;
    } catch (e) {
      toast(t("coder.jobs.actionFailed", { id: job.id }) + e.message, true);
      again = !!ev;
    }
    sending = false;
    draw();
    if (again) read();
    if (done && onDone) onDone(action);
  };
  const read = async (told = {}) => {
    if (told.state && told.state !== "running") job = { ...job, state: told.state, left: told.left };
    if (sending || reading) { again = true; return; }
    if (closed()) return;
    reading = true;
    again = false;
    const mine = turn;
    try {
      const r = await fetch(`/api/coder/jobs/${encodeURIComponent(job.id)}`, { headers: authHeaders() });
      const now = r.ok ? await r.json() : null;
      if (mine !== turn) again = true;
      else {
        refused = r.status === 403;
        if (r.status === 404) {
          job = { ...job, state: job.state === "running" ? "done" : job.state, left: job.left && !jobRuns(job) ? null : 0 };
        }
        else if (now && now.id === job.id) job = now;
        draw();
      }
    } catch { /* what the line says stays; its buttons still work */ }
    reading = false;
    if (again && !sending) read();
  };
  n.line.read = read;
  draw();
  return n.line;
}

/** The line of one background job in the window "Background": see jobNotice. */
export function buildCoderJobRow(job, onDone) {
  const line = jobNotice(job, { onDone });
  // Non-fatal problems the job recorded are shown, not dropped.
  for (const w of job.warnings || []) line.lastChild.appendChild(el("div", "modal-warn", w));
  return line;
}

/** The kept jobs on this server that are not in `exclude` (ids), rendered into
 *  `box`: one row each, a note when none runs, the banner when this key may not
 *  use background jobs. `onDone` runs after an action. */
export async function renderKeptJobs(box, exclude, onDone) {
  box.textContent = "";
  let data;
  try {
    const r = await fetch("/api/coder/jobs", { headers: authHeaders() });
    data = await r.json().catch(() => ({}));
    if (r.status === 403) {
      box.appendChild(el("div", "modal-warn coder-jobs-banner", t("coder.jobs.needFull")));
      return;
    }
    if (!r.ok) throw new Error((data && data.detail) || r.statusText);
  } catch (e) {
    box.appendChild(el("div", "modal-warn", t("coder.jobs.readFailed") + e.message));
    return;
  }
  const kept = (data.jobs || []).filter(
    (j) => j && (j.state === "running" || j.left !== 0) && j.disposition === "keep" && !exclude.has(j.id));
  if (!kept.length) {
    box.appendChild(el("div", "sub", t("coder.jobs.noneKept")));
  }
  for (const j of kept) box.appendChild(buildCoderJobRow(j, onDone));
}

/** The line shown when a background job of this session opened a port: what listens
 *  where, and Keep running / Stop, for this job, for this session's later jobs or always
 *  in this project. It never blocks the run, but the server keeps the session open while
 *  it waits; unanswered, the job stops when the session ends. The job's own record, when
 *  it can be read, replaces what the event said. */
export function buildJobPortCard(s, ev) {
  const line = jobNotice({ id: ev.job_id, label: "", state: "running", disposition: "with_run",
                           ports: ev.url ? [{ url: ev.url }] : [] }, { ev, closed: () => s.closed });
  line.read();
  return line;
}

// The page's language for dates; English keeps the browser's own format.
const dateLanguage = () => (currentLanguage() === "en" ? undefined : currentLanguage());

/** Whether *job* has a time of day and the clock of LocaLM's computer (`utc_offset`, minutes
 *  ahead of UTC) differs from this browser's. */
export const otherClock = (job) => job.utc_offset !== undefined
  && job.utc_offset !== -new Date().getTimezoneOffset() && !!(job.when.time || job.when.kind === "other");

/** The time line of a scheduled job (schedules.when on the server) as a sentence. */
export function scheduleText(when) {
  const [hour, minute] = String(when.time || "0:0").split(":").map(Number);
  const time = new Date(2024, 0, 1, hour, minute)
    .toLocaleTimeString(dateLanguage(), { hour: "2-digit", minute: "2-digit" });
  if (when.kind === "daily") return t("coder.schedule.daily", { time });
  if (when.kind === "weekly") {
    const days = when.days.join() === "0,1,2,3,4" ? t("coder.schedule.workdays")
      : new Intl.ListFormat(currentLanguage()).format(when.days.map((d) => t(`coder.schedule.day.${d}`)));
    return t("coder.schedule.weekly", { days: days.charAt(0).toUpperCase() + days.slice(1), time });
  }
  if (when.kind === "monthly") {
    const day = when.day === 1 && currentLanguage() === "fr" ? "1er" : when.day;
    return t(when.day > 28 ? "coder.schedule.monthlyLate" : "coder.schedule.monthly", { day, time });
  }
  if (when.kind === "other") return t("jobs.cron", { expression: when.schedule });
  if (when.kind === "seconds") return tn("coder.schedule.seconds", when.seconds);
  if (when.minutes % 1440 === 0) return tn("coder.schedule.days", when.minutes / 1440);
  return when.minutes % 60 === 0 ? tn("coder.schedule.hours", when.minutes / 60)
    : tn("coder.schedule.minutes", when.minutes);
}

/** What a job of the coder may do, from the server's `programs` and `asks`, as a sentence. */
export function jobRightsText({ programs, asks }) {
  if (!programs) return t("coder.schedule.files");
  return asks?.length ? t("coder.schedule.programsBut", { tools: asks.join(", ") }) : t("coder.schedule.programs");
}

/** The line of a scheduled job the coder set up in this session: what will run, when
 *  and with what rights, and the buttons that turn it on or off or remove it. It is
 *  drawn from what the server says about the job, read again after every click and
 *  when the window gets the focus. It never blocks the run. */
export function buildScheduleCard(s, ev) {
  const url = `/api/coder/sessions/${s.info.id}/schedules/${encodeURIComponent(ev.job_id)}`;
  const n = newNotice("schedule-card");
  const card = n.line;
  n.show("clock", "info");
  const what = el("span", "sched-what");
  const state = el("span", "sched-state");
  state.setAttribute("aria-live", "polite");
  const task = el("div", "sched-task");
  const needs = el("div", "modal-warn sched-needs");
  const problem = el("div", "modal-warn sched-problem");
  const lines = el("div", "sched-details");
  lines.hidden = true;
  const next = scheduleQuestion(ev.job_id, () => job.folder, readScheduleCards);
  n.facts.append(what, state);
  n.row.insertBefore(task, n.buttons);
  n.row.insertBefore(needs, n.buttons);
  n.row.insertBefore(problem, n.buttons);
  n.text.append(lines, next.box);

  let job = null;
  let busy = false;
  let started = false;
  let again = null;
  const ask = async (method, body, to = url) => {
    const r = await fetch(to, { method, headers: authHeaders(),
                                 body: body && JSON.stringify(body) });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(typeof data.detail === "string" ? data.detail : r.statusText);
    return data;
  };

  const unfold = (open) => {
    lines.hidden = !open;
    n.buttons.querySelector('[data-action="details"]')?.setAttribute("aria-expanded", String(open));
  };
  const draw = (trouble = "", known = true) => {
    problem.textContent = trouble;
    problem.hidden = !trouble;
    lines.textContent = "";
    const there = !!job && !job.gone;
    if (!there) lines.hidden = true;
    const name = there ? job.name : ev.name || ev.job_id;
    const title = job && (job.gone || job.on || job.ran_at) ? name : t("coder.schedule.title", { name });
    if (n.title.textContent !== title) n.title.textContent = title;
    const buttons = [];
    needs.hidden = !(there && job.needs_programs);
    needs.textContent = needs.hidden ? "" : t("coder.schedule.needsPrograms");
    if (there && known) {
      if (job.needs_programs) buttons.push(["programs", t("coder.schedule.allowPrograms"), (action) => act(action, "POST", undefined, `${url}/programs`)]);
      buttons.push([job.on ? "off" : "on", t(job.on ? "coder.schedule.turnOff" : "coder.schedule.turnOn"),
        (action) => act(action, "POST", { on: !job.on })]);
      if (job.on && !started && job.running === null) buttons.unshift(["run", t("jobs.runNow"), runNow]);
      buttons.push(["remove", t("coder.schedule.remove"), async (action) => {
        if (job.ran_at && !await confirmDangerAsync(t("jobs.deleteTitle", { name: job.name }),
          t("jobs.deleteBody"), t("coder.schedule.remove"))) return;
        act(action, "DELETE");
      }, true]);
    }
    if (there) buttons.push(["details", t("coder.schedule.details"), () => unfold(lines.hidden)]);
    drawButtons(n, buttons);
    unfold(!lines.hidden);
    next.show(there ? job.answer : null);
    card.classList.toggle("answered", !!(job && job.gone));
    task.textContent = job && !job.gone
      ? t("coder.schedule.task", { text: job.task.trim().split(/\s+/).join(" ") }) : "";
    if (!job) {
      what.textContent = ev.when ? scheduleText(ev.when) : "";
      return;
    }
    if (job.gone) {
      what.textContent = "";
      state.textContent = t("coder.schedule.removed");
      return;
    }
    what.textContent = [scheduleText(job.when), otherClock(job) ? t("coder.schedule.clock") : "",
      jobRightsText(job),
      job.paid ? t("coder.schedule.paid", { provider: job.paid }) : ""].filter(Boolean).join(" ");
    if (job.on) {
      const time = job.next_run ? new Date(job.next_run * 1000).toLocaleString(dateLanguage(),
        { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }) : "-";
      state.textContent = t(job.ran_at ? "coder.schedule.next"
        : job.started ? "coder.schedule.started" : "coder.schedule.on", { time });
    } else {
      state.textContent = [t("coder.schedule.off"), job.stored ? "" : t("coder.schedule.unsaved"),
        job.why ? t(`coder.schedule.why.${job.why}`) : "",
        job.replaces ? t("coder.schedule.replaces", { name: job.replaces }) : ""].filter(Boolean).join(" ");
    }
    clearTimeout(again);
    if (job.running !== null) {
      again = setTimeout(() => card.isConnected && read(), 5000);
      const time = job.running < 60 ? `${job.running} s` : `${Math.floor(job.running / 60)} min`;
      state.append(" ", el("span", "job-state st-running", t("jobs.running", { time })));
    }
    for (const text of [t("coder.schedule.task", { text: job.task }),
      t("coder.schedule.folder", { path: job.folder + (job.scope ? ` (${job.scope})` : "") }),
      t("coder.schedule.model"), t("coder.schedule.open"),
      job.private ? t("coder.schedule.private") : ""]) {
      if (text) lines.appendChild(el("div", "", text));
    }
  };

  const act = async (action, method, body, to) => {
    busy = true;
    sendingNotice(n, action);
    try {
      job = await ask(method, body, to);
      draw();
    } catch (e) {
      draw(t("coder.schedule.failed", { error: e.message }));
    } finally {
      busy = false;
    }
  };
  // The answer comes when the run has ended; read shows it running meanwhile.
  const runNow = async () => {
    started = true;
    draw();
    const shown = setTimeout(read, 500);
    let failed = "";
    try {
      const run = await ask("POST", undefined, `/api/jobs/${encodeURIComponent(ev.job_id)}/run`);
      if (run.status === "error") {
        failed = t("jobs.jobFailed", { name: job.name, error: run.error || t("jobs.statusError") });
      } else if (run.status === "tests fail") {
        failed = t("jobs.testsFail", { name: job.name });
      } else {
        toast(run.status === "stopped" ? t("jobs.stoppedToast", { name: job.name })
          : t("jobs.ran", { name: job.name, status: run.status === "ok" ? t("jobs.statusOk") : run.status }));
      }
    } catch (e) {
      failed = t("jobs.runFailed", { error: e.message });
    }
    clearTimeout(shown);
    started = false;
    if (failed) toast(failed, true);
    await read();
  };
  const read = async () => {
    if (busy || s.closed || (job && job.gone)) return;
    try {
      const now = await ask("GET");
      if (busy) return;
      job = now;
      draw();
    } catch (e) {
      if (!busy) draw(t("coder.schedule.unreadable", { error: e.message }), false);
    }
  };
  const onFocus = () => {
    if (card.isConnected) read();
    else window.removeEventListener("focus", onFocus);
  };
  window.addEventListener("focus", onFocus);
  card.read = read;
  draw();
  read();
  return card;
}

/** Background work THIS session started (the REPL's /bg). An owner session can
 *  start background shell jobs and sub-agents and, until now, could enumerate
 *  them nowhere. */
export async function openBackgroundModal(s = activeSession()) {
  if (!s) { toast(t("coder.session.startFirst"), true); return; }
  let data;
  try {
    const r = await fetch(`/api/coder/sessions/${s.info.id}/background`,
                          { headers: authHeaders() });
    data = await r.json();
    if (!r.ok) throw new Error(data.detail || r.statusText);
  } catch (e) { toast(t("coder.bg.readFailed") + e.message, true); return; }
  if (s.closed) return;

  openModal(t("coder.bg.modalTitle", { label: sessionLabel(s.info) }), (body) => {
    _bindModalToSession(body, s);
    const jobs = data.jobs || [];
    const running = jobs.filter(jobRuns);
    const done = jobs.filter((j) => !jobRuns(j));

    if (!jobs.length) {
      // "none yet" and "this session can never have any" are different answers
      // and the server tells us which, so we do not collapse them.
      body.appendChild(data.supported
        ? emptyState("clock", t("coder.bg.emptyTitle"), t("coder.bg.emptyHint"))
        : emptyState("clock", t("coder.bg.unsupportedTitle"), t("coder.bg.unsupportedHint")));
    }

    const reopen = () => { if (!s.closed) openBackgroundModal(s); };
    const section = (title, rows) => {
      if (!rows.length) return;
      body.appendChild(el("h4", "media-sub-head", title));
      for (const j of rows) {
        body.appendChild(buildCoderJobRow(j, reopen));
      }
    };
    section(t("coder.bg.runningHeading"), running);
    section(t("coder.bg.finishedHeading"), done);

    // Kept jobs of every session and terminal run on this server, which run
    // until localm stops. A session whose key runs no commands gets the banner.
    body.appendChild(el("h4", "media-sub-head", t("coder.jobs.heading")));
    const keptBox = el("div", "coder-kept-jobs");
    body.appendChild(keptBox);
    if (data.supported) {
      renderKeptJobs(keptBox, new Set(jobs.map((j) => j.id)), reopen);
    } else {
      keptBox.appendChild(el("div", "modal-warn coder-jobs-banner", t("coder.jobs.needFull")));
    }

    // What the bounded table discarded: lost sub-agent results as a warning,
    // aged-out finished jobs (no longer checkable by id) as a note.
    const dropped = data.dropped || {};
    if (dropped.agent) {
      body.appendChild(el("div", "modal-warn", tn("coder.bg.droppedAgent", dropped.agent)));
    }
    const other = Object.entries(dropped)
      .filter(([k]) => k !== "agent")
      .reduce((n, [, v]) => n + v, 0);
    if (other) {
      body.appendChild(el("div", "sub", tn("coder.bg.droppedOther", other)));
    }

    const foot = el("div", "actions");
    const refresh = el("button", "btn-secondary", t("coder.bg.refreshBtn"));
    refresh.onclick = () => openBackgroundModal(s);
    foot.appendChild(refresh);
    body.appendChild(foot);
  });
}

$("coder-controls").onclick = openSessionControls;
$("coder-memory").onclick = () => openCoderMemoryModal();
$("coder-bg").onclick = () => openBackgroundModal();
const coderModelBtn = $("coder-model");
if (coderModelBtn) coderModelBtn.onclick = openSessionControls;

window.addEventListener("localm:model-switched", (e) => {
  const model = e.detail && e.detail.model;
  if (!model) return;
  const active = activeSession();
  const sessions = [...coder.sessions.values()].sort(
    (a, b) => (b === active) - (a === active));
  (async () => {
    for (const s of sessions) await _followSidebarModel(s, model);
  })();
});



