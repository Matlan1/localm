// SPDX-License-Identifier: AGPL-3.0-or-later
/* localm GUI - what the server started without.
 *
 * GET /api/start-notes lists what was broken at the server's start and what it uses
 * instead. Each entry is one card above the page's content, closed with Dismiss until
 * the page is loaded again. A plugin left off has a button that turns it on.
 */
"use strict";

// --- ES module imports ---
import { $, authHeaders, el, reloadApp, toast } from "./helpers.js";
import { hasKey, onLanguageReload, t } from "./i18n.js";
import { NOT_ASKED, mayDo } from "./remedies.js";

let _notes = [];
const _closed = new Set();
// The version LocaLM now runs, set when it is not the one this page is from.
let _newVersion = "";

/** Say that LocaLM runs *version* and this page is still from the one before, with
 *  a button that loads it anew. The notice stays until the page is loaded again. */
export function showPageOutdated(version) {
  _newVersion = version;
  renderStartNotes();
}

function _outdatedCard() {
  const card = el("div", "load-notice");
  card.appendChild(el("p", "", t("reconnect.otherVersion", { version: _newVersion })));
  const actions = el("div", "actions");
  const again = el("button", "btn-secondary", t("reconnect.reload"));
  again.addEventListener("click", () => reloadApp());
  actions.appendChild(again);
  card.appendChild(actions);
  return card;
}

/** The catalog key of one note: its kind, with "_none" for a start model that no
 *  other model stands in for. */
function noteKey(note) {
  const none = note.kind === "start_model_gone" && !note.params.instead ? "_none" : "";
  return `startNote.${note.kind}${none}`;
}

export function renderStartNotes() {
  const host = $("start-notes");
  if (!host) return;
  host.textContent = "";
  if (_newVersion) host.appendChild(_outdatedCard());
  for (const note of _notes) {
    const id = JSON.stringify(note);
    if (_closed.has(id) || !hasKey(noteKey(note))) continue;
    const card = el("div", "load-notice");
    card.appendChild(el("p", "", t(noteKey(note), note.params)));
    const actions = el("div", "actions");
    if (note.kind === "plugin_off") {
      const on = el("button", "btn-secondary", t("startNote.turnOn"));
      on.addEventListener("click", () => turnOn(note.params.name, on));
      actions.appendChild(on);
    }
    const close = el("button", "btn-secondary", t("loadNotice.dismiss"));
    close.addEventListener("click", () => { _closed.add(id); renderStartNotes(); });
    actions.appendChild(close);
    card.appendChild(actions);
    host.appendChild(card);
  }
  host.hidden = !host.childElementCount;
}

/** Turn the plugin *name* on and load the page again. A refusal is shown. */
async function turnOn(name, button) {
  button.disabled = true;
  let said = "";
  try {
    const r = await fetch(`/api/plugins/${encodeURIComponent(name)}/enable`,
      { method: "POST", headers: authHeaders() });
    if (r.ok) { await reloadApp(); return; }
    said = (await r.json().catch(() => ({}))).detail || `HTTP ${r.status}`;
  } catch (e) {
    said = String(e && e.message || e);
  }
  button.disabled = false;
  toast(said, true, true);
}

/** Read the notes and show them. A read that fails or is refused keeps what is shown. */
export async function loadStartNotes() {
  try {
    const r = mayDo("readSettings") ? await fetch("/api/start-notes", { headers: authHeaders() }) : NOT_ASKED;
    if (!r.ok) return;
    _notes = (await r.json()).notes || [];
  } catch {
    return;
  }
  renderStartNotes();
}

onLanguageReload(renderStartNotes);
