// SPDX-License-Identifier: AGPL-3.0-or-later
/* localm GUI - the Basic | Advanced | Custom views of the Settings page and the length
   of its explanations. */
"use strict";

// --- ES module imports ---
import { $, authHeaders, el, safeStorageGet, safeStorageSet, toast } from "./helpers.js";
import { t, tn, tOr } from "./i18n.js";
import { emptyState } from "./icons.js";

/* ================================================================ */
/*  Settings views                                                   */
/* ================================================================ */

// Everything a view can show or hide carries a name in data-view-item:
//   f:<key>           a setting of the config schema
//   m:<plugin>:<key>  a setting of the image, music or video box
//   t:<key>           a text-to-speech setting
//   p:<plugin>:<key>  a setting an added plugin contributes
//   r:<name>          a setting with its own markup (Appearance, Live tuning)
//   s:<name>          the simple form of settings (settings-simple.js); never in Advanced
//   c:<name>          a card, or a part of one, that is shown as a whole
// data-view-with="<name> <name>" follows those items: it shows while one of them does.
// data-view-box holds items and hides once none of them shows.
// A section without any item, such as a warning or a card that failed to load,
// belongs to every view.

/** The settings and cards of the Basic view. */
export const SETTINGS_BASIC = [
  // Model
  "f:start_model", "s:context", "s:gpu", "s:mtp", "s:idle", "s:switch",
  "f:chat_system_prompt", "f:thinking", "s:style", "s:length",
  "f:models_show_scan_marks", "f:hf_token", "f:civitai_api_key", "c:avatars",
  // Server & network
  "f:bind_host", "c:sec-companion", "c:sec-server", "f:net_mode", "f:net_allow_model_downloads",
  "f:web_search_services",
  // Security
  "c:keys-card",
  // Plugins
  "t:voice", "t:speed", "f:voice_stt_language", "f:voice_stt_model",
  "f:coder_schedules",
  // Privacy & data
  "f:mode", "f:privacy_keep", "f:memory_enabled", "f:memory_auto_consolidate",
  "f:keep_diagnostics", "c:sec-privacy-data",
  // System
  "f:desktop_window_mode", "f:desktop_window_quit_on_close",
  "r:language", "r:theme", "r:chat-background", "c:app-update",
  "f:update_ignore_net_policy", "c:sec-bugreport",
];

/** Items of the Basic view that show there only while their plugins are active. */
export const SETTINGS_BASIC_PLUGIN = {
  "f:voice_stt_language": "voice", "f:voice_stt_model": "voice",
  "f:memory_enabled": "memory", "f:memory_auto_consolidate": "memory",
  "f:coder_schedules": "coder jobs",
};

export const SETTINGS_VIEWS = ["basic", "advanced", "custom"];

// Where a caller who may not store the view on the server keeps it.
const SETTINGS_VIEW_KEY = "localm.settingsView";

// The view in force. "advanced" until the first schema answer names one, so a
// page whose schema could not be read hides nothing.
export let _settingsView = "advanced";
// The names ticked for the Custom view.
export let _settingsTicks = new Set();
// Whether the Custom view shows every setting with a tick box.
export let _settingsViewEditing = false;
// Names shown on top of the view because a link led to them.
export let _settingsRevealed = new Set();

export const SETTINGS_HELP_LENGTHS = ["off", "short", "full"];
// How much explanation shows. "full" until the first schema answer names one.
export let _settingsHelp = "full";

let _settingHelpSeq = 0;

let _settingsViewOnServer = false;
let _settingsViewSaves = 0;
let _settingsViewChanges = 0;
// Whether the stored view was read. Until then the control is disabled.
let _settingsViewKnown = false;
let _settingsViewSaved = Promise.resolve();
let _settingsTickTimer = null;

/** The view name of a schema field. Media, speech and added-plugin fields are told
 *  apart by the first of their `catalog_scopes`. */
export function settingItemName(field) {
  const scope = (field.catalog_scopes || [])[0];
  if (!scope) return "f:" + field.key;
  if (scope === "tts") return "t:" + field.key;
  if (scope.startsWith("plugin-")) return `p:${scope.slice("plugin-".length)}:${field.key}`;
  return `m:${scope}:${field.key}`;
}

/** Take the stored view from the schema answer *fields*. An answer without it
 *  means this caller may not store it on the server: the choice is then read
 *  from this browser. *changesBefore* is what settingsViewChanges() returned before
 *  the answer was asked for: a choice made since then, or one being saved, stays. */
export function adoptSettingsView(fields, changesBefore) {
  const view = fields.find((f) => f.key === "settings_view");
  const custom = fields.find((f) => f.key === "settings_custom");
  const help = fields.find((f) => f.key === "settings_help");
  if (_settingsViewSaves || _settingsTickTimer || changesBefore !== _settingsViewChanges) return;
  _settingsViewKnown = true;
  _settingsViewOnServer = !!(view && custom && help);
  let stored = _settingsViewOnServer
    ? { view: view.default, custom: custom.default, help: help.default } : null;
  if (!stored) {
    try { stored = JSON.parse(safeStorageGet(SETTINGS_VIEW_KEY) || "null"); }
    catch { stored = null; }
  }
  _settingsView = stored && SETTINGS_VIEWS.includes(stored.view) ? stored.view : "advanced";
  _settingsTicks = new Set(stored && Array.isArray(stored.custom) ? stored.custom : []);
  if (_settingsView !== "custom") _settingsViewEditing = false;
  _settingsHelp = stored && SETTINGS_HELP_LENGTHS.includes(stored.help) ? stored.help : "full";
  paintSettingsHelp();
}

/** Run the PATCH of *body()* after the ones before it. A failed save says so with
 *  the text *failedKey* and leaves the page as it is. */
function patchSettingsChoice(body, failedKey) {
  _settingsViewSaves += 1;
  _settingsViewSaved = _settingsViewSaved.then(async () => {
    try {
      const r = await fetch("/v1/config", {
        method: "PATCH", headers: authHeaders(), body: JSON.stringify(body()),
      });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
    } catch (e) {
      console.warn("localm: a choice on the Settings page could not be saved:", e);
      toast(t(failedKey), true);
    } finally {
      _settingsViewSaves -= 1;
    }
  });
  return _settingsViewSaved;
}

/** Keep the view, the ticks and the length of the explanations in this browser. */
function keepSettingsChoiceHere() {
  safeStorageSet(SETTINGS_VIEW_KEY, JSON.stringify(
    { view: _settingsView, custom: [..._settingsTicks], help: _settingsHelp }));
}

/** How many choices were made on this page so far. See adoptSettingsView. */
export function settingsViewChanges() { return _settingsViewChanges; }

/** Store the view and the ticks: on the server for the owner, else in this
 *  browser. Saves run one after the other, each with the state of its moment. A
 *  failed save says so and leaves the page as it is. */
export function storeSettingsView() {
  clearTimeout(_settingsTickTimer);
  _settingsTickTimer = null;
  if (!_settingsViewOnServer) { keepSettingsChoiceHere(); return Promise.resolve(); }
  return patchSettingsChoice(
    () => ({ settings_view: _settingsView, settings_custom: [..._settingsTicks] }),
    "settings.view.saveFailed");
}

/** Switch to *view* and store it. Leaves Edit and drops what a link revealed. */
export function setSettingsView(view) {
  if (!SETTINGS_VIEWS.includes(view)) return;
  _settingsViewChanges += 1;
  _settingsView = view;
  _settingsViewEditing = false;
  _settingsRevealed = new Set();
  storeSettingsView();
}

/** Turn the tick boxes of the Custom view on or off. Turning them off stores the ticks. */
export function setSettingsViewEditing(on) {
  _settingsViewChanges += 1;
  _settingsViewEditing = !!on && _settingsView === "custom";
  _settingsRevealed = new Set();
  if (!_settingsViewEditing) storeSettingsView();
}

/** Tick or untick *name* for the Custom view; stored shortly after the last change. */
export function setSettingsTick(name, on) {
  _settingsViewChanges += 1;
  if (on) _settingsTicks.add(name); else _settingsTicks.delete(name);
  clearTimeout(_settingsTickTimer);
  _settingsTickTimer = setTimeout(storeSettingsView, 600);
}

/** Fill the Custom view with the settings of the Basic view. */
export function startCustomFromBasic() {
  _settingsViewChanges += 1;
  for (const name of SETTINGS_BASIC) _settingsTicks.add(name);
  storeSettingsView();
}

/** Show the items *names* on top of the view until the view, the section or the
 *  search changes. */
export function revealSettings(names) {
  _settingsRevealed = new Set(names);
}

/** True while the Custom view shows all its settings on one page. */
export function settingsViewStacked() {
  return _settingsView === "custom" && !_settingsViewEditing;
}

/** Whether the view in force contains the item *name*. *pluginOn(plugin)* tells
 *  whether a plugin is active. */
export function settingsViewHas(name, pluginOn = () => true) {
  if (_settingsView === "advanced") return !name.startsWith("s:");
  if (_settingsViewEditing) return true;
  if (_settingsView === "custom") return _settingsTicks.has(name);
  const plugin = SETTINGS_BASIC_PLUGIN[name];
  return SETTINGS_BASIC.includes(name) && (!plugin || plugin.split(" ").every(pluginOn));
}

/** The name a person reads on item *node*: the text of its heading or label
 *  without the elements inside it. */
function settingItemTitle(node) {
  const head = node.querySelector("h3, h4, label, .avatar-field-label");
  if (!head) return node.dataset.viewItem;
  const own = [...head.childNodes].filter((n) => n.nodeType === 3)
    .map((n) => n.nodeValue.trim()).filter(Boolean).join(" ");
  return own || head.textContent.trim();
}

/** Make everything inside *node* inert except *tick* and the explanations, which can
 *  still be opened. */
function lockSetting(node, tick) {
  for (const child of node.children) {
    if (child === tick || child.inert || child.hasAttribute("inert")) continue;
    if (child.classList.contains("setting-help") || child.classList.contains("setting-short")) continue;
    if (child.querySelector(".setting-short")) { lockSetting(child, tick); continue; }
    child.inert = true;
    child.setAttribute("inert", "");
    child.dataset.viewInert = "1";
  }
}

/** Give item *node* its tick box while editing, and take it away afterwards. The
 *  setting itself is inert meanwhile, and a click anywhere on it ticks it. */
function syncSettingTick(node) {
  let tick = node.querySelector(":scope > .view-tick");
  if (!_settingsViewEditing) {
    if (tick) tick.remove();
    for (const child of node.querySelectorAll("[data-view-inert]")) {
      child.inert = false;
      child.removeAttribute("inert");
      delete child.dataset.viewInert;
    }
    return;
  }
  const name = node.dataset.viewItem;
  if (!tick) {
    tick = document.createElement("input");
    tick.type = "checkbox";
    tick.className = "view-tick";
    tick.addEventListener("change", () => {
      setSettingsTick(name, tick.checked);
      paintSettingsViewNote();
    });
    node.prepend(tick);
  }
  tick.checked = _settingsTicks.has(name);
  tick.setAttribute("aria-label", t("settings.view.tick", { name: settingItemTitle(node) }));
  lockSetting(node, tick);
  if (!node.dataset.viewTickable) {
    node.dataset.viewTickable = "1";
    node.addEventListener("click", (e) => {
      const box = node.querySelector(":scope > .view-tick");
      if (box && e.target !== box && !e.target.closest(".setting-help-more")) box.click();
    });
  }
}

/** Whether *node* or an element around it, up to the page content, is not offered
 *  to this user. *gated(element)* decides for one element. */
function settingNotOffered(node, content, gated) {
  for (let n = node; n && n !== content; n = n.parentElement) if (gated(n)) return true;
  return false;
}

/**
 * Show and hide the items of *content* for the view in force.
 *
 * searching: every item shows, the ones outside the view carry a mark; a simple form
 *   outside the view stays hidden.
 * gated(el): whether an element is not offered to this user.
 * unsaved(el): whether an item holds an unsaved edit; such an item always shows.
 * pluginOn(name): whether a plugin is active.
 *
 * The settings behind a simple form of the view neither show for an unsaved edit nor
 * count as kept back.
 * A section with items of which nothing offered shows gets the class `view-empty`.
 * Returns `{groupId: n}`, the number of offered items each group keeps back.
 */
export function applySettingsView(content, { searching, gated, unsaved, pluginOn }) {
  const shown = new Set();
  const kept = {};
  const sections = new Map();
  const behind = new Set([...content.querySelectorAll("[data-simple-for]")]
    .filter((n) => settingsViewHas(n.dataset.viewItem, pluginOn))
    .flatMap((n) => n.dataset.simpleFor.split(" ")));
  for (const node of content.querySelectorAll("[data-view-item]")) {
    const name = node.dataset.viewItem;
    const inside = settingsViewHas(name, pluginOn);
    const hasForm = behind.has(node.dataset.fieldKey);
    const show = inside || _settingsRevealed.has(name) || (searching && !node.dataset.simpleFor)
      || (!hasForm && unsaved(node));
    const offered = !settingNotOffered(node, content, gated);
    node.classList.toggle("view-hidden", !show);
    node.classList.toggle("view-outside", show && !inside);
    if (show && !inside) node.dataset.viewTag = t("settings.view.outside");
    else delete node.dataset.viewTag;
    syncSettingTick(node);
    if (show) shown.add(name);
    const sec = node.closest(".settings-section");
    if (!sec) continue;
    sections.set(sec, !!sections.get(sec) || (show && offered));
    if (!show && offered && !hasForm && !node.dataset.simpleFor) {
      const group = sec.dataset.group || "system";
      kept[group] = (kept[group] || 0) + 1;
    }
  }
  for (const node of content.querySelectorAll("[data-view-with]")) {
    const show = searching || node.dataset.viewWith.split(/\s+/).some((n) => shown.has(n));
    node.classList.toggle("view-hidden", !show);
    const sec = node.closest(".settings-section");
    const full = node.classList.contains("setting-short") ? node.previousElementSibling : node;
    if (sec && show && !settingNotOffered(full, content, gated)) sections.set(sec, true);
  }
  for (const box of content.querySelectorAll("[data-view-box]")) {
    const items = [...box.querySelectorAll("[data-view-item]")];
    box.classList.toggle("view-hidden",
      items.length > 0 && items.every((n) => n.classList.contains("view-hidden")));
  }
  for (const [sec, any] of sections) sec.classList.toggle("view-empty", !any);
  content.classList.toggle("view-editing", _settingsViewEditing);
  paintSettingsViewControl();
  return kept;
}

/* ---------------- The length of the explanations ---------------- */

/** Show the explanations at the length in force. The full text stays in the page at
 *  every length, so the search always covers it. */
export function paintSettingsHelp() {
  const page = $("view-settings");
  if (!page) return;
  for (const n of SETTINGS_HELP_LENGTHS) {
    page.classList.toggle("settings-help-" + n, n === _settingsHelp);
  }
  const pick = $("settings-help");
  if (pick) { pick.disabled = !_settingsViewKnown; pick.value = _settingsHelp; }
  for (const more of page.querySelectorAll(".setting-help-more")) {
    more.textContent = t(more.getAttribute("aria-expanded") === "true" ? "settings.help.less" : "settings.help.more");
  }
}

/** Choose the length *length* of the explanations and store it. */
export function setSettingsHelp(length) {
  if (!SETTINGS_HELP_LENGTHS.includes(length)) return;
  _settingsViewChanges += 1;
  _settingsHelp = length;
  for (const n of document.querySelectorAll("#view-settings .setting-help.open")) closeSettingHelp(n);
  paintSettingsHelp();
  if (!_settingsViewOnServer) keepSettingsChoiceHere();
  else patchSettingsChoice(() => ({ settings_help: _settingsHelp }), "settings.help.saveFailed");
}

function closeSettingHelp(full) {
  full.classList.remove("open");
  const more = full.nextElementSibling && full.nextElementSibling.querySelector(".setting-help-more");
  if (!more) return;
  more.textContent = t("settings.help.more");
  more.setAttribute("aria-expanded", "false");
}

/** Mark *full*, the element with an explanation, and return the element with its
 *  short form *short*, to be placed right after it. Null without a short form: *full*
 *  then shows at every length but Off. */
export function shortHelpFor(full, short) {
  full.classList.add("setting-help");
  if (!short) return null;
  full.classList.add("has-short");
  const row = el("div", "sub setting-short");
  const line = el("span", "setting-short-text", short);
  line.id = `setting-short-${++_settingHelpSeq}`;
  if (!full.id) full.id = `setting-help-${_settingHelpSeq}`;
  const more = el("button", "setting-help-more", t("settings.help.more"));
  more.type = "button";
  more.setAttribute("aria-expanded", "false");
  more.setAttribute("aria-controls", full.id);
  more.setAttribute("aria-describedby", line.id);
  more.onclick = () => {
    if (full.classList.contains("open")) { closeSettingHelp(full); return; }
    full.classList.add("open");
    more.textContent = t("settings.help.less");
    more.setAttribute("aria-expanded", "true");
  };
  row.append(line, more);
  return row;
}

/** Give every explanation of index.html that has a `<key>.short` in the catalog its
 *  short form. An explanation without one, such as a text that says what is about to be
 *  sent or handed over, is no explanation of a setting and shows at every length. */
export function addShortHelpToCards() {
  const page = $("view-settings");
  if (!page) return;
  for (const full of page.querySelectorAll(".sub[data-i18n], .sub[data-i18n-rich]")) {
    const key = (full.dataset.i18n || full.dataset.i18nRich) + ".short";
    const short = tOr(key, "");
    if (!short || full.classList.contains("setting-help")) continue;
    const row = shortHelpFor(full, short);
    row.firstChild.dataset.i18n = key;
    if (full.dataset.viewWith) row.dataset.viewWith = full.dataset.viewWith;
    full.after(row);
  }
}

/* ---------------- One page for the Custom view ---------------- */

// The cards index.html places after the schema form, in their own order.
let _settingsFixedCards = null;

/** Put the cards of index.html back behind the form and drop the group headings.
 *  Call before the form is emptied: a card inside it would be lost. */
export function unstackSettings(content) {
  if (!content || !_settingsFixedCards) return;
  for (const h of content.querySelectorAll(".settings-view-group")) h.remove();
  const end = $("settings-view-foot");
  for (const card of _settingsFixedCards) {
    if (card.parentElement !== content) content.insertBefore(card, end);
  }
}

/** Put every section of *content* into the form in the order of *groups*
 *  (`[{id, label}]`), with a heading before the first visible one of each group. */
export function stackSettings(content, groups) {
  const form = $("config-form");
  if (!content || !form) return;
  if (!_settingsFixedCards) {
    _settingsFixedCards = [...content.querySelectorAll(":scope > .settings-section")];
  }
  for (const h of content.querySelectorAll(".settings-view-group")) h.remove();
  const rank = (sec) => {
    const at = groups.findIndex((g) => g.id === (sec.dataset.group || "system"));
    return (at < 0 ? groups.length : at) * 2 + (_settingsFixedCards.includes(sec) ? 1 : 0);
  };
  const now = [...content.querySelectorAll(".settings-section")];
  const want = now.map((sec, i) => [rank(sec), i, sec])
    .sort((a, b) => a[0] - b[0] || a[1] - b[1]).map((row) => row[2]);
  if (want.some((sec, i) => sec !== now[i] || sec.parentElement !== form)) {
    for (const sec of want) form.appendChild(sec);
  }
  for (const g of groups) {
    const first = want.find((sec) => (sec.dataset.group || "system") === g.id
      && sec.classList.contains("active") && !sec.hidden && !sec.classList.contains("sec-hidden"));
    if (!first) continue;
    const head = el("h3", "settings-view-group", g.label);
    head.dataset.group = g.id;
    form.insertBefore(head, first);
  }
}

/* ---------------- The control, the notes ---------------- */

// Redraws the page after a change made here. Set by setupSettingsViews.
let _settingsViewRedraw = () => {};

/** Focus the button of the view in force. For a button that its own click removes. */
function focusSettingsView() {
  const pressed = document.querySelector('#settings-views [aria-pressed="true"]');
  if (pressed) pressed.focus();
}

/** Mark the pressed view button and label the Edit button. */
export function paintSettingsViewControl() {
  for (const b of document.querySelectorAll("#settings-views [data-view]")) {
    b.disabled = !_settingsViewKnown;
    b.setAttribute("aria-pressed", String(_settingsViewKnown && b.dataset.view === _settingsView));
  }
  const edit = $("settings-view-edit");
  if (!edit) return;
  edit.hidden = _settingsView !== "custom";
  edit.textContent = t(_settingsViewEditing ? "settings.view.done" : "settings.view.edit");
  edit.classList.toggle("btn-primary", _settingsViewEditing);
  edit.classList.toggle("btn-secondary", !_settingsViewEditing);
}

/** The line above the settings: how many are ticked while editing, or what to do
 *  in a Custom view without a tick. Empty while *searching*. */
export function paintSettingsViewNote(searching = false) {
  const note = $("settings-view-note");
  if (!note) return;
  if (_settingsViewEditing) {
    note.replaceChildren(el("div", "sub", tn("settings.view.editHint", _settingsTicks.size)));
  } else if (_settingsView === "custom" && !_settingsTicks.size && !searching) {
    const box = emptyState("settings", t("settings.view.empty"), t("settings.view.emptyHint"));
    const start = el("button", "btn-secondary", t("settings.view.startBasic"));
    start.type = "button";
    start.onclick = () => { startCustomFromBasic(); _settingsViewRedraw(); focusSettingsView(); };
    box.appendChild(start);
    note.replaceChildren(box);
  } else {
    note.replaceChildren();
  }
  note.hidden = !note.firstChild;
}

/** The line below the settings of a Basic section: how many more it has. *count* 0
 *  removes it. */
export function paintSettingsViewFoot(count) {
  const foot = $("settings-view-foot");
  if (!foot) return;
  foot.hidden = !(_settingsView === "basic" && count > 0);
  if (foot.hidden) { foot.replaceChildren(); return; }
  const show = el("button", "btn-secondary", t("settings.view.showMore"));
  show.type = "button";
  show.onclick = () => {
    setSettingsView("advanced");
    _settingsViewRedraw();
    focusSettingsView();
  };
  foot.replaceChildren(el("span", "", tn("settings.view.more", count)), show);
}

/** Wire the view control. *redraw()* applies the view to the page; it also runs when a
 *  card or a part of one is offered or withdrawn after the page was drawn. */
export function setupSettingsViews(redraw) {
  _settingsViewRedraw = redraw;
  for (const b of document.querySelectorAll("#settings-views [data-view]")) {
    b.onclick = () => { setSettingsView(b.dataset.view); redraw(); };
  }
  const edit = $("settings-view-edit");
  if (edit) edit.onclick = () => { setSettingsViewEditing(!_settingsViewEditing); redraw(); };
  const head = document.querySelector(".settings-head");
  if (head && typeof ResizeObserver === "function") {
    new ResizeObserver(() => {
      if (head.offsetHeight) head.parentElement.style.setProperty("--settings-head-height", `${head.offsetHeight}px`);
    }).observe(head);
  }
  const content = $("settings-content");
  if (content) {
    const parts = ".settings-section, [data-view-item], [data-view-with], [data-view-box]";
    new MutationObserver((changes) => {
      if (changes.some((c) => c.target.matches(parts) && (c.oldValue === null) === c.target.hidden)) redraw();
    }).observe(content, { subtree: true, attributes: true, attributeOldValue: true, attributeFilter: ["hidden"] });
  }
  const pick = $("settings-help");
  if (pick) pick.onchange = () => setSettingsHelp(pick.value);
  addShortHelpToCards();
  paintSettingsViewControl();
  paintSettingsHelp();
}
