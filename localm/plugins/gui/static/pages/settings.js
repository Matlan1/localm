// SPDX-License-Identifier: AGPL-3.0-or-later
/* localm GUI - Settings page. */
"use strict";

// --- ES module imports ---
import { pickDirectory, pickFile } from "../app/picker.js";
import { pluginActive, signOutSession } from "../app/init.js";
import { $, applyChatBackground, authHeaders, clearImageProxyCache, confirmDanger, confirmDangerAsync, copyTextWithFeedback, el, fileToAvatarDataUri, fileToBackgroundDataUri, keepReason, openModal, pluginEntry, promptText, refreshCsrf, reloadApp, safeAvatarImageSrc, SHELL_TOKEN, showInlineError, streamJob, toast, whileBusy } from "../app/helpers.js";
import { chat, refreshCtxLimit } from "../app/chat.js";
import { buildServicesList } from "../app/search-services.js";
import { onLanguageReload, t, tn, tOr, tOrFirst } from "../app/i18n.js";
import { emptyState } from "../app/icons.js";
import { keyGateErrorText, loginWithKeyResult, modelCache, startModelText } from "../app/models-sidebar.js";
import { samplerPanel, samplerSearchText } from "../app/samplers.js";
import { buildScheduleAnswers, noteGeneralAnswer } from "../app/schedule-answers.js";
import { addSimpleForms } from "../app/settings-simple.js";
import { showView } from "../app/tabs.js";
import { openRemoveWindow } from "./models-remove.js";
import { nativeModelSelect } from "../app/native-models.js";
import { applyServerTtsConfig, browserVoiceOverride, caps, capsReady, clearBrowserVoiceOverride, keyLacks, refreshBackendInfo, refreshPerfEstimate, pluginReadable, reloadActiveModelAfterSave, syncIndexSpaceHint, syncPerfCtxHelp, ttsProvider } from "../app/settings-perf.js";
import { adoptSettingsView, applySettingsView, paintSettingsViewFoot, paintSettingsViewNote, revealSettings, settingItemName, settingsViewChanges, shortHelpFor, settingsViewStacked, setupSettingsViews, stackSettings, unstackSettings } from "../app/settings-views.js";
import { NOT_ASKED, keyCannotText, mayDo, checkText, pageText, failureText } from "../app/remedies.js";

/* ================================================================ */
/*  Settings page                                                    */
/* ================================================================ */

// The settings form is schema-driven: it fetches /v1/config/schema (the typed
// CORE_FIELDS metadata with each non-secret field's current value as its
// `default`) and renders the right control per field - a <select> for a fixed
// choice set, a checkbox for a bool, a number input with min/max, a masked
// input for a secret, a comma-edited LIST sent back as a JSON array. Fields the
// schema marks widget=hidden (plugins_enabled / plugins) are never rendered:
// they are plugin STATE managed by the Plugins page. Save PATCHes native types
// (numbers/bools/arrays).

// The schema field list from the last successful fetch, keyed by field for the
// save pass. Each entry mirrors a control: { field, read() }.
export let _settingsControls = [];
// Monotonic token so overlapping refreshes do not both render.
export let _settingsRenderToken = 0;
// The top-level GROUP the user is on (a group id below). Survives re-renders so
// saving a section keeps you on its group. Null = use the default (first) group.
export let _activeSettingsGroup = null;

// Top-level settings groups, in nav order. Every .settings-section is assigned to
// one of these via its data-group attribute (static cards carry it in index.html;
// schema + media sections get it set when rendered). A group nav link shows all of
// its sections stacked; conditionally-hidden cards (Updates/Issues via the `hidden`
// attribute, the owner-gated keys card via .sec-hidden) do not appear inside their
// group until they apply.
export const SETTINGS_GROUPS = [
  { id: "model",    label: "Model" },
  { id: "server",   label: "Server & network" },
  { id: "security", label: "Security" },
  { id: "plugins",  label: "Plugins" },
  { id: "media",    label: "Media" },
  { id: "privacy",  label: "Privacy & data" },
  { id: "system",   label: "System" },
];

// Per-section icon + category-colour class for the settings nav (icon names from
// app/icons.js; the `cat-*` class drives the hue via --nav-cat in style.css).
export const SETTINGS_NAV_META = {
  model:    { icon: "sliders",  cat: "cat-blue" },
  server:   { icon: "web",      cat: "cat-cyan" },
  security: { icon: "key",      cat: "cat-amber" },
  plugins:  { icon: "plugins",  cat: "cat-violet" },
  media:    { icon: "studio",   cat: "cat-teal" },
  privacy:  { icon: "memory",   cat: "cat-green" },
  system:   { icon: "settings", cat: "cat-slate" },
};

/** A .card-head (category icon + the section's h3) for a schema/plugin settings
 *  section. The h3 keeps its .settings-section-head class and text; the icon and
 *  hue follow the section's top-level group (SETTINGS_NAV_META). */
export function settingsSectionHead(heading, groupId) {
  const head = el("div", "card-head");
  const nav = SETTINGS_NAV_META[groupId] || {};
  head.appendChild(iconEl(nav.icon || "settings", "ic cat-ic " + (nav.cat || "cat-slate")));
  const txt = el("div", "card-head-text");
  txt.appendChild(el("h3", "settings-section-head", heading));
  head.appendChild(txt);
  return head;
}

/** A smaller .card-head for a sub-panel nested one level down inside a settings
 *  section (a "Shared"/"Advanced"/"Experimental" box, or the managed-ComfyUI
 *  panel): a category-hued icon plus the sub-head's own .media-sub-head <h4>. */
function subCardHead(heading, iconName, cat) {
  const head = el("div", "card-head");
  head.appendChild(iconEl(iconName, "ic cat-ic " + cat));
  const txt = el("div", "card-head-text");
  txt.appendChild(el("h4", "media-sub-head", heading));
  head.appendChild(txt);
  return head;
}

// Which top-level group a core schema `group` string belongs to. The Media
// section is its own top-level group (built directly with dataset.group =
// "media", not looked up here). This map is TOTAL: every `group` the schema can
// produce is listed, and an unmapped one warns before falling back to "system"
// (see settingsTopGroupFor).
export const CORE_GROUP_TO_TOP = {
  Engine: "model", Timeouts: "model", Chat: "model", Models: "model",
  Embeddings: "model",
  Server: "server", Network: "server",
  Security: "security",
  Plugins: "plugins", Coder: "plugins", Knowledge: "plugins", Voice: "plugins",
  Privacy: "privacy", Memory: "privacy", Diagnostics: "privacy",
  Updates: "system", "Bug reports": "system", General: "system",
  Media: "media", Desktop: "system",
};

/** The nav group for a core section, complaining loudly about an unmapped group
 *  instead of quietly parking it in System. A new schema group with no entry above
 *  is a bug in this file, and it should be visible the first time it renders. */
export function settingsTopGroupFor(group) {
  const top = CORE_GROUP_TO_TOP[group];
  if (top) return top;
  console.warn(`[settings] group "${group}" has no CORE_GROUP_TO_TOP entry; `
    + `showing it under System. Add it to CORE_GROUP_TO_TOP.`);
  return "system";
}

// Friendlier per-section headings once grouped (the schema `group` string is left
// unchanged, so section ids + validation are untouched - this is display only). An
// empty string means render NO heading: used for the lone require_auth toggle and
// the Privacy persistence block, which are the primary content of their group and
// would only repeat the group name.
// Every group gets a REAL heading. The two empty strings that used to live here
// (Security, Privacy) meant settings.js:1133 appended no .card-head at all, so the
// canon surface violated its own design rule 4 ("no card shows a bare grey title")
// in exactly the two sections this overhaul splits. An empty heading is no longer
// representable: each group below is named for what is under it.
//
// Note Server's heading is no longer "Network". That collided with the group
// literally CALLED Network (the net_* egress policy), so the page had two different
// panels a user could reasonably call Network and the search box indexed both.
//
// Catalog key per group (a function, not a plain object: a module-level object
// literal would freeze this in English forever, the same trap as models.js's
// EMBED_LABELS). English text is the fallback for a schema `group` this map
// does not recognise (SETTINGS_GROUPS' own catalog keys cover that case via
// t()/settingsTopGroupFor elsewhere; this one is display-only per group).
const CORE_SECTION_HEADING_KEY = {
  Engine: "settings.sectionHeading.engine",
  Timeouts: "settings.sectionHeading.timeouts",
  Chat: "settings.sectionHeading.chat",
  Models: "settings.sectionHeading.models",
  Embeddings: "settings.sectionHeading.embeddings",
  Server: "settings.sectionHeading.server",
  Network: "settings.sectionHeading.network",
  Security: "settings.sectionHeading.security",
  Plugins: "settings.sectionHeading.plugins",
  Privacy: "settings.sectionHeading.privacy",
  Memory: "settings.sectionHeading.memory",
  Diagnostics: "settings.sectionHeading.diagnostics",
  Updates: "settings.sectionHeading.updates",
  "Bug reports": "settings.sectionHeading.bugReports",
  General: "settings.sectionHeading.general",
  Coder: "settings.sectionHeading.coder",
  Knowledge: "settings.sectionHeading.knowledge",
  Voice: "settings.sectionHeading.voice",
  Desktop: "settings.sectionHeading.desktop",
};

export function coreSectionHeading(group) {
  const key = CORE_SECTION_HEADING_KEY[group];
  return key ? t(key) : undefined;
}

/** The top-level group id a section element belongs to (defaults to "system"). */
export function sectionTopGroup(sec) {
  return (sec && sec.dataset && sec.dataset.group) || "system";
}

// R10: track which setting inputs the user edited so we can warn before leaving
// with unsaved changes. A control that is re-rendered (full settings refresh, or
// the per-subsection media re-render in R12) disconnects its old node from the
// DOM; the isConnected check below makes those stop counting, so the signal stays
// honest without any per-save bookkeeping.
export const _dirtySettings = new Set();
export function markSettingDirty(input) { _dirtySettings.add(input); }

/** Schema controls by their dirty anchor node. A marked node found here counts
 *  as dirty only while its control's value differs from the value it shows as
 *  saved. */
const _controlByNode = new WeakMap();

/** True when two read() results are the same setting value: blank, null and
 *  undefined compare equal; arrays compare by content. */
export function sameSettingValue(a, b) {
  const norm = (v) => (v === undefined || v === null || v === "" ? null : v);
  return JSON.stringify(norm(a)) === JSON.stringify(norm(b));
}

/** True when a control's current value differs from the value it was drawn
 *  with, or last saved with. A secret compares strictly, so "" (clear it)
 *  differs from nothing entered. A control without a recorded `shown` value
 *  counts as changed whenever it has a value. */
export function settingControlChanged(ctrl) {
  const cur = ctrl.read();
  if (!("shown" in ctrl)) return cur !== undefined;
  if (ctrl.field && ctrl.field.widget === "secret") return cur !== ctrl.shown;
  return !sameSettingValue(cur, ctrl.shown);
}

export function settingsDirty() {
  for (const n of _dirtySettings) {
    if (!n.isConnected) continue;
    const ctrl = _controlByNode.get(n);
    if (!ctrl || settingControlChanged(ctrl)) return true;
  }
  return false;
}
window.settingsDirty = settingsDirty;

// True when a first plugin-list answer arrived while the open Settings page held
// unsaved edits: the page renders again once it is clean (saved or discarded).
let _renderWhenClean = false;

/** Render the open Settings page again when a first plugin-list answer is
 *  waiting for it and no unsaved edit is left. */
function renderIfWaitingAndClean() {
  if (_renderWhenClean && window.isSettingsView && window.isSettingsView()
      && !settingsDirty()) {
    _renderWhenClean = false;
    refreshSettingsPage();
  }
}

// A first plugin-list answer that arrives after a failed first read renders the
// open Settings page again, at once or when its unsaved edits are saved or
// discarded.
window.addEventListener("localm:plugins-changed", (e) => {
  if (!(e.detail && e.detail.firstAnswer) || window.__localmLocked !== false) return;
  if (!(window.isSettingsView && window.isSettingsView())) return;
  _renderWhenClean = true;
  renderIfWaitingAndClean();
});

/** Run a Save click handler with the button showing a disabled "Saving..." state
 *  until the request has settled. */
function savingState(btn, work) {
  return whileBusy(btn, t("settings.saving"), work);
}

/** R09: Ctrl+S on the Settings page saves the section the user is working in.
 *  A group shows several sections stacked, so target the one holding the focused
 *  control; otherwise fall back to the first savable active section. Reuses the
 *  section's own Save button (all validation/PATCH logic). Returns true on save. */
export function saveActiveSettingsSection() {
  const content = $("settings-content");
  if (!content) return false;
  const savable = (sec) => sec && sec.classList.contains("active")
    && !sec.classList.contains("sec-hidden") && !sec.hidden
    && (sec.querySelector(".settings-section-save") || sec.querySelector(".actions .btn-primary"));
  let sec = document.activeElement && document.activeElement.closest
    ? document.activeElement.closest(".settings-section") : null;
  if (!savable(sec)) {
    sec = [...content.querySelectorAll(".settings-section.active")].find(savable) || null;
  }
  if (!sec) return false;
  const save = sec.querySelector(".settings-section-save") ||
               sec.querySelector(".actions .btn-primary");
  if (!save) return false;
  save.click();
  return true;
}
window.saveActiveSettingsSection = saveActiveSettingsSection;

/** settings_schema.py field keys are snake_case (binary_dir); catalog keys
 *  follow this app's own camelCase convention (settings.field.binaryDir.*),
 *  matching every other namespace in the catalog - so a server field key is
 *  never used verbatim as (part of) a catalog key. */
function settingsFieldCatalogKey(fieldKey) {
  return fieldKey.replace(/_([a-z0-9])/g, (_, c) => c.toUpperCase());
}

/** A field's label or help (`part`) from the catalog. A field that sets
 *  `catalog_scopes` (media and tts fields, whose plain keys are shared with
 *  other plugins' fields) looks up only `settings.field.<scope>.<key>.<part>`
 *  for each scope in order; any other field uses `settings.field.<key>.<part>`.
 *  Falls back to the server-supplied text. */
function fieldCatalogText(field, part, fallback) {
  const ck = settingsFieldCatalogKey(field.key);
  const scopes = field.catalog_scopes;
  const keys = scopes && scopes.length
    ? scopes.map(s => `settings.field.${s}.${ck}.${part}`)
    : [`settings.field.${ck}.${part}`];
  return tOrFirst(keys, fallback);
}

/** Add the explanation of *field* to its row *wrap*, with its short form when the
 *  catalog has one. A select whose options have a sentence of their own in the catalog
 *  (`option.<value>.says`) shows the one of the option picked in *input*; `field.says` has
 *  the ones that say something else now, by option. */
function appendFieldHelp(wrap, field, input) {
  if (!field.help) return;
  const says = () => (field.says || {})[input.value]
    || fieldCatalogText(field, `option.${input.value}.says`, "");
  if (field.options && input && says()) {
    const line = el("div", "sub", says());
    shortHelpFor(line, "");
    input.addEventListener("change", () => { line.textContent = says(); });
    wrap.appendChild(line);
    return;
  }
  const full = el("div", "sub", fieldCatalogText(field, "help", field.help));
  wrap.appendChild(full);
  const brief = fieldCatalogText(field, "short", "");
  const short = shortHelpFor(full, brief === full.textContent ? "" : brief);
  if (short) wrap.appendChild(short);
}

/** Add the explanation with the catalog key *key*, and its short form `<key>.short`,
 *  to *box*. */
function appendCardHelp(box, key) {
  const full = el("div", "sub", t(key));
  box.append(full, shortHelpFor(full, t(key + ".short")));
}

/** Build one labelled control for a schema field. Returns { field, read } or
 *  null for HIDDEN fields (never rendered). */
let _settingControlSeq = 0;

/** Offer the ids field.suggest answers in the text box, which still takes any
 *  typed value. They are asked for when the box is first focused; a list that
 *  cannot be read is said under the box. */
function offerModelIds(field, input, wrap) {
  const list = document.createElement("datalist");
  list.id = `suggest-${field.key}-${++_settingControlSeq}`;
  input.setAttribute("list", list.id);
  wrap.appendChild(list);
  let asked = false;
  input.addEventListener("focus", async () => {
    if (asked) return;
    asked = true;
    let data = null;
    try {
      const r = await fetch(field.suggest, { headers: authHeaders() });
      if (r.ok) data = await r.json();
    } catch (e) {
      console.warn("model ids not read", e);
    }
    if (!data) {
      asked = false;
      return;
    }
    for (const id of data.models || []) {
      const option = document.createElement("option");
      option.value = id;
      list.appendChild(option);
    }
    if (data.problem) wrap.appendChild(el("div", "sub", data.problem));
  });
}

/** The rows of the installed chat models; empty when they cannot be read. */
async function chatModelRows() {
  try {
    const r = await fetch("/api/models?type=llm", { headers: authHeaders() });
    const models = r.ok ? (await r.json()).models : null;
    return Array.isArray(models) ? models : [];
  } catch { return []; }
}

/** The text of option *opt* of the select *field*: its own words in the catalog, else the
 *  words any setting uses for it, else the option itself (a name or a number). The options
 *  of start_model are model names except the first two, with why one cannot load behind it. */
function optionText(field, opt) {
  if (field.key === "start_model") {
    const problem = opt === field.default ? field.problem : field.missing?.has(opt) && "file";
    if (opt === ":last" && field.last) {
      return t("settings.field.startModel.option.lastNamed", { name: startModelText(field.last, problem) });
    }
    return opt.startsWith(":") ? fieldCatalogText(field, `option.${opt.slice(1)}`, opt) : startModelText(opt, problem);
  }
  return fieldCatalogText(field, `option.${opt}`,
    opt === "" ? t("settings.field.inheritOption") : tOrFirst([`settings.option.${opt}`], opt));
}

export function buildSettingControl(field) {
  if (field.widget === "hidden") return null;
  const value = field.default;     // current value (omitted for secrets)
  // True when the current value is STILL the factory default (never saved, or
  // saved back to exactly what it already was) - see settings_schema.py's
  // schema_json() for why this needs its OWN field instead of comparing
  // `value` to some remembered constant: `default` is the CURRENT value, which
  // after a save IS the user's override, so only a separately-sourced
  // `shipped_default` (always DEFAULT_CONFIG) can tell the two apart
  // (NEW-DEFAULT-VALUE-PLACEHOLDER). Media per-plugin fields never set
  // shipped_default (renderMediaSubsection builds a plain object literal
  // without it), so this is always false for them - their own
  // `.media-inherited` mechanism is untouched by this.
  // A field with `chosen` tells a choice from the default by itself: chosen at
  // the default value it renders solid, and a cleared box unsets it.
  const keepsChoice = typeof field.chosen === "boolean";
  const isShippedDefault = field.shipped_default !== undefined
    && value === field.shipped_default && field.chosen !== true;

  const wrap = el("div");
  wrap.dataset.fieldKey = field.key;   // so cross-field wiring can find a control
  wrap.dataset.viewItem = settingItemName(field);
  const label = el("label", "",
    fieldCatalogText(field, "label", field.label || field.key));
  label.title = field.key;
  let statusTag = null;
  if (field.widget === "secret") {
    const isConfigured = !!(field.is_set || field.is_override);
    if (field.status_unknown) {
      statusTag = el("span", "secret-status-tag is-unknown");
      statusTag.textContent = t("settings.field.secretUnknownTag");
    } else {
      statusTag = el("span", "secret-status-tag" + (isConfigured ? " is-set" : ""));
      statusTag.textContent = field.env_set
        ? t("settings.field.secretEnvTag")
        : (isConfigured ? t("settings.field.secretConfiguredTag") : t("settings.field.secretNotSetTag"));
    }
    label.appendChild(statusTag);
  }
  wrap.appendChild(label);

  let input;
  let read;
  let secretClearBtn = null;
  switch (field.widget) {
    case "select": {
      input = document.createElement("select");
      for (const opt of field.options || []) {
        const o = document.createElement("option");
        o.value = opt;
        o.textContent = optionText(field, opt);
        input.appendChild(o);
      }
      input.value = value == null ? "" : String(value);
      // A field with `chosen` keeps a pick of the default's own option: until
      // it is chosen, a leading "default (X)" option is shown, so picking X is
      // a change that is saved.
      if (keepsChoice && !(field.options || []).includes("")) {
        if (!field.chosen) {
          const o = document.createElement("option");
          o.value = "";
          o.textContent = t("settings.field.defaultChoice",
            { value: optionText(field, String(field.shipped_default)) });
          input.insertBefore(o, input.firstChild);
          input.value = "";
          input.classList.add("auto-detected");
        }
        const shownChoice = input.value;
        read = () => {
          const v = input.value;
          return v === "" || v === shownChoice ? undefined : v;
        };
        break;
      }
      // A dropdown always shows SOME selected option - there is no blank state
      // to hide the default behind the way a number/text box has - so the
      // GREY CUE is visual-only (reusing/extending .auto-detected, see
      // style.css). The SAVE PAYLOAD still needs the same omit-when-unchanged
      // contract NUMBER/TEXT get, though, or the grey styling would be lying:
      // without this, selecting nothing and merely saving some OTHER field in
      // the same section would silently pin this untouched default as an
      // explicit override (still displayed grey, but no longer actually
      // inheriting - a future DEFAULT_CONFIG change would then leave this
      // install stuck on the old value while its own UI keeps claiming
      // "default"). Compare against the option shown at RENDER time, not a
      // live "still equals shipped_default" check - correct either way here
      // since isShippedDefault was already true, but this is the same shape
      // as the number/text branches: a value genuinely unchanged from what
      // was shown is a no-op, independent of whether the user's mouse ever
      // touched the control.
      if (isShippedDefault && !["start_model", "thinking"].includes(field.key)) {
        input.classList.add("auto-detected");
      }
      const shownAsDefault = isShippedDefault ? input.value : null;
      read = () => {
        const v = input.value;
        if (shownAsDefault !== null && v === shownAsDefault) return undefined;
        return v === "" ? null : v;
      };
      break;
    }
    case "toggle": {
      input = document.createElement("input");
      input.type = "checkbox";
      input.checked = !!value;
      input.style.width = "auto";
      read = () => input.checked;
      break;
    }
    case "number": {
      input = document.createElement("input");
      input.type = "number";
      if (field.min != null) input.min = field.min;
      if (field.max != null) input.max = field.max;
      input.step = field.step != null
        ? field.step
        : (Number.isInteger(value) ? "1" : "0.05");
      // Still the factory default: leave the box BLANK with the value shown as
      // a native placeholder (exactly the chat-drawer / image-gen pattern),
      // rather than a solid value indistinguishable from something the user
      // typed.
      if (value != null && isShippedDefault) input.placeholder = t("settings.field.defaultPlaceholder", { value });
      else if (value != null) input.value = value;
      // A blanked box that held a saved override resets that field to its
      // shipped default (null for a nullable field); a blank box that showed
      // the default sends nothing.
      const blankValue = value != null && field.shipped_default !== undefined
        && value !== field.shipped_default ? field.shipped_default : undefined;
      read = () => (input.value.trim() === "" ? blankValue : Number(input.value));
      break;
    }
    case "secret": {
      input = document.createElement("input");
      input.type = "password";
      input.value = "";                 // never prefill a real secret
      let willClear = false;
      const isUnknown = !!field.status_unknown;
      const isConfigured = !isUnknown && !!(field.is_set || field.is_override);
      const isEnv = !isUnknown && !!field.env_set;

      const configuredPlaceholder = t("settings.field.secretConfiguredPlaceholder");
      const envPlaceholder = t("settings.field.secretEnvPlaceholder");
      const notSetPlaceholder = t("settings.field.secretNotSetPlaceholder");
      const willClearPlaceholder = t("settings.field.secretWillClearPlaceholder");
      const unknownPlaceholder = t("settings.field.secretUnknownPlaceholder");

      if (isUnknown) {
        input.placeholder = unknownPlaceholder;
      } else if (isEnv) {
        input.placeholder = envPlaceholder;
      } else if (isConfigured) {
        input.placeholder = configuredPlaceholder;
      } else {
        input.placeholder = notSetPlaceholder;
      }

      if (isConfigured && !isEnv) {
        secretClearBtn = el("button", "btn-secondary secret-clear-btn", t("settings.field.secretClearButton"));
        secretClearBtn.type = "button";
        secretClearBtn.title = t("settings.field.secretClearTitle");
        secretClearBtn.onclick = () => {
          willClear = !willClear;
          if (willClear) {
            input.value = "";
            input.placeholder = willClearPlaceholder;
            if (statusTag) {
              statusTag.textContent = t("settings.field.secretWillClearTag");
              statusTag.className = "secret-status-tag is-clearing";
            }
            secretClearBtn.textContent = t("settings.field.secretUndoButton");
            secretClearBtn.title = t("settings.field.secretUndoTitle");
          } else {
            input.placeholder = configuredPlaceholder;
            if (statusTag) {
              statusTag.textContent = t("settings.field.secretConfiguredTag");
              statusTag.className = "secret-status-tag is-set";
            }
            secretClearBtn.textContent = t("settings.field.secretClearButton");
            secretClearBtn.title = t("settings.field.secretClearTitle");
          }
          markSettingDirty(input);
        };
      }

      input.addEventListener("input", () => {
        if (input.value.trim()) {
          willClear = false;
          if (statusTag) {
            statusTag.textContent = t("settings.field.secretNewValueTag");
            statusTag.className = "secret-status-tag is-set";
          }
          if (secretClearBtn) {
            secretClearBtn.textContent = t("settings.field.secretClearButton");
            secretClearBtn.title = t("settings.field.secretClearTitle");
          }
        } else if (isConfigured && !isEnv) {
          if (!willClear) {
            if (statusTag) {
              statusTag.textContent = t("settings.field.secretConfiguredTag");
              statusTag.className = "secret-status-tag is-set";
            }
            input.placeholder = configuredPlaceholder;
          }
        } else if (isUnknown) {
          if (statusTag) {
            statusTag.textContent = t("settings.field.secretUnknownTag");
            statusTag.className = "secret-status-tag is-unknown";
          }
          input.placeholder = unknownPlaceholder;
        } else {
          if (statusTag) {
            statusTag.textContent = isEnv
              ? t("settings.field.secretEnvTag")
              : t("settings.field.secretNotSetTag");
            statusTag.className = "secret-status-tag" + (isEnv ? " is-set" : "");
          }
          input.placeholder = isEnv ? envPlaceholder : notSetPlaceholder;
        }
      });

      read = () => {
        if (willClear) return "";
        const v = input.value.trim();
        return v === "" ? undefined : v;
      };
      break;
    }
    case "list": {
      if (field.key === "web_search_services") {
        const list = buildServicesList(field.options || [], value,
          { onChange: () => markSettingDirty(list.node) });
        wrap.appendChild(list.node);
        appendFieldHelp(wrap, field);
        const servicesCtrl = {
          field, node: wrap, read: list.read, shown: list.read(),
          write: (v) => { list.write(v); markSettingDirty(list.node); },
        };
        _controlByNode.set(list.node, servicesCtrl);
        list.load();
        return servicesCtrl;
      }
      if ((field.options || []).length) {
        const box = el("div", "option-list");
        const boxes = field.options.map((opt) => {
          const row = el("label", "inline-check");
          const check = document.createElement("input");
          check.type = "checkbox";
          check.value = opt;
          check.dataset.key = field.key;
          check.checked = Array.isArray(value) && value.includes(opt);
          check.addEventListener("change", () => markSettingDirty(check));
          row.append(check, " " + fieldCatalogText(field, `option.${opt}`, opt));
          box.appendChild(row);
          return check;
        });
        read = () => boxes.filter((c) => c.checked).map((c) => c.value);
        const write = (v) => {
          for (const c of boxes) c.checked = Array.isArray(v) && v.includes(c.value);
          markSettingDirty(boxes[0]);
        };
        wrap.appendChild(box);
        appendFieldHelp(wrap, field);
        const optionsCtrl = { field, node: wrap, read, write, shown: read() };
        for (const c of boxes) _controlByNode.set(c, optionsCtrl);
        return optionsCtrl;
      }
      input = document.createElement("input");
      input.type = "text";
      input.value = Array.isArray(value) ? value.join(", ") : (value ?? "");
      input.placeholder = t("settings.field.listPlaceholder");
      read = () => input.value.split(",").map((s) => s.trim()).filter(Boolean);
      break;
    }
    case "pathlist": {
      // A list of server-disk FOLDERS, edited as add/remove rows each with a
      // Browse button (the shared folder picker). Like the FOLDER/PATH controls,
      // it is hidden from a caller without host filesystem access - they cannot
      // browse or set server paths; the server still enforces on write.
      if (caps.fsAccess !== "host") return null;
      // The list container is the dirty anchor: a removed row's <input> is
      // disconnected (so settingsDirty ignores it), but `list` stays in the DOM,
      // so marking IT keeps the unsaved-changes signal honest across add/remove.
      const folders = folderList(fieldCatalogText(field, "pickTitle", t("settings.field.pathlistPickTitle")),
        () => markSettingDirty(folders.list), field.key);
      const list = folders.list, write = (v) => { folders.write(v); markSettingDirty(list); };
      folders.write(value);
      read = folders.read;
      wrap.append(list, folders.add);
      appendFieldHelp(wrap, field);
      const listCtrl = { field, node: wrap, read, write, shown: read() };
      _controlByNode.set(list, listCtrl);
      return listCtrl;
    }
    case "textarea": {   // free-form multi-line (e.g. the default system prompt)
      input = document.createElement("textarea");
      input.rows = 4;
      input.spellcheck = false;
      input.value = value ?? "";
      // Blank is a real, savable value here ("Empty = no default system
      // prompt" - the field's own default IS ""), not a leave-unchanged
      // sentinel like a SECRET field's blank box. Preserve the text's own
      // line breaks otherwise.
      read = () => input.value;
      break;
    }
    default: {   // text / folder / path
      input = document.createElement("input");
      input.type = "text";
      const stored = value ?? "";
      const auto = field.auto || "";   // resolved path for a blank auto-detect field
      if (!stored && auto) {
        // "Blank = auto-detect" used to leave the box EMPTY, hiding what was
        // actually in use. Show the auto-detected path (greyed) so the field is
        // never blank; read() returns null while it is unchanged, so saving
        // keeps the value dynamic (auto) instead of pinning a stale path.
        input.value = auto;
        input.classList.add("auto-detected");
        input.dataset.auto = auto;
        input.addEventListener("input", () => {
          input.classList.toggle("auto-detected", input.value === auto);
        });
        read = () => {
          const v = input.value.trim();
          // Unchanged auto (or cleared back to blank) -> omit from the PATCH, so
          // the field stays dynamic (auto-detect) instead of being pinned.
          if (v === auto || v === "") return undefined;
          return v;
        };
      } else if (isShippedDefault && stored) {
        // Still the shipped default (e.g. mdns_name="localm",
        // embedding_model="bge-small-en-v1.5") - same treatment as the
        // auto-detect branch above: show it as a placeholder, not a solid
        // value, and treat "still blank or still exactly the default text" as
        // no change. Safe by construction: this branch only runs when the
        // CURRENT value already equals the shipped default, so there is
        // nothing customized to lose - a genuinely customized value (the
        // common "clear it back to empty" case) always takes the plain `else`
        // branch below instead, whose null-on-blank explicit-clear semantics
        // are completely untouched by this branch's existence.
        input.placeholder = t("settings.field.defaultPlaceholder", { value: stored });
        // With `chosen` the default's own text is a choice.
        read = () => {
          const v = input.value.trim();
          if (keepsChoice) return v || null;
          if (v === "" || v === stored) return undefined;
          return v;
        };
      } else {
        input.value = stored;
        // A cleared box returns the field to its shipped default (null when
        // that default is blank, or when null unsets the field).
        const cleared = typeof field.shipped_default === "string" && field.shipped_default
          && !keepsChoice ? field.shipped_default : null;
        read = () => (input.value.trim() === "" ? cleared : input.value.trim());
      }
      break;
    }
  }
  input.dataset.key = field.key;
  // Ties the label to this control, so the label names it for assistive tech.
  input.id = `setting-${++_settingControlSeq}-${field.key}`;
  label.htmlFor = input.id;
  // R10: editing any control marks the page dirty (programmatic value-setting
  // above does not fire these events, so building a control stays clean).
  input.addEventListener("input", () => markSettingDirty(input));
  input.addEventListener("change", () => markSettingDirty(input));
  // R11: set this control's value (used by the media "Copy from" prefill). Mirrors
  // each widget's read() format, drops the greyed auto-detect look, and fires
  // change so the dirty tracker (R10) and the per-field save diff both see it.
  const write = (v) => {
    if (input.type === "checkbox") input.checked = !!v;
    else if (Array.isArray(v)) input.value = v.join(", ");
    else input.value = v == null ? "" : String(v);
    // A select without a blank option goes back to the option shown as saved.
    if (input.tagName === "SELECT" && input.selectedIndex < 0) input.value = String(value);
    input.classList.remove("auto-detected");
    if (field.widget === "secret" && statusTag && input.value) {
      statusTag.textContent = t("settings.field.secretNewValueTag");
      statusTag.className = "secret-status-tag is-set";
    }
    input.dispatchEvent(new Event("change", { bubbles: true }));
  };
  // FOLDER / PATH fields get a "Browse..." button wired to the existing
  // directory picker, so the user does not have to type a path by hand (U10).
  // TAGGING ONLY - never guess from the label or the key spelling (NEW-M-BROWSE
  // said "tagging beats guessing"; the guessing was left in as a fallback and
  // over-matched into six fields that are not paths at all).
  //
  // The old heuristic also matched `lbl.includes("file"/"folder"/"dir"/"cmd")` and
  // the key suffixes `_path`/`_file`/`_dir`. Measured 2026-08-13, that flagged
  // import_max_depth (number, "Folder import depth"), autoprune_missing_models
  // (toggle, "...missing files"), coder_grep_max_per_file (number - matched the
  // KEY suffix as well as the label), coder_grep_max_file_bytes (number),
  // rag_indexing_mode (select, "Indexing folder rule") and
  // rag_classify_unknown_files (toggle). Each got a "Browse..." button it has no
  // use for, and - because the gate below hides a path field until capabilities
  // load - each vanished entirely from a cold render, taking the whole Knowledge
  // section with it.
  //
  // A widget/accepts_* flag is the field's own declaration and cannot drift with
  // wording, so the set is exactly right by construction: only path, folder and
  // pathlist widgets browse. Verified this loses no control that has a picker
  // today (binary_dir, rag_allowed_roots, rag_denied_roots, comfy_workdir,
  // comfy_output_dir all declare a path widget).
  const isPath = field.widget === "path" || !!field.accepts_path;
  const isDir = field.widget === "folder" || !!field.accepts_dir;
  // A host-path / folder field is server-side config: hide it entirely from a
  // caller without host filesystem access - they cannot (and should not) browse
  // or set paths on the server disk. The server still enforces on /api/fs/* and
  // the config write; this just avoids rendering a dead, confusing field.
  if ((isPath || isDir) && caps.fsAccess !== "host") return null;
  if (isPath || isDir) {
    const row = el("div", "dir-picker-row");
    const browse = el("button", "btn-secondary dir-picker-btn", t("settings.field.browse"));
    browse.type = "button";                 // never submit the settings form
    browse.dataset.browse = field.key;
    browse.onclick = async () => {
      let picked;
      if (isPath) {
        picked = await pickFile(t("picker.pickFileTitle"), input.value.trim());
      } else {
        picked = await pickDirectory(t("picker.pickDirTitle"), input.value.trim());
      }
      if (picked) { input.value = picked; input.classList.remove("auto-detected"); }
    };
    row.append(input, browse);
    wrap.appendChild(row);
  } else if (secretClearBtn) {
    const row = el("div", "dir-picker-row secret-row");
    row.append(input, secretClearBtn);
    wrap.appendChild(row);
  } else {
    wrap.appendChild(input);
  }
  if (field.suggest && input.type === "text") offerModelIds(field, input, wrap);
  if (field.key === "start_model" && field.problem) {
    const line = el("div", "sub start-model-problem", t("settings.field.startModel.startsWithout"));
    input.addEventListener("change", () => { line.hidden = input.value !== value; });
    wrap.appendChild(line);
  }
  appendFieldHelp(wrap, field, input);
  // The server port: show the LIVE bound port when it is known and differs
  // from the persisted default above (an explicit -p override, or an
  // auto-bump onto a different free port never gets written back to disk).
  // Two full templates rather than gluing a translated fragment ("the saved
  // value") into an English sentence - the fragment would stay English inside
  // an otherwise-translated sentence in any language whose word order differs.
  if (field.key === "port" && field.live_port != null && field.live_port !== value) {
    const msg = value == null
      ? t("settings.field.livePort.unknownValue", { port: field.live_port })
      : t("settings.field.livePort.knownValue", { port: field.live_port, value });
    wrap.appendChild(el("div", "sub", msg));
  }
  if (field.key === "coder_schedules") wrap.appendChild(buildScheduleAnswers());
  if (field.link) {
    const link = el("a", "settings-field-link",
      tOr(`settings.field.${settingsFieldCatalogKey(field.key)}.link.label`, field.link.label));
    link.href = field.link.url;
    link.target = "_blank";
    link.rel = "noopener";
    wrap.appendChild(link);
  }
  if (field.action) {
    const actRow = el("div", "");
    actRow.style.marginTop = "0.5rem";
    const btn = el("button", "btn-secondary",
      fieldCatalogText(field, "action.label", field.action.label));
    btn.type = "button";
    btn.onclick = async () => {
      const r = await fetch(field.action.endpoint, { method: "POST", headers: authHeaders() });
      if (r.ok) {
        toast(fieldCatalogText(field, "action.done",
          field.action.success_msg || t("settings.field.actionCompleted")));
        refreshSettingsPage();
      } else {
        const err = await r.json().catch(() => ({}));
        toast(err.detail || err.error || t("settings.field.actionFailed"), true);
      }
    };
    actRow.appendChild(btn);
    wrap.appendChild(actRow);
  }
  const ctrl = { field, node: wrap, read, write, shown: read() };
  _controlByNode.set(input, ctrl);
  return ctrl;
}

// Fetch the server-rendered key QR (owner-scope) and show the "Pair a phone"
// block. Hidden in open mode / when no key is configured (the endpoint 404s).
export async function refreshPairingQR() {
  const wrap = $("pairing"), box = $("pairing-qr");
  if (!wrap || !box) return;
  try {
    const r = mayDo("owner") ? await fetch("/api/pairing/qr", { headers: authHeaders() }) : NOT_ASKED;
    if (!r.ok) { wrap.style.display = "none"; return; }
    const svg = await r.text();   // server-rendered (qrcode) SVG, same-origin
    // Sanitize even though it is our own endpoint (defense in depth, SVG profile).
    box.innerHTML = DOMPurify.sanitize(svg, { USE_PROFILES: { svg: true, svgFilters: true } });
    wrap.style.display = "block";
  } catch {
    wrap.style.display = "none";
  }
}

// Decide what the Companion-app card shows from the server's address info
// (/api/companion) and the current page location. Returns
// { urls: [{kind, url}], hint }:
//   - urls : phone-reachable address(es) - LAN, then Tailscale - each built from
//            THIS page's own scheme + port (the server listens on one port for
//            every interface), so the card never shows the loopback address
//            (127.0.0.1 on a phone is the phone itself).
//   - hint : a one-line note when there is no reachable address to show - on the
//            default loopback bind, how to bind to the network instead.
// Pure + exported so the branches are unit-tested without a live server.
export function companionView(info, loc) {
  info = info || {};
  loc = loc || {};
  const proto = loc.protocol || "https:";
  const port = loc.port ? ":" + loc.port : "";
  const mk = (ip, kind) => ({ kind, url: proto + "//" + ip + port + "/" });
  const urls = [];
  if (info.network_bind) {
    if (info.lan) urls.push(mk(info.lan, t("settings.companion.kindLan")));
    if (info.tailscale) urls.push(mk(info.tailscale, t("settings.companion.kindTailscale")));
  }
  let hint = "";
  if (info.bind_fallback) {
    // The server REFUSED a configured network bind at startup (no strong API
    // key / TLS unavailable) and stayed on loopback. That reason outranks the
    // generic hints below: without it, setting Bind address and restarting
    // would look like it silently did nothing.
    hint = info.bind_fallback;
  } else if (!urls.length) {
    hint = info.network_bind
      ? t("settings.companion.hintNoAddress")
      : t("settings.companion.hintLoopback");
  }
  return { urls, hint };
}

// Fill the Companion-app card with the phone-reachable address(es) from
// /api/companion, or a hint when there is none yet. Best-effort: a failed fetch
// falls through to companionView's loopback-bind hint.
export async function refreshCompanion() {
  const list = $("companion-addrs"), hintEl = $("companion-hint");
  if (!list || !hintEl) return;
  let info = {};
  try {
    const r = await fetch("/api/companion", { headers: authHeaders() });
    if (r.ok) info = await r.json();
  } catch { /* offline / no endpoint - show the generic hint */ }
  const view = companionView(info, window.location);
  list.replaceChildren();
  for (const u of view.urls) {
    const li = el("li", "companion-addr");
    const a = el("a", "companion-addr-url", u.url);
    a.href = u.url; a.target = "_blank"; a.rel = "noopener";
    li.appendChild(a);
    li.appendChild(el("span", "sub companion-addr-kind", u.kind));
    list.appendChild(li);
  }
  list.style.display = view.urls.length ? "block" : "none";
  hintEl.textContent = view.hint;
  hintEl.style.display = view.hint ? "block" : "none";
  showBindFallbackNote(info.bind_fallback || "");
}

/** Show *text* in the note element *noteId* under the drawn field *fieldKey*
 *  (created on first use); remove the note when *text* is empty or the field is
 *  not drawn. */
export function setFieldNote(fieldKey, noteId, text) {
  const field = document.querySelector(`[data-field-key="${fieldKey}"]`);
  const old = document.getElementById(noteId);
  if (!text || !field) { if (old) old.remove(); return; }
  const note = old || el("div", "sub key-warn field-override-note");
  note.id = noteId;
  note.textContent = text;
  if (!old) field.appendChild(note);
}

/** Under the Bind address field: a note with *reason* (the server's
 *  bind_fallback text) when a configured network bind was not applied at
 *  startup; no note when *reason* is empty. */
export function showBindFallbackNote(reason) {
  setFieldNote("bind_host", "bind-fallback-note",
    reason ? t("settings.field.bindHost.fallbackNote", { reason }) : "");
}

// Scopes offered in the GUI key minter (label per scope). Privileged scopes
// are shown but OWNER-ONLY: the /v1/keys API refuses them for a non-owner key
// (create_key's allow_privileged gate), so a keys:admin device cannot hand
// itself a broader grant through this form.
// Catalog key per scope id, not literal English - a module-level array
// evaluated once at import time would otherwise freeze this in English
// forever (the EMBED_LABELS trap). Resolved fresh per render in
// refreshKeysPanel via t().
export const KEY_SCOPES = [
  ["chat", "settings.keyScopes.chat"],
  ["coder", "settings.keyScopes.coder"],
  ["coder:full", "settings.keyScopes.coderFull"],
  ["models:read", "settings.keyScopes.modelsRead"],
  ["models:write", "settings.keyScopes.modelsWrite"],
  ["rag", "settings.keyScopes.rag"],
  ["rag:add", "settings.keyScopes.ragAdd"],
  ["rag:search", "settings.keyScopes.ragSearch"],
  ["image", "settings.keyScopes.image"],
  ["music", "settings.keyScopes.music"],
  ["video", "settings.keyScopes.video"],
  ["voice", "settings.keyScopes.voice"],
  ["web", "settings.keyScopes.web"],
  ["browser", "settings.keyScopes.browser"],
  ["mcp", "settings.keyScopes.mcp"],
  ["jobs", "settings.keyScopes.jobs"],
  ["memory", "settings.keyScopes.memory"],
  ["tts", "settings.keyScopes.tts"],
  ["exllama", "settings.keyScopes.exllama"],
  ["config:read", "settings.keyScopes.configRead"],
  ["config:write", "settings.keyScopes.configWrite"],
  ["plugins:read", "settings.keyScopes.pluginsRead"],
  ["plugins:admin", "settings.keyScopes.pluginsAdmin"],
  ["keys:admin", "settings.keyScopes.keysAdmin"],
  ["admin", "settings.keyScopes.admin"],
];

// Mirrors localm.scopes.PRIVILEGED_SCOPES exactly, and is bound to it by
// tests/test_gui_key_scope_options.py, which reads this file: a scope here
// that drifted from the Python set would either dim a safe scope for no
// reason or, worse, leave a real privileged one un-dimmed - the /v1/keys API
// would still refuse the mint, but only after the confusing failed-submit
// round trip this list exists to avoid.
export const PRIVILEGED_KEY_SCOPES = new Set([
  "admin", "coder:full", "keys:admin", "plugins:admin", "config:write",
]);

/** A list of folders of this computer, a row each with Browse and Remove, and the button
 *  that adds one: {list, add, read(), write(paths)}. *changed* runs after each change by
 *  the person; *pickTitle* heads the folder picker, *key* marks the text fields. */
export function folderList(pickTitle, changed, key) {
  const list = el("div", "pathlist");
  const addRow = (path = "") => {
    const row = el("div", "dir-picker-row pathlist-row");
    const inp = document.createElement("input");
    inp.type = "text";
    inp.value = path;
    inp.placeholder = t("settings.field.pathlistRowPlaceholder");
    if (key) inp.dataset.key = key;
    inp.addEventListener("input", changed);
    inp.addEventListener("change", changed);
    const browse = el("button", "btn-secondary dir-picker-btn", t("settings.field.browse"));
    browse.type = "button";
    browse.onclick = async () => {
      const picked = await pickDirectory(pickTitle, inp.value.trim());
      if (picked) { inp.value = picked; changed(); }
    };
    const rm = el("button", "btn-secondary pathlist-rm");
    rm.type = "button";
    rm.title = t("settings.field.pathlistRemoveTitle");
    rm.appendChild(iconEl("trash", "ic"));
    rm.onclick = () => { row.remove(); changed(); };
    row.append(inp, browse, rm);
    list.appendChild(row);
  };
  const add = el("button", "btn-secondary pathlist-add");
  add.type = "button";
  add.appendChild(iconEl("plus", "ic"));
  add.appendChild(document.createTextNode(t("settings.field.pathlistAddButton")));
  add.onclick = async () => {
    // A cancelled picker still adds an empty row to type into.
    addRow(await pickDirectory(pickTitle, "") || "");
    changed();
  };
  return { list, add,
    read: () => [...list.querySelectorAll("input")].map((i) => i.value.trim()).filter(Boolean),
    write: (paths) => { list.replaceChildren(); (Array.isArray(paths) ? paths : []).forEach((p) => addRow(p)); } };
}

// Quick-select preset buttons. Presets + owner-flag come from the /v1/keys envelope
// (so a keys:admin device that lacks config:read still sees the bundles). Clicking a
// preset sets the scope checkboxes; the OWNER can also save the current pick as a
// preset or delete one (persisted via PATCH /v1/config, which needs config:write).
export function buildKeyPresets(presets, isOwner) {
  const box = $("key-presets");
  if (!box) return;
  box.replaceChildren();
  if (presets && presets.length) {
    box.appendChild(el("span", "sub key-presets-label", t("settings.keys.presetsLabel")));
    for (const p of presets) {
      const b = el("button", "btn-secondary key-preset-btn", p.name);
      b.type = "button";
      b.onclick = () => applyKeyPreset(p.scopes || []);
      if (isOwner) {
        const x = el("span", "key-preset-del", "×");
        x.title = t("settings.keys.deletePresetTooltip", { name: p.name });
        x.onclick = (ev) => { ev.stopPropagation(); deleteKeyPreset(p.name, presets); };
        b.appendChild(x);
      }
      box.appendChild(b);
    }
  }
  if (isOwner) {
    const save = el("button", "btn-secondary key-preset-save", t("settings.keys.savePresetButton"));
    save.type = "button";
    save.onclick = () => saveCurrentAsPreset(presets || []);
    box.appendChild(save);
  }
}

export function applyKeyPreset(want) {
  const set = new Set(want), box = $("key-scopes");
  if (!box) return;
  const skipped = [];
  for (const cb of box.querySelectorAll(".key-scope-cb")) {
    if (cb.disabled && set.has(cb.value)) skipped.push(cb.value);
    cb.checked = !cb.disabled && set.has(cb.value);   // never check a disabled (owner-only) scope
  }
  showPresetSkipped(skipped);
  syncKeyChatLine();
}

/** Above the create button: whether a key with the ticked scopes can chat. */
export function syncKeyChatLine() {
  const line = $("key-chat-line");
  if (!line) return;
  const can = [...document.querySelectorAll("#key-scopes .key-scope-cb")]
    .some((c) => c.checked && (c.value === "chat" || c.value === "admin"));
  line.textContent = t(can ? "settings.keys.newCanChat" : "settings.keys.newCannotChat");
  $("key-coder-note").hidden = !tickedKeyScopes().includes("coder:full");
  $("key-knowledge-note").hidden = !tickedKeyScopes().some((s) => s === "rag" || s.startsWith("rag:"));
  const ends = $("key-change-ends");
  if (!ends) return;
  const ticked = tickedKeyScopes();
  $("key-memory-block").hidden = !keyMemoryIsMine || ticked.includes("admin");
  const admin = ticked.includes("admin"), own = $("key-folders").value === "own";
  $("key-folders-block").hidden = !keyReachIsMine || admin || !ticked.some((s) => s === "rag" || s.startsWith("rag:"));
  $("key-folders-list").hidden = !own;
  $("key-folders-adds").hidden = own || !ticked.includes("rag:add") || ticked.includes("rag");
  $("key-files-block").hidden = !keyReachIsMine || admin;
  const wider = { coder: ["coder:full"], "rag:add": ["rag"], "rag:search": ["rag:add", "rag"] };
  const holds = (scope) => ["admin", scope, ...(wider[scope] || [])].some((s) => ticked.includes(s));
  const now = keyReachNow(), had = changingKey && keyReachOf(changingKey);
  const less = changingKey && !admin && (had.files && !now.files
    || String(now.folders) !== String(had.folders)
      && !(had.folders.length && had.folders.every((f) => now.folders.some((n) => liesIn(f, n)))));
  ends.hidden = !changingKey || (!less && !(had.ownerKeys && !now.ownerKeys)
    && (changingKey.scopes || []).every((scope) => scope === "chat" || holds(scope)));
  ends.textContent = ends.hidden ? "" : t("settings.keys.changeEnds");
}

/** The key whose rights the form shows, or null while the form makes a new one. */
let changingKey = null;

/** Whether the person at this page may choose and delete the memory of a key: the owner
 *  or an admin key, while Memory is on. */
let keyMemoryIsMine = false;

/** Whether the person at this page may choose which files and folders a key reaches: the
 *  owner or an admin key. */
let keyReachIsMine = false;

/** The folder list of the form, made once. */
let _keyFolders = null;
function keyFolders() {
  if (!_keyFolders) {
    _keyFolders = folderList(t("settings.field.pathlistPickTitle"), syncKeyChatLine);
    $("key-folders-list").append(_keyFolders.list, _keyFolders.add);
  }
  return _keyFolders;
}

/** Whether *folder* is *other* or lies in it, as the paths are written. */
function liesIn(folder, other) {
  const path = (p) => p.replace(/\\/g, "/").replace(/\/*$/, "/");
  return path(folder).startsWith(path(other));
}

/** What the key *k* reaches: {folders, files, ownerKeys}; without one, what a new key does. */
const keyReachOf = (k) => ({ folders: (k && k.rag_roots) || [],
  files: !!k && (k.fs_access || "none") !== "none", ownerKeys: !!k && !!k.owner_provider_keys });

/** What the form lets the key reach. */
function keyReachNow() {
  return { folders: $("key-folders").value === "own" ? keyFolders().read() : [],
    files: $("key-files").checked, ownerKeys: $("key-owner-keys").checked };
}

/** Puts *reach* (keyReachOf) into the form; *own* keeps "Only these folders" with none. */
function showKeyReach(reach, own = reach.folders.length > 0) {
  keyFolders().write(reach.folders);
  $("key-folders").value = own ? "own" : "general";
  $("key-files").checked = reach.files;
  $("key-owner-keys").checked = reach.ownerKeys;
}

/** The parts of the request *body* that say what the key reaches, as far as they differ
 *  from *had* (keyReachOf). False, with a message, when "Only these folders" names none. */
function addKeyReach(body, had) {
  const now = keyReachNow();
  if (!$("key-folders-block").hidden) {
    if ($("key-folders").value === "own" && !now.folders.length) {
      toast(t("settings.keys.folders.none"), true);
      return false;
    }
    if (String(now.folders) !== String(had.folders)) {
      body.rag_roots = now.folders;
      if (changingKey) body.rag_roots_before = had.folders;
    }
  }
  if (!$("key-files-block").hidden && now.files !== had.files) body.fs_access = now.files ? "host" : "none";
  if (!$("key-owner-keys").disabled && now.ownerKeys !== had.ownerKeys) body.owner_provider_keys = now.ownerKeys;
  return true;
}

function tickedKeyScopes() {
  return [...document.querySelectorAll("#key-scopes .key-scope-cb")]
    .filter((c) => c.checked).map((c) => c.value);
}

function keyScopeBox(scope, label, extra) {
  const danger = PRIVILEGED_KEY_SCOPES.has(scope);
  const lab = el("label", "key-scope" + (danger ? " key-scope-danger" : "") + (extra ? " key-scope-extra" : ""));
  const cb = document.createElement("input");
  cb.type = "checkbox"; cb.value = scope; cb.className = "key-scope-cb";
  cb.addEventListener("change", syncKeyChatLine);
  lab.appendChild(cb);
  lab.appendChild(document.createTextNode(" " + label));
  return lab;
}

/** Draws the boxes of the form and the note above them in the language of the page.
 *  What the form shows stays. */
function buildKeyBoxes() {
  const box = $("key-scopes");
  const shown = box.childElementCount ? keyFormNow() : undefined;
  $("key-folders-list").replaceChildren();
  _keyFolders = null;
  box.replaceChildren(...KEY_SCOPES.map(([scope, labelKey]) => keyScopeBox(scope, t(labelKey), false)));
  showKeyChange(changingKey, shown);
  for (const id of ["key-scope-note", "key-scope-note-short"]) {
    const old = $(id);
    if (old) old.remove();
  }
  const note = el("div", "sub", t("settings.keys.scopeNote"));
  note.id = "key-scope-note";
  box.insertAdjacentElement("beforebegin", note);
  const short = shortHelpFor(note, t("settings.keys.scopeNote.short"));
  short.id = "key-scope-note-short";
  note.after(short);
}

/** What the form shows now. */
function keyFormNow() {
  return { name: $("key-name").value, scopes: tickedKeyScopes(), expiry: $("key-expiry").value,
    memory: $("key-memory").value, reach: keyReachNow(), own: $("key-folders").value === "own" };
}

/** Shows the key *k* in the form, to be changed there; null makes it the form for a
 *  new key again. *shown* (keyFormNow) is put in place of what the key has. */
export function showKeyChange(k, shown) {
  changingKey = k;
  const box = $("key-scopes"), expiry = $("key-expiry");
  for (const old of [...box.querySelectorAll(".key-scope-extra")]) old.remove();
  for (const old of [...expiry.querySelectorAll('[value="keep"]')]) old.remove();
  const has = k ? k.scopes || [] : ["chat"];
  const held = new Set(shown ? shown.scopes : has);
  const boxes = () => [...box.querySelectorAll(".key-scope-cb")];
  const known = new Set(boxes().map((c) => c.value));
  for (const scope of has) if (!known.has(scope)) box.appendChild(keyScopeBox(scope, scope, true));
  for (const c of boxes()) c.checked = held.has(c.value);
  if (k && k.expires) {
    const keep = el("option", "", keyExpiryLabel(k.expires));
    keep.value = "keep";
    expiry.prepend(keep);
  }
  expiry.value = shown ? shown.expiry : k && k.expires ? "keep" : "";
  $("key-name").value = shown ? shown.name : k ? k.name || "" : "";
  $("key-memory").value = (shown || k || {}).memory || "own";
  $("key-memory-forget").hidden = !k;
  if (shown) showKeyReach(shown.reach, shown.own);
  else showKeyReach(keyReachOf(k));
  const title = $("key-change-title");
  title.hidden = !k;
  title.textContent = k ? t("settings.keys.changeTitle", { name: k.name || k.id }) : "";
  for (const id of ["key-change-save", "key-change-cancel"]) $(id).hidden = !k;
  $("key-create").hidden = !!k;
  showPresetSkipped([]);
  syncKeyChatLine();
}

/** Saves what the form shows as the new name, rights and expiry of the key in it. */
async function saveKeyChange() {
  const k = changingKey, save = $("key-change-save");
  const name = $("key-name").value.trim(), expiry = $("key-expiry").value;
  if (!name) { toast(t("settings.keys.enterNameToast"), true); return; }
  const scopes = tickedKeyScopes(), had = k.scopes || [];
  const body = { name };
  if (scopes.length !== had.length || scopes.some((s) => !had.includes(s))) {
    body.scopes = scopes;
    body.scopes_before = had;
  }
  if (Number(expiry) > 0) body.expires_in = Number(expiry);
  else if (expiry === "" && k.expires) body.expires = null;
  if (!$("key-memory-block").hidden && $("key-memory").value !== (k.memory || "own")) body.memory = $("key-memory").value;
  if (!addKeyReach(body, keyReachOf(k))) return;
  save.disabled = true;
  try {
    const r = await fetch(`/v1/keys/${encodeURIComponent(k.id)}`, {
      method: "PATCH", headers: authHeaders(), body: JSON.stringify(body) });
    const done = await r.json().catch(() => ({}));
    if (!r.ok) {
      toast((typeof done.detail === "string" && done.detail) || r.statusText, true);
      if (r.status === 409) refreshKeysPanel();
      return;
    }
    for (const warning of done.warnings || []) toast(warning, true);
    showKeyChange(null);
    refreshKeysPanel();
  } catch (e) {
    toast(e.message, true);
  } finally {
    save.disabled = false;
  }
}

/** Deletes what was remembered with the key in the form, once the person has said yes to
 *  a question that names the key and how much it is. */
async function forgetKeyMemory() {
  const k = changingKey, url = `/v1/keys/${encodeURIComponent(k.id)}/memory`;
  const ask = async (method) => {
    const r = await fetch(url, { method, headers: authHeaders() });
    const answer = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error((typeof answer.detail === "string" && answer.detail) || r.statusText);
    return answer;
  };
  try {
    const { entries } = await ask("GET");
    if (!(await confirmDangerAsync(t("settings.keys.memory.forgetTitle", { name: k.name || k.id }),
      tn("settings.keys.memory.forgetBody", entries), t("settings.keys.memory.forget")))) return;
    await ask("DELETE");
    toast(t("settings.keys.memory.forgotten"));
  } catch (e) {
    toast(e.message, true);
  }
}

/** Lets the key *k* chat, or stops it, and shows the list again. */
async function setKeyChat(k, chat) {
  try {
    const r = await fetch(`/v1/keys/${encodeURIComponent(k.id)}`, {
      method: "PATCH", headers: authHeaders(), body: JSON.stringify({ chat }) });
    const done = await r.json().catch(() => ({}));
    if (!r.ok) toast((typeof done.detail === "string" && done.detail) || r.statusText, true);
    for (const warning of done.warnings || []) toast(warning, true);
  } catch (e) {
    toast(e.message, true);
  }
  refreshKeysPanel();
}

/** Under the preset buttons: a line naming the owner-only scopes of the pressed
 *  preset that were left unticked, or no line when *skipped* is empty. */
export function showPresetSkipped(skipped) {
  let note = $("key-preset-note");
  if (!skipped.length) { if (note) note.remove(); return; }
  if (!note) {
    note = el("div", "sub key-warn");
    note.id = "key-preset-note";
    const presets = $("key-presets");
    if (!presets) return;
    presets.insertAdjacentElement("afterend", note);
  }
  note.textContent = t("settings.keys.presetSkippedNote", { scopes: skipped.join(", ") });
}

// Disable + dim the owner-only (privileged) scopes for a non-owner key minter, so a
// keys:admin device cannot even try to mint a coder:full / admin / keys:admin /
// plugins:admin / config:write key (the API would 403 anyway; this avoids the
// confusing failed-submit round-trip).
export function applyOwnerGate(isOwner, openMode) {
  for (const cb of document.querySelectorAll("#key-scopes .key-scope-cb")) {
    const ownerOnly = PRIVILEGED_KEY_SCOPES.has(cb.value);
    cb.disabled = ownerOnly && !isOwner;
    if (cb.disabled) cb.checked = false;
    const lab = cb.closest(".key-scope");
    if (lab) {
      lab.classList.toggle("key-scope-disabled", cb.disabled);
      if (cb.disabled) lab.title = t("settings.keys.ownerOnlyTitle");
      else lab.removeAttribute("title");
    }
  }
  const box = $("key-scopes");
  if (!box) return;
  let note = $("key-owner-note");
  if (isOwner) { if (note) note.remove(); return; }
  if (!note) {
    note = el("div", "sub key-owner-note");
    note.id = "key-owner-note";
    box.insertAdjacentElement("afterend", note);
  }
  note.textContent = t(openMode ? "settings.keys.ownerOnlyOpenNote" : "settings.keys.ownerOnlyNote");
}

// Owner-only: persist an edited preset list (PATCH /v1/config needs config:write).
export async function saveKeyPresets(presets) {
  const r = await fetch("/v1/config", {
    method: "PATCH",
    headers: { ...authHeaders(), "Content-Type": "application/json" },
    body: JSON.stringify({ key_presets: presets }),
  });
  if (r.ok) { toast(t("settings.keys.presetsSavedToast")); refreshKeysPanel(); }
  else {
    const e = await r.json().catch(() => ({}));
    toast(e.detail || t("settings.keys.presetsSaveFailedToast"), true);
  }
}

export async function saveCurrentAsPreset(presets) {
  const scopes = tickedKeyScopes();
  if (!scopes.length) { toast(t("settings.keys.noScopesToast")); return; }
  const name = (await promptText(t("settings.keys.presetNamePrompt")) || "").trim();
  if (!name) return;
  const next = presets.filter((p) => p.name !== name);   // replace an existing name
  next.push({ name, scopes });
  saveKeyPresets(next);
}

export function deleteKeyPreset(name, presets) {
  confirmDanger(t("settings.keys.deletePresetConfirmTitle", { name }),
    t("settings.keys.deletePresetConfirmBody"), t("settings.keys.deletePresetConfirm"), () => {
      saveKeyPresets(presets.filter((p) => p.name !== name));
    });
}

// Server-rendered pairing QR for a freshly-minted SCOPED key: scan it in localm
// on the other device to pair it with exactly these capabilities (no typing).
export async function renderKeyQR(box, key) {
  const unavailable = () => box.appendChild(el("div", "sub", t("settings.keys.qrUnavailable")));
  try {
    const r = await fetch("/api/pairing/qr", {
      method: "POST",
      headers: { ...authHeaders(), "Content-Type": "application/json" },
      body: JSON.stringify({ key }),
    });
    if (!r.ok) { unavailable(); return; }
    const svg = await r.text();
    const wrap = el("div", "key-qr");
    wrap.appendChild(el("div", "sub", t("settings.keys.qrHint")));
    const holder = document.createElement("div");
    holder.className = "key-qr-img";
    // Same-origin server-rendered SVG; sanitized (SVG profile) exactly like
    // refreshPairingQR - defense in depth before assigning to innerHTML.
    holder.innerHTML = DOMPurify.sanitize(svg, { USE_PROFILES: { svg: true, svgFilters: true } });
    wrap.appendChild(holder);
    box.appendChild(wrap);
  } catch { unavailable(); }
}

export function keyExpiryLabel(expires) {
  if (!expires) return t("settings.keyExpiry.never");
  const ms = expires * 1000 - Date.now();
  if (ms <= 0) return t("settings.keyExpiry.expired");
  const hours = Math.round(ms / 3600000);
  if (hours >= 24) return t("settings.keyExpiry.days", { days: Math.floor(hours / 24) });
  return t("settings.keyExpiry.hours", { hours: Math.max(1, hours) });
}

export function keyLastUsedLabel(ts) {
  if (!ts) return t("settings.lastUsed.never");
  const ms = Date.now() - ts * 1000;
  if (ms < 0) return t("settings.lastUsed.justNow");
  const days = Math.floor(ms / 86400000);
  if (days >= 1) return t("settings.lastUsed.days", { days });
  const hrs = Math.floor(ms / 3600000);
  if (hrs >= 1) return t("settings.lastUsed.hours", { hours: hrs });
  return t("settings.lastUsed.recently");
}

/** What refuses everyone without a key ("setting" or "environment") when the server did
 *  not remove a key for being the last one, else "". */
function lastKeyRefusal(response) {
  return (response.status === 409 && response.headers && response.headers.get("X-Localm-Last-Key")) || "";
}

// Settings -> API keys: mint named, scope-limited keys, list them, revoke them.
// Owner-gated (/v1/keys needs keys:admin); the card hides for a non-owner key.
export async function refreshKeysPanel() {
  const card = $("keys-card"), list = $("keys-list"), scopesBox = $("key-scopes");
  if (!card || !list || !scopesBox) return;

  if (!scopesBox.childElementCount) buildKeyBoxes();

  // The keys card is a settings SECTION; hide/show it via a class so the section
  // nav (built by buildSettingsNav) drops/re-adds its link for non-owners,
  // rather than an inline display style that would fight the section show/hide.
  const setHidden = (hidden) => {
    card.classList.toggle("sec-hidden", hidden);
    if (typeof buildSettingsNav === "function") buildSettingsNav();
  };
  let keys, isOwner, presets, mayGrantOwnerKeys;
  try {
    const r = mayDo("keys") ? await fetch("/v1/keys", { headers: authHeaders() }) : NOT_ASKED;
    if (!r.ok) { setHidden(true); return; }   // 401/403 -> not a key minter
    setHidden(false);
    const data = await r.json();
    keys = data.keys || [];
    isOwner = !!data.is_owner;
    presets = data.presets || [];
    mayGrantOwnerKeys = !!data.may_grant_owner_keys;
  } catch { setHidden(true); return; }
  // Open mode as GET /api/session last reported it (refreshCsrf).
  applyOwnerGate(isOwner, window.__LOCALM_AUTH_REQUIRED__ === false);
  const fresh = changingKey && keys.find((k) => k.id === changingKey.id);
  const other = (now) => JSON.stringify(now(fresh)) !== JSON.stringify(now(changingKey));
  if (changingKey && !fresh) showKeyChange(null);
  else if (changingKey) {
    const scopes = other((k) => k.scopes || []) && { scopes: fresh.scopes || [] };
    const reach = other(keyReachOf) && { reach: keyReachOf(fresh), own: keyReachOf(fresh).folders.length > 0 };
    if (scopes || reach) showKeyChange(fresh, { ...keyFormNow(), ...scopes, ...reach });
  }
  const ownerKeys = $("key-owner-keys");
  keyMemoryIsMine = isOwner && pluginReadable("memory");
  ownerKeys.disabled = !mayGrantOwnerKeys;
  if (ownerKeys.disabled && !changingKey) ownerKeys.checked = false;
  keyReachIsMine = isOwner;
  $("key-folders").onchange = $("key-files").onchange = ownerKeys.onchange = syncKeyChatLine;
  buildKeyPresets(presets, isOwner);
  syncKeyChatLine();

  list.replaceChildren();
  if (!keys.length) {
    list.appendChild(emptyState("key", t("settings.keys.emptyTitle"),
      t("settings.keys.emptyHint")));
  }
  for (const k of keys) {
    const row = el("div", "key-row");
    row.appendChild(el("span", "name", k.name || k.id));
    row.appendChild(el("span", "mono key-scope-tags", (k.scopes || []).join(", ")));
    row.appendChild(el("span", "sub key-expiry-tag",
      t(k.can_chat ? "settings.keys.canChat" : "settings.keys.cannotChat")));
    if (k.owner_provider_keys) {
      row.appendChild(el("span", "sub key-expiry-tag", t("settings.keys.ownerKeysTag")));
    }
    if ((k.fs_access || "none") !== "none") {
      row.appendChild(el("span", "sub key-expiry-tag", t("settings.keys.files.tag")));
    }
    if (k.rag_roots && k.rag_roots.length) {
      row.appendChild(el("span", "sub key-expiry-tag", tn("settings.keys.folders.tag", k.rag_roots.length)));
    }
    if (k.memory === "owner") {
      row.appendChild(el("span", "sub key-expiry-tag", t("settings.keys.memory.tag")));
    }
    if (k.own_provider_keys === null) {
      row.appendChild(el("span", "sub key-expiry-tag", t("settings.keys.ownUnread")));
    }
    if (k.own_provider_keys && k.own_provider_keys.length) {
      const names = k.own_provider_keys
        .map((n) => (n === "openai" ? "OpenAI" : "Anthropic")).join(", ");
      row.appendChild(el("span", "sub key-expiry-tag",
        t("settings.keys.ownTag", { names })));
      const drop = el("button", "btn-secondary", t("settings.keys.ownRemove"));
      drop.onclick = () => {
        confirmDanger(t("settings.keys.ownRemove"),
          t("settings.keys.ownRemoveBody", { name: k.name || k.id }),
          t("settings.keys.ownRemove"), async () => {
            try {
              const d = await fetch(`/v1/keys/${encodeURIComponent(k.id)}/provider-keys`,
                                    { method: "DELETE", headers: authHeaders() });
              if (!d.ok) {
                const e = await d.json().catch(() => ({}));
                toast((typeof e.detail === "string" && e.detail) || d.statusText, true);
              }
            } catch (e) {
              toast(e.message, true);
            }
            refreshKeysPanel();
          });
      };
      row.appendChild(drop);
    }
    row.appendChild(el("span", "sub key-expiry-tag", keyExpiryLabel(k.expires)));
    row.appendChild(el("span", "sub key-lastused-tag", keyLastUsedLabel(k.last_used)));
    if (isOwner && !(k.scopes || []).includes("admin")) {
      const chat = el("button", "btn-secondary",
        t(k.can_chat ? "settings.keys.stopChat" : "settings.keys.allowChat"));
      chat.onclick = () => { chat.disabled = true; return setKeyChat(k, !k.can_chat); };
      row.appendChild(chat);
    }
    if (isOwner) {
      const change = el("button", "btn-secondary", t("settings.keys.changeButton"));
      change.onclick = () => {
        showKeyChange(k);
        $("key-change-title").scrollIntoView({ block: "nearest" });
        $("key-name").focus();
      };
      row.appendChild(change);
    }
    const rm = el("button", "btn-secondary", t("settings.keys.revokeButton"));
    rm.onclick = () => {
      const forget = document.createElement("input");
      forget.type = "checkbox";
      forget.id = "key-forget-too";
      confirmDanger(t("settings.keys.revokeConfirmTitle", { name: k.name || k.id }),
        t("settings.keys.revokeConfirmBody"), t("settings.keys.revokeButton"), async () => {
          let d;
          try {
            d = await fetch(`/v1/keys/${encodeURIComponent(k.id)}?last_key=ask${forget.checked ? "&forget=true" : ""}`,
                            { method: "DELETE", headers: authHeaders() });
          } catch { toast(t("settings.keys.revokeFailedToast"), true); return; }
          if (d.ok) {
            toast(t("settings.keys.revokedToast"));
            const done = await d.json().catch(() => ({}));
            for (const warning of done.warnings || []) toast(warning, true);
            const shown = $("key-secret");
            if (shown && shown.dataset.keyId === k.id) clearKeySecretBox(shown);
            refreshKeysPanel();
            return;
          }
          const demands = lastKeyRefusal(d);
          const e = demands ? {} : await d.json().catch(() => ({}));
          toast(demands
            ? t(demands === "setting" ? "settings.keys.lastKey" : "settings.keys.lastKeyEnvironment")
            : (typeof e.detail === "string" && e.detail) || t("settings.keys.revokeFailedToast"), true);
        });
      if (!keyMemoryIsMine) return;
      const line = el("label", "key-owner-keys");
      line.append(forget, el("span", "", t("settings.keys.memory.forgetToo")));
      $("modal-body").querySelector(".actions").before(line);
    };
    row.appendChild(rm);
    list.appendChild(row);
  }

  $("key-change-save").onclick = saveKeyChange;
  $("key-change-cancel").onclick = () => showKeyChange(null);
  $("key-forget").onclick = forgetKeyMemory;
  $("key-create").onclick = async () => {
    const name = ($("key-name").value || "").trim();
    if (!name) { toast(t("settings.keys.enterNameToast"), true); return; }
    const scopes = tickedKeyScopes();
    // A zero-scope key is valid for embeddings and reranking. Confirm so an empty
    // pick is intentional rather than a forgotten checkbox. The in-page
    // modal, not window.confirm(): a native dialog blocks the page (and any
    // automation driving it) until dismissed, with no on-page affordance to
    // reach it - confirmDanger/-Async exists for exactly this reason.
    if (!scopes.length && !(await confirmDangerAsync(
        t("settings.keys.noRightsConfirmTitle"), t("settings.keys.noRightsConfirmBody"),
        t("settings.keys.noRightsConfirmButton")))) return;
    const body = { name, scopes };
    const ttl = Number(($("key-expiry") || {}).value || 0);
    if (ttl > 0) body.expires_in = ttl;   // server computes the deadline (its own clock)
    if (!addKeyReach(body, keyReachOf(null))) return;
    if (!$("key-memory-block").hidden && $("key-memory").value === "owner") body.memory = "owner";
    let r;
    try {
      r = await fetch("/v1/keys", {
        method: "POST",
        headers: { ...authHeaders(), "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
    } catch { toast(t("settings.keys.createFailedToast"), true); return; }
    if (!r.ok) {
      const e = await r.json().catch(() => ({}));
      toast((typeof e.detail === "string" && e.detail) || t("settings.keys.createFailedToast"), true);
      return;
    }
    const made = await r.json();
    showKeyReach(keyReachOf(null));       // the next key is asked about anew
    $("key-memory").value = "own";
    // The first key on an open-mode server turns authentication on: the shell
    // token stops working and the reply set an owner session cookie, so switch
    // this page to that session before anything else is fetched.
    if (!window.__LOCALM_CSRF__ && SHELL_TOKEN) await refreshCsrf();
    const box = $("key-secret");
    box.replaceChildren();
    box.dataset.keyId = made.id || "";
    const madeScopes = made.scopes || [];
    box.appendChild(el("div", "sub", madeScopes.length
      ? t("settings.keys.newKeyIntro", { name: made.name, scopes: madeScopes.join(", ") })
      : t("settings.keys.newKeyIntroNoRights", { name: made.name })));
    for (const w of made.warnings || []) box.appendChild(el("div", "key-warn", w));
    if (made.owner_key_created === true) box.appendChild(el("div", "sub", t("settings.keys.ownerKeySeeded")));
    const secret = document.createElement("input");
    secret.type = "text"; secret.readOnly = true; secret.value = made.key;
    secret.className = "key-secret-value";
    box.appendChild(secret);
    const copy = el("button", "btn-secondary", t("settings.keys.copyButton"));
    copy.onclick = async () => {
      secret.select();
      if (await copyTextWithFeedback(copy, made.key, t("settings.keys.copyButton"),
                                     t("settings.keys.copiedToast"))) {
        toast(t("settings.keys.copiedToast"));
      }
    };
    box.appendChild(copy);
    await renderKeyQR(box, made.key);
    box.style.display = "";
    $("key-name").value = "";
    scopesBox.querySelectorAll(".key-scope-cb").forEach((c) => { c.checked = c.value === "chat"; });
    showPresetSkipped([]);
    refreshKeysPanel();
    // The reply carries owner_key_created when it also signed this browser in as owner.
    if ("owner_key_created" in made) refreshOwnerKeyPanel();
  };
}

/** Empty the "copy it now" box *box* of a key that no longer exists (secret and
 *  pairing QR included) and hide it. */
export function clearKeySecretBox(box) {
  box.replaceChildren();
  delete box.dataset.keyId;
  box.style.display = "none";
}

// Settings -> Owner key: roll or set the ONE key that grants full access. The GUI
// form of `localm key generate` and `localm key set <key>`.
//
// Hidden from a non-owner the same way the keys card is, but the gate that MATTERS is
// the server's: POST /api/auth/key/rotate requires the owner scope, because setting a
// key the caller CHOSE is a promotion to owner. Hiding this card is a courtesy so a
// keys:admin device is not shown a control it cannot use; it is never the control.
export async function refreshOwnerKeyPanel() {
  const card = $("owner-key-card"), box = $("owner-key-secret");
  const warn = $("owner-key-downgrade-warning");
  if (!card || !box) return;

  // A settings SECTION, so show/hide via the class the section nav reads, exactly as
  // refreshKeysPanel does - an inline display style fights the section show/hide.
  const setHidden = (hidden) => {
    card.classList.toggle("sec-hidden", hidden);
    if (typeof buildSettingsNav === "function") buildSettingsNav();
  };
  const setWarnHidden = (hidden, text) => {
    if (!warn) return;
    warn.hidden = hidden;
    warn.textContent = hidden ? "" : (text || "");
    if (typeof buildSettingsNav === "function") buildSettingsNav();
  };
  // Same probe the keys card uses. /v1/keys reports is_owner, and a non-ok answer
  // means this caller is not even a key minter.
  try {
    const r = mayDo("keys") ? await fetch("/v1/keys", { headers: authHeaders() }) : NOT_ASKED;
    if (!r.ok) { setHidden(true); setWarnHidden(true); return; }
    const data = await r.json();
    // Independent of is_owner: the downgrade this reports can put the server
    // in OPEN mode, where this caller is no longer recognised as owner - the
    // warning must still reach them, unlike the rotate controls below.
    setWarnHidden(!data.owner_key_warning, pageText(data.owner_key_warning));
    if (!data.is_owner) { setHidden(true); return; }
  } catch { setHidden(true); setWarnHidden(true); return; }
  setHidden(false);

  // Two full templates per branch rather than gluing a translated `verb` into
  // an English "${verb} failed" - the same trap as buildSettingControl's
  // live-port sentence (settings.field.livePort.*).
  const rotate = async (body, failedKey) => {
    let r;
    try {
      r = await fetch("/api/auth/key/rotate", {
        method: "POST",
        headers: { ...authHeaders(), "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
    } catch { toast(t(failedKey), true); return; }
    if (!r.ok) {
      const e = await r.json().catch(() => ({}));
      toast((!body.sign_out && e.detail) || t(failedKey), true);
      return;
    }
    const out = await r.json();
    box.replaceChildren();
    // READ `rotated`; never infer success from the 200. The server answers 200 with
    // rotated:false when the key reached disk but is NOT the credential it accepts
    // (LOCALM_API_KEY outranks the stored key). A green "key updated" there is exactly
    // the lie the route's shape exists to prevent: someone rotating a leaked key would
    // be told the leaked one was dead while it still authenticates.
    if (out.rotated) {
      toast(t("settings.ownerKey.updatedToast"));
      box.appendChild(el("div", "sub", t("settings.ownerKey.newKeyIntro")));
    } else {
      toast(t("settings.ownerKey.notInEffectToast"), true);
      for (const w of out.warnings || []) box.appendChild(el("div", "key-warn", w));
      box.appendChild(el("div", "sub", t("settings.ownerKey.writtenNotEffectiveIntro")));
    }
    if (body.sign_out) toast(t(Number.isInteger(out.signed_out) ? "settings.ownerKey.signedOut" : "settings.ownerKey.signOutFailed"), !Number.isInteger(out.signed_out));
    const secret = document.createElement("input");
    secret.type = "text"; secret.readOnly = true; secret.value = out.key;
    secret.className = "key-secret-value";
    box.appendChild(secret);
    const copy = el("button", "btn-secondary", t("settings.keys.copyButton"));
    copy.onclick = async () => {
      secret.select();
      if (await copyTextWithFeedback(copy, out.key, t("settings.keys.copyButton"),
                                     t("settings.keys.copiedToast"))) {
        toast(t("settings.keys.copiedToast"));
      }
    };
    box.appendChild(copy);
    box.style.display = "";
    $("owner-key-value").value = "";
  };

  // Confirm both paths: this cuts off every other device holding the old key, which is
  // not obvious from a button labelled "Generate".
  const WARN = t("settings.ownerKey.rotateWarning");
  // Guarded, unlike its siblings: a missing control here would otherwise throw
  // partway through this refresh and take the whole Owner key panel with it.
  const clearBtn = $("owner-key-clear");
  if (clearBtn) clearBtn.onclick = () => {
    // /api/auth/key/clear has existed all along with no control calling it, so a
    // server put into protected mode from here could never be taken back out of it
    // from here. This is a real downgrade, so it goes through confirmDanger like
    // the other destructive key actions rather than a bare click.
    // *lastKey* "ask" removes nothing when everyone would then be refused; "open" also
    // switches off the setting that refuses them.
    const remove = async (lastKey) => {
        let r;
        try {
          r = await fetch("/api/auth/key/clear",
                          { method: "POST", headers: authHeaders(),
                            body: JSON.stringify({ last_key: lastKey }) });
        } catch { toast(t("settings.ownerKey.removeFailedToast"), true); return; }
        const demands = lastKeyRefusal(r);
        if (demands === "setting") {
          confirmDanger(t("settings.ownerKey.lastKeyTitle"), t("settings.ownerKey.lastKeyBody"),
            t("settings.ownerKey.lastKeyConfirm"), () => remove("open"));
          return;
        }
        if (demands) {
          box.replaceChildren(el("div", "sub", t("settings.ownerKey.lastKeyEnvironment")));
          box.style.display = "";
          return;
        }
        if (!r.ok) {
          const e = await r.json().catch(() => ({}));
          toast(e.detail || t("settings.ownerKey.removeFailedToast"), true);
          return;
        }
        const out = await r.json().catch(() => ({}));
        if (out.cleared === true && out.still_protected) {
          // The server still refuses keyless callers, so the message stays on screen
          // until the next request reaches the key gate.
          const text = t(out.still_protected === "require_auth"
            ? "settings.ownerKey.removedRequireAuth" : "settings.ownerKey.removedStillKey");
          toast(text);
          box.replaceChildren(el("div", "sub", text));
          box.style.display = "";
          return;
        }
        if (out.cleared === true) {
          toast(t("settings.ownerKey.removedToast"));
          // That call invalidates this session cookie, so re-read the page state
          // rather than leaving a view authed by a session that no longer exists.
          reloadApp();
          return;
        }
        // Not fully cleared. The session cookie is already gone regardless (the
        // route drops it either way), so a reload here would only discard the
        // warnings below without restoring anything.
        toast(t("settings.ownerKey.notFullyRemovedToast"), true);
        box.replaceChildren();
        for (const w of out.warnings || []) box.appendChild(el("div", "key-warn", w));
        box.appendChild(el("div", "sub", t(out.still_protected === null
          ? "settings.ownerKey.leftoverBody" : "settings.ownerKey.notFullyRemovedBody")));
        box.style.display = "";
    };
    confirmDanger(t("settings.ownerKey.removeConfirmTitle"),
      t("settings.ownerKey.removeConfirmBody"), t("settings.ownerKey.removeConfirm"),
      () => remove("ask"));
  };

  if ($("owner-key-signout")) $("owner-key-signout").onclick = () => {
    const label = t("settings.ownerKey.signOutButton");
    confirmDanger(label, t("settings.ownerKey.signOutBody"), label, () => rotate({ sign_out: true }, "settings.ownerKey.generateFailedToast"));
  };
  $("owner-key-roll").onclick = () => {
    confirmDanger(t("settings.ownerKey.generateConfirmTitle"), WARN, t("settings.ownerKey.generateConfirm"),
                  () => rotate({}, "settings.ownerKey.generateFailedToast"));
  };
  $("owner-key-set").onclick = () => {
    const chosen = ($("owner-key-value").value || "").trim();
    // Guard here as well as server-side: an empty value GENERATES a random key on the
    // server, which is not what a user pressing "Set this key" asked for.
    if (!chosen) { toast(t("settings.ownerKey.pasteOrGenerateToast"), true); return; }
    confirmDanger(t("settings.ownerKey.setConfirmTitle"), WARN, t("settings.ownerKey.setConfirm"),
                  () => rotate({ key: chosen }, "settings.ownerKey.setFailedToast"));
  };
}

// Settings -> Sign in on this device: save (or, blank, clear) the API-key cookie
// this browser uses. Moved here from workflow.js, where it lived only because
// #gui-key-save/#gui-api-key were originally rendered from that file too.
const guiKeySave = $("gui-key-save");
if (guiKeySave) guiKeySave.onclick = async () => {
  const key = $("gui-api-key").value.trim();
  if (key) {
    await refreshCsrf();
    if (window.__LOCALM_AUTH_REQUIRED__ === false) { toast(t("settings.signIn.noKeyOnServer"), true); return; }
    const res = await loginWithKeyResult(key);   // POST /api/session -> server sets the HttpOnly cookie
    if (!res.ok) { toast(keyGateErrorText(res), true); return; }
    try { sessionStorage.setItem("localm.loginOk", "1"); } catch { /* private mode */ }
    toast(t("settings.signIn.keySaved"));
    setTimeout(() => reloadApp(), 600);
    return;
  }
  // Empty -> sign out on the server (which clears the session cookie).
  const out = await signOutSession();
  if (!out.ok) {
    toast(out.unreachable ? t("reconnect.resetUnreachable")
      : out.cookieCleared ? t("reconnect.resetServerKept", { reason: out.warnings.join("; ") })
      : t("reconnect.resetFailed", { reason: out.detail || "HTTP " + out.status }), true);
    return;
  }
  toast(t("settings.signIn.signedOut"));
  setTimeout(() => reloadApp(), 600);
};

// Friendly section label per plugin owner (falls back to the capitalized scope).
export const PLUGIN_SECTION_LABEL = {
  image: "Image", web: "Web access", voice: "Voice", coder: "Coder",
  music: "Music", video: "Video", rag: "Knowledge",
  mcp: "MCP", chat: "Chat",
};

/** Which settings section a field belongs to: its `group`, always.
 *
 *  This used to route by `owner` whenever owner != "core", so a plugin's whole
 *  config landed on one tab and the schema's `group` tag stopped predicting
 *  anything. Measured 2026-08-13: 49 of the 84 visible fields rendered in a nav
 *  group their group label did not predict. Worse, the two are not equivalent -
 *  `owner` says who OWNS the code, `group` says what the setting is ABOUT, and a
 *  user searches by the second. The Privacy group was the casualty: its nine
 *  fields have four different owners, so seven of them left the Privacy panel
 *  entirely and a user could not find "does memory still recall in privacy mode"
 *  under Privacy & data.
 *
 *  `owner` keeps its real jobs - which plugin's config a key migrates to, and the
 *  scope gate. Both are server-side. Placement is a display concern and is now
 *  decided by the display tag alone.
 *
 *  A group may legitimately hold fields from several owners (Privacy holds core,
 *  chat, coder and memory keys). That is safe for saving: every CORE_FIELDS key
 *  lives in the flat config - DEFAULT_CONFIG and CORE_FIELDS are the same 99 keys -
 *  so one PATCH /v1/config saves a mixed-owner section exactly like any other. */
export function settingsSectionOf(field) {
  return { id: "core-" + field.group, label: field.group, plugin: false };
}

/* ================================================================ */
/*  Settings search                                                  */
/* ================================================================ */

// One box over the WHOLE page. The form is ~80 schema fields plus the hand-built
// rows, behind a 7-group nav, so finding a setting used to mean knowing (or
// guessing) its group. With a query, matches from every group show at once, each
// still inside its own section so you can see where a setting lives; clearing it
// restores the ordinary one-group-at-a-time view.
export let _settingsFilterQuery = "";

/** Is this element invisible to the user right now? Gate-hidden content must not
 *  be findable: the Main GPU / Split rows on a single-GPU box, the keys card for
 *  a non-owner. Surfacing a control that is not offered would send the user
 *  hunting through a card that then shows nothing. */
function filterHiddenFromUser(node) {
  return !!(node.hidden || (node.classList && node.classList.contains("sec-hidden"))
    || (node.style && node.style.display === "none"));
}

/** The text of *root* for matching, skipping anything gate-hidden and, when
 *  *skipFields* is set, the schema controls (each is indexed on its own). What
 *  remains is the section's OWN text: its heading plus every hand-built row that
 *  has no schema field behind it (Main GPU, Split across GPUs, the logo picker,
 *  the key presets, the server buttons). Indexing those by EXCLUSION rather than
 *  from a hand-listed set of custom rows is deliberate - a list goes stale, which
 *  is exactly how three media settings ended up rendered nowhere (2026-07-22
 *  settings-exposure audit); this way a row added later is searchable already. */
function filterTextOf(root, skipFields, parts = []) {
  for (const node of root.childNodes) {
    if (node.nodeType === 3) { parts.push(node.nodeValue); continue; }   // text
    if (node.nodeType !== 1) continue;                                    // element
    if (filterHiddenFromUser(node)) continue;
    if (node.classList.contains("setting-help-more")) continue;
    if (node.classList.contains("setting-short") && node.previousElementSibling
        && filterHiddenFromUser(node.previousElementSibling)) continue;
    if (skipFields && node.dataset && node.dataset.fieldKey) continue;
    filterTextOf(node, skipFields, parts);
  }
  return parts;
}

/** The search terms of the current query, lowercased; empty for a query of
 *  nothing but whitespace, which shows the grouped view. */
function settingsFilterTerms() {
  return _settingsFilterQuery.toLowerCase().split(/\s+/).filter(Boolean);
}

/** Every term must appear (AND), case-insensitively, so "gpu split" narrows. */
function filterMatches(text, terms) {
  const hay = text.toLowerCase();
  return terms.every((t) => hay.includes(t));
}

/** Whether item *node* holds an edit that is not saved yet. */
function holdsUnsavedEdit(node) {
  for (const n of _dirtySettings) {
    if (!n.isConnected || !node.contains(n)) continue;
    const ctrl = _controlByNode.get(n);
    if (!ctrl || settingControlChanged(ctrl)) return true;
  }
  return false;
}

/** Apply the view in force to the page. A search shows every setting. Returns how
 *  many settings each group keeps back, by group id. */
function syncSettingsView(content) {
  return applySettingsView(content, {
    searching: settingsFilterTerms().length > 0,
    gated: filterHiddenFromUser,
    unsaved: holdsUnsavedEdit,
    pluginOn: pluginActive,
  });
}

/** Apply the search box's current query to the whole page.
 *
 *  A section matches either through its own text (heading, hand-built rows), in
 *  which case it is shown whole, or through individual schema fields, in which
 *  case only those fields stay visible inside it. Sections that match are shown
 *  regardless of group; gate-hidden ones never match. An empty query restores the
 *  grouped view. */
export function applySettingsFilter() {
  const content = $("settings-content");
  if (!content) return;
  const note = $("settings-filter-empty");
  const terms = settingsFilterTerms();

  if (terms.length) {
    revealSettings([]);
    unstackSettings(content);
    syncSettingsView(content);
    paintSettingsViewNote(true);
    paintSettingsViewFoot(0);
  }
  if (!terms.length) {
    for (const n of content.querySelectorAll(".filter-hidden")) n.classList.remove("filter-hidden");
    if (note) note.hidden = true;
    buildSettingsNav();          // back to one group at a time
    return;
  }

  let shown = 0;
  for (const sec of content.querySelectorAll(".settings-section")) {
    const gated = filterHiddenFromUser(sec);
    const secText = filterTextOf(sec, true).join(" ") + " " + (sec.dataset.secLabel || "");
    const secHit = !gated && filterMatches(secText, terms);
    let fieldHits = 0;
    for (const field of sec.querySelectorAll("[data-field-key]")) {
      const hit = !gated && !field.classList.contains("view-hidden") && (secHit || filterMatches(
        filterTextOf(field, false).join(" ") + " " + field.dataset.fieldKey, terms));
      field.classList.toggle("filter-hidden", !hit);
      if (hit) fieldHits += 1;
    }
    for (const form of sec.querySelectorAll("[data-simple-for]:not(.filter-hidden)")) {
      for (const key of form.dataset.simpleFor.split(" ")) {
        const raw = sec.querySelector(`[data-field-key="${key}"]`);
        if (raw.classList.contains("view-outside")) raw.classList.add("filter-hidden");
      }
    }
    const show = !gated && (secHit || fieldHits > 0);
    sec.classList.toggle("active", show);
    if (show) shown += 1;
  }

  const nav = $("settings-nav");
  if (nav) {
    // Results span groups, so no single group is the selected one while filtering.
    for (const link of nav.querySelectorAll(".settings-nav-link")) link.classList.remove("active");
  }
  if (note) {
    note.textContent = shown ? "" : t("settings.filter.noMatch", { query: _settingsFilterQuery.trim() });
    note.hidden = shown > 0;
  }
}

/** Empty the search box and restore the grouped view (no-op when not filtering,
 *  so an ordinary group click does not trigger a pointless nav rebuild). */
export function clearSettingsFilter() {
  const box = $("settings-filter");
  if (box) box.value = "";
  if (!_settingsFilterQuery) return;
  _settingsFilterQuery = "";
  applySettingsFilter();
}

/** Show one top-level GROUP: activate every section assigned to it that the view in
 *  force has something in, hide the rest, then highlight its nav link. Null, when no
 *  group has anything to show, leaves only the notes of the view. The Custom
 *  view shows every group on one page and highlights none. Sections stay `.active` in DOM order, so a
 *  group renders its members stacked. Conditionally-hidden members (Updates/Issues
 *  via the `hidden` attribute, the owner-gated keys card via `.sec-hidden`) are
 *  still activated but kept invisible by their display:none !important rule, so
 *  they self-reveal the moment they apply without another nav rebuild. */
export function showSettingsGroup(groupId) {
  const content = $("settings-content");
  if (!content) return;
  // While a search is live the page shows matches from every group at once. An
  // async rebuild (the owner-only keys panel resolving, a post-save re-render)
  // must not yank the user back to a single group mid-search.
  if (settingsFilterTerms().length) { applySettingsFilter(); return; }
  const kept = syncSettingsView(content);
  const stacked = settingsViewStacked();
  for (const sec of content.querySelectorAll(".settings-section")) {
    sec.classList.toggle("active", !sec.classList.contains("view-empty")
      && (stacked || sectionTopGroup(sec) === groupId));
  }
  if (stacked) {
    stackSettings(content, SETTINGS_GROUPS.map((g) => ({ id: g.id, label: t("settings.group." + g.id) })));
  } else {
    unstackSettings(content);
  }
  paintSettingsViewNote();
  paintSettingsViewFoot(kept[groupId] || 0);
  const nav = $("settings-nav");
  if (nav) {
    for (const link of nav.querySelectorAll(".settings-nav-link")) {
      const on = !stacked && link.dataset.target === groupId;
      link.classList.toggle("active", on);
      if (on) link.setAttribute("aria-current", "true"); else link.removeAttribute("aria-current");
    }
  }
}

/** Show the section of *groupId* in the Custom view, which has them all on one page. */
function scrollToSettingsGroup(groupId) {
  const head = document.querySelector(`.settings-view-group[data-group="${groupId}"]`);
  if (head && typeof head.scrollIntoView === "function") head.scrollIntoView({ block: "start" });
}

/** Jump to the GROUP that owns section *secId* and scroll that section into view,
 *  remembering the group so an async rebuild (e.g. the owner-only keys card
 *  resolving) cannot bounce the selection. Used by the command palette to reach
 *  "Keys & devices" (inside the Security group) directly. Accepts a raw section id
 *  ("keys-card") or a schema section id; falls back to treating the arg as a group
 *  id so older callers still work. What the link leads to shows in every view: *item*
 *  (an element) alone, else everything in the section. */
export function gotoSettingsSection(secId, item) {
  const sec = document.getElementById(secId)
    || document.getElementById("settings-sec-" + secId);
  const groupId = sec ? sectionTopGroup(sec)
    : (SETTINGS_GROUPS.some((g) => g.id === secId) ? secId : null);
  if (!groupId) return;
  clearSettingsFilter();     // a deep link lands on a group, so leave the search
  _activeSettingsGroup = groupId;
  const root = item ? item.closest("[data-view-item]") || item : sec;
  if (root) {
    revealSettings([root, ...root.querySelectorAll("[data-view-item]")]
      .map((n) => n.dataset.viewItem).filter(Boolean));
  }
  buildSettingsNav();
  if (sec && typeof sec.scrollIntoView === "function") {
    sec.scrollIntoView({ block: "start" });
  }
}
window.gotoSettingsSection = gotoSettingsSection;

/** Open Settings at the control of setting *key* and mark it. The Settings page builds
 *  its controls when it is shown, so the control is looked for until it exists. *plugin*
 *  ("image", "music", "video") names whose field it is where each has one. */
export function gotoSetting(key, plugin = "") {
  if (typeof window.showView === "function") window.showView("settings");
  const started = Date.now();
  const find = () => {
    const row = document.querySelector(
      `#view-settings ${plugin && `[data-plugin="${plugin}"] `}[data-field-key="${key}"]`);
    if (!row) {
      if (Date.now() - started < 5000) setTimeout(find, 100);
      return;
    }
    const input = row.querySelector("[data-key]");
    const sec = row.closest(".settings-section");
    if (sec && sec.id) gotoSettingsSection(sec.id, row);
    if (typeof row.scrollIntoView === "function") row.scrollIntoView({ block: "center" });
    row.classList.add("setting-spotlight");
    setTimeout(() => row.classList.remove("setting-spotlight"), 4000);
    if (input && typeof input.focus === "function") input.focus();
  };
  find();
}
window.gotoSetting = gotoSetting;

/** Whether a group has at least one section that is NOT gate-hidden (owner-only
 *  keys card via .sec-hidden, or a proxy-gated Updates/Issues card via [hidden]).
 *  A group with only gated-away sections drops out of the nav until one applies. */
function groupHasVisibleSection(content, groupId) {
  for (const sec of content.querySelectorAll(".settings-section")) {
    if (sectionTopGroup(sec) !== groupId) continue;
    if (sec.classList.contains("sec-hidden") || sec.hidden) continue;
    if (sec.classList.contains("view-empty")) continue;
    return true;
  }
  return false;
}

/** (Re)build the row of sections as ONE link per top-level group (SETTINGS_GROUPS
 *  order), listing only groups that currently have something to show. The active group is
 *  the user's explicit choice if still present, else the first group - chosen
 *  deterministically so a stray rebuild (e.g. the owner-only keys panel resolving)
 *  can never bounce the selection. */
export function buildSettingsNav() {
  const nav = $("settings-nav"), content = $("settings-content");
  if (!nav || !content) return;
  if (!settingsFilterTerms().length) syncSettingsView(content);
  const present = SETTINGS_GROUPS.filter((g) => groupHasVisibleSection(content, g.id));
  const focused = nav.contains(document.activeElement) ? document.activeElement.dataset.target : null;
  nav.replaceChildren();
  for (const g of present) {
    const meta = SETTINGS_NAV_META[g.id] || {};
    const link = el("button", "settings-nav-link" + (meta.cat ? " " + meta.cat : ""));
    link.dataset.target = g.id;
    link.appendChild(iconEl(meta.icon || "settings", "nav-ic"));
    link.appendChild(document.createTextNode(t("settings.group." + g.id)));
    link.onclick = () => {
      clearSettingsFilter();     // picking a group means leaving the search view
      _activeSettingsGroup = g.id;
      revealSettings([]);
      buildSettingsNav();
      if (settingsViewStacked()) scrollToSettingsGroup(g.id);
    };
    nav.appendChild(link);
    if (focused === g.id) link.focus();
  }
  showSettingsGroup(settingsTargetGroup(content));
}

// The nav labels are built from the catalog, so they are redrawn when the
// interface language changes.
onLanguageReload(() => {
  if (!mayDo("readSettings")) return;
  buildSettingsNav();
  if ($("key-scopes")) buildKeyBoxes();
  // The schema-driven fields (CORE_FIELDS label/help, section headings) are
  // painted from fetched data, not markup, so a language switch has to
  // re-fetch and redraw them. refreshSettingsPage() is already safe to call
  // more than once (see _settingsRenderToken above); it also re-runs
  // refreshKeysPanel/refreshOwnerKeyPanel/refreshCompanion at its own tail.
  refreshSettingsPage();
  // The Live-tuning card's JS-rendered pieces: none of these re-fetch a value
  // the user could have unsaved (the GPU-layers/context sliders themselves
  // are untouched - only their text is redrawn), so re-running is safe.
  syncPerfCtxHelp();
  refreshPerfEstimate();
  refreshBackendInfo();
  syncIndexSpaceHint();
  refreshDiagnosticsCard();
});

/** Which group the settings page should be SHOWING: the user's explicit choice if it
 *  still has a visible section, else the first group that does (Model). Extracted from
 *  buildSettingsNav so refreshSettingsPage can apply it to freshly built sections
 *  IMMEDIATELY, before the awaited plugin builders run - see the why-comment there. */
function settingsTargetGroup(content) {
  const present = SETTINGS_GROUPS.filter((g) => groupHasVisibleSection(content, g.id));
  if (_activeSettingsGroup && present.some((g) => g.id === _activeSettingsGroup)) {
    return _activeSettingsGroup;                   // the user's chosen group, still present
  }
  return present.length ? present[0].id : null;    // default: the first group (Model)
}

/** In-page confirm before a PATCH /v1/config that would switch embedding_model
 *  and invalidate existing collections' semantic search - mirrors
 *  knowledge.js's kbConfirmEmbeddingSwitch for the RAG picker's identical gate
 *  (NEW-RAG-DIM-NO-REEMBED: PATCH /v1/config is the second writer of this
 *  key and needed the same pre-switch warning). */
function confirmEmbeddingModelSwitch(model, report) {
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
    openModal(t("settings.embeddingSwitch.title", { model }), (body) => {
      body.appendChild(el("p", "", pageText(report.note)));
      const list = el("ul", "");
      for (const c of report.collections || []) {
        list.appendChild(el("li", "",
          c.name + (c.built_with ? " " + t("settings.embeddingSwitch.builtWith", { model: c.built_with }) : "")
          + (c.n_chunks != null ? " " + t("settings.embeddingSwitch.chunks", { count: c.n_chunks }) : "")));
      }
      body.appendChild(list);
      body.appendChild(el("p", "sub", t("settings.embeddingSwitch.reembed")));
      const row = el("div", "actions");
      const cancel = el("button", "btn-secondary", t("common.modal.cancel"));
      cancel.onclick = () => finish(false);
      const ok = el("button", "btn-primary", t("settings.embeddingSwitch.confirm"));
      ok.onclick = () => finish(true);
      row.append(cancel, ok);
      body.appendChild(row);
    });
    // The shared modal chrome (x / Escape) only sets display:none; treat that
    // as a decline.
    watch = setInterval(() => {
      if ($("modal").style.display === "none") finish(false);
    }, 200);
  });
}

/** Save just one section: PATCH only the keys whose controls live in it.
 *
 *  NEW-RAG-DIM-NO-REEMBED: when the section's updates include an
 *  embedding_model change that would invalidate existing RAG collections,
 *  PATCH /v1/config answers with a needs_confirm dry-run report instead of
 *  writing (no config write happened yet). Show it, and only if the user
 *  proceeds, re-PATCH the exact same body plus confirm:true - so the whole
 *  section's edits (not just embedding_model) land together, same as the
 *  single-step case, once confirmed. */
/** The catalog key of the toast after a section save: the saved values that
 *  changed decide it by their schema `applies` (restart wins over next_load,
 *  which wins over live). A secret sent at all counts as changed; blank, null
 *  and a missing value compare equal. */
export function savedToastKey(updates) {
  const blankAsNull = (v) => (v === undefined || v === null || v === "" ? null : v);
  const applies = new Set();
  const restartKeys = new Set();
  for (const { field } of _settingsControls) {
    if (!(field.key in updates)) continue;
    const changed = field.widget === "secret"
      || JSON.stringify(blankAsNull(updates[field.key])) !== JSON.stringify(blankAsNull(field.default));
    if (changed) applies.add(field.applies);
    if (changed && field.applies === "restart") restartKeys.add(field.key);
  }
  if (restartKeys.size === 1 && restartKeys.has("port")) return "settings.toast.savedPort";
  if (restartKeys.size === 1 && restartKeys.has("keep_diagnostics")) return "settings.toast.savedDiagnostics";
  if (applies.has("restart")) return "settings.toast.savedRestart";
  if (applies.has("next_load")) return "settings.toast.savedEngine";
  return "settings.toast.saved";
}

/** A save refusal *detail* with a leading "<setting key>: " replaced by that
 *  setting's label as the page shows it. Any other detail is returned as is. */
export function labelledRefusal(detail, controls) {
  if (typeof detail !== "string") return detail;
  const m = /^([a-z][a-z0-9_]*): /.exec(detail);
  if (!m) return detail;
  const ctrl = (controls || []).find((c) => c.field && c.field.key === m[1]);
  if (!ctrl) return detail;
  const label = fieldCatalogText(ctrl.field, "label", ctrl.field.label || ctrl.field.key);
  return `${label}: ${detail.slice(m[0].length)}`;
}

/** The edits in section *secId* (only those inside *within*, when given):
 *  ``{updates, saved}``, where *updates* maps each setting key whose control
 *  differs from the value it shows as saved to its new value and *saved* lists
 *  the ``[control, value]`` pairs. Null when the section is not on the page. */
export function settingsSectionEdits(secId, within) {
  const panel = $("settings-sec-" + secId);
  if (!panel) return null;
  const box = within || panel;
  const updates = {};
  const saved = [];
  for (const ctrl of _settingsControls) {
    if (!ctrl.node || !box.contains(ctrl.node)) continue;
    const value = ctrl.read();
    if (value === undefined) continue;     // untouched secret / blank number
    if (!settingControlChanged(ctrl)) continue;
    updates[ctrl.field.key] = value;
    saved.push([ctrl, value]);
  }
  return { updates, saved };
}

/** Save the controls of section *secId* (only those inside *within*, when
 *  given) whose value differs from the value they show as saved. Returns true
 *  when the server holds the shown values afterwards (saved now, or nothing
 *  changed), false when nothing was saved. A question to the user runs inside
 *  *asking* (see whileBusy). */
export async function saveSettingsSection(secId, within, asking = (question) => question()) {
  const edits = settingsSectionEdits(secId, within);
  if (!edits) return;
  const { updates, saved } = edits;
  if (!Object.keys(updates).length) { toast(t("settings.toast.nothingChanged")); return true; }
  // A request that cannot reach the server says so and saves nothing.
  const patch = async (body) => {
    try {
      const resp = await fetch("/v1/config", {
        method: "PATCH", headers: authHeaders(), body: JSON.stringify(body),
      });
      return { r: resp, data: await resp.json().catch(() => ({})) };
    } catch (e) {
      toast(`${t("settings.toast.saveFailed")} (${e.message || e})`, true);
      return null;
    }
  };
  let sent = await patch(updates);
  if (!sent) return false;
  let { r, data } = sent;
  if (r.ok && data.needs_confirm) {
    const proceed = await asking(() => confirmEmbeddingModelSwitch(data.model, data));
    if (!proceed) { toast(t("settings.toast.cancelled")); return false; }
    sent = await patch({ ...updates, confirm: true });
    if (!sent) return false;
    ({ r, data } = sent);
  }
  if (r.ok) {
    // A save the server took with a warning (for example an embedding model
    // name that resolves to nothing yet) shows the warning in an error toast.
    const warnings = (Array.isArray(data.warnings) ? data.warnings : []).filter(Boolean);
    const savedText = t(savedToastKey(updates));
    const more = [...(data.comfy_link_added ? [t("said.comfyLinkAdded")] : []), ...warnings.map(pageText)];
    toast(more.length ? `${savedText}. ${more.join(" ")}` : savedText, warnings.length > 0);
    // A save may have moved "Show remote images in replies" (off / ask / on).
    // The route re-decides immediately, but an already-fetched image is held in
    // a page-lifetime blob cache and the reader's per-origin answers are held
    // beside it, so without this the change appears to do nothing for every
    // image already on screen. Both are cleared unconditionally: it costs one
    // refetch and at most one re-ask, and reading which key moved would put a
    // security decision behind a diff.
    clearImageProxyCache();
    for (const [ctrl, value] of saved) ctrl.shown = value;
    noteGeneralAnswer(updates.coder_schedules);
    refreshSettingsPage();   // re-render to reflect server-normalized values
    // Re-reads the session mode and the other chat values a save can change.
    refreshCtxLimit();
    refreshPerfEstimate();
    return true;
  }
  toast(labelledRefusal(data.detail, _settingsControls) || t("settings.toast.saveFailed"), true);
  return false;
}

/** The "Browser setup" box under Settings > Server & network: whether the configured
 *  browser engine can start a browser, the one-time download of the bundled
 *  browser when that is what is missing, and a switch to the bundled browser
 *  when no installed browser was found. */
export function buildBrowserSetupBox() {
  const box = el("div", "media-comfy-box browser-setup-box");
  box.appendChild(subCardHead(t("browser.setup.heading"), "web", "cat-cyan"));
  const statusLine = el("div", "sub browser-setup-status", t("browser.setup.checking"));
  const log = el("div", "sub browser-setup-log");
  const actions = el("div", "actions");
  actions.style.marginTop = "0.5rem";
  box.append(statusLine, actions, log);
  let downloading = false;

  const button = (text, onClick) => {
    const btn = el("button", "btn-secondary browser-setup-btn", text);
    btn.type = "button";
    btn.onclick = () => onClick(btn);
    actions.appendChild(btn);
  };

  const refresh = async () => {
    if (downloading) return null;
    actions.replaceChildren();
    const plugin = await pluginEntry("browser");
    if (plugin && !plugin.active) {
      statusLine.textContent = t(plugin.installed
        ? "browser.setup.pluginDisabled" : "browser.setup.pluginMissing");
      button(t("browser.setup.openPlugins"), () => showView("plugins"));
      return null;
    }
    let st = null;
    try {
      const r = await fetch("/api/browser/engine", { headers: authHeaders() });
      if (r.ok) st = await r.json();
    } catch { /* reported below */ }
    if (!st) {
      showInlineError(statusLine, t("browser.setup.checkFailed"));
      return null;
    }
    if (st.ready) {
      statusLine.textContent = st.engine === "system"
        ? t("browser.setup.readySystem", { browser: (st.system_browsers || []).join(", ") })
        : t("browser.setup.readyBundled");
    } else if (st.problem === "bundled_missing") {
      statusLine.textContent = t("browser.setup.bundledMissing");
      if (st.downloading) {
        statusLine.textContent += " " + t("browser.setup.alreadyDownloading");
      } else if (st.can_download) {
        button(t("browser.setup.download"), download);
      } else if (st.download_blocked === "network") {
        statusLine.textContent += " " + t("browser.setup.downloadBlockedNetwork");
      } else {
        statusLine.textContent += " " + t("browser.setup.downloadBlockedPermission");
      }
    } else if (st.problem === "system_missing") {
      statusLine.textContent = t("browser.setup.systemMissing",
        { names: (st.looked_for || []).join(", ") });
      button(t("browser.setup.useBundled"), useBundled);
    } else {
      statusLine.textContent = t("browser.setup.playwrightMissing");
    }
    return st;
  };

  const download = async (btn) => {
    downloading = true;
    btn.disabled = true;
    btn.textContent = t("browser.setup.downloading");
    log.textContent = "";
    let lastLine = "";
    try {
      const r = await fetch("/api/browser/download",
                            { method: "POST", headers: authHeaders() });
      const d = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(typeof d.detail === "string" ? d.detail : r.statusText);
      if (d.job_id) {
        await streamJob(d.job_id, (line) => { lastLine = line; log.textContent = line; });
      }
    } catch (err) {
      lastLine = "error: " + (err.message || err);
    }
    downloading = false;
    log.textContent = "";
    const st = await refresh();
    if (st && st.ready) {
      toast(t("browser.setup.downloadDone"));
    } else {
      toast(t("browser.setup.downloadFailed",
        { detail: lastLine.replace(/^error:\s*/i, "") }), true);
    }
  };

  const useBundled = async (btn) => {
    btn.disabled = true;
    try {
      const r = await fetch("/v1/config", {
        method: "PATCH", headers: authHeaders(),
        body: JSON.stringify({ browser_engine: "bundled" }),
      });
      const d = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(typeof d.detail === "string" ? d.detail : r.statusText);
      toast(t("browser.setup.switchedToBundled"));
      refreshSettingsPage();
    } catch (err) {
      toast(err.message || String(err), true);
      btn.disabled = false;
    }
  };

  refresh();
  return box;
}

/** Unsaved edits carried across a Settings re-render: "c:<key>" for a core or
 *  shared control, "m:<plugin>:<key>" for a media plugin box control. */
const _pendingEdits = new Map();

/** Call fn(id, ctrl) for every drawn control whose value differs from its
 *  saved value; ids as in _pendingEdits. */
function forEachChangedControl(fn) {
  const take = (id, ctrl) => {
    if (!ctrl.write || !ctrl.node || !ctrl.node.isConnected) return;
    if (!("shown" in ctrl) || !settingControlChanged(ctrl)) return;
    fn(id, ctrl);
  };
  for (const ctrl of _settingsControls) take("c:" + ctrl.field.key, ctrl);
  for (const [name, ctrls] of Object.entries(_mediaControls)) {
    for (const ctrl of ctrls) take(`m:${name}:${ctrl.field.key}`, ctrl);
  }
}

/** Record every drawn control whose value differs from its saved value. */
export function collectPendingEdits() {
  forEachChangedControl((id, ctrl) => _pendingEdits.set(id, ctrl.read()));
}

/** sessionStorage key of the unsaved Settings edits kept across a reload. */
export const SETTINGS_DRAFT_KEY = "localm.settingsDraft";
// True once this page load has read the stored draft (or found none).
let _draftRead = false;
// True after the person chose to discard their unsaved edits.
let _draftDiscarded = false;
// Edits read from the stored draft and not yet put back into the controls.
let _draftRestored = 0;

/** Keep the unsaved Settings edits in sessionStorage while the page unloads,
 *  so a reload puts them back. Secret fields are never kept, and no drawn edit
 *  is kept in privacy mode or before the session mode is known. A draft this
 *  page load has not read yet is left as it is; one read but not yet put back
 *  into the controls is kept again. */
export function storeSettingsDraft() {
  try {
    if (_draftDiscarded) { sessionStorage.removeItem(SETTINGS_DRAFT_KEY); return; }
    if (!_draftRead) return;
    const entries = new Map(_draftRestored ? _pendingEdits : []);
    if (chat.modeKnown && !chat.serverPrivacy && settingsDirty()) {
      forEachChangedControl((id, ctrl) => {
        if (ctrl.field && ctrl.field.widget === "secret") return;
        entries.set(id, ctrl.read());
      });
    }
    if (entries.size) sessionStorage.setItem(SETTINGS_DRAFT_KEY, JSON.stringify([...entries]));
    else sessionStorage.removeItem(SETTINGS_DRAFT_KEY);
  } catch (e) {
    console.warn("localm: could not keep the unsaved settings for the reload:", e);
  }
}
window.addEventListener("pagehide", storeSettingsDraft);

/** Drop the unsaved Settings edits: no draft is kept for the next load. */
export function discardSettingsDraft() {
  _draftDiscarded = true;
  try { sessionStorage.removeItem(SETTINGS_DRAFT_KEY); } catch { /* storage blocked: nothing kept */ }
}

/** Discard the unsaved Settings edits while the page stays: every drawn
 *  control goes back to its saved value, the carried edits and the stored
 *  draft are dropped, and later edits are kept for a reload again. */
export function discardSettingsEdits() {
  forEachChangedControl((id, ctrl) => ctrl.write(ctrl.shown));
  _pendingEdits.clear();
  _dirtySettings.clear();
  _draftRestored = 0;
  try { sessionStorage.removeItem(SETTINGS_DRAFT_KEY); } catch { /* storage blocked: nothing kept */ }
  renderIfWaitingAndClean();
}
window.discardSettingsEdits = discardSettingsEdits;

/** Move a draft stored by an earlier load of this tab into the carried edits,
 *  once per page load. Returns the number of edits read. */
function readSettingsDraft() {
  if (_draftRead) return 0;
  _draftRead = true;
  let entries = [];
  try {
    const raw = sessionStorage.getItem(SETTINGS_DRAFT_KEY);
    sessionStorage.removeItem(SETTINGS_DRAFT_KEY);
    if (raw) entries = JSON.parse(raw);
  } catch (e) {
    console.warn("localm: the unsaved settings kept from the last load could not be read:", e);
    return 0;
  }
  if (!Array.isArray(entries)) return 0;
  let n = 0;
  for (const entry of entries) {
    if (!Array.isArray(entry) || typeof entry[0] !== "string") continue;
    if (!_pendingEdits.has(entry[0])) { _pendingEdits.set(entry[0], entry[1]); n++; }
  }
  return n;
}

/** Save every Settings section that holds an unsaved edit, with each
 *  section's own Save button, one after another, then wait 600 ms for the
 *  redraw the saves start. Resolves true when no unsaved edit is left
 *  afterwards. */
export async function saveDirtySettings() {
  const buttons = [];
  for (const n of _dirtySettings) {
    if (!n.isConnected) continue;
    const ctrl = _controlByNode.get(n);
    if (ctrl && !settingControlChanged(ctrl)) continue;
    const btn = sectionSaveButton(n);
    if (btn && !buttons.includes(btn)) buttons.push(btn);
  }
  for (const btn of buttons) {
    if (!btn.isConnected || btn.disabled) continue;
    btn.click();
    const until = Date.now() + 120000;
    while (btn.isConnected && btn.disabled && Date.now() < until) {
      await new Promise((r) => setTimeout(r, 100));
    }
  }
  // Each save redraws Settings; let that redraw's requests finish before a reload.
  if (buttons.length) await new Promise((r) => setTimeout(r, 600));
  return !settingsDirty();
}

/** The Save button of the nearest box around *node* that has one: a
 *  `.settings-section-save`, `.media-save` or `.settings-save` button in an
 *  `.actions` row that is a direct child of that box. */
function sectionSaveButton(node) {
  for (let box = node.parentElement; box; box = box.parentElement) {
    for (const row of box.children) {
      if (!row.classList.contains("actions")) continue;
      const btn = row.querySelector(".settings-section-save, .media-save, .settings-save");
      if (btn) return btn;
    }
    if (box.id === "settings-content") break;
  }
  return null;
}

/** Put the carried edits back into the freshly drawn controls. */
export function restorePendingEdits() {
  const give = (id, ctrl) => {
    if (!_pendingEdits.has(id) || !ctrl.write) return;
    ctrl.write(_pendingEdits.get(id));
    if (ctrl.node) ctrl.node.classList.remove("media-inherited");
  };
  for (const ctrl of _settingsControls) give("c:" + ctrl.field.key, ctrl);
  for (const [name, ctrls] of Object.entries(_mediaControls)) {
    for (const ctrl of ctrls) give(`m:${name}:${ctrl.field.key}`, ctrl);
  }
  _pendingEdits.clear();
}

/** Redraw the Settings page from the server. Unsaved edits in the drawn
 *  controls are kept: they are written back into the new controls, which then
 *  count as unsaved again. */
export async function refreshSettingsPage() {
  const myToken = ++_settingsRenderToken;
  collectPendingEdits();
  _draftRestored += readSettingsDraft();
  _dirtySettings.clear();   // R10: a fresh render is a clean baseline
  _renderWhenClean = false;
  $("gui-api-key").value = "";   // HttpOnly key is unreadable; field is for entry only
  const form = $("config-form");
  const viewChanges = settingsViewChanges();
  let fields;
  try {
    const r = await fetch("/v1/config/schema", { headers: authHeaders() });
    if (!r.ok) throw new Error(r.statusText);
    fields = (await r.json()).fields || [];
  } catch (e) {
    if (myToken === _settingsRenderToken) {
      unstackSettings($("settings-content"));
      form.replaceChildren(el("div", "sub", t("settings.loadFailed", { message: e.message })));
    }
    return;
  }
  if (myToken !== _settingsRenderToken) return;  // a newer refresh superseded us

  // The live bound port: GET /v1/config/schema only ever carries the PERSISTED
  // "port" default, never what the server actually bound (an explicit -p
  // override, or an auto-bump onto a different free port, never gets written
  // back to disk). Best-effort - a failed fetch just leaves live_port unset,
  // and the field renders its persisted value only, same as before this.
  const portField = fields.find((f) => f.key === "port");
  if (portField) {
    try {
      const cr = await fetch("/v1/config", { headers: authHeaders() });
      if (cr.ok) portField.live_port = (await cr.json()).instance_port ?? null;
    } catch { /* live_port stays unset */ }
  }
  const startField = fields.find((f) => f.key === "start_model");
  if (startField) {
    const rows = await chatModelRows();
    const stored = startField.default;
    startField.widget = "select";
    startField.default = stored || ":none";
    startField.last = fields.find((f) => f.key === "last_model")?.default;
    startField.options = [...new Set([":none", ":last", startField.default, ...rows.map((m) => m.name)])];
    startField.missing = new Set(rows.filter((m) => m.missing).map((m) => m.name));
  }
  if (myToken !== _settingsRenderToken) return;

  // Host-path fields (folder/path/pathlist) are hidden from a caller without host
  // filesystem access, and that decision reads caps.fsAccess - which starts at the
  // SAFE default until /api/capabilities lands, and is only populated by a
  // fire-and-forget call in init.js. Rendering before it resolves cannot tell "may
  // not" from "do not know yet", so a cold load silently dropped every path field
  // and the whole Knowledge section with it. Wait for the ANSWER, then decide.
  await capsReady;
  if (myToken !== _settingsRenderToken) return;  // awaiting is a suspension point

  // One section per `group`, in schema order. There is no longer a separate
  // per-plugin section: a plugin-owned field renders under the category it
  // declares, so Coder/Knowledge/Voice still get their own panels (their group IS
  // that name) while Privacy finally keeps its memory and per-surface toggles.
  //
  // The old crossFiledInto map, and the "Related settings also live on plugin
  // tabs: ..." line it produced, are GONE. That line existed only to paper over
  // owner-first routing: it told a user browsing Privacy that the rest of Privacy
  // was somewhere else. With the fields back where their group says they belong
  // there is nothing to point at, and keeping it would have every section
  // cheerfully cross-referencing itself.
  const controls = [];
  const sections = new Map();        // id -> { id, label, plugin, ctrls: [] }
  for (const field of fields) {
    // Media (ComfyUI) config is rendered in its own Media section below, one
    // subsection per plugin (image/music/video), edited per-plugin via the
    // /v1/media/config endpoint - not as flat keys here.
    if (field.group === "Media") continue;
    // With a SearXNG address set, no other search service is asked.
    if (field.key === "web_search_services" &&
        fields.some((f) => f.key === "net_search_url" && f.default)) continue;
    const ctrl = buildSettingControl(field);
    if (!ctrl) continue;             // HIDDEN
    controls.push(ctrl);
    const s = settingsSectionOf(field);
    if (!sections.has(s.id)) sections.set(s.id, { ...s, ctrls: [] });
    sections.get(s.id).ctrls.push(ctrl);
  }
  _settingsControls = controls;

  // Schema order, which is the display order the schema already documents.
  const ordered = [...sections.values()];

  adoptSettingsView(fields, viewChanges);
  unstackSettings($("settings-content"));
  form.replaceChildren();
  // The two update-behavior toggles (update_allow_prerelease,
  // update_ignore_net_policy, both admin_only) render into the static "App
  // update" sub-block (index.html's #update-toggles-block, inside
  // #app-update-block) instead of a section of their own. Reset to hidden first
  // so a caller without those fields (or a schema fetch that dropped them)
  // leaves it empty rather than showing a stale render from an earlier refresh.
  const updateToggleBlock = $("update-toggles-block");
  if (updateToggleBlock) updateToggleBlock.hidden = true;
  for (const sec of ordered) {
    if (sec.id === "core-Updates" && updateToggleBlock) {
      // The integrity check's two settings render into the Integrity sub-block,
      // which shows whether or not an update channel is configured.
      const integrityGrid = $("integrity-settings");
      const isIntegrity = (c) => integrityGrid && c.field && c.field.key.startsWith("integrity_");
      const grid = $("settings-sec-core-Updates");
      const rest = sec.ctrls.filter((c) => !isIntegrity(c));
      grid.replaceChildren(...rest.map((c) => c.node));
      const save = $("update-toggles-save");
      if (save) save.onclick = () => savingState(save, () => saveSettingsSection(sec.id));
      updateToggleBlock.hidden = !rest.length;
      if (integrityGrid) {
        const own = sec.ctrls.filter(isIntegrity);
        integrityGrid.replaceChildren(...own.map((c) => c.node));
        const isave = $("integrity-settings-save");
        if (isave) isave.onclick = () => savingState(isave, () => saveSettingsSection(sec.id, integrityGrid));
        $("integrity-settings-block").hidden = !own.length;
      }
      continue;
    }
    // Every group has a real heading now (coreSectionHeading is total, and an
    // empty string is no longer representable), so a section can never render as
    // a bare grey block again - design rule 4.
    const heading = coreSectionHeading(sec.label) ?? sec.label;
    const topGroup = settingsTopGroupFor(sec.label);
    const panel = el("section", "card settings-section");
    panel.id = "settings-sec-" + sec.id;
    panel.dataset.sec = sec.id;
    panel.dataset.group = topGroup;
    panel.dataset.secLabel = heading || sec.label;
    if (heading) panel.appendChild(settingsSectionHead(heading, topGroup));
    const grid = el("div", "settings-fields");
    for (const c of sec.ctrls) grid.appendChild(c.node);
    panel.appendChild(grid);
    addSimpleForms(sec.ctrls);

    if (sec.label === "Voice") {
      const sttBox = el("div", "media-comfy-box voice-model-setup-box");
      sttBox.dataset.viewWith = "f:voice_stt_model f:voice_stt_language";
      sttBox.appendChild(subCardHead(t("settings.voice.setupHead"), "mic", "cat-violet"));
      const sttStatus = el("div", "sub voice-setup-status", t("settings.voice.checking"));
      const sttActions = el("div", "actions");
      sttActions.style.marginTop = "0.5rem";
      const sttBtn = el("button", "btn-secondary voice-download-model-btn", t("settings.voice.downloadNow"));
      sttBtn.type = "button";
      sttBtn.style.display = "none";
      sttActions.appendChild(sttBtn);
      sttBox.appendChild(sttStatus);
      sttBox.appendChild(sttActions);
      panel.appendChild(sttBox);

      const updateSttStatus = async () => {
        try {
          const r = keyLacks("voice") ? NOT_ASKED : await fetch("/api/voice/status", { headers: authHeaders() });
          if (!r.ok) {
            sttStatus.textContent = keyLacks("voice") ? keyCannotText(t("voice.dictation")) : t("settings.voice.inactive");
            sttBtn.style.display = "none";
            return;
          }
          const data = await r.json();
          if (data.model_cached) {
            sttStatus.textContent = t("settings.voice.ready", { model: data.model || "Whisper" });
            sttBtn.style.display = "none";
          } else {
            const why = pageText(data.download_blocked || data.reason);
            sttStatus.textContent = t("settings.voice.notDownloaded", { model: data.model || "Whisper" }) +
              (why ? " " + why : "");
            sttBtn.textContent = t("settings.voice.downloadNow");
            sttBtn.style.display = data.can_download ? "" : "none";
          }
        } catch {
          showInlineError(sttStatus, t("settings.voice.statusFailed"));
        }
      };
      updateSttStatus();

      sttBtn.onclick = async () => {
        sttBtn.disabled = true;
        sttBtn.textContent = t("settings.voice.downloading");
        try {
          const r = await fetch("/api/voice/model/download", {
            method: "POST", headers: authHeaders(),
          });
          const d = await r.json().catch(() => ({}));
          if (!r.ok) throw new Error(d.detail || r.statusText);
          if (d.job_id) {
            toast(t("settings.voice.downloadingToast"));
            let lastLine = "";
            const end = await streamJob(d.job_id, (line) => { lastLine = line; });
            if (end.status !== "done" || /^error:/i.test(lastLine)) {
              throw new Error(lastLine.replace(/^error:\s*/i, "") || t("settings.voice.downloadIncomplete"));
            }
          }
          toast(t("settings.voice.readyToast"));
        } catch (err) {
          toast(t("settings.voice.downloadFailed", { message: err.message || err }), true);
        } finally {
          sttBtn.disabled = false;
          await updateSttStatus();
        }
      };
    }

    if (sec.label === "Network"
        && sec.ctrls.some((c) => c.field && c.field.key === "browser_engine")) {
      const browserBox = buildBrowserSetupBox();
      browserBox.dataset.viewWith = "f:browser_engine";
      panel.appendChild(browserBox);
    }

    const actions = el("div", "actions");
    const save = el("button", "btn-primary settings-section-save",
      t("settings.save.section", { name: heading || sec.label }));
    save.dataset.sec = sec.id;
    save.onclick = () => savingState(save, (asking) => saveSettingsSection(sec.id, undefined, asking));
    actions.appendChild(save);
    if (sec.label === "Engine") {
      const saveReload = el("button", "btn-secondary settings-section-save-reload",
        t("settings.saveReload.button"));
      saveReload.title = t("settings.saveReload.title");
      saveReload.dataset.sec = sec.id;
      saveReload.hidden = !modelCache.active;
      saveReload.onclick = () => whileBusy(saveReload, t("settings.saveReload.working"), async () => {
        const edits = settingsSectionEdits(sec.id);
        if (edits && !Object.keys(edits.updates).length) {
          await reloadActiveModelAfterSave({ saved: false });
        } else if (await saveSettingsSection(sec.id)) {
          await reloadActiveModelAfterSave();
        }
      });
      actions.appendChild(saveReload);
    }
    panel.appendChild(actions);
    form.appendChild(panel);
  }

  // SHOW what was just built, NOW, before the three awaited builders below.
  //
  // Every .settings-section is `display: none` until it carries `.active`
  // (style.css), and the only thing that adds `.active` is showSettingsGroup -
  // which used to be reached ONLY from buildSettingsNav(), after all three
  // awaited fetches. So a re-render inserted the whole form invisible and left
  // it that way across three network round-trips: the page collapsed to less
  // than one viewport, the browser clamped scrollTop to 0 because there was no
  // longer anything to scroll, and the content came back 20-50 ms later with the
  // position already gone. That is the settings half of the scroll jump - saving
  // any section threw you back to the top. MEASURED before this line existed:
  // scrollHeight 3157 -> 889 (== clientHeight) -> 3157, scrollTop 966 -> 0, with
  // zero scroll calls from our own code and no reload.
  //
  // buildSettingsNav() still runs at the end and re-applies the same group; this
  // is deliberately idempotent rather than a replacement for it, because the
  // sections the builders below append need the nav rebuilt once they exist.
  syncSettingsView($("settings-content"));
  showSettingsGroup(settingsTargetGroup($("settings-content")));

  // Per-plugin Media (ComfyUI) config: one "Media" section (its own top-level
  // nav group) with a compact managed-ComfyUI panel on top and one subsection
  // per plugin (image/music/video) below. Appended after the core schema
  // sections; fields is passed through so the two managed-ComfyUI schema
  // fields (group="Media", skipped from the flat loop above) can be rendered
  // here instead.
  const tailLoading = el("div", "sub settings-loading", t("settings.loadingMore"));
  form.appendChild(tailLoading);
  try {
    await buildMediaSection(form, fields);
    if (myToken !== _settingsRenderToken) return;  // a newer refresh superseded us

    // user_avatar / model_avatar_default / model_avatar_overrides: HIDDEN
    // schema fields (skipped from the flat loop above, same as Media's own
    // fields), rendered here with their own picker UI instead.
    await buildAvatarsSection(form, fields);
    if (myToken !== _settingsRenderToken) return;  // a newer refresh superseded us

    await buildSamplersSection(form, fields);
    if (myToken !== _settingsRenderToken) return;  // a newer refresh superseded us

    // The tts plugin's own settings block (its own section in the Plugins group).
    // Not part of the core schema: those keys live under config["plugins"]["tts"]
    // and are edited through /v1/tts/config, like the media blocks above.
    await buildTtsSection(form);
    if (myToken !== _settingsRenderToken) return;  // a newer refresh superseded us

    // Any OTHER active plugin's own contributed fields (host.add_settings()),
    // one section per plugin - the generic counterpart to the tts block above
    // for a plugin the core has no bespoke schema for.
    await buildPluginSettingsSections(form);
    if (myToken !== _settingsRenderToken) return;  // a newer refresh superseded us
  } finally {
    tailLoading.remove();
  }

  restorePendingEdits();
  if (_draftRestored) {
    _draftRestored = 0;
    toast(t("settings.unsaved.restored"));
  }
  // Build the nav now that the schema sections exist, so the first config
  // section (not a static card) is the default tab. The owner-gated panels then
  // refresh: each may rebuild the nav, but they preserve the active section.
  buildSettingsNav();
  syncRagIndexingModeHint();
  syncEmbeddingWarmupButton();
  refreshPairingQR();
  refreshCompanion();
  refreshKeysPanel();
  refreshOwnerKeyPanel();
  // Wires the wallpaper picker (a static card, never rebuilt above) only from
  // this auth-gated point, never at module load. See keygate.test.mjs.
  setupChatBackgroundPicker();
}

/** Mark which folder list the current RAG indexing MODE actually uses (Allowed in
 *  whitelist mode, Denied in blacklist mode) with a small "in use" tag, while
 *  keeping BOTH lists visible and editable - you can curate both without flipping
 *  the mode. The lists are stored separately, so the mode never reinterprets your
 *  entries. No-op when the owner-only Knowledge fields are absent (a non-owner
 *  never receives them). */
export function syncRagIndexingModeHint() {
  const sel = document.querySelector('select[data-key="rag_indexing_mode"]');
  const allow = document.querySelector('[data-field-key="rag_allowed_roots"]');
  const deny = document.querySelector('[data-field-key="rag_denied_roots"]');
  if (!sel || !allow || !deny) return;
  const mark = (wrap, on) => {
    const label = wrap.querySelector("label");
    if (!label) return;
    let tag = label.querySelector(".rag-inuse");
    if (on && !tag) label.appendChild(el("span", "rag-inuse", t("settings.rag.inUse")));
    else if (!on && tag) tag.remove();
  };
  const apply = () => {
    const whitelist = sel.value !== "blacklist";
    mark(allow, whitelist);
    mark(deny, !whitelist);
  };
  sel.addEventListener("change", apply);
  apply();
}

/** ADR-0004 Unit B: a "Warm up now" action next to the embedding_model field, so
 *  a user can pay the (possibly minute-long) first-load cost explicitly instead
 *  of it happening silently on their first real memory/RAG/embeddings call -
 *  measured up to two 300s timeout windows on a cold server. Coarse STAGE text
 *  (not a spinner), streamed via the same job/SSE mechanism model pull already
 *  uses. Runs every refreshSettingsPage() rebuild, appending to the freshly
 *  built field wrapper - no de-dup needed, the whole form is rebuilt each time.
 *  No-op when the field is absent (a non-owner never receives it - admin_only). */
export function syncEmbeddingWarmupButton() {
  const wrap = document.querySelector('[data-field-key="embedding_model"]');
  if (!wrap) return;
  const row = el("div", "embedding-warmup-row");
  // btn-SECONDARY, not "btn": there is no `.btn` rule in style.css, so that
  // class rendered a fully native light-grey/black/square button inside the
  // dark app (gui-design.md rules 3 and 8). Only visible in a real browser -
  // jsdom parses but never paints, so every DOM test passed on it.
  const btn = el("button", "btn-secondary", t("settings.warmup.button"));
  btn.type = "button";
  const status = el("span", "embedding-warmup-status sub");
  row.appendChild(btn);
  row.appendChild(status);
  wrap.appendChild(row);

  btn.onclick = async () => {
    btn.disabled = true;
    status.textContent = t("settings.warmup.starting");
    try {
      const r = await fetch("/api/embedding/warmup",
                            { method: "POST", headers: authHeaders() });
      const data = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(data.detail || r.statusText);
      const end = await streamJob(data.job_id, (line) => { status.textContent = line; });
      if (end.status !== "done") {
        toast(t("settings.warmup.notClean"), true);
      }
    } catch (e) {
      status.textContent = t("settings.warmup.failed", { message: e.message });
      toast(t("settings.warmup.failed", { message: e.message }), true);
    } finally {
      btn.disabled = false;
    }
  };
}

// Media plugins, in display order, that the Media section configures.
export const MEDIA_PLUGIN_ORDER = ["image", "music", "video"];

/** Did a media control's value change from what was displayed? Treats
 *  null/undefined/"" as the same "empty", so saving an untouched inherited field
 *  does not pin it as an override. */
export function _mediaChanged(cur, orig) {
  const empty = (v) => v === null || v === undefined || v === "";
  if (empty(cur) && empty(orig)) return false;
  return cur !== orig;
}

/** Build the "Media" settings section (its own top-level nav group): a compact
 *  "localm's own ComfyUI" panel on top (its own little box - the set-up/remove
 *  action plus the two coexistence fields), then one subsection per media
 *  plugin (image/music/video) below, laid out as a responsive grid of three
 *  boxes. Each subsection edits that plugin's own ComfyUI config block via
 *  /v1/media/config; a field left at its inherited value is not sent, so the
 *  plugin keeps falling back to the shared default until the user overrides it.
 *  *fields* is the full core schema list, so the two managed-ComfyUI toggle
 *  fields (group="Media", skipped from the flat core loop above) can be pulled
 *  out and rendered here instead of vanishing. */
export async function buildMediaSection(form, fields) {
  let data;
  try {
    const r = await fetch("/v1/media/config", { headers: authHeaders() });
    if (!r.ok) throw new Error(r.statusText);
    data = await r.json();
  } catch (e) {
    // Surface, do not hide (binding rule 5): the group=Media fields are skipped
    // from the flat form, so if this fetch fails we must SHOW that the media
    // settings could not load - silently dropping the section would make those
    // settings vanish with no clue why.
    const fail = el("section", "card settings-section");
    fail.id = "settings-sec-media";
    fail.dataset.sec = "media";
    fail.dataset.group = "media";
    fail.dataset.secLabel = t("settings.sectionHeading.media");
    fail.appendChild(settingsSectionHead(t("settings.sectionHeading.media"), "media"));
    fail.appendChild(el("div", "sub",
      t("settings.media.loadFailed", { message: e.message })));
    form.appendChild(fail);
    return;
  }
  const byName = {};
  for (const p of (data.plugins || [])) byName[p.plugin] = p;

  const panel = el("section", "card settings-section");
  panel.id = "settings-sec-media";
  panel.dataset.sec = "media";
  panel.dataset.group = "media";
  panel.dataset.secLabel = t("settings.sectionHeading.media");
  panel.appendChild(settingsSectionHead(t("settings.sectionHeading.media"), "media"));
  appendCardHelp(panel, "settings.media.intro");

  // S5: localm's OWN managed ComfyUI (set up / status / remove), plus the S1
  // coexistence field (comfy_target) it needs to be useful - a compact box of
  // its own, ahead of the three per-plugin boxes.
  const ownPlace = el("div");
  _ownComfy = { place: ownPlace, field: (fields || []).find(f => f.key === "comfy_downloads"), shown: "[]" };
  const targetField = (fields || []).find(f => f.key === "comfy_target");
  const managedBox = el("div", "media-comfy-box");
  managedBox.dataset.viewItem = "c:comfy";
  const managed = el("div");
  managedBox.appendChild(managed);
  panel.appendChild(managedBox);
  renderManagedComfyPanel(managed, { targetField });

  // SHARED media settings: every remaining visible group="Media" schema field
  // that is neither explicitly placed here (comfy_target above, comfy_downloads and
  // comfy_gpu_placement below) nor per-plugin-mapped (media_per_plugin, from
  // MEDIA_PLUGIN_FIELDS - those render inside the per-plugin boxes instead).
  // Rendered by EXCLUSION, not an allowlist, on purpose: a name allowlist is
  // exactly how comfy_launch_timeout / comfy_disable_auto_launch /
  // comfy_func_shim ended up rendered NOWHERE in the GUI (schema-visible,
  // CLI-only in practice; 2026-07-22 settings-exposure audit) - this way a
  // future Media field is visible by default and cannot silently vanish.
  // Saved through the Media section's generic PATCH /v1/config path.
  const sharedFields = (fields || []).filter(f =>
    f.group === "Media" && !f.media_per_plugin
    && !["comfy_target", "comfy_downloads", "comfy_gpu_placement"].includes(f.key));
  const sharedCtrls = sharedFields.map(f => buildSettingControl(f)).filter(Boolean);
  if (sharedCtrls.length) {
    const box = el("div", "media-comfy-box");
    box.dataset.viewBox = "";
    box.appendChild(subCardHead(t("settings.media.sharedHead"), "sliders", "cat-teal"));
    appendCardHelp(box, "settings.media.sharedHelp");
    for (const ctrl of sharedCtrls) {
      box.appendChild(ctrl.node);
      // Same de-dup-then-register dance as the boxes below: a re-render must
      // not pile up stale detached entries for these keys in the shared list.
      _settingsControls = _settingsControls.filter(c => c.field.key !== ctrl.field.key);
      _settingsControls.push(ctrl);
    }
    const actions = el("div", "actions");
    const save = el("button", "btn-primary settings-save",
      t("settings.media.saveShared"));
    save.type = "button";
    save.onclick = () => savingState(save, () => saveSettingsSection("media", box));
    actions.appendChild(save);
    box.appendChild(actions);
    panel.appendChild(box);
  }

  // EXPERIMENTAL per-component GPU placement toggle (comfy_gpu_placement). Unlike
  // the managed box's comfy_target - which only matters once a managed instance is
  // installed - this applies to a user's OWN ComfyUI too, so it renders
  // UNCONDITIONALLY (not gated on the managed-status fetch). Saved through the
  // Media section's generic PATCH /v1/config path, exactly like comfy_target; the
  // control shows its own help (why it is experimental and default-off).
  const placementField = (fields || []).find(f => f.key === "comfy_gpu_placement");
  if (placementField) {
    const box = el("div", "media-comfy-box");
    box.dataset.viewBox = "";
    box.appendChild(subCardHead(t("settings.media.experimentalHead"), "warning", "cat-teal"));
    const ctrl = buildSettingControl(placementField);
    if (ctrl) {
      box.appendChild(ctrl.node);
      // Same de-dup-then-register dance as renderManagedComfyPanel: a re-render
      // must not pile up stale detached entries for this key in the shared list.
      _settingsControls = _settingsControls.filter(c => c.field.key !== placementField.key);
      _settingsControls.push(ctrl);
      const actions = el("div", "actions");
      const save = el("button", "btn-primary settings-save",
        t("settings.media.saveExperimental"));
      save.type = "button";
      save.onclick = () => savingState(save, () => saveSettingsSection("media", box));
      actions.appendChild(save);
      box.appendChild(actions);
    }
    panel.appendChild(box);
  }

  // R11/R12: register every subsection's node + label first (empty), so that when
  // we render each, its "Copy from <other>" buttons can see the other subsections,
  // and a later single-subsection re-render (R12) can find its node.
  _mediaSubs = {};
  _mediaControls = {};
  panel.appendChild(ownPlace);
  const grid = el("div", "media-settings-grid");
  panel.appendChild(grid);
  for (const name of MEDIA_PLUGIN_ORDER) {
    const p = byName[name];
    if (!p) continue;
    const sub = el("div", "media-subsection");
    sub.dataset.plugin = name;
    sub.dataset.viewBox = "";
    _mediaSubs[name] = { sub, label: tOr(`settings.media.name.${name}`, p.label), fields: p.fields || [] };
    grid.appendChild(sub);
  }
  for (const name of MEDIA_PLUGIN_ORDER) {
    if (_mediaSubs[name]) renderMediaSubsection(name);
  }
  renderOwnComfyBox(data.own_comfy);

  form.appendChild(panel);
}

/** The box "My own ComfyUI" above the media plugins: where it goes, the field of the setting
 *  in it, the folders it shows (as JSON) and whether LocaLM's own ComfyUI was in use when
 *  last asked. */
let _ownComfy = null;

/** Show the folders *own* (``own_comfy`` of /v1/media/config) of the person's own ComfyUI
 *  with where its downloaded models are kept, and a Save for that; no box without one.
 *  Under the choice of LocaLM's folder stands which of them cannot be told about it. A box
 *  that already shows all this is left as it is, and a choice not saved yet is kept. */
function renderOwnComfyBox(own) {
  const { place, field } = _ownComfy;
  const shown = JSON.stringify(own || []);
  if (shown === _ownComfy.shown) return;
  _ownComfy.shown = shown;
  const old = place.firstChild && _settingsControls.find(c => c.field.key === "comfy_downloads");
  place.replaceChildren();
  _settingsControls = _settingsControls.filter(c => c.field.key !== "comfy_downloads");
  const untold = (own || []).filter((one) => one.can_be_told === false)
    .map(({ folder }) => t("said.comfyNotTold", { folder })).join(" ");
  const ctrl = shown !== "[]" && field && buildSettingControl({ ...field, says: { localm: untold } });
  if (!ctrl) return;
  _settingsControls.push(ctrl);
  const box = el("div", "media-comfy-box");
  box.dataset.viewBox = "";
  box.appendChild(subCardHead(t("settings.comfyOwn.head"), "folder", "cat-teal"));
  for (const { folder, plugins } of own) {
    const names = plugins.map((name) => (_mediaSubs[name] || {}).label || name).join(", ");
    box.appendChild(el("div", "sub", own.length > 1
      ? t("settings.comfyOwn.folderFor", { names, folder }) : t("settings.comfyOwn.folder", { folder })));
  }
  box.appendChild(ctrl.node);
  const actions = el("div", "actions");
  const save = el("button", "btn-primary settings-save",
    t("settings.save.section", { name: t("settings.comfyOwn.head") }));
  save.type = "button";
  save.onclick = () => savingState(save, () => saveSettingsSection("media", box));
  actions.appendChild(save);
  box.appendChild(actions);
  place.appendChild(box);
  if (old && settingControlChanged(old)) ctrl.write(old.read());
}

/** Bring the box "My own ComfyUI" up to date once LocaLM's own ComfyUI is in use, or no
 *  longer (*managed*), since it was last asked. */
async function followManagedComfy(managed) {
  if (!_ownComfy) return;
  const before = _ownComfy.managed;
  _ownComfy.managed = managed;
  if (before === undefined || before === managed) return;
  try {
    const r = await fetch("/v1/media/config", { headers: authHeaders() });
    if (!r.ok) throw new Error(r.statusText);
    renderOwnComfyBox((await r.json()).own_comfy);
    syncSettingsView($("settings-content"));
  } catch (e) {
    toast(t("settings.media.loadFailed", { message: e.message }), true);
  }
}

/* ---------------- Avatars (user_avatar / model_avatar_default /
   model_avatar_overrides - HIDDEN schema fields, bespoke picker UI) -------- */

/** A small avatar-picker widget: preview + emoji/glyph text input + upload +
 * clear. The value is always either "" or a data:image/... URI (never a URL
 * - fileToAvatarDataUri only ever produces one from a local file). Reused for
 * user_avatar, model_avatar_default, and each per-model override row. */
function buildAvatarPicker(initial) {
  let value = initial || "";
  const wrap = el("div", "avatar-picker");
  const preview = el("div", "avatar-picker-preview");
  const glyphInput = document.createElement("input");
  glyphInput.type = "text";
  glyphInput.placeholder = t("settings.avatars.glyphPlaceholder");
  glyphInput.maxLength = 16;
  glyphInput.className = "avatar-picker-glyph";
  const fileInput = document.createElement("input");
  fileInput.type = "file";
  fileInput.accept = "image/png,image/jpeg,image/gif,image/webp";
  fileInput.hidden = true;
  const uploadBtn = el("button", "btn-secondary", t("settings.avatars.upload"));
  uploadBtn.type = "button";
  const clearBtn = el("button", "btn-secondary", t("settings.avatars.clear"));
  clearBtn.type = "button";

  function renderPreview() {
    preview.replaceChildren();
    const safeSrc = safeAvatarImageSrc(value);
    if (safeSrc) {
      const img = document.createElement("img");
      img.src = safeSrc;
      preview.appendChild(img);
      glyphInput.value = "";
    } else {
      preview.textContent = value;
      glyphInput.value = value;
    }
  }

  glyphInput.oninput = () => { value = glyphInput.value; renderPreview(); };
  uploadBtn.onclick = () => fileInput.click();
  fileInput.onchange = async () => {
    const f = fileInput.files[0];
    fileInput.value = "";
    if (!f) return;
    try {
      value = await fileToAvatarDataUri(f);
      renderPreview();
    } catch (e) {
      toast(e.message, true);
    }
  };
  clearBtn.onclick = () => { value = ""; renderPreview(); };

  renderPreview();
  wrap.append(preview, glyphInput, uploadBtn, clearBtn, fileInput);
  return { node: wrap, getValue: () => value };
}

/** One row of the per-model override list: a model-id <select> (populated from
 * *installedNames*, the real registry keys /api/models returns) beside its own
 * avatar picker, and a remove button that detaches the row.
 *
 * modelId is always kept as a selectable option even when it is not in
 * installedNames, so an override saved for a model that is currently
 * uninstalled (or temporarily missing) is never silently dropped or
 * rewritten to a different model just because the picker rendered. */
function buildAvatarOverrideRow(modelId, iconValue, installedNames) {
  const row = el("div", "avatar-override-row");
  const idSelect = document.createElement("select");
  idSelect.className = "avatar-override-id";
  const names = [...new Set(installedNames || [])];
  if (modelId && !names.includes(modelId)) names.push(modelId);
  if (!names.length) {
    const placeholder = document.createElement("option");
    placeholder.value = "";
    placeholder.textContent = t("settings.avatars.noModels");
    placeholder.disabled = true;
    idSelect.appendChild(placeholder);
  }
  for (const name of names) {
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = (installedNames || []).includes(name) ? name : t("settings.avatars.notInstalled", { name });
    idSelect.appendChild(opt);
  }
  idSelect.value = modelId || "";
  const picker = buildAvatarPicker(iconValue);
  const removeBtn = el("button", "btn-secondary", t("settings.avatars.remove"));
  removeBtn.type = "button";
  removeBtn.onclick = () => row.remove();
  row.append(idSelect, picker.node, removeBtn);
  return { node: row, getModelId: () => idSelect.value, getValue: picker.getValue };
}

/** The Avatars section: user_avatar / model_avatar_default /
 * model_avatar_overrides are Widget.HIDDEN (buildSettingControl skips them,
 * same as logo_style/gpu_split_ratios), so they get their own bespoke picker
 * UI here instead of the generic text/number grid - a dict and an image blob
 * do not fit any existing Widget shape. Registers into _settingsControls so
 * the existing saveSettingsSection("avatars") PATCH /v1/config flow applies
 * unchanged. Returns null (renders nothing) on a schema/fetch mismatch,
 * matching the flat form's own tolerance for a field it cannot find. */
export async function buildAvatarsSection(form, fields) {
  const userField = (fields || []).find((f) => f.key === "user_avatar");
  const nameField = (fields || []).find((f) => f.key === "user_name");
  const modelField = (fields || []).find((f) => f.key === "model_avatar_default");
  const overridesField = (fields || []).find((f) => f.key === "model_avatar_overrides");
  if (!userField || !nameField || !modelField || !overridesField) return;

  let current;
  try {
    const r = await fetch("/v1/config", { headers: authHeaders() });
    if (!r.ok) throw new Error(r.statusText);
    current = await r.json();
  } catch {
    return;   // best-effort: skip this refresh rather than show a broken panel
  }

  // Real installed model names, for the per-model override picker below.
  // Best-effort exactly like the /v1/config fetch above: an empty list just
  // means every override row falls back to its own preserved current value.
  const installedModels = (await chatModelRows()).map((m) => m.name);

  const panel = el("section", "card settings-section");
  panel.id = "settings-sec-avatars";
  panel.dataset.sec = "avatars";
  panel.dataset.viewItem = "c:avatars";
  panel.dataset.group = "model";
  panel.dataset.secLabel = t("settings.sectionHeading.avatars");
  panel.appendChild(settingsSectionHead(t("settings.sectionHeading.avatars"), "model"));
  appendCardHelp(panel, "settings.avatars.intro");

  const userPicker = buildAvatarPicker(current.user_avatar || "");
  const userRow = el("div", "avatar-field-row");
  const nameInput = document.createElement("input");
  nameInput.type = "text";
  nameInput.placeholder = t("settings.avatars.namePlaceholder");
  nameInput.value = current.user_name || "";
  nameInput.className = "avatar-name-input";
  nameInput.addEventListener("input", () => markSettingDirty(nameInput));
  nameInput.addEventListener("change", () => markSettingDirty(nameInput));
  userRow.append(el("div", "avatar-field-label", t("settings.avatars.yourIcon")), userPicker.node, nameInput);
  panel.appendChild(userRow);

  const modelPicker = buildAvatarPicker(current.model_avatar_default || "");
  const modelRow = el("div", "avatar-field-row");
  modelRow.append(el("div", "avatar-field-label", t("settings.avatars.modelIcon")), modelPicker.node);
  panel.appendChild(modelRow);

  const overridesBox = el("div", "avatar-overrides-box");
  overridesBox.appendChild(el("div", "avatar-field-label", t("settings.avatars.perModel")));
  const overridesList = el("div", "avatar-overrides-list");
  overridesBox.appendChild(overridesList);
  const rows = [];
  for (const [mid, icon] of Object.entries(current.model_avatar_overrides || {})) {
    const row = buildAvatarOverrideRow(mid, icon, installedModels);
    rows.push(row);
    overridesList.appendChild(row.node);
  }
  const addBtn = el("button", "btn-secondary", t("settings.avatars.addOverride"));
  addBtn.type = "button";
  addBtn.onclick = () => {
    const row = buildAvatarOverrideRow("", "", installedModels);
    rows.push(row);
    overridesList.appendChild(row.node);
  };
  overridesBox.appendChild(addBtn);
  panel.appendChild(overridesBox);

  _settingsControls = _settingsControls.filter((c) =>
    !["user_avatar", "user_name", "model_avatar_default", "model_avatar_overrides"].includes(c.field.key));
  _settingsControls.push({ field: userField, node: userRow, read: () => userPicker.getValue() });
  _settingsControls.push({ field: nameField, node: userRow, read: () => nameInput.value.trim() });
  _settingsControls.push({ field: modelField, node: modelRow, read: () => modelPicker.getValue() });
  _settingsControls.push({
    field: overridesField, node: overridesBox,
    read: () => {
      const out = {};
      for (const row of rows) {
        if (!row.node.isConnected) continue;   // a removed row
        const mid = row.getModelId();
        const v = row.getValue();
        if (mid && v) out[mid] = v;
      }
      return out;
    },
  });

  const actions = el("div", "actions");
  const save = el("button", "btn-primary settings-save", t("settings.save.section", { name: t("settings.sectionHeading.avatars") }));
  save.type = "button";
  save.onclick = () => savingState(save, () => saveSettingsSection("avatars"));
  actions.appendChild(save);
  panel.appendChild(actions);

  form.appendChild(panel);
}

/** The "Repetition and style" section: the saved values of the optional samplers,
 *  HIDDEN schema fields shown together by samplerPanel. One control per field, all
 *  anchored on the panel's box, saved with the section's own Save button. */
async function buildSamplersSection(form, fields) {
  let cfg;
  try {
    const r = await fetch("/v1/config", { headers: authHeaders() });
    if (!r.ok) throw new Error(r.statusText);
    cfg = await r.json();
  } catch (e) {
    console.warn("localm: the sampler settings could not be read:", e);
    return;
  }
  const box = el("div");
  const samplers = samplerPanel(box, { settings: true, onChange: () => markSettingDirty(box) });
  samplers.config(cfg);
  const saved = samplers.values();
  const own = (fields || []).filter((f) => f.key in saved);
  if (!cfg.sampler_start || !own.length) return;

  const heading = t("settings.sectionHeading.samplers");
  const panel = el("section", "card settings-section");
  panel.id = "settings-sec-samplers";
  panel.dataset.sec = "samplers";
  panel.dataset.viewItem = "c:samplers";
  panel.dataset.group = "model";
  panel.dataset.secLabel = `${heading} ${samplerSearchText()}`;
  panel.appendChild(settingsSectionHead(heading, "model"));
  appendCardHelp(panel, "settings.samplers.intro");
  panel.appendChild(box);
  _settingsControls = _settingsControls.filter((c) => !(c.field.key in saved));
  for (const field of own) {
    _settingsControls.push({
      field, node: box, shown: saved[field.key], read: () => samplers.values()[field.key],
      write: (v) => { samplers.write(field.key, v); markSettingDirty(box); },
    });
  }
  _controlByNode.set(box, { read: samplers.values, shown: saved });
  const actions = el("div", "actions");
  const save = el("button", "btn-primary settings-save", t("settings.save.section", { name: heading }));
  save.type = "button";
  save.onclick = () => savingState(save, () => saveSettingsSection("samplers"));
  actions.appendChild(save);
  panel.appendChild(actions);
  form.appendChild(panel);
}

/* ---------------- Chat background (Settings -> System -> Appearance) ------ */

/** Wire the "Chat background" upload/preview/clear controls in the static
 *  Appearance card (index.html #sec-appearance, alongside the logo picker).
 *  Self-contained: its own GET /v1/config to seed the preview, each action
 *  PATCHes /v1/config immediately, with the same optimistic-apply-then-PATCH
 *  shape setupResidencyControls in settings-perf.js uses - but unlike that
 *  function, this one projects the new value onto other live surfaces
 *  (applyChatBackground's CSS var, the preview swatch) before the PATCH
 *  resolves, so a failed save must roll both back to the last
 *  server-confirmed value, not just report the failure. No-op if the card is
 *  absent. */
export function setupChatBackgroundPicker() {
  const preview = $("chat-bg-preview"), fileInput = $("chat-bg-file"),
        uploadBtn = $("chat-bg-upload"), clearBtn = $("chat-bg-clear");
  if (!preview || !fileInput || !uploadBtn || !clearBtn) return;

  let current = "";   // last value confirmed persisted on the server

  const renderPreview = (value) => {
    const src = safeAvatarImageSrc(value);
    preview.style.backgroundImage = src ? `url("${src}")` : "";
    preview.classList.toggle("empty", !src);
  };

  const save = async (value) => {
    applyChatBackground(value);
    try {
      const r = await fetch("/v1/config", {
        method: "PATCH", headers: authHeaders(),
        body: JSON.stringify({ chat_background: value }),
      });
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
      current = value;
      return true;
    } catch (e) {
      applyChatBackground(current);
      renderPreview(current);
      toast(t("settings.chatBg.saveFailed", { message: e.message }), true);
      return false;
    }
  };

  fetch("/v1/config", { headers: authHeaders() })
    .then((r) => (r.ok ? r.json() : {}))
    .then((cfg) => {
      current = cfg.chat_background || "";
      renderPreview(current);
    })
    .catch(() => { /* server unreachable - stays on the empty placeholder */ });

  uploadBtn.onclick = () => fileInput.click();
  fileInput.onchange = async () => {
    const f = fileInput.files[0];
    fileInput.value = "";
    if (!f) return;
    let dataUri;
    try {
      dataUri = await fileToBackgroundDataUri(f);
    } catch (e) { toast(e.message, true); return; }
    renderPreview(dataUri);
    if (await save(dataUri)) toast(t("settings.chatBg.saved"));
  };
  clearBtn.onclick = async () => {
    renderPreview("");
    if (await save("")) toast(t("settings.chatBg.cleared"));
  };
}

/* ---------------- Text-to-speech (the tts plugin's own block) -------------- */

// The controls currently rendered in the tts section, for the save pass. Kept
// out of _settingsControls: those are PATCH /v1/config keys, and these are the
// plugin block's own fields (POSTed to /v1/tts/config).
export let _ttsControls = [];

/** Build the "Text-to-speech" settings section: the tts plugin's own config
 *  block (voice / speed / model, plus an Advanced box for device + precision),
 *  edited through /v1/tts/config. Skipped when the plugin is not active - those
 *  settings would do nothing - but a FAILED fetch still renders a visible
 *  failure rather than silently vanishing (binding rule 5).
 *
 *  It also names the split the settings-exposure audit found: the server-side
 *  voice is the DEFAULT, while the chat picker stores a per-browser override.
 *  When this browser has one, the section says so and offers to clear it -
 *  otherwise changing the default here would look like it did nothing. */
export async function buildTtsSection(form) {
  let data;
  _ttsControls = [];               // reset first: a failed fetch renders no controls
  try {
    const r = await fetch("/v1/tts/config", { headers: authHeaders() });
    if (!r.ok) throw new Error(r.statusText);
    data = await r.json();
  } catch (e) {
    const fail = el("section", "card settings-section");
    fail.id = "settings-sec-tts";
    fail.dataset.sec = "tts";
    fail.dataset.group = "plugins";
    fail.dataset.secLabel = t("settings.sectionHeading.tts");
    fail.appendChild(settingsSectionHead(t("settings.sectionHeading.tts"), "plugins"));
    fail.appendChild(el("div", "sub",
      t("settings.tts.loadFailed", { message: e.message })));
    form.appendChild(fail);
    return;
  }
  if (!data.active) return;        // plugin not installed/enabled: nothing to set

  const fields = (data.fields || []).filter(f => f.gui);
  const panel = el("section", "card settings-section");
  panel.id = "settings-sec-tts";
  panel.dataset.sec = "tts";
  panel.dataset.group = "plugins";
  panel.dataset.secLabel = t("settings.sectionHeading.tts");
  panel.appendChild(settingsSectionHead(t("settings.sectionHeading.tts"), "plugins"));
  appendCardHelp(panel, "settings.tts.intro");

  const mkControl = (f) => {
    // A SELECT can only round-trip a value that is one of its options: a value
    // outside the list reads back as "" (= clear this override), so saving any
    // OTHER field in the section would silently wipe it. Two guards:
    //   - no options at all (the shipped voice list could not be read - the
    //     server then falls back to a shape check) -> render a text box, so the
    //     setting stays usable instead of an empty, value-destroying dropdown;
    //   - a current value outside the list (hand-edited config, or a list that
    //     changed) -> keep it as an option so it displays and survives a save.
    // An empty option is offered whenever the field IS overridden, so a select-backed
    // override can be cleared from the GUI, not only through the API.
    const hasOptions = !!(f.options || []).length;
    const widget = (f.widget === "select" && !hasOptions) ? "text" : f.widget;
    let options = hasOptions ? [...f.options] : f.options;
    let labels = f.option_labels ? [...f.option_labels] : null;
    if (options && f.value != null && f.value !== "" && !options.includes(f.value)) {
      options.unshift(f.value);
      if (labels) labels.unshift(f.value);
    }
    if (options && f.is_override) {
      options.unshift("");                   // optionText() words it
      if (labels) labels.unshift(t("settings.tts.inherit"));
    }
    const ctrl = buildSettingControl({
      key: f.key, widget, label: f.label, help: f.help, catalog_scopes: ["tts"],
      default: f.value, options, min: f.min, max: f.max, step: f.step,
      is_set: f.is_set, is_override: f.is_override, env_set: f.env_set,
    });
    if (!ctrl) return null;
    // Show the friendly voice names ("Heart (en-us, Female, A)") the chat picker
    // uses, while the option VALUES stay the ids the server validates.
    if (labels) {
      const sel = ctrl.node.querySelector("select");
      if (sel) for (const [i, o] of [...sel.options].entries()) {
        if (labels[i]) o.textContent = labels[i];
      }
    }
    // model gets one extra, CLIENT-ONLY option: picking it reveals a free-text
    // box for any other Kokoro-compatible repo id. The sentinel value never
    // reaches the save payload - read() substitutes the text box's value (or
    // the unchanged original, while it is still empty) instead.
    if (f.key === "model") {
      const sel = ctrl.node.querySelector("select");
      if (sel) {
        const CUSTOM = "__custom__";
        const custom = document.createElement("option");
        custom.value = CUSTOM;
        custom.textContent = t("settings.tts.custom");
        sel.appendChild(custom);
        const box = document.createElement("input");
        box.type = "text";
        box.placeholder = "owner/name";
        box.hidden = true;
        box.style.marginTop = "0.5rem";
        box.dataset.key = f.key;
        ctrl.node.appendChild(box);
        sel.addEventListener("change", () => {
          box.hidden = sel.value !== CUSTOM;
          if (!box.hidden) box.focus();
        });
        box.addEventListener("input", () => markSettingDirty(box));
        box.addEventListener("change", () => markSettingDirty(box));
        const baseRead = ctrl.read;
        ctrl.read = () => {
          if (sel.value !== CUSTOM) return baseRead();
          const typed = box.value.trim();
          return typed || ctrl.orig;    // still empty: report unchanged, not a clear
        };
      }
    }
    ctrl.orig = f.value;
    if (!f.is_override) ctrl.node.classList.add("media-inherited");
    _ttsControls.push(ctrl);
    return ctrl;
  };

  const grid = el("div", "settings-fields");
  for (const f of fields.filter(f => !f.advanced)) {
    const ctrl = mkControl(f);
    if (ctrl) grid.appendChild(ctrl.node);
  }
  panel.appendChild(grid);

  // This browser's own voice override, if any: without this the user changes
  // the default above, hears the old voice, and concludes the setting is fake.
  const voiceField = fields.find(f => f.key === "voice") || {};
  const serverVoice = voiceField.value || "";
  const voiceName = (id) => {
    const i = (voiceField.options || []).indexOf(id);
    return (i >= 0 && (voiceField.option_labels || [])[i]) || id;
  };
  const override = browserVoiceOverride();
  if (override && override !== serverVoice) {
    const note = el("div", "sub tts-browser-override");
    note.dataset.viewWith = "t:voice";
    note.append(t("settings.tts.browserPlays", { voice: voiceName(override) }));
    const clear = el("button", "btn-secondary tts-clear-override",
                     t("settings.tts.useServerDefault"));
    clear.type = "button";
    clear.onclick = () => {
      // Never report a clear that did not happen (rule 5): this button exists
      // only because the value was READ back, so a failure is a real one and
      // the override is still in force.
      if (!clearBrowserVoiceOverride(serverVoice)) {
        toast(t("settings.tts.clearBlocked"), true);
        return;
      }
      toast(t("settings.tts.followsDefault"));
      refreshSettingsPage();
    };
    note.appendChild(clear);
    panel.appendChild(note);
  }

  const advanced = fields.filter(f => f.advanced);
  if (advanced.length) {
    const box = el("div", "media-comfy-box");
    box.dataset.viewBox = "";
    box.appendChild(subCardHead(t("settings.tts.advancedHead"), "sliders", "cat-violet"));
    appendCardHelp(box, "settings.tts.advancedHelp");
    const advGrid = el("div", "settings-fields");
    for (const f of advanced) {
      const ctrl = mkControl(f);
      if (ctrl) advGrid.appendChild(ctrl.node);
    }
    box.appendChild(advGrid);
    panel.appendChild(box);
  }

  const modelField = fields.find(f => f.key === "model") || {};
  const currentModel = modelField.value || "onnx-community/Kokoro-82M-v1.0-ONNX";
  const setupBox = el("div", "media-comfy-box tts-model-setup-box");
  setupBox.dataset.viewWith = "t:voice t:model";
  setupBox.appendChild(subCardHead(t("settings.tts.setupHead"), "voice", "cat-violet"));
  const setupStatus = el("div", "sub tts-setup-status", t("settings.tts.checking"));
  const setupActions = el("div", "actions");
  setupActions.style.marginTop = "0.5rem";
  const setupBtn = el("button", "btn-secondary tts-download-model-btn", t("settings.tts.download"));
  setupBtn.type = "button";
  setupBtn.style.display = "none";
  setupActions.appendChild(setupBtn);
  setupBox.appendChild(setupStatus);
  setupBox.appendChild(setupActions);
  panel.appendChild(setupBox);

  const updateKokoroStatus = async () => {
    if (typeof caches === "undefined") {
      setupStatus.textContent = t("settings.tts.insecure");
      setupBtn.style.display = "none";
      return;
    }
    try {
      const c = await caches.open("transformers-cache");
      const keys = await c.keys();
      const cached = keys.some((req) => req.url && req.url.includes(currentModel));
      if (cached) {
        setupStatus.textContent = t("settings.tts.cached", { model: currentModel });
        setupBtn.textContent = t("settings.tts.redownload");
        setupBtn.style.display = "";
      } else {
        setupStatus.textContent = t("settings.tts.notCached", { model: currentModel });
        setupBtn.textContent = t("settings.tts.downloadNow");
        setupBtn.style.display = "";
      }
    } catch (e) {
      showInlineError(setupStatus, t("settings.tts.cacheCheckFailed", { message: e.message }));
      setupBtn.style.display = "";
    }
  };
  updateKokoroStatus();

  setupBtn.onclick = async () => {
    setupBtn.disabled = true;
    setupBtn.textContent = t("settings.tts.downloading");
    try {
      if (ttsProvider && typeof ttsProvider.ready === "function") {
        await ttsProvider.ready();
      } else {
        const cfgRes = await fetch("/api/tts/config", { headers: authHeaders() });
        const cfg = cfgRes.ok ? await cfgRes.json() : {};
        const mode = cfg.net_mode || "ask";
        const allowOff = !!cfg.net_allow_model_downloads;
        if (mode === "off" && !allowOff) throw new Error(t("settings.tts.needsNetwork"));
        if (mode !== "allow" && mode !== "off") throw new Error(t("settings.tts.cannotAsk"));
        const libUrl = new URL(cfg.library || "vendor/kokoro.min.js", window.location.origin + "/plugins/tts/");
        const mod = await import(libUrl.href);
        const dev = cfg.device && cfg.device !== "auto" ? cfg.device : "wasm";
        const dt = cfg.dtype && cfg.dtype !== "auto" ? cfg.dtype : "fp32";
        await mod.KokoroTTS.from_pretrained(currentModel, { dtype: dt, device: dev });
      }
      toast(t("settings.tts.modelReady"));
    } catch (err) {
      // A provider error flagged `shown` has already been toasted with its reason.
      if (!(err && err.shown)) {
        toast(t("settings.tts.setupFailed", { message: (err && err.message) || err }), true);
      }
    } finally {
      setupBtn.disabled = false;
      await updateKokoroStatus();
    }
  };

  const actions = el("div", "actions");
  const save = el("button", "btn-primary settings-section-save", t("settings.save.section", { name: t("settings.sectionHeading.tts") }));
  save.type = "button";
  save.dataset.sec = "tts";
  save.onclick = () => savingState(save, () => saveTtsSettings());
  actions.appendChild(save);
  panel.appendChild(actions);
  form.appendChild(panel);
}

/** Save the tts block: POST only the fields the user changed (so an untouched
 *  field is never pinned as an override), then apply the new voice/speed to the
 *  RUNNING provider so the change is audible without a reload. */
export async function saveTtsSettings() {
  const updates = {};
  for (const c of _ttsControls) {
    const cur = c.read();
    if (_mediaChanged(cur, c.orig)) updates[c.field.key] = cur === undefined ? "" : cur;
  }
  if (!Object.keys(updates).length) { toast(t("settings.toast.nothingChanged")); return; }
  const r = await fetch("/v1/tts/config", {
    method: "POST", headers: authHeaders(), body: JSON.stringify(updates),
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) { toast(labelledRefusal(data.detail, _ttsControls) || t("settings.toast.saveFailed"), true); return; }
  if (!Array.isArray(data.fields)) {
    // A 200 whose body we cannot read means the save probably landed but we
    // cannot say what is now in effect - do not claim a clean "Saved".
    toast(t("settings.tts.savedUnreadable"), true);
    refreshSettingsPage();
    return;
  }
  const saved = {};
  for (const f of data.fields) saved[f.key] = f.value;
  const live = applyServerTtsConfig({ voice: saved.voice, speed: saved.speed });
  // Say what actually took effect, per case - never a flat "Saved" that leaves
  // the user waiting to hear a change that cannot happen yet. The model, device
  // and precision are baked into the loaded model; this browser's own voice pick
  // deliberately still wins until it is cleared.
  const voiceChanged = "voice" in updates;
  let msg = t("settings.toast.saved");
  if (["model", "device", "dtype"].some(k => k in updates)) {
    msg = t("settings.tts.savedReload");
  } else if (voiceChanged && browserVoiceOverride()) {
    msg = t("settings.tts.savedBrowserVoice");
  } else if (voiceChanged && !live) {
    msg = t("settings.tts.savedNextLoad");
  }
  toast(msg);
  refreshSettingsPage();
}

// ------------------------------------------------------------------ //
//  Generic plugin-contributed settings (host.add_settings())          //
// ------------------------------------------------------------------ //

// Controls per plugin section, keyed by plugin name, mirroring _ttsControls -
// saving section "myplug" reads only its own entry and POSTs to
// /v1/plugins/myplug/settings.
export let _pluginSettingsControls = {};

/** Build one settings section per ACTIVE plugin that called host.add_settings()
 *  (the generic seam for a plugin the core has no bespoke schema for - e.g.
 *  the Open WebUI Valves interop path, see docs/plugin-interop.md). Unlike the
 *  tts/media sections above, the field LIST is not known ahead of time: it
 *  comes from GET /v1/plugins/settings, which reflects whatever the
 *  currently-loaded plugins registered. A plugin that is inactive, or that
 *  registered no fields (or only ones this caller cannot see), contributes no
 *  section here. A FAILED fetch still renders a visible failure rather than
 *  silently vanishing (rule 5), mirroring buildTtsSection. */
export async function buildPluginSettingsSections(form) {
  _pluginSettingsControls = {};        // reset first: a failed fetch renders no controls
  let data;
  try {
    const r = await fetch("/v1/plugins/settings", { headers: authHeaders() });
    if (!r.ok) throw new Error(r.statusText);
    data = await r.json();
  } catch (e) {
    const fail = el("section", "card settings-section");
    fail.id = "settings-sec-plugin-settings";
    fail.dataset.sec = "plugin-settings";
    fail.dataset.group = "plugins";
    fail.dataset.secLabel = t("settings.sectionHeading.pluginSettings");
    fail.appendChild(settingsSectionHead(t("settings.sectionHeading.pluginSettings"), "plugins"));
    fail.appendChild(el("div", "sub", t("settings.pluginSettings.loadFailed", { message: e.message })));
    form.appendChild(fail);
    return;
  }
  for (const sec of data.plugins || []) {
    const ctrls = [];
    _pluginSettingsControls[sec.plugin] = ctrls;
    const panel = el("section", "card settings-section");
    panel.id = "settings-sec-plugin-" + sec.plugin;
    panel.dataset.sec = "plugin-" + sec.plugin;
    panel.dataset.group = "plugins";
    panel.dataset.secLabel = sec.label;
    panel.appendChild(settingsSectionHead(sec.label, "plugins"));
    const grid = el("div", "settings-fields");
    for (const f of sec.fields || []) {
      // Same SELECT handling as buildTtsSection's mkControl: a value outside
      // the option list (hand-edited config) must stay selectable so it
      // survives a save, no options at all falls back to a text box rather
      // than an empty value-destroying dropdown, and an overridden field
      // offers an empty option so the override is clearable from the GUI.
      const hasOptions = !!(f.options || []).length;
      const widget = (f.widget === "select" && !hasOptions) ? "text" : f.widget;
      let options = hasOptions ? [...f.options] : f.options;
      if (options && f.value != null && f.value !== "" && !options.includes(f.value)) {
        options.unshift(f.value);
      }
      if (options && f.is_override) {
        options.unshift("");                 // optionText() words it
      }
      const ctrl = buildSettingControl({
        key: f.key, widget, label: f.label, help: f.help,
        catalog_scopes: ["plugin-" + sec.plugin],
        default: f.value, options, min: f.min, max: f.max, step: f.step,
        is_set: f.is_set, is_override: f.is_override, env_set: f.env_set,
      });
      if (!ctrl) continue;             // HIDDEN
      ctrl.orig = f.value;
      if (!f.is_override) ctrl.node.classList.add("media-inherited");
      ctrls.push(ctrl);
      grid.appendChild(ctrl.node);
    }
    panel.appendChild(grid);
    const actions = el("div", "actions");
    const save = el("button", "btn-primary settings-section-save", t("settings.save.section", { name: sec.label }));
    save.type = "button";
    save.dataset.sec = "plugin-" + sec.plugin;
    save.onclick = () => savingState(save, () => savePluginSettings(sec.plugin));
    actions.appendChild(save);
    panel.appendChild(actions);
    form.appendChild(panel);
  }
}

/** Save one plugin's add_settings() block: POST only the fields the user
 *  actually changed (mirrors saveTtsSettings), so an untouched field is never
 *  pinned as an override. */
export async function savePluginSettings(name) {
  const ctrls = _pluginSettingsControls[name] || [];
  const updates = {};
  for (const c of ctrls) {
    const cur = c.read();
    if (c.field.widget === "secret") {
      if (cur !== undefined) updates[c.field.key] = cur;
    } else if (_mediaChanged(cur, c.orig)) {
      updates[c.field.key] = cur === undefined ? "" : cur;
    }
  }
  if (!Object.keys(updates).length) { toast(t("settings.toast.nothingChanged")); return; }
  const r = await fetch("/v1/plugins/" + encodeURIComponent(name) + "/settings", {
    method: "POST", headers: authHeaders(), body: JSON.stringify(updates),
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) { toast(labelledRefusal(data.detail, ctrls) || t("settings.toast.saveFailed"), true); return; }
  toast(t("settings.toast.saved"));
  refreshSettingsPage();
}

/** Starts a "still working" indicator for a long-running comfy job (Set up,
 *  Update, Repair, or a reattach to one already running after a reload): a
 *  small spinner appended to *anchorEl* (the disabled button, or the status
 *  pill when there is no button to disable) plus a live "still working"
 *  readout inserted just above *logEl*. Without this, a quiet stretch in the
 *  streamed log - a large git clone, a slow pip install, a multi-GB download
 *  with no per-line progress - looks identical to a hung job, because the
 *  only signal so far was a disabled button and a static log.
 *
 *  Shared by every call site that starts or attaches to one of these jobs
 *  (both a fresh click and the reattach-after-reload path) so the start/stop
 *  bookkeeping - and the interval it owns - lives in one place. Returns
 *  { onLine, stop }: call onLine() whenever a log line arrives (it resets
 *  the "ago" clock so the readout reflects real silence, not wall-clock
 *  runtime) and stop() once the job settles, success or failure - every call
 *  site must call stop() on every exit path or the interval leaks. */
function startComfyJobIndicator(anchorEl, logEl) {
  const spinner = el("span", "comfy-managed-spinner");
  anchorEl.appendChild(spinner);
  const readout = el("div", "sub comfy-managed-elapsed");
  logEl.insertAdjacentElement("beforebegin", readout);
  let lastOutput = Date.now();
  const tick = () => {
    const secs = Math.max(0, Math.round((Date.now() - lastOutput) / 1000));
    readout.textContent = secs < 2
      ? t("settings.comfy.stillWorking")
      : t("settings.comfy.stillWorkingQuiet", { secs });
  };
  tick();
  const timer = setInterval(tick, 1000);
  return {
    onLine: () => { lastOutput = Date.now(); },
    stop: () => {
      clearInterval(timer);
      spinner.remove();
      readout.remove();
    },
  };
}

/** (Re)render the compact "localm's own ComfyUI" box in *host*: read
 *  /api/comfy/managed-status, then show either a Set-up button (not installed
 *  yet, so the coexistence field below would be inert - progressive
 *  disclosure keeps the box small) or, once installed, the install path plus
 *  the coexistence control (comfy_target, from *toggleFields*) with its own
 *  small Save, and a Remove button. Set-up
 *  POSTs /api/comfy/setup and streams the install job; Remove POSTs
 *  /api/comfy/remove. Re-renders itself in place after either finishes, so the
 *  view always matches what is on disk. Off by default: nothing here runs
 *  until the user clicks Set up. */
export async function renderManagedComfyPanel(host, toggleFields) {
  host.replaceChildren();
  const head = subCardHead(t("settings.comfy.ownHead"), "download", "cat-teal");
  const pill = el("span", "comfy-pill", t("settings.comfy.pillChecking"));
  head.appendChild(pill);
  host.appendChild(head);

  let st;
  try {
    const r = await fetch("/api/comfy/managed-status", { headers: authHeaders() });
    if (!r.ok) throw new Error(r.statusText);
    st = await r.json();
  } catch (e) {
    // Surface, do not hide (rule 5): if the managed state cannot be read, say so
    // rather than defaulting to a possibly-wrong (e.g. Set-up) view.
    pill.textContent = t("settings.comfy.pillUnknown");
    host.appendChild(el("div", "sub",
      t("settings.comfy.statusFailed", { message: e.message })));
    return;
  }
  followManagedComfy(st.managed_active);

  if (st.installed) {
    // Durable disclosure of whether media generation ACTUALLY routes here
    // right now (matches `localm comfy status`'s "Target now" line) - not
    // just a one-time setup toast, so it stays visible on every later visit
    // to this page too, whichever way comfy_target is currently set.
    pill.textContent = st.managed_active ? t("settings.comfy.pillInUse") : t("settings.comfy.pillNotInUse");
    if (st.managed_active) pill.classList.add("ok");
    const info = el("div", "sub");
    info.append(t("settings.comfy.installedAt"));
    info.appendChild(el("code", null, st.path || ""));
    if (!st.managed_active) {
      info.append(t("settings.comfy.usingOwn"));
    }
    host.appendChild(info);

    // The S1 coexistence control only matters once an instance exists; render
    // it here (rather than earlier as an inert field) and save it with the
    // Media section's own generic save path (it is an ordinary core field).
    // Built independently of the actions row below: Remove must always be
    // offered once installed, even if the schema fetch is missing this field
    // for some reason (rule 5 - a partial schema must not hide Remove).
    const row = el("div", "media-comfy-row");
    const ctrls = [];
    for (const field of [toggleFields.targetField]) {
      if (!field) continue;
      const ctrl = buildSettingControl(field);
      if (!ctrl) continue;
      delete ctrl.node.dataset.viewItem;   // part of the item around this panel
      ctrls.push(ctrl);
      row.appendChild(ctrl.node);
    }
    if (ctrls.length) {
      host.appendChild(row);
      // This panel can re-render in place (after Set up / Remove / Save)
      // without a full page refresh, which would otherwise leave stale,
      // detached-node entries for these two keys piling up in the shared
      // control list every time - drop any prior entries for them first.
      const keys = new Set(ctrls.map(c => c.field.key));
      _settingsControls = _settingsControls.filter(c => !keys.has(c.field.key));
      _settingsControls.push(...ctrls);
    }

    const actions = el("div", "actions");
    if (ctrls.length) {
      const save = el("button", "btn-primary settings-save",
        t("settings.save.section", { name: t("settings.comfy.ownHead") }));
      save.type = "button";
      save.onclick = () => savingState(save, () => saveSettingsSection("media", host));
      actions.appendChild(save);
    }
    // Update: move the managed checkout to the pin localm ships. Long (a re-checkout,
    // optionally a dependency reinstall), so it streams a job exactly like Set up.
    // ALWAYS rendered once installed - an unreadable/unknown update status must never
    // silently remove the only way to update (rule 5); it is disabled only for the one
    // case where updating is genuinely impossible, and then it says why.
    const update = el("button", "btn-secondary comfy-managed-update-btn", t("settings.comfy.update"));
    update.type = "button";
    if (st.updatable === false) {
      update.disabled = true;
      update.title = pageText(st.update_blocked_reason) || t("settings.comfy.cannotUpdate");
    }
    actions.appendChild(update);

    const remove = el("button", "btn-secondary comfy-managed-remove-btn", t("settings.comfy.remove"));
    remove.type = "button";
    remove.onclick = () => confirmDanger(
      t("settings.comfy.removeTitle"),
      t("settings.comfy.removeBody"),
      t("settings.comfy.remove"),
      async () => {
        remove.disabled = true;
        try {
          const r = await fetch("/api/comfy/remove",
                                { method: "POST", headers: authHeaders() });
          const d = await r.json().catch(() => ({}));
          toast(r.ok ? t("settings.comfy.removed") : (d.detail || t("settings.comfy.removeFailed")), !r.ok);
          if (r.ok) sayComfyLink(d);
        } catch {
          toast(t("settings.comfy.removeFailed"), true);
        }
        renderManagedComfyPanel(host, toggleFields);
      });
    actions.appendChild(remove);
    host.appendChild(actions);

    // Say WHICH version is installed and which localm ships, so "Update" is a
    // decision rather than a mystery button. update_available is deliberately
    // tri-state: null means the marker could not be read, which is NOT "up to date".
    const vers = el("div", "sub comfy-managed-version");
    if (st.update_available === true) {
      vers.textContent = t("settings.comfy.updateAvailable", {
        installed: st.installed_version || st.installed_commit || "",
        pinned: st.pinned_version || t("settings.comfy.newerPin"),
      });
    } else if (st.update_available === false) {
      vers.textContent = t("settings.comfy.upToDate", { pinned: st.pinned_version || "" });
    } else if (st.installed) {
      vers.textContent = t("settings.comfy.versionUnknown");
    }
    if (vers.textContent) host.appendChild(vers);

    if (st.updatable === false) {
      // The blocking reason as TEXT, not only a hover title - a disabled button with
      // no visible explanation is exactly the opaque dead end this route exists to fix.
      host.appendChild(el("div", "sub", pageText(st.update_blocked_reason)));
    }

    if (st.torch_unfit) {
      host.appendChild(el("div", "sub comfy-managed-torch",
        t("settings.comfy.torchUnfit", { card: st.torch_unfit.card })));
    }

    const deps = el("label", "comfy-managed-reinstall");
    const depsBox = el("input");
    depsBox.type = "checkbox";
    depsBox.className = "comfy-managed-reinstall-box";
    deps.appendChild(depsBox);
    deps.append(t("settings.comfy.reinstallDeps"));
    if (st.updatable !== false) host.appendChild(deps);

    // Advanced/testing knob, matching `localm comfy update --commit` exactly - update
    // to a specific ComfyUI commit instead of the shipped pin. Left blank (the common
    // case) it is omitted entirely, so update_managed_comfy() falls back to its own
    // COMFYUI_PINNED_COMMIT default rather than the GUI silently pinning "".
    const commitRow = el("label", "comfy-managed-commit");
    commitRow.append(t("settings.comfy.commitLabel"));
    const commitBox = el("input");
    commitBox.type = "text";
    commitBox.className = "comfy-managed-commit-box";
    commitBox.style.maxWidth = "220px";
    commitBox.placeholder = t("settings.comfy.commitPlaceholder");
    commitRow.appendChild(commitBox);
    if (st.updatable !== false) host.appendChild(commitRow);

    const ulog = el("pre", "comfy-managed-log");
    ulog.style.display = "none";
    host.appendChild(ulog);

    update.onclick = async () => {
      update.disabled = true;
      update.textContent = t("settings.comfy.updating");
      ulog.style.display = "";
      ulog.textContent = "";
      // Drop any error block from a PREVIOUS attempt, or a retry stacks a stale
      // reason above the fresh one and the user reads the wrong failure.
      for (const old of host.querySelectorAll(".comfy-managed-update-error")) old.remove();
      const resetUpdate = () => { update.disabled = false; update.textContent = t("settings.comfy.update"); };
      const indicator = startComfyJobIndicator(update, ulog);
      let jobId;
      try {
        const params = new URLSearchParams();
        if (depsBox.checked) params.set("reinstall_requirements", "true");
        const commitVal = commitBox.value.trim();
        if (commitVal) params.set("commit", commitVal);
        const q = params.toString() ? "?" + params.toString() : "";
        const r = await fetch("/api/comfy/update" + q,
                              { method: "POST", headers: authHeaders() });
        const d = await r.json().catch(() => ({}));
        if (!r.ok) {
          toast(d.detail || t("settings.comfy.updateFailed"), true);
          indicator.stop();
          resetUpdate();
          ulog.style.display = "none";
          return;
        }
        jobId = d.job_id;
      } catch {
        toast(t("settings.comfy.updateFailed"), true);
        indicator.stop();
        resetUpdate();
        return;
      }
      const tail = [];
      const end = await streamJob(jobId, (line, raw) => {
        indicator.onLine();
        ulog.textContent += line + "\n";
        // Keep a short TAIL, not just the last line: update_managed_comfy's failure
        // messages are long sentences and the console wraps them, so the final line
        // alone is often a fragment ("...comfy setup'.") with the actual reason lost.
        keepReason(tail, raw);
        ulog.scrollTop = ulog.scrollHeight;
      });
      indicator.stop();
      const ok = !!(end && end.status === "done");
      const reason = failureText(tail);
      if (!ok) {
        // Rule 5: update_managed_comfy distinguishes states a user MUST be able to
        // tell apart - rolled back cleanly, rolled back but the patch re-apply
        // failed, and the rollback ITSELF failed (a genuinely mixed install). A GUI
        // that renders all of them as "update failed" swallows exactly the
        // distinction that module goes to trouble to make, so show its own words.
        const why = el("div", "sub comfy-managed-update-error");
        why.textContent = reason || t("settings.comfy.updateUnfinished");
        host.insertBefore(why, ulog);
      }
      toast(ok ? t("settings.comfy.updatedToast")
               : (reason || t("settings.comfy.updateUnfinishedToast")), !ok);
      // Same reasoning as Set up: never re-render over a failure log the toast just
      // pointed at. On success re-render so the version line and pill refresh.
      if (ok) renderManagedComfyPanel(host, toggleFields);
      else resetUpdate();
    };
    return;
  }

  if (st.state === "corrupt") {
    // An earlier setup attempt was abandoned (a crashed process, a closed
    // browser tab mid-setup) before the completion marker was written - the
    // checkout dir exists but is_managed_comfy_installed() correctly says no.
    // Offer Repair instead of a dead end: Set up would just hit the route's
    // own "already exists" 409, and there is no Remove button in THIS branch
    // (that only appears once genuinely installed) - a user would otherwise
    // have no way out short of the CLI.
    pill.textContent = t("settings.comfy.pillIncomplete");
    host.appendChild(el("div", "sub",
      t("settings.comfy.incompleteBody", { path: st.path || t("settings.comfy.dataFolder") })));
    const actions = el("div", "actions");
    const repair = el("button", "btn-primary comfy-managed-repair-btn", t("settings.comfy.repair"));
    repair.type = "button";
    actions.appendChild(repair);
    host.appendChild(actions);
    const log = el("pre", "comfy-managed-log");
    log.style.display = "none";
    host.appendChild(log);
    repair.onclick = () => confirmDanger(
      t("settings.comfy.repairTitle"),
      t("settings.comfy.repairBody"),
      t("settings.comfy.repair"),
      async () => {
        repair.disabled = true;
        repair.textContent = t("settings.comfy.repairing");
        log.style.display = "";
        log.textContent = "";
        const indicator = startComfyJobIndicator(repair, log);
        let jobId;
        try {
          const r = await fetch("/api/comfy/repair",
                                { method: "POST", headers: authHeaders() });
          const d = await r.json().catch(() => ({}));
          if (!r.ok) {
            toast(d.detail || t("settings.comfy.repairFailed"), true);
            indicator.stop();
            repair.disabled = false;
            repair.textContent = t("settings.comfy.repair");
            log.style.display = "none";
            return;
          }
          jobId = d.job_id;
        } catch {
          toast(t("settings.comfy.repairFailed"), true);
          indicator.stop();
          repair.disabled = false;
          repair.textContent = t("settings.comfy.repair");
          return;
        }
        const end = await streamJob(jobId, (line) => {
          indicator.onLine();
          log.textContent += line + "\n";
          log.scrollTop = log.scrollHeight;
        });
        indicator.stop();
        const ok = !!(end && end.status === "done");
        toast(ok ? t("settings.comfy.readyToast") : t("settings.comfy.repairUnfinishedToast"), !ok);
        if (ok) {
          renderManagedComfyPanel(host, toggleFields);
        } else {
          // Same reasoning as the Set-up flow below: do not re-render over a
          // failure log the toast just pointed the user at.
          repair.disabled = false;
          repair.textContent = t("settings.comfy.repair");
        }
      });
    return;
  }

  // "installing": a setup job is genuinely running right now (checked by
  // reading the actual job registry, not inferred). This page has no local
  // job id for it - it may have been started from this very tab moments ago
  // (a navigate-away-and-back resets the local `jobId` variable the click
  // handler below uses) just as easily as from another tab/session, so the
  // message must not guess which. Look the running job up via /api/activity
  // (ADR-0008 - the one route that finds a job without already holding its
  // id) and re-attach a live log to it, same as the Setup button's own flow,
  // instead of leaving the user with a static "please wait".
  pill.textContent = st.state === "installing" ? t("settings.comfy.pillInstalling") : t("settings.comfy.pillNotSetUp");
  if (st.state === "installing") {
    host.appendChild(el("div", "sub",
      t("settings.comfy.setupRunning")));
    const log = el("pre", "comfy-managed-log");
    host.appendChild(log);
    let jobId = null;
    try {
      const r = await fetch("/api/activity", { headers: authHeaders() });
      if (r.ok) {
        const d = await r.json();
        const op = (d.operations || [])
          .find((o) => o.kind === "comfy-setup" && o.status === "running");
        if (op) jobId = op.id;
      }
    } catch { /* fall through to the not-found message below */ }
    if (!jobId) {
      // Not found is not necessarily stale: /api/activity is owner-filtered
      // (KEY-SCOPE-2), so on a keyed server with distinct principals this is
      // the expected, PERSISTENT result for a job another key started - state
      // will keep reading "installing" on every future check too. Do NOT
      // recurse into another render here: state staying "installing" forever
      // would turn that into an unbounded fetch loop. Say plainly that the
      // live log is unavailable and stop; the pill above already shows
      // "installing...", and revisiting this page later re-checks fresh.
      log.textContent = t("settings.comfy.noLiveOutput");
      return;
    }
    // No button exists in this branch (an "installing" state deliberately
    // offers no action button - see the test asserting that), so the
    // indicator's spinner anchors to the status pill instead.
    const indicator = startComfyJobIndicator(pill, log);
    const end = await streamJob(jobId, (line) => {
      indicator.onLine();
      log.textContent += line + "\n";
      log.scrollTop = log.scrollHeight;
    });
    indicator.stop();
    const ok = !!(end && end.status === "done");
    toast(ok ? t("settings.comfy.readyToast") : t("settings.comfy.setupUnfinishedToast"), !ok);
    // Same reasoning as the Set-up flow below: only re-render on success. On
    // failure, renderManagedComfyPanel's host.replaceChildren() would destroy
    // the log this toast just told the user to check, the instant it appears.
    if (ok) renderManagedComfyPanel(host, toggleFields);
    return;
  }
  appendCardHelp(host, "settings.comfy.setupIntro");

  // Not installed: offer to set it up. Provisioning is long (multi-GB), so it runs
  // as a background job whose log streams into <pre> below - the request never blocks.
  const actions = el("div", "actions");
  const setup = el("button", "btn-primary comfy-managed-setup-btn",
                   t("settings.comfy.setup"));
  setup.type = "button";
  actions.appendChild(setup);
  host.appendChild(actions);
  const log = el("pre", "comfy-managed-log");
  log.style.display = "none";
  host.appendChild(log);
  const reset = () => {
    setup.disabled = false;
    setup.textContent = t("settings.comfy.setup");
  };
  setup.onclick = async () => {
    setup.disabled = true;
    setup.textContent = t("settings.comfy.settingUp");
    log.style.display = "";
    log.textContent = "";
    const indicator = startComfyJobIndicator(setup, log);
    let jobId;
    try {
      const r = await fetch("/api/comfy/setup",
                            { method: "POST", headers: authHeaders() });
      const d = await r.json().catch(() => ({}));
      if (!r.ok) {
        toast(d.detail || t("settings.comfy.setupFailed"), true);
        indicator.stop();
        reset();
        log.style.display = "none";
        return;
      }
      jobId = d.job_id;
    } catch {
      toast(t("settings.comfy.setupFailed"), true);
      indicator.stop();
      reset();
      return;
    }
    const end = await streamJob(jobId, (line) => {
      indicator.onLine();
      log.textContent += line + "\n";
      log.scrollTop = log.scrollHeight;
    });
    indicator.stop();
    const ok = !!(end && end.status === "done");
    toast(ok ? t("settings.comfy.readyToast") : t("settings.comfy.setupUnfinishedToast"), !ok);
    if (ok) {
      // Re-read status: swaps to the coexistence-fields + Remove view.
      renderManagedComfyPanel(host, toggleFields);
    } else {
      // Do NOT re-render on failure: renderManagedComfyPanel starts with
      // host.replaceChildren(), which would destroy the log this toast just
      // told the user to check, the instant it appears - the log window
      // "vanishes when it errors" with no way to read the real reason.
      // Leave it visible; re-enable the button so a retry is one click away
      // (its own onclick clears the log itself, before starting fresh).
      reset();
    }
  };
}

// R11/R12: live media subsection registry, so we can re-render just the saved one
// (R12) and prefill fields between subsections client-side (R11).
export let _mediaSubs = {};        // name -> { sub: <div.media-subsection>, label, fields }
export let _mediaControls = {};    // name -> controls[] (each {field,node,read,write,orig})

// media subsection name -> {badge, paint}: paint(d) sets that card's ComfyUI
// badge and Stop/Restart from one /v1/comfy/status answer (null when the
// status could not be read).
const _comfyStatusViews = {};
let _comfyStatusRead = 0;

/** Read /v1/comfy/status once and repaint the ComfyUI badge of every media
 *  card on the Settings page: they all show the same ComfyUI. */
export function checkComfyStatus() {
  const read = ++_comfyStatusRead;
  return fetch("/v1/comfy/status", { headers: authHeaders() })
    .then(r => (r.ok ? r.json() : null))
    .catch(() => null)
    .then(d => {
      if (read !== _comfyStatusRead) return;
      for (const [name, view] of Object.entries(_comfyStatusViews)) {
        if (_mediaSubs[name]?.sub.contains(view.badge)) view.paint(d);
        else delete _comfyStatusViews[name];
      }
    });
}

/** (Re)build one media subsection's body in place (head + grid + Copy-from + Save)
 *  from its registered fields. Used for the initial build and the R12 single-
 *  subsection re-render after a save. */
export function renderMediaSubsection(name) {
  const entry = _mediaSubs[name];
  if (!entry) return;
  const { sub, label, fields } = entry;
  sub.replaceChildren();
  const head = el("h4", "media-sub-head", label);
  const wrap = el("div", "card-head");
  wrap.appendChild(iconEl(name, "ic cat-ic cat-teal"));
  const txt = el("div", "card-head-text");
  txt.appendChild(head);
  wrap.appendChild(txt);
  sub.appendChild(wrap);
  if (["image", "music", "video"].includes(name)) {
    // docs/gui-design.md rule 6: state renders as a .job-state pill, not an
    // inline-JS-styled span. checking -> base pill (neutral, matches the old
    // no-color-set look); Running/Stopped/Unknown are set by checkComfyStatus().
    const badge = el("span", "comfy-status-badge job-state", t("settings.comfy.checking"));
    head.appendChild(badge);
    
    // NEW-STOPCOMFY: Stop/Restart controls. Stop shows whenever ComfyUI is up
    // (it always aborts the render + clears the queue; it terminates the process
    // only if localm launched it). Restart shows only for a localm-launched one.
    const stopBtn = el("button", "btn-secondary comfy-stop-btn", t("settings.comfy.stop"));
    const restartBtn = el("button", "btn-secondary comfy-restart-btn", t("settings.comfy.restart"));
    for (const b of [stopBtn, restartBtn]) {
      b.type = "button";
      b.style.marginLeft = "8px";
      b.style.display = "none";
    }
    head.appendChild(stopBtn);
    head.appendChild(restartBtn);

    // ComfyUI status is checked here (Settings page opened), on app start, on
    // the Image/Music/Video page being opened, before the first task
    // submission, and after Stop/Restart below - not on a recurring timer.
    // /v1/comfy/status answers for the one ComfyUI every media card shows, so
    // each card registers its badge and every check repaints all of them.
    _comfyStatusViews[name] = { badge, paint: (d) => {
      if (!d) {
        badge.textContent = t("settings.comfy.unknown");
        badge.className = "comfy-status-badge job-state st-unknown";
        stopBtn.style.display = "none";
        restartBtn.style.display = "none";
        return;
      }
      badge.textContent = d.alive ? t("settings.comfy.running") : t("settings.comfy.stopped");
      badge.className = "comfy-status-badge job-state " + (d.alive ? "st-ok" : "st-error");
      stopBtn.style.display = d.alive ? "" : "none";
      restartBtn.style.display = d.launched_by_localm ? "" : "none";
    } };

    const comfyAction = (path, btn, busyLabel) => {
      const prev = btn.textContent;
      btn.disabled = true; btn.textContent = busyLabel;
      fetch(path, { method: "POST", headers: authHeaders() })
        .then(r => r.json())
        .then(d => { if (d && d.message) toast(d.message, !d.ok); })
        .catch(() => toast(t("settings.comfy.controlFailed"), true))
        .finally(() => { btn.disabled = false; btn.textContent = prev; checkComfyStatus(); });
    };
    stopBtn.onclick = () => comfyAction("/v1/comfy/stop", stopBtn, t("settings.comfy.stopping"));
    restartBtn.onclick = () => comfyAction("/v1/comfy/restart", restartBtn, t("settings.comfy.restarting"));

    checkComfyStatus();
  }
  
  const grid = el("div", "settings-fields");
  const controls = [];
  for (const f of (fields || [])) {
    const ctrl = buildSettingControl({
      key: f.key, widget: f.widget, label: f.label, help: f.help,
      catalog_scopes: [name, "media"],
      default: f.value, options: f.options,
      is_set: f.is_set, is_override: f.is_override, env_set: f.env_set,
      auto: f.auto, action: f.action,
    });
    if (!ctrl) continue;
    ctrl.orig = f.value;
    if (!f.is_override) ctrl.node.classList.add("media-inherited");
    controls.push(ctrl);
    grid.appendChild(ctrl.node);
  }
  _mediaControls[name] = controls;
  sub.appendChild(grid);
  enhanceNativeModelFields(name, controls);

  const actions = el("div", "actions");
  // R11/R13: client-side "Copy from <other>" - prefills this subsection's shared
  // fields from another subsection's CURRENT in-DOM values. It is a one-shot
  // SNAPSHOT copy (reads the source once on click, writes here), with NO live
  // binding between subsections, so an A->B then B->A sequence cannot loop. Never
  // shown on the subsection's own row (no self-copy).
  for (const other of MEDIA_PLUGIN_ORDER) {
    if (other === name || !_mediaSubs[other]) continue;
    const copy = el("button", "btn-secondary media-copy-from",
                    t("settings.media.copyFrom", { name: _mediaSubs[other].label }));
    copy.type = "button";
    copy.dataset.from = other;
    copy.onclick = () => copyMediaFields(other, name);
    actions.appendChild(copy);
  }
  const save = el("button", "btn-primary media-save", t("settings.save.section", { name: label }));
  save.onclick = () => savingState(save, () => saveMediaPlugin(name));
  actions.appendChild(save);
  sub.appendChild(actions);
}

const NATIVE_MODEL_ROUTES = { image: "imagine", video: "video", music: "music" };
const CUSTOM_PATH = "__custom_path__";

/** The registered models each native model setting can name, from the
 *  page's native-models route: `{fieldKey: [{name, file, family_label}]}`. */
function nativeFieldOptions(name, data) {
  if (name === "music") {
    const c = data.components || {};
    return { native_dit: c.dit, native_text_encoder: c.text_encoder,
             native_vae: c.vae, native_lm: c.lm, native_vocoder: c.vocoder };
  }
  const s = data.slots || {};
  return { native_model: data.models, native_clip_l: s.clip_l, native_clip_g: s.clip_g,
           native_t5xxl: s.t5xxl, native_llm: s.llm, native_vae: s.vae,
           native_clip_vision: s.clip_vision, native_high_noise_model: data.models };
}

/** Put a dropdown of registered models in front of each native model text
 *  field of media subsection *name*. The text box stays the saved value: a
 *  pick writes the model name into it; "Custom path..." (or a saved value that
 *  is not a registered name) shows it for a file path. */
export async function enhanceNativeModelFields(name, controls) {
  const route = NATIVE_MODEL_ROUTES[name];
  if (!route) return;
  const keys = new Set(["native_model", "native_clip_l", "native_clip_g", "native_t5xxl",
    "native_llm", "native_vae", "native_clip_vision", "native_high_noise_model", "native_dit",
    "native_text_encoder", "native_lm", "native_vocoder"]);
  const targets = controls.filter((c) => keys.has(c.field.key));
  if (!targets.length) return;
  let data;
  try {
    const r = await fetch(`/api/${route}/native-models`, { headers: authHeaders() });
    if (!r.ok) return;
    data = await r.json();
  } catch { return; }
  const opts = nativeFieldOptions(name, data);
  for (const c of targets) {
    const input = c.node.querySelector("input");
    if (!input || c.node.querySelector("select.native-model-select")) continue;
    const items = opts[c.field.key] || [];
    const value = input.value.trim();
    const known = !value || items.some((it) => it.name === value);
    const sel = nativeModelSelect(items, known ? value : "", t("settings.nativeModel.automatic"));
    sel.classList.add("native-model-select");
    const custom = document.createElement("option");
    custom.value = CUSTOM_PATH;
    custom.textContent = t("settings.nativeModel.customPath");
    sel.appendChild(custom);
    if (!known) sel.value = CUSTOM_PATH;
    input.hidden = known;
    sel.onchange = () => {
      if (sel.value === CUSTOM_PATH) {
        input.hidden = false;
        input.focus();
      } else {
        input.hidden = true;
        input.value = sel.value;
        input.dispatchEvent(new Event("input", { bubbles: true }));
      }
      c.node.classList.remove("media-inherited");
    };
    input.before(sel);
  }
}

/** R11: prefill the *to* subsection's shared fields from the *from* subsection's
 *  current in-DOM values. Prefill only (no server call); the user still presses
 *  Save. Only fields present in BOTH subsections are copied. */
export function copyMediaFields(from, to) {
  const src = _mediaControls[from] || [];
  const dst = _mediaControls[to] || [];
  const byKey = {};
  for (const c of src) byKey[c.field.key] = c;
  let n = 0;
  for (const c of dst) {
    const s = byKey[c.field.key];
    if (!s || !c.write) continue;     // only fields both subsections have
    c.write(s.read());
    c.node.classList.remove("media-inherited");
    n += 1;
  }
  const label = (_mediaSubs[from] || {}).label || from;
  toast(n ? tn("settings.media.copied", n, { label })
          : t("settings.media.nothingToCopy"), !n);
}

/** Wire the search box (top level, like the other page controls). Typing filters
 *  live; Escape clears without leaving the page. */
setupSettingsViews(() => {
  if (settingsFilterTerms().length) applySettingsFilter();
  else buildSettingsNav();
});
const _settingsFilterBox = $("settings-filter");
if (_settingsFilterBox) {
  _settingsFilterBox.addEventListener("input", () => {
    _settingsFilterQuery = _settingsFilterBox.value || "";
    applySettingsFilter();
  });
  _settingsFilterBox.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { e.preventDefault(); clearSettingsFilter(); }
  });
}

/** Say what a save, answered with *saved*, did to the link in the person's ComfyUI: that it
 *  was added, and what could not be done. */
function sayComfyLink(saved) {
  if (saved.comfy_link_added) toast(t("said.comfyLinkAdded"));
  for (const warning of saved.warnings || []) toast(warning, true);
}

/** Save one media plugin's block: POST only the fields the user changed (so an
 *  untouched inherited field is not pinned), then re-render JUST this subsection
 *  (R12) so unsaved edits in the other subsections are preserved. */
export async function saveMediaPlugin(name) {
  const controls = _mediaControls[name] || [];
  const updates = {};
  for (const c of controls) {
    const cur = c.read();
    if (_mediaChanged(cur, c.orig)) updates[c.field.key] = cur === undefined ? "" : cur;
  }
  if (!Object.keys(updates).length) { toast(t("settings.toast.nothingChanged")); return; }
  const r = await fetch("/v1/media/config/" + encodeURIComponent(name), {
    method: "POST", headers: authHeaders(), body: JSON.stringify(updates),
  });
  const data = await r.json().catch(() => ({}));
  if (r.ok) {
    toast(t("settings.toast.saved"));
    sayComfyLink(data);
    // R12: re-render ONLY this subsection from the server's normalised fields. A
    // full refreshSettingsPage() here wiped unsaved edits in the other two.
    if (data && Array.isArray(data.fields) && _mediaSubs[name]) {
      _mediaSubs[name].fields = data.fields;
      renderMediaSubsection(name);
      renderOwnComfyBox(data.own_comfy);
      syncSettingsView($("settings-content"));
      renderIfWaitingAndClean();
    } else {
      refreshSettingsPage();   // fallback if the response shape is unexpected
    }
  } else {
    toast(labelledRefusal(data.detail, controls) || t("settings.toast.saveFailed"), true);
  }
}


/* ================================================================ */
/*  Settings > Diagnostics                                           */
/* ================================================================ */
/* The ACTIVE self-checks from `localm doctor`, run in the app. The five probes
   live server-side in localm/diagnostics.py and are shared with the CLI, so the
   two surfaces cannot drift; this only renders them.

   THE WORDING IS THE DESIGN DECISION HERE. A terminal shows a transcript and the
   reader draws their own conclusion; a card has to state one. So the verdict line
   always says WHAT was checked ("5 active checks"), never "your system is fine" -
   these five probes are a real but narrow slice, and a card that overclaims is
   worse than no card, because the next person trusts it. */

// Rendered pill per check status. `skipped` is deliberately the NEUTRAL pill
// (no st- modifier): an absent optional backend is the common case and is not a
// fault, so painting it yellow would put a warning on every ordinary box.
const _DOCTOR_PILL = { ok: "st-ok", warn: "st-warn", fail: "st-error",
                       error: "st-error", skipped: "" };
const _DOCTOR_WORD_KEY = { ok: "settings.diagnostics.wordOk", warn: "settings.diagnostics.wordWarn",
                           fail: "settings.diagnostics.wordFail", error: "settings.diagnostics.wordError",
                           skipped: "settings.diagnostics.wordSkipped" };
function _doctorWord(status) {
  return _DOCTOR_WORD_KEY[status] ? t(_DOCTOR_WORD_KEY[status]) : status;
}

// The poll that runs, so entering Settings twice does not start a second poll loop
// against the same job; null when none does.
let _doctorPolling = null;

// What stands under a line of the model scan, by its kind (Finding.page in
// localm/diagnostics.py): the advice, the buttons and the words after them.
const _SCAN_LINES = {
  problem: { advice: "settings.diagnostics.scanAdviceProblem", buttons: ["remove", "again", "keep"] },
  check: { advice: "settings.diagnostics.scanAdviceCheck", buttons: ["remove", "again", "keep"] },
  incomplete: { advice: "settings.diagnostics.scanAdviceIncomplete", buttons: ["again", "remove"] },
  missing: { buttons: ["models"] },
  "runtime-missing": { buttons: ["install"], after: "settings.diagnostics.scanThenAgain" },
  "runtime-broken": { buttons: ["repair"], after: "settings.diagnostics.scanThenAgain" },
};

// The buttons. `right` is the one of the caller's rights (`may`) it needs, `busy` what it
// says while its action runs.
const _SCAN_BUTTONS = {
  remove: { label: "models.remove.confirmLabel", right: "remove",
    run: (names, button) => openRemoveWindow(names, button) },
  keep: { label: "settings.diagnostics.scanKeep", right: "keep",
    run: (names) => window.keepModelAsItIs(names[0]) },
  again: { label: "settings.diagnostics.scanAgain", busy: "settings.diagnostics.scanRunning", right: "scan",
    run: async (names) => {
      const error = await _startDoctorRun(_DOCTOR_PARTS.scan, names[0]);
      if (error) toast(error, true);
    } },
  models: { label: "settings.diagnostics.scanOpenModels", run: () => showView("models") },
  install: { label: "loadNotice.action.installRuntime", right: "runtime",
    run: () => window.installRuntimeFromElsewhere() },
  repair: { label: "loadNotice.action.repairRuntime", right: "runtime",
    run: () => window.installRuntimeFromElsewhere() },
};

// The buttons whose action is still running, by label key and models. A row drawn anew
// meanwhile has them disabled.
const _scanBusy = new Set();

// What the server says was done to a model since the scan (`page.done`).
const _SCAN_DONE = { removed: "settings.diagnostics.scanRemoved", kept: "settings.diagnostics.scanKept" };

// What runs now: the model scan, and either of the two runs.
const _doctorRuns = { scan: false, any: false };

/** Disables the buttons under the lines of the model scan while a scan runs, Scan again also
 *  while the self-checks do, and each one while its own action does. */
function paintScanButtons() {
  for (const b of document.querySelectorAll(".doctor-scan-actions button")) {
    const busy = _scanBusy.has(b.dataset.key);
    b.disabled = busy || (b.dataset.busy ? _doctorRuns.any : _doctorRuns.scan);
    if (!b.dataset.busy) continue;
    b.textContent = busy ? b.dataset.busy : b.dataset.label;
    b.setAttribute("aria-label", `${b.textContent}: ${b.dataset.model}`);
  }
}

/** The elements under a line of the model scan: its advice, buttons and box. *page* is the
 *  line's Finding.page, *may* says what the caller has the right to. */
function scanLineParts(page, may) {
  const look = _SCAN_LINES[page.kind] || {};
  const names = page.names || [];
  // A screen reader hears which model a button or a box belongs to.
  const label = (node, text) => {
    if (names.length) node.setAttribute("aria-label", `${text}: ${names[0]}`);
    return node;
  };
  const said = (key) => el("div", "doctor-check-hint", t(key));
  const parts = [];
  const buttons = (look.buttons || []).map((b) => _SCAN_BUTTONS[b]).filter((b) => !b.right || (may || {})[b.right]);
  if (_SCAN_DONE[page.done]) {
    const done = said(_SCAN_DONE[page.done]);
    done.dataset.done = names[0];
    done.tabIndex = -1;
    parts.push(done);
  } else {
    if (look.advice) {
      parts.push(said(page.kind === "incomplete" && page.again
        ? "settings.diagnostics.scanAgainIncomplete" : look.advice));
      parts[0].classList.add("doctor-scan-advice");
    }
    const row = el("div", "doctor-scan-actions");
    for (const b of buttons) {
      const button = label(el("button", "btn-secondary", t(b.label)), t(b.label));
      button.type = "button";
      const key = button.dataset.key = JSON.stringify([b.label, names]);
      if (b.busy) Object.assign(button.dataset, { label: t(b.label), busy: t(b.busy), model: names[0] });
      button.onclick = async () => {
        if (_scanBusy.has(key)) return;
        _scanBusy.add(key);
        try {
          await b.run(names, button);
        } finally {
          _scanBusy.delete(key);
          paintScanButtons();
        }
        await refreshDiagnosticsCard();
        const next = [...document.querySelectorAll("[data-done], [data-key]")]
          .find((n) => n.dataset.done === names[0] || n.dataset.key === key);
        if (next && document.activeElement === document.body) next.focus();
      };
      row.appendChild(button);
    }
    if (buttons.length) {
      if (look.after) row.appendChild(el("span", "doctor-check-hint", t(look.after)));
      parts.push(row);
    }
  }
  const entries = page.box || [];
  if (entries.length) {
    const count = entries.reduce((n, e) => n + (e.names || []).length, 0);
    const title = count ? tn("settings.diagnostics.scanWhich", count) : t("settings.diagnostics.scanDetails");
    const box = el("details", "think-block scan-box");
    box.appendChild(label(el("summary", "", title), title));
    const inside = el("div");
    for (const e of entries) {
      if (e.text) inside.appendChild(el("p", "", checkText(e.text)));
      if (!e.names) continue;
      const list = el("ul");
      for (const name of e.names) list.appendChild(el("li", "", name));
      inside.appendChild(list);
    }
    box.appendChild(inside);
    parts.push(box);
  }
  return parts;
}

/** One check as a row: name + status pill, its sentence, and any extra lines
 *  the check produced (an ABI mismatch lists the fields that differ). *may*: see
 *  scanLineParts. */
function renderDoctorCheck(check, may) {
  const box = el("div", "doctor-check");
  const head = el("div", "job-head");
  head.appendChild(el("span", "job-name", checkText(check.label)));
  const pill = el("span", "job-state " + (_DOCTOR_PILL[check.status] || ""),
                  _doctorWord(check.status));
  head.appendChild(pill);
  box.appendChild(head);
  // `summary` is already the finding that carries the check's verdict (the
  // server picks it, so both surfaces agree on which line leads). Show the
  // OTHERS underneath - for a library that was found and then failed its BLAS
  // kernel check, the "found it" line is the context that makes the failure
  // readable - plus every finding's hints, which is where an ABI mismatch lists
  // the fields that actually differ.
  const findings = check.findings || [];
  const lead = findings.find((f) => f.status === check.status);
  // Its class gives a line the sign `localm doctor` prints for it (style.css). A check
  // with one line has its result in the pill alone.
  const sign = (f) => " doctor-line-" + (f.info ? "info" : f.status);
  const words = (f) => (f.page ? checkText(f.page.text || f.text)
    : f.note ? `${checkText(f.text).replace(/\.$/, "")} (${checkText(f.note)})` : checkText(f.text));
  if (check.summary) {
    const said = lead && (lead.page || check.summary.startsWith(lead.text)) ? words(lead) : checkText(check.summary);
    box.appendChild(el("div", "sub" + (lead && findings.length > 1 ? sign(lead) : ""), said));
  }
  // The line in `summary` keeps its hints under it, wherever it stands in the list.
  for (const f of lead ? [lead, ...findings.filter((x) => x !== lead)] : findings) {
    if (f !== lead) {
      box.appendChild(el("div", "doctor-check-hint" + sign(f), words(f)));
    }
    if (f.page) {
      box.append(...scanLineParts(f.page, may));
      // Tells the fold-out of this line apart from the others, in every language.
      if (box.lastChild.tagName === "DETAILS") box.lastChild.dataset.line = f.text;
    }
    else for (const h of f.hints || []) box.appendChild(el("div", "doctor-check-hint", checkText(h)));
  }
  return box;
}

// The card's two halves: the self-checks and the model scan. Each has its own
// button, status line, rows and wording.
const _DOCTOR_PARTS = {
  checks: {
    button: "doctor-run", status: "doctor-status", list: "doctor-checks",
    request: { scan_models: false },
    keys: {
      notRun: "settings.diagnostics.notRunYet",
      starting: "settings.diagnostics.startingChecks",
      couldNotRun: "settings.diagnostics.couldNotRun",
      couldNotStart: "settings.diagnostics.couldNotStart",
      lostContact: "settings.diagnostics.lostContact",
    },
    running(body) {
      const p = body.progress || {};
      // "3 of 5" counts what has FINISHED and names what is running now, which
      // is what the server sends - never a percentage invented here.
      return p.phase
        ? t("settings.diagnostics.runningPhase",
            { phase: checkText(p.phase), done: p.done || 0, total: p.total || (body.covers || []).length })
        : t("settings.diagnostics.runningGeneric");
    },
    finished(checks) {
      const bad = checks.filter((c) => c.status === "fail" || c.status === "warn");
      const ran = checks.filter((c) => c.status !== "skipped").length;
      return bad.length
        ? t("settings.diagnostics.needAttention", { bad: bad.length, ran })
        : t("settings.diagnostics.allPassed", { ran });
    },
  },
  scan: {
    button: "doctor-run-scan", status: "model-scan-status", list: "model-scan-checks",
    request: { scan_models: true, self_checks: false },
    keys: {
      notRun: "settings.diagnostics.scanNotRunYet",
      starting: "settings.diagnostics.scanStarting",
      couldNotRun: "settings.diagnostics.scanCouldNotRun",
      couldNotStart: "settings.diagnostics.scanCouldNotStart",
      lostContact: "settings.diagnostics.scanLostContact",
    },
    running(body) {
      // A scan reading a model sends "<check>: <model> (i/n), p%" as its phase.
      const phase = (body.progress || {}).phase || "";
      const at = phase.indexOf(": ");
      return at < 0
        ? t("settings.diagnostics.scanRunning")
        : t("settings.diagnostics.scanProgress", { detail: phase.slice(at + 2) });
    },
    finished: (checks) => (checks.some((c) => c.status === "fail" || c.status === "warn")
      ? t("settings.diagnostics.scanNeedsAttention")
      : t("settings.diagnostics.scanNothingFound")),
  },
};

function _doctorButtons() {
  return Object.values(_DOCTOR_PARTS).map((p) => $(p.button)).filter(Boolean);
}

/** Paint one half of the card from its own part of the GET body. */
function renderDoctorPart(part, body) {
  const status = $(part.status), list = $(part.list);
  if (!list) return;
  const report = body.report;
  const covers = body.covers || [];

  if (status) {
    status.hidden = false;
    if (body.running) {
      status.textContent = part.running(body);
    } else if (!report) {
      status.textContent = t(part.keys.notRun);
    } else if (report.verdict === "error") {
      // The run did not happen. This must never render as a clean result.
      showInlineError(status, t(part.keys.couldNotRun,
        { error: report.error || t("settings.diagnostics.noReasonReported") }));
    } else {
      const checks = report.checks || [];
      // The line of the model that was scanned again.
      const again = checks.flatMap((c) => c.findings || []).map((f) => f.page || {}).find((page) => page.again);
      const name = again && again.names[0];
      status.textContent = again && again.kind === "clean" ? t("settings.diagnostics.scanAgainClean", { name })
        : (again ? t("settings.diagnostics.scanAgainDone", { name }) + " " : "") + part.finished(checks);
    }
  }

  // Before the first run, still show the rows - so the card names what it is
  // about to check rather than presenting an unexplained button.
  //
  // Mid-run, each row says where it is, from the server's `done` count.
  const done = (body.progress || {}).done || 0;
  const placeholder = (i) => {
    if (!body.running) return t("settings.diagnostics.placeholderNotRunYet");
    if (i < done) return t("settings.diagnostics.placeholderChecked");
    return i === done ? t("settings.diagnostics.placeholderChecking") : t("settings.diagnostics.placeholderWaiting");
  };
  const rows = (report && report.checks && report.checks.length)
    ? report.checks
    : covers.map((c, i) => ({ key: c.key, label: c.label, status: "skipped",
                              summary: placeholder(i), findings: [] }));
  // The rows stay as they are while they say the same, so an open box, its scroll position
  // and the keyboard focus outlive the poll.
  const shown = JSON.stringify([document.documentElement.lang, body.may, rows]);
  if (list.dataset.shown !== shown) {
    list.dataset.shown = shown;
    const open = [...list.querySelectorAll("details[open]")].map((box) => box.dataset.line);
    list.replaceChildren(el("div", "sub doctor-earlier", t("settings.diagnostics.scanEarlier")),
      ...rows.map((c) => renderDoctorCheck(c, body.may)));
    for (const box of list.querySelectorAll("details")) box.open = open.includes(box.dataset.line);
  }
  // A scan that runs or could not be made leaves the result of the one before it.
  list.firstChild.hidden = !(part === _DOCTOR_PARTS.scan && report && (report.checks || []).length
    && (body.running || report.verdict === "error"));
  if (part === _DOCTOR_PARTS.scan) paintScanButtons();
}

// The half whose run was last seen in flight.
let _doctorRunningPart = _DOCTOR_PARTS.checks;

function _doctorIsRunning(body) {
  return !!(body.running || (body.model_scan && body.model_scan.running));
}

/** Paint the card from one GET /api/doctor body: the self-check fields at the
 *  top level, the model scan's under `model_scan`. */
export function renderDoctorReport(body) {
  const scan = body.model_scan || {};
  if (scan.running) _doctorRunningPart = _DOCTOR_PARTS.scan;
  else if (body.running) _doctorRunningPart = _DOCTOR_PARTS.checks;
  // A run of either kind disables both buttons.
  Object.assign(_doctorRuns, { scan: !!scan.running, any: _doctorIsRunning(body) });
  for (const b of _doctorButtons()) b.disabled = _doctorRuns.any;
  renderDoctorPart(_DOCTOR_PARTS.checks, body);
  renderDoctorPart(_DOCTOR_PARTS.scan, scan);
}

/** Fetch and paint. Also resumes polling when a run started elsewhere (another
 *  tab, or this one before a reload) is still in flight - ADR-0008. */
export async function refreshDiagnosticsCard() {
  if (!$("doctor-checks")) return;
  try {
    const r = await fetch("/api/doctor", { headers: authHeaders() });
    if (!r.ok) return;
    const body = await r.json();
    renderDoctorReport(body);
    if (_doctorIsRunning(body)) pollDiagnostics();
  } catch { /* a card that cannot reach the server just stays as it was */ }
}

/** Poll until the run finishes, then paint the result. Resolves to the last answer, or to
 *  undefined when the server could not be reached. One poll at a time: a second call waits
 *  for the first. */
export function pollDiagnostics() {
  _doctorPolling = _doctorPolling || _pollDiagnostics();
  return _doctorPolling;
}

async function _pollDiagnostics() {
  try {
    for (;;) {
      await new Promise((res) => setTimeout(res, 1000));
      const r = await fetch("/api/doctor", { headers: authHeaders() });
      if (!r.ok) throw new Error(r.statusText);
      const body = await r.json();
      renderDoctorReport(body);
      if (!_doctorIsRunning(body)) return body;
    }
  } catch {
    // Say so rather than leaving the card frozen mid-run: a stalled poll and a
    // still-running check look identical from the outside.
    const status = $(_doctorRunningPart.status);
    if (status) { status.hidden = false; status.textContent = t(_doctorRunningPart.keys.lostContact); }
    Object.assign(_doctorRuns, { scan: false, any: false });
    for (const b of _doctorButtons()) b.disabled = false;
    paintScanButtons();
  } finally { _doctorPolling = null; }
}

/** Start the runs of *part* and wait for the result; *again* names a model to read anew.
 *  Resolves to "" when the result is there, else to what the status line says went wrong. */
async function _startDoctorRun(part, again) {
  const status = $(part.status);
  const buttons = _doctorButtons();
  for (const b of buttons) b.disabled = true;
  Object.assign(_doctorRuns, { scan: part === _DOCTOR_PARTS.scan, any: true });
  paintScanButtons();
  _doctorRunningPart = part;
  if (status) { status.hidden = false; status.textContent = t(part.keys.starting); }
  try {
    const r = await fetch("/api/doctor/run", {
      method: "POST", headers: authHeaders(),
      body: JSON.stringify({ ...part.request, ...(again && { scan_again: again }) }),
    });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d.detail || r.statusText);
  } catch (e) {
    showInlineError(status, t(part.keys.couldNotStart, { message: e.message }));
    Object.assign(_doctorRuns, { scan: false, any: false });
    for (const b of buttons) b.disabled = false;
    paintScanButtons();
    return status.textContent;
  }
  const body = await pollDiagnostics();
  const made = body && (body.model_scan || {}).report;
  return made && made.verdict !== "error" ? "" : status.textContent;
}
window.scanModelAgain = (name) => _startDoctorRun(_DOCTOR_PARTS.scan, name);
/** The model scan that runs, wherever it was started, as {ended}: a promise for its end; else null. */
window.modelScanUnderWay = async () => {
  if (!_doctorPolling) await refreshDiagnosticsCard();
  return _doctorRuns.scan && _doctorPolling ? { ended: _doctorPolling } : null;
};

/** Start the self-checks; the models are not scanned. */
export async function runDiagnostics() {
  await _startDoctorRun(_DOCTOR_PARTS.checks);
}

/** Start the model scan; no self-check runs. */
export async function runModelScan() {
  await _startDoctorRun(_DOCTOR_PARTS.scan);
}
if ($("doctor-run")) $("doctor-run").onclick = () => runDiagnostics();
if ($("doctor-run-scan")) $("doctor-run-scan").onclick = () => runModelScan();
