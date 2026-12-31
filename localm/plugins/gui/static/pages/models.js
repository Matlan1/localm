// SPDX-License-Identifier: AGPL-3.0-or-later
/* localm GUI - Models page. */
"use strict";

// --- ES module imports ---
import { clearRecentGuiErrors, dismissRecentGuiError, onRecentGuiErrorsChange, recentGuiErrors } from "../app/client-log.js";
import { pickDirectory } from "../app/picker.js";
import { $, GIB, askAndConvert, authHeaders, cancelJob, chooseComfyPlace, comfyPlace, confirmDanger, confirmDangerAsync, copyTextWithFeedback, downloadRate, el, fmtBytes, fmtDuration, keepReason, okToQuit, openModal, promptText, readSSE, renderMarkdown, showInlineError, streamJob, toast, setBusy, whileBusy } from "../app/helpers.js";
import { initModelRemoval, keepTicks, openRemoveWindow, refreshOffList, removalTick } from "./models-remove.js";
import { onLanguageReload, t, tn } from "../app/i18n.js";
import { onServerUnreachable } from "../app/init.js";
import { bugAttachmentIds, bugAttachmentsBlocked, offerBugLeaveOut, clearBugAttachments, createAttachmentArea, initBugAttachments, showReviewFiles, stagedFiles } from "../app/bugreport-attachments.js";
import { emptyState, iconEl } from "../app/icons.js";
import { fitTable } from "../app/table-fit.js";
import { refreshModels, scanMarkShown, setScanMarkSettings, showKeyGate, switchModel, toastLoadFailure, toastLoadResult } from "../app/models-sidebar.js";
import { deleteInterrupted, findInterrupted, interruptedState, loadInterrupted, onInterruptedChange, renderInterrupted, setResumeHandler, startResume } from "../app/interrupted-pulls.js";
import { PLAIN_RELOAD_KEYS, backendOverrideNote, caps, capsLoaded, refreshBackendInfo, refreshPerfEstimate, reloadWithToasts } from "../app/settings-perf.js";
import { failureText, mayDo, pageText, partsText, scanText, updateText } from "../app/remedies.js";
import { onSetupCard, setupCardUpdateLine } from "../app/setup-card.js";

/* ================================================================ */
/*  Models page                                                      */
/* ================================================================ */

export function fmtSize(bytes) {
  if (bytes == null) return "";
  return (bytes / GIB).toFixed(2) + " GB";   // binary GiB, labelled GB
}

// An ISO calendar date. mtime is a nullable epoch-seconds float from /api/models.
export function fmtModelDate(mtime) {
  if (mtime == null) return "";
  try { return new Date(mtime * 1000).toISOString().slice(0, 10); }
  catch { return ""; }
}

// The Registered-models table tab (All/LLMs/Embedding/...). Scopes only the
// installed-models TABLE below; the HuggingFace SEARCH has its own Type
// checkboxes (discTypes()).
let currentTypeFilter = "all";

// The Other tab's data-type, not a MODEL_TYPES value. It collects every type
// the strip has no tab for: "unknown", mmproj, and whatever the registry gains
// next.
export const OTHER_TAB = "other";

// Two browser-only display preferences for this list, read from localStorage at
// RENDER time rather than cached in a module variable.
export const SHOW_OTHER_KEY = "localm.showOtherModelsInAll";
export const GROUP_BY_TYPE_KEY = "localm.modelsGroupByType";

// Selectable model types - mirrors localm.model_manager.registry.MODEL_TYPES
// (keep in sync). Powers the per-row one-click set-type control, and gives the
// group-by-type headings a stable order for a type the tab strip does not name.
const MODEL_TYPE_OPTIONS =
  ["llm", "embedding", "mmproj", "tts", "diffusion-unet", "text-encoder", "vae", "vocoder", "planner",
   "lora", "upscaler", "controlnet", "textual-inversion", "segmentation", "decision", "unknown"];

// Types whose purpose is not obvious from the name: what the model is for, shown
// under the type pill and in its tooltip.
const TYPE_HINT_KEYS = {
  "decision": "models.typeHint.decision",
  "text-encoder": "models.typeHint.textEncoder",
  "vocoder": "models.typeHint.vocoder",
  "planner": "models.typeHint.planner",
};

// The type reported for a registry entry with no recorded model_type. The route
// still sends `model_type: "llm"` for such an entry, plus
// `model_type_recorded: false`; an absent flag means recorded. Not
// identifier-shaped, so it can never collide with a MODEL_TYPES member and is
// never used as a selector (typeLabel's regex rejects it and returns it as the
// heading).
export const UNTAGGED_TYPE = "(not set)";

// The type a model reads as: UNTAGGED_TYPE when the route reports none is
// recorded, the recorded model_type otherwise, falling back to "llm". Every
// filter, count and grouping decision goes through this one helper.
export function modelTypeOf(m) {
  if (m && m.model_type_recorded === false) return UNTAGGED_TYPE;
  return (m && m.model_type) || "llm";
}

// The text typed in the installed-models search box. Narrows the TABLE (and its
// tab counts) only; the HuggingFace search is a separate control.
let currentSearchQuery = "";

// A model matches when the query is a case-insensitive substring of its name,
// source, type or architecture. An empty query matches everything.
export function modelMatchesQuery(m, query) {
  const q = String(query || "").trim().toLowerCase();
  if (!q) return true;
  const fields = [m && m.name, modelSourceText(m), modelTypeOf(m), m && m.architecture];
  return fields.some((f) => f && String(f).toLowerCase().includes(q));
}

// Which types have a tab of their own, read from the tab strip itself rather
// than from a second list here.
export function typesWithOwnTab() {
  const out = new Set();
  const nav = $("models-tab-nav");
  if (!nav) return out;
  for (const btn of nav.querySelectorAll(".tab-btn")) {
    const t = btn.dataset.type;
    if (t && t !== "all" && t !== OTHER_TAB) out.add(t);
  }
  return out;
}

// A group heading borrows the tab strip's own label. A type with no tab has no
// label to borrow and shows its raw registry value.
export function typeLabel(type) {
  const nav = $("models-tab-nav");
  if (nav && /^[a-z0-9-]+$/i.test(type)) {
    const btn = nav.querySelector(`.tab-btn[data-type="${type}"]`);
    if (btn) {
      const clone = btn.cloneNode(true);
      for (const c of clone.querySelectorAll(".tab-count")) c.remove();
      const text = clone.textContent.trim();
      if (text) return text;
    }
  }
  return type === UNTAGGED_TYPE ? `(${t("models.typeSelect.notSet")})` : type;
}

// Heading order: the tab strip's order first, then any remaining known type,
// then anything the registry grew that neither list names. Only types actually
// PRESENT are ordered.
function _groupOrder(present) {
  const have = new Set(present);
  const seen = new Set();
  const order = [];
  const push = (t) => {
    if (have.has(t) && !seen.has(t)) { seen.add(t); order.push(t); }
  };
  const nav = $("models-tab-nav");
  if (nav) for (const b of nav.querySelectorAll(".tab-btn")) push(b.dataset.type);
  for (const t of MODEL_TYPE_OPTIONS) push(t);
  for (const t of [...present].sort()) {
    if (t !== UNTAGGED_TYPE) push(t);
  }
  // Last: the untagged bucket, after every recorded type.
  push(UNTAGGED_TYPE);
  return order;
}

// Turn an already-sorted model list into a flat render list of heading markers
// and models, all for one table.
export function groupModelsByType(models) {
  const byType = new Map();
  for (const m of models) {
    const t = modelTypeOf(m);
    if (!byType.has(t)) byType.set(t, []);
    byType.get(t).push(m);
  }
  const out = [];
  for (const t of _groupOrder([...byType.keys()])) {
    const list = byType.get(t);
    out.push({ head: true, type: t, label: typeLabel(t), count: list.length });
    for (const m of list) out.push({ model: m });
  }
  return out;
}

// Grouping applies only to a view that can hold more than one type: All and
// Other. The control hides itself on a single-type tab (_syncViewOptControls).
function _groupingActive() {
  if (localStorage.getItem(GROUP_BY_TYPE_KEY) !== "true") return false;
  return currentTypeFilter === "all" || currentTypeFilter === OTHER_TAB;
}

// The note naming how many rows the All tab left out and where to find them.
// Also stands in for the empty state when every model is one of the hidden ones.
export function otherHiddenNote(n) {
  return el("div", "sub models-other-note", tn("models.otherHiddenNote", n));
}

// Show each display toggle only in the views it applies to.
function _syncViewOptControls() {
  const showOther = $("models-show-other-wrap");
  const group = $("models-group-wrap");
  if (showOther) showOther.hidden = currentTypeFilter !== "all";
  if (group) group.hidden = !(currentTypeFilter === "all" || currentTypeFilter === OTHER_TAB);
}
// Set when a discovery result is chosen, cleared on a successful add or a spec
// edit. {spec, type} - the Add handler attaches model_type only while spec
// still matches exactly what was prefilled.
let pendingPullTypeHint = null;
// The CivitAI file in an older format chosen in the search: {spec, name, virus, pickle}.
let pendingLegacyPull = null;

// The source as pulled: "hf:owner/repo", followed by "@revision" when the model was pulled at a named branch, tag or commit.
function modelSourceText(m) {
  const source = (m && m.source) || "";
  return source && m.revision ? source + "@" + m.revision : source;
}
// Registered-models table columns: label, how to read/compare a row, and
// whether it is sortable (the actions column is not). "kind" picks the
// comparator - "number" (size_bytes/mtime, both nullable) vs "string"
// (case-insensitive). The header row, the click/keydown handlers and the
// comparator all read this one list.
const MODEL_COLUMNS = [
  { key: "name", label: "models.col.name", sortable: true, kind: "string", get: (m) => m.name || "" },
  { key: "model_type", label: "models.col.role", sortable: true, kind: "string",
    get: (m) => (modelTypeOf(m) === UNTAGGED_TYPE ? "" : (m.model_type || "llm")) },
  { key: "source", label: "models.col.source", sortable: true, optional: true, kind: "string", get: (m) => modelSourceText(m) },
  { key: "size_bytes", label: "models.col.size", sortable: true, kind: "number", get: (m) => m.size_bytes },
  { key: "mtime", label: "models.col.modified", sortable: true, optional: true, kind: "number", get: (m) => m.mtime },
  { key: "actions", label: "", sortable: false },
];
const _SORTABLE_KEYS = MODEL_COLUMNS.filter((c) => c.sortable).map((c) => c.key);

// Persisted sort choice. Falls back to alphabetical-by-name whenever nothing is
// stored yet, or a stored value no longer names a real column.
let currentSortKey = _SORTABLE_KEYS.includes(localStorage.getItem("localm.modelsSortKey"))
  ? localStorage.getItem("localm.modelsSortKey") : "name";
let currentSortDir = ["asc", "desc"].includes(localStorage.getItem("localm.modelsSortDir"))
  ? localStorage.getItem("localm.modelsSortDir") : "asc";

// Compare two model rows on one column. Numbers (size_bytes, mtime) can be
// null, and a null ALWAYS sorts last, in both directions.
function _compareModelRows(a, b, col, dir) {
  const av = col.get(a);
  const bv = col.get(b);
  if (col.kind === "number") {
    const aNull = av == null;
    const bNull = bv == null;
    if (aNull && bNull) return 0;
    if (aNull) return 1;
    if (bNull) return -1;
    return dir === "asc" ? av - bv : bv - av;
  }
  const as = String(av).toLowerCase();
  const bs = String(bv).toLowerCase();
  if (as < bs) return dir === "asc" ? -1 : 1;
  if (as > bs) return dir === "asc" ? 1 : -1;
  return 0;
}

// Sort a copy of `models` by `sortKey`/`sortDir` ("asc"/"desc"). An unknown or
// non-sortable sortKey returns an unsorted copy rather than throwing.
export function sortModels(models, sortKey, sortDir) {
  const col = MODEL_COLUMNS.find((c) => c.key === sortKey && c.sortable);
  if (!col) return models.slice();
  return models.slice().sort((a, b) => _compareModelRows(a, b, col, sortDir));
}

// Guards refreshModelsPage() against overlapping calls. Every call captures this
// counter BEFORE it awaits anything, then re-checks it immediately before its
// single write into the shared `box`: a call superseded by a newer one discards
// its own render. Each render path writes with ONE replaceChildren().
let _modelsRenderGen = 0;
// True while _loadPullShortcuts() below is in flight, or once it has
// succeeded; false again after a failed fetch.
let _pullShortcutsLoaded = false;

// ---- GGUF LoRA adapters ----
// The unfiltered list from the last /api/models read: the attach dialog offers
// its chat models as bases.
let _modelsSnapshot = [];

/** "x0.8" for an adapter scale; "x1" for a whole number. */
export function fmtAdapterScale(scale) {
  const n = Number(scale);
  if (!Number.isFinite(n)) return "?";
  return "\u00d7" + String(Math.round(n * 1000) / 1000);
}

/** How a base model's attached adapters relate to what it runs with right now:
 *  "none" (nothing attached or applied), "attached" (not loaded; applied at the
 *  next load), "active" (loaded and running exactly the attached set),
 *  "pending" (loaded and running a different set: reload to apply the change). */
export function adapterLoadState(m) {
  const attached = Array.isArray(m.adapters) ? m.adapters : [];
  const applied = Array.isArray(m.applied_adapters) ? m.applied_adapters : [];
  if (!m.loaded && !m.adapter_resident) return attached.length ? "attached" : "none";
  if (!attached.length && !applied.length) return "none";
  const key = (a) => `${a.file || a.name}|${Number(a.scale)}`;
  const want = attached.map(key).sort();
  const have = applied.map(key).sort();
  return want.length === have.length && want.every((k, i) => k === have[i])
    ? "active" : "pending";
}

/** The adapter badges for one registered-models row as [{text, title, cls}].
 *  An adapter row says what it is attached to; a base row names the adapters it
 *  runs with (loaded), will run with (not loaded) or needs a reload to change. */
export function adapterBadgeSpecs(m) {
  const out = [];
  if (m.adapter) {
    if (m.base) {
      out.push({
        text: t("models.adapter.attachedTo", { base: m.base, scale: fmtAdapterScale(m.scale) }),
        title: m.base_registered === false ? t("models.adapter.baseMissing", { base: m.base }) : "",
        cls: m.base_registered === false ? "adapter-badge adapter-warn" : "adapter-badge",
      });
    } else {
      out.push({ text: t("models.adapter.notAttached"), title: t("models.adapter.notAttachedTitle"),
                 cls: "adapter-badge adapter-idle" });
    }
    return out;
  }
  const state = adapterLoadState(m);
  if (state === "none") return out;
  const listing = (m.adapters || []).map((a) => `${a.name} ${fmtAdapterScale(a.scale)}`).join(", ");
  if (state === "active") {
    for (const a of m.applied_adapters) {
      out.push({ text: t("models.adapter.running", { name: a.name, scale: fmtAdapterScale(a.scale) }),
                 title: t("models.adapter.runningTitle"), cls: "adapter-badge adapter-active" });
    }
  } else if (state === "pending") {
    out.push({ text: t("models.adapter.pendingReload"),
               title: t("models.adapter.pendingReloadTitle", { listing: listing || t("chat.none") }),
               cls: "adapter-badge adapter-warn" });
  } else {
    out.push({ text: tn("models.adapter.attachedCount", m.adapters.length), title: listing,
               cls: "adapter-badge" });
  }
  return out;
}

/** POST an attach. Resolves {ok, data}: data.detail carries the server's own
 *  refusal (a mismatched architecture names both). */
export async function postAdapterAttach(adapter, base, scale) {
  const r = await fetch("/api/models/adapters/attach", {
    method: "POST", headers: authHeaders(),
    body: JSON.stringify({ adapter, base, scale }),
  });
  const data = await r.json().catch(() => ({}));
  return { ok: r.ok, data };
}

export async function postAdapterDetach(adapter) {
  const r = await fetch("/api/models/adapters/detach", {
    method: "POST", headers: authHeaders(),
    body: JSON.stringify({ adapter }),
  });
  const data = await r.json().catch(() => ({}));
  return { ok: r.ok, data };
}

/** The chat models an adapter can be attached to, from the last list read:
 *  a chat model of another architecture is left out only when both
 *  architectures are known (the attach route refuses only that case). */
export function adapterBaseCandidates(adapter) {
  const arch = adapter && adapter.architecture;
  return _modelsSnapshot.filter((x) => !x.adapter && !x.missing
    && (!x.model_type || x.model_type === "llm")
    && (!arch || !x.architecture || x.architecture === arch));
}

export function openAdapterAttachModal(m) {
  const bases = adapterBaseCandidates(m);
  openModal(t("models.adapter.attachTitle", { name: m.name }), (body) => {
    if (!bases.length) {
      body.appendChild(el("p", "", t("models.adapter.noBases")));
      return;
    }
    const baseSel = el("select", "adapter-base-select");
    baseSel.id = "adapter-base";
    baseSel.setAttribute("aria-label", t("models.adapter.baseLabel"));
    for (const b of bases) {
      const opt = el("option", "", b.name);
      opt.value = b.name;
      if (b.name === m.base) opt.selected = true;
      baseSel.appendChild(opt);
    }
    const scaleIn = el("input", "adapter-scale-input");
    scaleIn.id = "adapter-scale";
    scaleIn.type = "number";
    scaleIn.step = "0.05";
    scaleIn.value = String(m.scale ?? 1);
    scaleIn.setAttribute("aria-label", t("models.adapter.scaleLabel"));
    const err = el("p", "form-error adapter-error");
    err.setAttribute("role", "alert");
    err.hidden = true;
    for (const [label, input] of [[t("models.adapter.baseLabel"), baseSel],
                                  [t("models.adapter.scaleLabel"), scaleIn]]) {
      const row = el("div", "adapter-field");
      row.appendChild(el("label", "", label));
      row.appendChild(input);
      body.appendChild(row);
    }
    body.appendChild(el("p", "sub", t("models.adapter.scaleHint")));
    body.appendChild(err);
    const actions = el("div", "actions adapter-actions");
    const cancel = el("button", "btn-secondary", t("common.modal.cancel"));
    cancel.onclick = () => ($("modal").style.display = "none");
    const ok = el("button", "btn-secondary adapter-attach-confirm", t("models.adapter.attachConfirm"));
    ok.onclick = async () => {
      const scale = Number(scaleIn.value);
      if (!Number.isFinite(scale) || scale === 0) {
        err.textContent = t("models.adapter.badScale");
        err.hidden = false;
        return;
      }
      ok.disabled = true;
      err.hidden = true;
      try {
        const { ok: good, data } = await postAdapterAttach(m.name, baseSel.value, scale);
        if (!good) {
          showInlineError(err, data.detail || t("models.adapter.attachFailed"));
          err.hidden = false;
          return;
        }
        $("modal").style.display = "none";
        toast(t(data.needs_reload ? "models.adapter.attachedReload" : "models.adapter.attachedToast",
                { name: m.name, base: baseSel.value }));
        refreshModelsPage();
      } catch (e) {
        showInlineError(err, t("models.adapter.attachFailedWith", { message: e.message }));
        err.hidden = false;
      } finally { ok.disabled = false; }
    };
    actions.appendChild(cancel);
    actions.appendChild(ok);
    body.appendChild(actions);
  });
}

export async function detachAdapterAction(m) {
  try {
    const { ok, data } = await postAdapterDetach(m.name);
    if (!ok) { toast(data.detail || t("models.adapter.detachFailed"), true); return; }
    toast(t(data.needs_reload ? "models.adapter.detachedReload" : "models.adapter.detachedToast",
            { name: m.name }));
    refreshModelsPage();
  } catch (e) {
    toast(t("models.adapter.detachFailedWith", { message: e.message }), true);
  }
}

export async function refreshModelsPage() {
  const myGen = ++_modelsRenderGen;
  // Fire-and-forget. This authenticated read must run only after the boot auth
  // probe has confirmed the client is authed, which is what onViewShown
  // (dispatch.js) gates refreshModelsPage() on.
  if (!_pullShortcutsLoaded) {
    _pullShortcutsLoaded = true;
    _loadPullShortcuts().then((ok) => { if (!ok) _pullShortcutsLoaded = false; });
  }
  await refreshModels();
  loadInterrupted();

  const box = $("models-table");
  if (myGen !== _modelsRenderGen) return;
  if (!box.firstChild) box.replaceChildren(el("div", "sub", t("models.loading")));
  // `box` is NOT cleared here: every write below REPLACES its content in one
  // call, so the scroll container never sits empty across the fetch.

  // Fetched unfiltered and narrowed to the active tab below, so the per-type tab
  // counts can cover the whole registry.
  let models;
  try {
    const r = await fetch("/api/models", { headers: authHeaders() });
    if (r.status === 401) {
      // Expired or absent session. Show the in-page key gate rather than falling
      // through to the models=[] path, which would read as "No models yet". Not
      // gated on myGen.
      if (window.__localmLocked !== true) showKeyGate("models.keyRequired");
      return;
    }
    if (!r.ok) {
      // A non-401 error (403 = key lacks models.read, 500, 503, ...) also
      // returns a body with no `models` array. Surface the status instead of
      // falling through to the empty-list path.
      if (myGen !== _modelsRenderGen) return;
      box.replaceChildren(el("div", "sub", t("models.loadError", { status: r.status })));
      return;
    }
    const data = await r.json();
    models = (data && Array.isArray(data.models)) ? data.models : [];
    _modelsSnapshot = models;
    refreshOffList();
    setScanMarkSettings(data);
  } catch (e) {
    if (myGen !== _modelsRenderGen) return;
    box.replaceChildren(el("div", "sub", t("models.loadException", { message: e.message })));
    return;
  }

  if (myGen !== _modelsRenderGen) return;
  keepTicks(models.filter((m) => !m.active).map((m) => m.name));
  // Counts come from the WHOLE registry (narrowed by the search text), so a tab
  // keeps showing how many it holds while a different one is active.
  const searching = currentSearchQuery.trim() !== "";
  if (searching) models = models.filter((m) => modelMatchesQuery(m, currentSearchQuery));
  syncTabCounts(models);
  _syncViewOptControls();

  // Narrow to the active tab. A named type is the same comparison the
  // /api/models route makes. The two multi-type views differ from it:
  //   Other - every model whose type has no tab of its own.
  //   All   - those same models are left OUT by default and merged back in on
  //           demand; whatever it leaves out is counted on Other and named below.
  const tabbed = typesWithOwnTab();
  const mergeOther = localStorage.getItem(SHOW_OTHER_KEY) === "true";
  let hiddenOther = 0;
  if (currentTypeFilter !== "all" && currentTypeFilter !== OTHER_TAB) {
    models = models.filter((m) => modelTypeOf(m) === currentTypeFilter);
  } else if (tabbed.size === 0) {
    // No strip to read, so "has a tab of its own" has no answer: leave the list
    // whole rather than treating every type as an Other.
  } else if (currentTypeFilter === OTHER_TAB) {
    models = models.filter((m) => !tabbed.has(modelTypeOf(m)));
  } else if (!mergeOther) {
    const before = models.length;
    models = models.filter((m) => tabbed.has(modelTypeOf(m)));
    hiddenOther = before - models.length;
  }

  if (!models.length) {
    // The hidden-rows note when the registry is not empty and All is merely
    // hiding all of it; the empty state otherwise.
    if (searching) {
      const noMatch = el("div", "sub models-no-match",
        t("models.search.noMatch", { query: currentSearchQuery.trim() }));
      noMatch.setAttribute("role", "status");
      box.replaceChildren(...(hiddenOther ? [otherHiddenNote(hiddenOther), noMatch] : [noMatch]));
    } else if (hiddenOther) {
      box.replaceChildren(otherHiddenNote(hiddenOther));
    } else if (currentTypeFilter !== "all" && (_modelsSnapshot || []).length) {
      box.replaceChildren(emptyState("models", t("models.empty.tabText", { type: typeLabel(currentTypeFilter) }),
        t("models.empty.tabHint")));
    } else {
      box.replaceChildren(emptyState("models", t("models.empty.text"), t("models.empty.hint")));
    }
    return;
  }

  models = sortModels(models, currentSortKey, currentSortDir);
  // Sorted FIRST, then partitioned, so each section keeps the active column
  // sort's order.
  const renderList = _groupingActive()
    ? groupModelsByType(models)
    : models.map((m) => ({ model: m }));

  const table = el("table", "data-table");
  const thead = el("thead");
  const hr = el("tr");
  for (const col of MODEL_COLUMNS) {
    const th = el("th", col.optional ? "opt-cell" : "", col.label ? t(col.label) : "");
    if (col.sortable) {
      th.classList.add("sortable");
      th.tabIndex = 0;
      th.setAttribute("role", "columnheader");
      const active = col.key === currentSortKey;
      th.setAttribute("aria-sort", active ? (currentSortDir === "asc" ? "ascending" : "descending") : "none");
      if (active) {
        th.appendChild(iconEl("caret", "ic sort-arrow" + (currentSortDir === "desc" ? " sort-desc" : "")));
      }
      const activate = () => {
        if (currentSortKey === col.key) {
          currentSortDir = currentSortDir === "asc" ? "desc" : "asc";
        } else {
          currentSortKey = col.key;
          currentSortDir = "asc";
        }
        localStorage.setItem("localm.modelsSortKey", currentSortKey);
        localStorage.setItem("localm.modelsSortDir", currentSortDir);
        refreshModelsPage();
      };
      th.onclick = activate;
      th.onkeydown = (e) => {
        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); activate(); }
      };
    }
    hr.appendChild(th);
  }
  thead.appendChild(hr);
  table.appendChild(thead);
  const tbody = el("tbody");
  for (const entry of renderList) {
    if (entry.head) {
      // A group heading spans the whole row rather than sitting in a column, so
      // the data columns keep the widths the header row set for them.
      const headTr = el("tr", "group-head");
      const headTh = el("th", "group-head-cell");
      headTh.colSpan = MODEL_COLUMNS.length;
      headTh.setAttribute("scope", "colgroup");
      headTh.appendChild(el("span", "group-head-label", entry.label));
      headTh.appendChild(el("span", "group-head-count", String(entry.count)));
      headTr.appendChild(headTh);
      tbody.appendChild(headTr);
      continue;
    }
    const m = entry.model;
    const tr = el("tr");
    const nameTd = el("td", "name-cell");
    // The icon/name/badge flex line lives on this inner span, never on the td: a
    // display:flex td stops being a table-cell, so its border-bottom draws under
    // its own content rather than at the row's foot.
    const nameLine = el("span", "cell-line");
    nameTd.appendChild(nameLine);
    if (!m.active) nameLine.appendChild(removalTick(m.name));
    nameLine.appendChild(iconEl("models", "ic ic-model"));
    nameLine.appendChild(el("span", "name", m.name));
    // Architecture/MoE badges from the model's own file header, read at
    // registration/pull time. Falsy-checked (m.architecture,
    // m.expert_count > 0), never defaulted: a model whose header carries
    // neither shows neither badge.
    if (m.architecture) {
      nameLine.appendChild(el("span", "arch-badge", m.architecture));
    }
    if (m.part_of) {
      nameLine.appendChild(el("span", "arch-badge", t("models.partOf", { model: m.part_of })));
    }
    if (m.own_code_off) {
      const ownCode = el("span", "moe-badge moe-likely", t("models.ownCodeOff"));
      ownCode.title = t("models.ownCodeOffHint");
      nameLine.appendChild(ownCode);
    }
    if (m.expert_count > 0) {
      nameLine.appendChild(el("span", "moe-badge moe-confirmed", t(MOE_LABEL.confirmed)));
    }
    const integrityBadge = integrityBadgeFor(m);
    if (integrityBadge) nameLine.appendChild(integrityBadge);
    const convertBadge = conversionBadge(m);
    if (convertBadge) nameLine.appendChild(convertBadge);
    const visBadge = visionBadge(m.vision);
    if (visBadge) nameLine.appendChild(visBadge);
    for (const b of adapterBadgeSpecs(m)) {
      const badge = el("span", b.cls, b.text);
      if (b.title) badge.title = b.title;
      nameLine.appendChild(badge);
    }
    if (m.active) nameLine.appendChild(el("span", "active-tag job-state st-ok", t("models.tag.active")));
    // Independent of "active": a model can sit resident in VRAM without being
    // the one currently serving requests. Wears job-state's "on" variant rather
    // than active-tag, so it looks distinct and does not trigger the
    // tr:has(.active-tag) row highlight.
    else if (m.loaded) nameLine.appendChild(el("span", "loaded-tag job-state on", t("models.tag.loaded")));
    // The file behind this entry is gone (moved or deleted). The relocate
    // action in the actions cell below is the fix.
    if (m.missing) nameLine.appendChild(el("span", "missing-tag job-state st-error", t("models.tag.missing")));
    tr.appendChild(nameTd);
    
    // Role column. The set-type control IS this column - one pill that both
    // shows the type and changes it, wearing the .type-<name> colour.
    const roleTd = el("td", "mono shrink-cell");
    // An entry with nothing recorded wears "unset", never an "llm" badge.
    const untagged = modelTypeOf(m) === UNTAGGED_TYPE;
    const roleType = untagged ? "unset" : (m.model_type || "llm");

    // On every row, outside the LLM-only gate below. Changing it POSTs the
    // chosen type, then re-renders (so an unknown->llm switch reveals
    // use/alias).
    const typeSel = el("select", "model-type-select type-badge type-" + roleType);
    const typeHint = TYPE_HINT_KEYS[roleType] ? t(TYPE_HINT_KEYS[roleType]) : "";
    typeSel.title = untagged
      ? t("models.typeSelect.titleUnset")
      : (typeHint ? typeHint + ". " : "") + t("models.typeSelect.titleChange");
    typeSel.setAttribute("aria-label", t("models.typeSelect.ariaLabel", { name: m.name }));
    if (untagged) {
      // A placeholder, not a value: "not set" is not a MODEL_TYPES member and
      // the set-type route rejects it, so it is disabled and can never be
      // chosen or posted. Rendered only while no type is recorded.
      const none = el("option", "", t("models.typeSelect.notSet"));
      none.value = "";
      none.disabled = true;
      none.selected = true;
      typeSel.appendChild(none);
    }
    for (const type of MODEL_TYPE_OPTIONS) {
      const opt = el("option", "", type);
      opt.value = type;
      if (!untagged && (m.model_type || "llm") === type) opt.selected = true;
      typeSel.appendChild(opt);
    }
    typeSel.onchange = async () => {
      typeSel.disabled = true;
      try {
        const r = await fetch("/api/models/type", {
          method: "POST", headers: authHeaders(),
          body: JSON.stringify({ model: m.name, model_type: typeSel.value }),
        });
        const data = await r.json().catch(() => ({}));
        if (!r.ok) { toast(data.detail || t("models.setType.failed"), true); return; }
        toast(t("models.setType.toast", { name: m.name, type: typeSel.value }));
        refreshModelsPage();
        refreshPerfEstimate();
      } finally { typeSel.disabled = false; }
    };
    roleTd.appendChild(typeSel);
    if (typeHint) roleTd.appendChild(el("div", "role-hint", typeHint));
    tr.appendChild(roleTd);

    // The source clips to an ellipsis, with the full value on hover.
    const sourceText = modelSourceText(m);
    const sourceTd = el("td", "mono clip-cell opt-cell", sourceText);
    if (sourceText) sourceTd.title = sourceText;
    tr.appendChild(sourceTd);
    tr.appendChild(el("td", "mono shrink-cell", fmtSize(m.size_bytes)));
    tr.appendChild(el("td", "mono shrink-cell opt-cell", fmtModelDate(m.mtime)));

    const actions = el("td", "actions-cell");
    const detail = el("button", "secondary", t("models.action.info"));
    detail.onclick = () => whileBusy(detail, t("models.detail.loading"), () => showModelDetail(m.name));
    actions.appendChild(detail);

    // Not gated on isLlm below: any model type can be an externally-referenced
    // file that gets moved. Rendered only when the file is missing.
    if (m.missing) {
      const relocateBtn = el("button", "secondary", t("models.action.relocate"));
      relocateBtn.title = t("models.relocate.title");
      relocateBtn.onclick = async () => {
        const path = await promptText(
          t("models.relocate.prompt", { name: m.name }),
          m.last_path || "");
        if (!path || !path.trim()) return;
        await whileBusy(relocateBtn, t("models.relocate.working"), async () => {
          const r = await fetch("/api/models/relocate", {
            method: "POST", headers: authHeaders(),
            body: JSON.stringify({ model: m.name, new_path: path.trim() }),
          });
          const data = await r.json().catch(() => ({}));
          if (r.ok) { toast(t("models.relocate.toast", { name: m.name })); refreshModelsPage(); }
          else toast(data.detail || t("models.relocate.failed"), true);
        });
      };
      actions.appendChild(relocateBtn);
    }

    if (m.adapter) {
      const attachBtn = el("button", "secondary adapter-attach",
        t(m.base ? "models.adapter.change" : "models.adapter.attach"));
      attachBtn.title = t("models.adapter.attachTitleHint");
      attachBtn.onclick = () => openAdapterAttachModal(m);
      actions.appendChild(attachBtn);
      if (m.base) {
        const detachBtn = el("button", "secondary adapter-detach", t("models.adapter.detach"));
        detachBtn.onclick = () => detachAdapterAction(m);
        actions.appendChild(detachBtn);
      }
    }

    const canChat = !m.model_type || m.model_type === "llm";
    if (canChat) {
      if (!m.active) {
        const use = el("button", "primary", t("models.action.use"));
        use.onclick = async () => {
          // An inline busy label on the button itself, alongside the sidebar
          // #status-text pill switchModel() drives.
          const prevLabel = use.textContent;
          use.disabled = true;
          use.textContent = t("models.use.loading");
          try {
            const res = await switchModel(m.name, { anchor: $("models-tab-nav") });
            if (!res || (res.status !== "superseded" && res.status !== "cancelled")) {
              toastLoadResult(res, m.name);
              refreshModelsPage();
              // Keep the Settings "Live tuning" VRAM estimate, which defaults
              // to the active model, in sync.
              refreshPerfEstimate();
            }
          } catch (e) {
            await toastLoadFailure(m.name, "models.use.loadFailed", e);
            refreshModelsPage();
          } finally { use.disabled = false; use.textContent = prevLabel; }
        };
        actions.appendChild(use);
      }
      if (m.loaded && (m.active || adapterLoadState(m) === "pending")) {
        const reload = el("button", "primary", t("models.action.reload"));
        reload.title = t("models.reload.title");
        reload.onclick = async () => {
          const prevLabel = reload.textContent;
          reload.disabled = true;
          reload.textContent = t("models.reload.loading");
          try {
            const res = await reloadWithToasts(m.name, PLAIN_RELOAD_KEYS);
            if (res.status !== "failed") refreshPerfEstimate();
          } finally {
            reload.disabled = false;
            reload.textContent = prevLabel;
            refreshModelsPage();
          }
        };
        actions.appendChild(reload);
      }
      if (m.packages && m.packages.installable && mayDo("packages")) {
        const pkgBtn = el("button", "primary", t("models.action.packages"));
        pkgBtn.title = t("models.packages.hint", { packages: m.packages.addable.join(", ") });
        pkgBtn.onclick = () => installModelPackages(m.name, pkgBtn);
        actions.appendChild(pkgBtn);
      }
    }
    const aliasBtn = el("button", "secondary", t("models.action.alias"));
    aliasBtn.onclick = async () => {
      const name = await promptText(t("models.alias.prompt", { name: m.name }));
      if (!name) return;
      const r = await fetch("/api/models/alias", {
        method: "POST", headers: authHeaders(),
        body: JSON.stringify({ model: m.name, alias: name.trim() }),
      });
      const data = await r.json().catch(() => ({}));
      // Report the alias the SERVER stored, not the raw text: aliases are
      // sanitized server-side ("daily driver" -> "daily-driver").
      if (r.ok) {
        toast(t("models.alias.toast", { alias: data.alias || name.trim() }));
        refreshModelsPage();
      } else toast(data.detail || t("models.alias.failed"), true);
    };
    actions.appendChild(aliasBtn);
    const renameBtn = el("button", "secondary", t("models.action.rename"));
    renameBtn.title = t("models.rename.title");
    renameBtn.onclick = async () => {
      const name = await promptText(t("models.rename.prompt", { name: m.name }), m.name);
      if (!name || name.trim() === m.name) return;
      const r = await fetch("/api/models/rename", {
        method: "POST", headers: authHeaders(),
        body: JSON.stringify({ model: m.name, new_name: name.trim() }),
      });
      const data = await r.json().catch(() => ({}));
      // Same as alias above: the server sanitizes the name, so report what it
      // actually stored, not the raw text typed in.
      if (r.ok) {
        let msg = t("models.rename.toast", { name: data.new_name || name.trim() });
        // Notes the server returned are shown to the user.
        if (Array.isArray(data.notes) && data.notes.length) {
          msg += ". " + data.notes.map((n) => pageText(n).replace(/\.+$/, "")).join(". ") + ".";
        }
        toast(msg);
        window.dispatchEvent(new CustomEvent("localm:model-renamed",
          { detail: { from: m.name, to: data.new_name || name.trim() } }));
        refreshModelsPage();
      } else toast(data.detail || t("models.rename.failed"), true);
    };
    actions.appendChild(renameBtn);
    if (m.loaded) {
      const unload = el("button", "secondary", t("models.action.unload"));
      unload.title = t("models.unload.title");
      unload.onclick = async () => {
        unload.disabled = true;
        try {
          const post = async (force) => {
            const r = await fetch("/api/models/unload", {
              method: "POST", headers: authHeaders(),
              body: JSON.stringify(force ? { model: m.name, force: true } : { model: m.name }),
            });
            const data = await r.json().catch(() => ({}));
            if (!r.ok) throw new Error(data.detail || t("models.unload.failed"));
            return data;
          };
          let data = await post(false);
          // unload_one_model() (http_server.py) answers HTTP 200 for a
          // busy engine too - a request is mid-generation against it, or a
          // coder session is using it, so nothing was released yet.
          if (data.status === "confirm_required") {
            const confirmed = await confirmDangerAsync(
              t("models.unload.confirmTitle"), data.detail, t("models.unload.confirmLabel"));
            if (!confirmed) { refreshModelsPage(); return; }
            data = await post(true);
          }
          if (data.status === "in_use") {
            toast(t("models.unload.inUse", { name: m.name }), true);
            refreshModelsPage();
            return;
          }
          toast(t("models.unload.toast", { name: m.name }));
          refreshModelsPage();
          refreshPerfEstimate();
        } catch (e) {
          toast(e.message ? t("models.unload.failedMsg", { message: e.message }) : t("models.unload.failed"), true);
        } finally { unload.disabled = false; }
      };
      actions.appendChild(unload);
    }
    if (!m.active) {
      const rm = el("button", "danger", t("models.action.remove"));
      rm.onclick = () => removeModelWithConfirm(m.name, rm);
      actions.appendChild(rm);
    }
    tr.appendChild(actions);
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  if (myGen !== _modelsRenderGen) return;
  // One call, so the old table stays on screen until the new one is ready.
  box.replaceChildren(...(hiddenOther ? [otherHiddenNote(hiddenOther), table] : [table]));
  fitTable(box);
}

/** Ask the user to agree to the packages localm would install for *plan*
 *  (from /api/models/packages/plan), under the text *intro*. Resolves true only on Install. */
function confirmPackages(name, plan, intro) {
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
    openModal(t("models.packages.title", { name }), (body) => {
      body.appendChild(el("p", "", t(intro,
                                     { packages: (plan.packages || []).join(", ") })));
      if (caps.networkBind !== false) {
        body.appendChild(el("p", "", [t("packages.where"), caps.container ? t("packages.container") : ""].filter(Boolean).join(" ")));
      }
      if ((plan.adds || []).length) {
        const list = el("ul", "packages-plan");
        for (const a of plan.adds) {
          const li = el("li", "");
          li.appendChild(el("span", "mono", `${a.name} ${a.version}`));
          li.appendChild(el("span", "sub", " " + t("models.packages.from", { source: a.source })));
          list.appendChild(li);
        }
        body.appendChild(list);
      } else {
        body.appendChild(el("p", "sub", t("models.packages.nothingNew")));
      }
      const row = el("div", "actions");
      const cancel = el("button", "btn-secondary", t("common.modal.cancel"));
      cancel.onclick = () => finish(false);
      const ok = el("button", "btn-primary", t("models.packages.confirmLabel"));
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

/** List what installing the packages model *name* needs would add, ask, then
 *  install exactly that list on the host and follow its progress on *btn*. With
 *  *grammar* it is what an answer in a fixed format needs, whatever the model, and
 *  *name* is only shown. Resolves true when all of it is installed. */
export async function installModelPackages(name, btn, grammar = false) {
  const prevLabel = btn.textContent;
  btn.disabled = true;
  btn.textContent = t("models.packages.planning");
  let plan;
  try {
    const r = await fetch("/api/models/packages/plan", {
      method: "POST", headers: authHeaders(), body: JSON.stringify(grammar ? { grammar } : { model: name }),
    });
    plan = await r.json().catch(() => ({}));
    if (!r.ok) {
      toast(plan.detail || t("models.packages.failed", { message: r.status }), true);
      return;
    }
  } catch (e) {
    toast(t("models.packages.failed", { message: e.message }), true);
    return;
  } finally {
    btn.disabled = false;
    btn.textContent = prevLabel;
  }
  if (!(await confirmPackages(name, plan, grammar ? "chat.grammar.packages" : "models.packages.intro"))) return;
  btn.disabled = true;
  btn.textContent = t("models.packages.working", { name });
  let end = null;
  try {
    const r = await fetch("/api/models/packages/install", {
      method: "POST", headers: authHeaders(), body: JSON.stringify({ plan_id: plan.plan_id }),
    });
    const started = await r.json().catch(() => ({}));
    if (!r.ok) {
      toast(started.detail || t("models.packages.failed", { message: r.status }), true);
      return;
    }
    const stream = await fetch("/api/models/packages/install/events", { headers: authHeaders() });
    if (stream.ok) {
      await readSSE(stream, (payload) => {
        let ev;
        try { ev = JSON.parse(payload); } catch { return; }
        if (ev.type === "log" && ev.line) btn.title = pageText(ev.line);
        if (ev.type === "end") end = ev;
      });
    }
  } catch (e) {
    toast(t("models.packages.failed", { message: e.message }), true);
    return;
  } finally {
    btn.disabled = false;
    btn.textContent = prevLabel;
    refreshModelsPage();
  }
  if (end && end.ok && grammar) return true;
  if (end && end.ok) toast(t("models.packages.toast", { name }));
  else if (end) toast(t("models.packages.failed", { message: end.error || "" }), true);
  else toast(t("models.packages.incomplete"), true);
}

/** Opens the details of the model *name*, unless *wanted* says no once they are read. */
export async function showModelDetail(name, wanted = () => true) {
  const r = await fetch(`/v1/models/${encodeURIComponent(name)}`, {
    headers: authHeaders() });
  const data = await r.json().catch(() => ({}));
  if (!wanted()) return;
  if (!r.ok) { toast(data.detail || t("models.detail.lookupFailed"), true); return; }
  openModal(t("models.detail.title", { name }), (body) => {
    // Same three-state read as the list: `model_type` alone would render the
    // route's "llm" default as though it had been chosen.
    const modelUntagged = data.model_type_recorded === false;
    const modelType = modelUntagged ? "unset" : (data.model_type || "llm");
    // rowKind is a stable internal discriminator, never localized: the
    // "Type" row's own display label IS translated, so the special-case
    // branch below cannot key off it directly.
    const rows = [
      ["path", t("models.detail.path"), data.path],
      ["type", t("models.detail.type"), null],
      ["source", t("models.detail.source"), modelSourceText(data)],
      ["size", t("models.detail.size"), fmtSize(data.size_bytes)],
      ["sha256", t("models.detail.sha256"), data.sha256 || t("models.detail.sha256Pending")],
      ["aliases", t("models.detail.aliases"),
        data.aliases.length ? data.aliases.join(", ") : t("chat.none")],
      ["status", t("models.detail.status"),
        data.active ? (data.loaded ? t("models.detail.statusActiveLoaded")
                                    : t("models.detail.statusActiveNotLoaded"))
                    : t("models.detail.statusRegistered")],
    ];
    if (Array.isArray(data.adapters) && data.adapters.length) {
      rows.push(["adapters", t("models.detail.adapters"),
        data.adapters.map((a) => `${a.name} ${fmtAdapterScale(a.scale)}`).join(", ")]);
    }
    for (const [rowKind, label, v] of rows) {
      const row = el("div", "log-entry");
      row.appendChild(el("span", "t", label));
      if (rowKind === "type") {
        row.appendChild(el("span", "type-badge type-" + modelType,
                            modelUntagged ? t("models.typeSelect.notSet") : modelType));
        // Rendered beside the type, not as a row of its own, so an unconfirmed
        // capability renders nothing at all.
        const visBadge = visionBadge(data.vision);
        if (visBadge) row.appendChild(visBadge);
      } else row.appendChild(document.createTextNode(String(v)));
      body.appendChild(row);
    }
    const scanRow = scanDetailRow(name, data.integrity);
    if (scanRow) body.appendChild(scanRow);
  });
}

/* ---- model discovery (HuggingFace search + VRAM fit badges) ---- */

export function fmtCount(n) {
  if (n == null) return "0";
  if (n >= 1e6) return (n / 1e6).toFixed(1) + "M";
  if (n >= 1e3) return (n / 1e3).toFixed(1) + "k";
  return String(n);
}

// Parameter COUNT (e.g. gguf.total / safetensors.total from discover.py), not a
// byte size - fmtSize is the formatter for bytes.
export function fmtParamCount(n) {
  if (!n) return "";
  if (n >= 1e9) return (n / 1e9).toFixed(1) + "B params";
  if (n >= 1e6) return (n / 1e6).toFixed(1) + "M params";
  return String(n) + " params";
}

// Values are catalog key names; t() resolves them at each render site below.
export const FIT_TEXT = { "fits": "models.fit.fits", "tight": "models.fit.tight",
                   "too-big": "models.fit.tooBig", "experts-in-ram": "models.fit.expertsInRam" };

// moe: "confirmed" (the model's own architecture header says MoE) or "likely"
// (a name-pattern guess, e.g. "8x7B"/"A3B" in the repo id - see discover.py's
// _moe_signal). The label and tooltip keep the two distinct.
//
// Values are catalog key names; t() resolves them at each render site below.
const MOE_LABEL = { confirmed: "models.moe.confirmed", likely: "models.moe.likely" };

// Model CAPABILITY pills - what a model can DO, separate from the
// .fit.fits/.tight/.too-big scale, which grades file SIZE against VRAM. Vision
// is the only capability with a detector (registry.model_vision_capability, the
// same lookup the load path uses).
//
// Values are catalog key names; t() resolves them at each render site below.
const CAP_LABEL = { vision: "models.cap.vision" };
const CAP_TITLE = { vision: "models.cap.visionTitle" };

// How each scan state that is not a finding looks: the icon shape and the colour
// class. A plain grey shield is not scanned or not finished; green with a check is
// checked with nothing found; a half-filled shield is partly checked; an amber
// alert shield is a scan that could not vouch for the model or a result that cannot
// be read; a dimmed alert shield is a finding the user kept. Which of them a list
// draws is scanMarkShown's (models-sidebar.js).
const SCAN_MARK_LOOK = {
  clean: { icon: "shieldCheck", cls: "scan-mark-clean" },
  partial: { icon: "shieldHalf", cls: "scan-mark-partial" },
  missing: { icon: "shield", cls: "" },
  stale: { icon: "shield", cls: "" },
  pending: { icon: "shield", cls: "" },
  incomplete: { icon: "shieldAlert", cls: "scan-mark-warn" },
  unreadable: { icon: "shieldAlert", cls: "scan-mark-warn" },
  kept: { icon: "shieldAlert", cls: "scan-mark-kept" },
};

// The small icon for a scan state that is not a finding. Its tooltip and its
// accessible name are the state's label, detail lines and hint. Null when lists
// do not draw it, unless *always* is set.
function integrityMark(state, labelKey, lines, hintKey, vars, always) {
  const look = SCAN_MARK_LOOK[state];
  if (!always && !scanMarkShown(state)) return null;
  const label = t(labelKey);
  const text = label + "\n" + (lines.length ? lines.join("\n") + "\n" : "") + "\n" + t(hintKey, vars);
  const mark = iconEl(look.icon, look.cls ? "scan-mark " + look.cls : "scan-mark");
  mark.dataset.scanState = state;
  mark.setAttribute("role", "img");
  mark.setAttribute("aria-label", text.replace(/\n+/g, ". "));
  mark.tabIndex = 0;
  mark.title = text;
  return mark;
}

// The date the integrity scan of a model ran, for its tooltip, or "" when the
// record carries none.
function scannedOn(iso) {
  const d = iso ? new Date(iso) : null;
  return d && !Number.isNaN(d.getTime()) ? d.toLocaleDateString() : "";
}

// A labelled integrity pill: a span with class *cls*, text *labelKey* and a
// title of *lines* followed by the *hintKey* text.
function integrityPill(cls, labelKey, lines, hintKey, vars) {
  const pill = el("span", "job-state " + cls, t(labelKey));
  pill.title = (lines.length ? lines.join("\n") + "\n\n" : "") + t(hintKey, vars);
  return pill;
}

// The integrity-scan state of a model row (row.integrity, present for every
// model the scan covers). A finding stays loud: a red "unsafe file" button for
// a high-severity one and an amber "check file" button for a medium one (a click
// offers Keep anyway). Every other state is a small icon (integrityMark, looks in
// SCAN_MARK_LOOK) with the text in its tooltip. A scan that could not check
// everything or whose record is unreadable says nothing about the model being
// unsafe, and never reads as clean.
// What the scan state of model *m* says: its state key (the SCAN_MARK_LOOK keys,
// plus "unsafe" and "check" for a finding the user has not kept), the label key,
// the detail lines, the hint key and the text variables. Null for a model the
// scan does not cover. A verdict this page does not know reads as unreadable.
function integrityDescribe(m) {
  const res = m.integrity;
  if (!res) return null;
  const vars = { name: m.name, when: res.acknowledged };
  const d = (state, labelKey, lines, hintKey) => ({ state, labelKey, lines, hintKey, vars });
  if (res.state === "missing") return d("missing", "models.integrity.notScanned", [], "models.integrity.notScannedHint");
  if (res.state === "stale") return d("stale", "models.integrity.notScanned", [], "models.integrity.staleHint");
  if (res.state === "pending") return d("pending", "models.integrity.pending", [], "models.integrity.pendingHint");
  if (res.state !== "fresh") return d("unreadable", "models.integrity.unreadable", [], "models.integrity.unreadableHint");
  if (res.verdict === "incomplete") return d("incomplete", "models.integrity.incomplete", (res.incomplete || []).map((line) => scanText(line, "not checked")), "models.integrity.incompleteHint");
  if (res.verdict === "clean") {
    const on = scannedOn(res.scanned_at);
    return d("clean", "models.integrity.clean", on ? [t("models.integrity.scannedOn", { when: on })] : [],
      "models.integrity.cleanHint");
  }
  if (res.verdict === "partial") return d("partial", "models.integrity.partial", (res.not_judged || []).map((line) => scanText(line, "left out")), "models.integrity.partialHint");
  if (res.verdict !== "findings") return d("unreadable", "models.integrity.unreadable", [], "models.integrity.unreadableHint");
  const lines = (res.findings || []).map((line, i) => scanText(line, (res.finding_codes || [])[i]));
  if (res.finding_count > lines.length) lines.push(t("scanPart.more", { count: (res.finding_count - lines.length).toLocaleString(document.documentElement.lang) }));
  if (res.acknowledged) return d("kept", "models.integrity.kept", lines, "models.integrity.keptHint");
  return res.severity !== "medium"
    ? d("unsafe", "models.integrity.findings", lines, "models.integrity.findingsHint")
    : d("check", "models.integrity.check", lines, "models.integrity.checkHint");
}

// The scan mark or finding button of model *m*, or null. *always* draws the
// marks even with the Show model scan marks setting off.
function integrityBadgeFor(m, always) {
  const d = integrityDescribe(m);
  if (!d) return null;
  if (d.state !== "unsafe" && d.state !== "check") {
    return integrityMark(d.state, d.labelKey, d.lines, d.hintKey, d.vars, always);
  }
  if (!always && !scanMarkShown(d.state === "unsafe" ? "unsafe-file" : "check-file")) return null;
  const badge = el("button", "job-state " + (d.state === "unsafe" ? "st-error" : "st-warn"), t(d.labelKey));
  badge.type = "button";
  badge.title = d.lines.join("\n") + "\n\n" + t(d.hintKey, d.vars);
  badge.onclick = () => keepModelAsItIs(m.name);
  return badge;
}

/** Show what the last scan of the model *name* found, ask whether to keep it as it is, and
 *  keep it on a yes. */
export async function keepModelAsItIs(name) {
  try {
    const now = await fetch(`/v1/models/${encodeURIComponent(name)}`, { headers: authHeaders() });
    const model = await now.json().catch(() => ({}));
    if (!now.ok) { toast(model.detail || t("models.detail.lookupFailed"), true); return; }
    const d = integrityDescribe({ name, integrity: model.integrity });
    if (!d || (d.state !== "unsafe" && d.state !== "check")) {
      toast(t("models.integrity.nothingToKeep", { name }), true);
      return;
    }
    if (!await confirmDangerAsync(t("models.integrity.keepTitle", { name }),
      [d.lines.join("\n"), t("models.integrity.keepMessage"), t(d.state === "unsafe"
        ? "settings.diagnostics.scanAdviceProblem" : "settings.diagnostics.scanAdviceCheck")].join("\n\n"),
      t("models.integrity.keepConfirm"))) return;
    const r = await fetch("/api/models/integrity/keep", {
      method: "POST", headers: authHeaders(), body: JSON.stringify({ model: name }),
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) { toast(data.detail || t("models.integrity.keepFailed"), true); return; }
  } catch (e) {
    toast(e.message, true);
    return;
  }
  toast(t("models.integrity.keptToast", { name }));
  refreshModelsPage();
}
window.keepModelAsItIs = keepModelAsItIs;

/** A Convert button for a model llama.cpp cannot read until it is converted,
 *  or null for every other model. */
function conversionBadge(m) {
  if (m.conversion !== "needed") return null;
  const button = el("button", "btn-secondary", t("models.convert.button"));
  button.type = "button";
  button.title = t("models.convert.hint");
  button.onclick = async () => {
    button.disabled = true;
    const ready = await askAndConvert(m.name, t("models.convert.hint"), (pct) => {
      button.textContent = t("models.convert.progress", { pct });
    });
    if (ready) toast(t("models.convert.done", { model: ready }));
    refreshModelsPage();
  };
  return button;
}

// The "Integrity scan" row of the model detail: the mark (always drawn), its
// label, every detail line and the hint. Null for a model the scan does not cover.
function scanDetailRow(name, integrity) {
  const m = { name, integrity };
  const d = integrityDescribe(m);
  if (!d) return null;
  const row = el("div", "log-entry");
  row.appendChild(el("span", "t", t("models.detail.scan")));
  const badge = integrityBadgeFor(m, true);
  row.appendChild(badge);
  if (badge.tagName !== "BUTTON") row.appendChild(document.createTextNode(" " + t(d.labelKey)));
  for (const line of d.lines) row.appendChild(el("div", "sub", line));
  row.appendChild(el("div", "sub", t(d.hintKey, d.vars)));
  if (!caps.modelScan) return row;
  const again = el("button", "btn-secondary scan-again", t("settings.diagnostics.scanAgain"));
  again.type = "button";
  const open = () => row.isConnected && $("modal").style.display !== "none";
  // Says that the *scan* runs, and shows the model anew after it.
  const wait = async (scan) => {
    const focused = document.activeElement === again;
    await whileBusy(again, t("settings.diagnostics.scanRunning"), () => scan);
    if (!open()) return;
    await showModelDetail(name, open);
    const next = $("modal-body").querySelector(".scan-again");
    if (focused && next && document.activeElement === document.body) next.focus();
  };
  again.onclick = () => wait(window.scanModelAgain(name).then((error) => {
    toast(error || t("settings.diagnostics.scanAgainDone", { name }), !!error);
    refreshModelsPage();
  }));
  row.appendChild(again);
  window.modelScanUnderWay().then((scan) => { if (scan && open() && !again.disabled) wait(scan.ended); });
  return row;
}

/** The vision pill for a `vision` field, or null when there must be no pill.
 *
 *  Shared by the list row and the detail modal. Tests `=== true`, never
 *  truthiness: the server sends true, false, or no key at all, and the absent
 *  case means the model's files could not be inspected. false and absent both
 *  render nothing. */

function visionBadge(v) {
  if (v !== true) return null;
  const badge = el("span", "cap-badge cap-vision", t(CAP_LABEL.vision));
  badge.title = t(CAP_TITLE.vision);
  return badge;
}
// Catalog key name; t() resolves it at each render site below.
const MOE_TITLE = { likely: "models.moe.likelyTitle" };

// Values are catalog key names; t() resolves them at each render site below.
export const FMT_LABEL = { gguf: "models.fmt.gguf", hf: "models.fmt.hf" };

/** Fetch the GPU list AND the configured split once per search/files-load, for
 *  the split-fit hint and the VRAM-basis caption below. Empty on any failure
 *  (server unreachable, no scope). */
async function _gpuInfo() {
  try {
    const r = await fetch("/api/gpus", { headers: authHeaders() });
    if (!r.ok) return { gpus: [], gpu_split_indices: [] };
    const data = await r.json();
    return {
      gpus: Array.isArray(data.gpus) ? data.gpus : [],
      gpu_split_indices: Array.isArray(data.gpu_split_indices) ? data.gpu_split_indices : [],
      main_gpu_index: Number.isInteger(data.main_gpu_index) ? data.main_gpu_index : null,
      index_space: typeof data.index_space === "string" ? data.index_space : null,
    };
  } catch { return { gpus: [], gpu_split_indices: [] }; }
}

/** The GPU array alone, for the split hint and row rendering. */
async function _splitGpus() {
  const info = await _gpuInfo();
  return info.index_space === "driver" ? [] : info.gpus;
}

/** *info* of _gpuInfo() as a GGUF load sees it: without the cards the installed engine
 *  cannot use, also in the saved split and main GPU. */
export function ggufGpuInfo(info) {
  const gpus = info.gpus.filter((g) => !g.left_out);
  const used = (i) => !info.gpus.some((g) => g.index === i && g.left_out);
  return { ...info, gpus, gpu_split_indices: info.gpu_split_indices.filter(used),
           main_gpu_index: used(info.main_gpu_index) ? info.main_gpu_index : gpus[0]?.index };
}

/** Caption naming what the fit-badge VRAM number is. Mirrors
 *  discover.vram_capacity: the number is COMBINED when 2+ configured split
 *  indices map to detected devices, or when neither a split nor a main GPU is
 *  configured and 2+ discrete GPUs are detected (a load then spreads over all
 *  of them); a 1-entry gpu_split_indices naming a detected device makes it that
 *  GPU's (discover.resolve_load_gpu_index); a chosen main GPU, or a split
 *  naming GPUs that are not present, makes it the main GPU's.
 *  `gpuInfo` is {gpus, gpu_split_indices, main_gpu_index} from _gpuInfo(). */
export function vramBasisCaption(totalBytes, gpuInfo) {
  const gib = (totalBytes / GIB).toFixed(0);
  const gpus = Array.isArray(gpuInfo?.gpus) ? gpuInfo.gpus : [];
  if (gpuInfo?.index_space === "driver") {
    return gpus.length > 1 ? t("models.vramBasis.mainGpu", { gib, count: gpus.length })
                           : t("models.vramBasis.single", { gib });
  }
  const rawSplit = Array.isArray(gpuInfo?.gpu_split_indices) ? gpuInfo.gpu_split_indices : [];
  // Dedup and keep only indices that map to a detected device - the same
  // resolve_gpu_split validation vram_capacity() applies.
  const split = [...new Set(rawSplit.filter((i) => gpus.some((g) => g.index === i)))];
  if (split.length >= 2) {
    return t("models.vramBasis.combined", { gib, count: split.length });
  }
  if (rawSplit.length === 1 && split.length === 1 && gpus.length > 1) {
    return t("models.vramBasis.oneGpu", { gib, index: split[0] });
  }
  const discrete = gpus.filter((g) => g.integrated !== true);
  const mainChosen = Number.isInteger(gpuInfo?.main_gpu_index);
  if (rawSplit.length === 0 && !mainChosen && discrete.length >= 2) {
    return t("models.vramBasis.combined", { gib, count: discrete.length });
  }
  if (gpus.length > 1) {
    return t("models.vramBasis.mainGpu", { gib, count: gpus.length });
  }
  return t("models.vramBasis.single", { gib });
}

/** Non-blocking "might not fit on one GPU, but may fit split across them" hint,
 *  or "" when not applicable: unknown size, fewer than 2 GPUs detected, it
 *  already fits the single largest device, or it would not fit even split
 *  across every device. A rough client-side suggestion; the server's own fit
 *  badges (`m.fit`/`f.fit`) are the authoritative numbers, and a real split load
 *  applies its own per-device VRAM check (gpu_split_shortfall). Uses the same
 *  need-math as the fit badge (weights * 1.10 + ~3.3 GB overhead). Enables
 *  nothing - it only points at the "Split across GPUs" control. */
export function splitFitHint(sizeBytes, gpus) {
  if (!sizeBytes || !Array.isArray(gpus) || gpus.length < 2) return "";
  const frees = gpus.map((g) => (typeof g.free === "number" ? g.free : g.total));
  if (frees.some((f) => typeof f !== "number")) return "";
  const need = sizeBytes * 1.10 + 3.3e9;   // same basis as the fit badge (fit_label)
  const largest = Math.max(...frees);
  const total = frees.reduce((a, b) => a + b, 0);
  if (need <= largest || need > total) return "";
  return t("models.splitHint", { count: gpus.length });
}

export function discFormats() {
  // The search-page FORMAT toggles -> the formats list. "hf" is the non-gguf /
  // safetensors world (labelled "Safetensors" in the UI). Defaults to gguf when
  // the checkboxes are absent. Empty (both unchecked) is a real state the
  // caller handles.
  const g = $("disc-fmt-gguf"), h = $("disc-fmt-hf");
  if (!g && !h) return ["gguf"];
  const out = [];
  if (!g || g.checked) out.push("gguf");
  if (h && h.checked) out.push("hf");
  return out;
}

const ALL_SEARCH_TYPES =
  ["llm", "embedding", "diffusion-unet", "text-encoder", "vae", "lora", "unknown"];

export function discTypes() {
  // The search-page TYPE checkboxes -> the model_types list, independent of the
  // Registered-models tab. Defaults to all types when the checkboxes are
  // absent. Empty (none ticked) is a real state the caller surfaces, same as no
  // format.
  const boxes = [...document.querySelectorAll(".disc-type")];
  if (!boxes.length) return ALL_SEARCH_TYPES.slice();
  return boxes.filter((b) => b.checked).map((b) => b.value);
}

export function discSource() {
  const s = $("disc-source");
  return s && s.value === "civitai" ? "civitai" : "hf";
}

export function discCivitaiTypes() {
  // Mirrors discTypes() for the CivitAI-only type chips (localm/model_manager/
  // sources.py CIVITAI_TYPE_MAP keys). Defaults to all when absent; empty (none
  // ticked) is a real state the caller surfaces, same as discTypes().
  const boxes = [...document.querySelectorAll(".disc-civitai-type")];
  return boxes.filter((b) => b.checked).map((b) => b.value);
}

export function discCivitaiNsfw() {
  const b = $("disc-civitai-nsfw");
  return !!(b && b.checked);
}

export function discCivitaiLegacyFormats() {
  const b = $("disc-civitai-legacy");
  return !!(b && b.checked);
}

// The model_type hint carried into a pull for a chosen discovery result: the
// badged detected_type, or - when HF gave no confident type ("unknown") and the
// search is narrowed to exactly ONE type - that single type. Null otherwise, so
// the pull auto-detects.
function resolveTypeHint(detectedType) {
  if (detectedType && detectedType !== "unknown") return detectedType;
  const types = discTypes();
  return types.length === 1 ? types[0] : null;
}

function showHfHint() {
  const hint = $("disc-hf-hint");
  if (!hint) return;
  // Non-blocking: HF (transformers) models still download, they just cannot run
  // until torch + transformers are installed.
  hint.textContent = t("models.disc.noTransformersHint");
  hint.style.display = "block";
}
function hideHfHint() {
  const hint = $("disc-hf-hint");
  if (hint) hint.style.display = "none";
}

// A bare owner/repo (no :file.gguf) tells `localm pull` to fetch the WHOLE
// transformers repo -> the HF backend. Prefills the Add box for the user to
// confirm.
function prefillHfPull(repo, detectedType) {
  $("pull-spec").value = repo;
  $("pull-name").value = repo.split("/").pop();
  const typeHint = resolveTypeHint(detectedType);
  pendingPullTypeHint = typeHint ? { spec: repo, type: typeHint } : null;
  const mmprojSelect = $("pull-mmproj");
  if (mmprojSelect) { mmprojSelect.replaceChildren(); mmprojSelect.style.display = "none"; }
  const nameInput = $("pull-name");
  // scrollIntoView is absent in some environments (e.g. jsdom); guard so the
  // prefill never throws where it is unimplemented.
  if (typeof nameInput.scrollIntoView === "function") {
    nameInput.scrollIntoView({ behavior: "smooth", block: "center" });
  }
  nameInput.focus();
  nameInput.select();
  toast(t("models.disc.hfPullHint"));
}

// One search-result repo: name + type badge + per-format badge(s) + the right
// pull affordance (GGUF -> a per-quant file list; HF -> a whole-repo add). A
// repo tagged with both formats gets both. Each pull affordance resolves its
// model_type hint at click time from the result's detected type and the current
// Type checkboxes (resolveTypeHint).
function discRepoRow(m, gpus) {
  const row = el("div", "disc-repo");
  const head = el("div", "head");
  head.appendChild(iconEl("models", "ic ic-model"));
  head.appendChild(el("span", "name", m.id));
  // Best-effort HF classification, DISPLAY ONLY - never gates whether a result
  // is shown.
  if (m.detected_type) {
    head.appendChild(el("span", "type-badge type-" + m.detected_type, m.detected_type));
  }
  // Architecture family, MoE-ness and param count from discover.py's
  // classified-row fields - display only, never gating which results show, and
  // outside the type-badge colour palette.
  if (m.architecture) {
    head.appendChild(el("span", "arch-badge", m.architecture));
  }
  if (m.moe) {
    const moeBadge = el("span", "moe-badge moe-" + m.moe, MOE_LABEL[m.moe] ? t(MOE_LABEL[m.moe]) : "MoE");
    if (MOE_TITLE[m.moe]) moeBadge.title = t(MOE_TITLE[m.moe]);
    head.appendChild(moeBadge);
  }
  if (m.param_count) {
    head.appendChild(el("span", "param-count", fmtParamCount(m.param_count)));
  }
  const fmts = Array.isArray(m.formats) ? m.formats : ["gguf"];
  for (const f of fmts) {
    head.appendChild(el("span", "fmt-badge fmt-" + f, FMT_LABEL[f] ? t(FMT_LABEL[f]) : f));
  }
  // HF repos pull whole, so show total size + a VRAM fit badge inline (from the
  // server's safetensors param estimate), or "size unknown" when there is no
  // estimate. GGUF results are sized per-quant in the files expander instead.
  if (fmts.includes("hf")) {
    if (m.size_bytes) {
      head.appendChild(el("span", "disc-hf-size", fmtSize(m.size_bytes)));
      if (m.fit) {
        const fitBadge = el("span", "fit " + m.fit, t(FIT_TEXT[m.fit]));
        fitBadge.title = t("models.fit.estimateTitle");
        head.appendChild(fitBadge);
      }
      if (m.exceeds_memory) head.appendChild(el("span", "sub split-hint", t("models.fit.exceedsMemory")));
      // "fits"/"tight" already account for a configured split (the server sums
      // capacity across it - see discover.vram_capacity), so no split hint.
      const hint = (m.fit === "fits" || m.fit === "tight")
        ? "" : splitFitHint(m.size_bytes, gpus);
      if (hint) head.appendChild(el("span", "sub split-hint", hint));
    } else {
      head.appendChild(el("span", "disc-hf-size sub", t("models.sizeUnknown")));
    }
  }
  // Downloads + likes as inline SVGs.
  const meta = el("span", "meta disc-stats");
  meta.appendChild(iconEl("download", "meta-ic"));
  meta.appendChild(el("span", "", fmtCount(m.downloads)));
  meta.appendChild(iconEl("heart", "meta-ic"));
  meta.appendChild(el("span", "", fmtCount(m.likes)));
  head.appendChild(meta);
  const filesBox = el("div", "files");
  if (fmts.includes("gguf")) {
    const btn = el("button", "btn-secondary", t("models.disc.filesButton"));
    btn.onclick = () => discoverFiles(m.id, filesBox, btn, gpus, m.detected_type);
    head.appendChild(btn);
  }
  if (fmts.includes("hf")) {
    const btn = el("button", "btn-secondary", t("models.disc.addFullRepoButton"));
    btn.onclick = () => prefillHfPull(m.id, m.detected_type);
    head.appendChild(btn);
  }
  row.appendChild(head);
  row.appendChild(filesBox);
  return row;
}

// CivitAI's own license flag system (allowCommercialUse/allowDerivatives/
// allowNoCredit/allowDifferentLicense), never an SPDX string - CivitAI has no
// SPDX equivalent, so this is displayed as what it is rather than mapped onto
// discRepoRow's HF `license` shape. true/false/absent (three-state, since the
// API may omit a flag) each get their own word - never collapsed to "yes/no".
function civitaiFlag(value) {
  if (value === true) return t("models.civitai.flag.yes");
  if (value === false) return t("models.civitai.flag.no");
  return t("models.civitai.flag.unknown");
}

// allowCommercialUse is an array of the specific permitted uses (e.g.
// ["Image", "Sell"]), not a boolean like the other three flags - shown as the
// actual permitted uses rather than collapsed into a lossy yes/no, and an
// EMPTY array is a real "no commercial use", not "unknown" (only an absent
// field is unknown).
function civitaiCommercialUse(value) {
  if (Array.isArray(value)) return value.length ? value.join(", ") : t("models.civitai.flag.no");
  if (value === true) return t("models.civitai.flag.yes");
  if (value === false) return t("models.civitai.flag.no");
  return t("models.civitai.flag.unknown");
}

// One CivitAI search result: name + type badge + license-flag summary + NSFW
// badge (only when flagged; a `minor`-flagged model never reaches this - the
// server hard-excludes it regardless of the NSFW toggle) + downloads + a
// "files" expander for its latest model VERSION. Unlike discRepoRow, CivitAI
// has no per-repo GGUF/HF format split - one row always means one model.
function discCivitaiRow(m) {
  const row = el("div", "disc-repo");
  const head = el("div", "head");
  head.appendChild(iconEl("models", "ic ic-model"));
  head.appendChild(el("span", "name", m.name || t("models.civitai.unnamed")));
  if (m.type) head.appendChild(el("span", "arch-badge", m.type));
  if (m.nsfw === true) {
    const badge = el("span", "type-badge type-unknown",
      typeof m.nsfwLevel === "number"
        ? t("models.civitai.nsfw", { level: m.nsfwLevel }) : t("models.disc.nsfw"));
    badge.title = t("models.civitai.nsfwTitle");
    head.appendChild(badge);
  }
  const flags = el("span", "sub civitai-license",
    t("models.civitai.flagsLine", {
      commercial: civitaiCommercialUse(m.allowCommercialUse),
      derivatives: civitaiFlag(m.allowDerivatives),
      credit: civitaiFlag(typeof m.allowNoCredit === "boolean" ? !m.allowNoCredit : undefined),
      license: civitaiFlag(m.allowDifferentLicense),
    }));
  flags.title = t("models.civitai.flagsTitle");
  const meta = el("span", "meta disc-stats");
  meta.appendChild(iconEl("download", "meta-ic"));
  meta.appendChild(el("span", "", fmtCount((m.stats || {}).downloadCount)));
  head.appendChild(meta);
  const versions = Array.isArray(m.modelVersions) ? m.modelVersions : [];
  const latestVersion = versions[0] && versions[0].id;
  const filesBox = el("div", "files");
  if (latestVersion != null) {
    const btn = el("button", "btn-secondary", t("models.disc.filesButton"));
    btn.onclick = () => discoverCivitaiFiles(latestVersion, filesBox, btn);
    head.appendChild(btn);
  }
  row.appendChild(head);
  row.appendChild(flags);
  row.appendChild(filesBox);
  return row;
}

// A CivitAI safety-scan status pill: CivitAI's own upload-time scan result,
// evidence rather than a guarantee (per ADR-0015) - so it borrows the MoE-pill
// "inferred, not confirmed" visual treatment (dashed border) for anything that
// is not an affirmative clean result, rather than reading as a green light.
function civitaiScanBadge(status) {
  const s = (status || "").trim();
  const clean = /^success$/i.test(s);
  const badge = el("span", "moe-badge " + (clean ? "moe-confirmed" : "moe-likely"),
    t("models.civitai.scanBadge", { status: s || t("models.civitai.flag.unknown") }));
  badge.title = t("models.civitai.scanBadgeTitle");
  return badge;
}

// What CivitAI's own scans of a file say: {virus, pickle}, each "Success", "Danger" or
// anything else for a scan without a result.
function civitaiCheckText({ virus, pickle }) {
  const found = [[virus, "models.civitai.foundVirus"], [pickle, "models.civitai.foundCode"]]
    .filter(([result]) => result === "Danger").map(([, key]) => t(key));
  if (found.length) return t("models.civitai.checkFound", { what: found.join(", ") });
  return t(virus === "Success" && pickle === "Success" ? "models.civitai.checkNothing" : "models.civitai.checkNone");
}

export async function discoverCivitaiFiles(versionId, filesBox, btn) {
  if (filesBox.childElementCount) {            // toggle collapse
    filesBox.replaceChildren();
    return;
  }
  if (btn) btn.disabled = true;
  filesBox.replaceChildren(el("div", "sub", t("models.disc.loadingFiles")));
  try {
    const legacy = discCivitaiLegacyFormats();
    const r = await fetch("/api/discover/files?repo=" + encodeURIComponent(versionId)
                          + "&source=civitai&legacy_formats=" + (legacy ? "true" : "false"),
                          { headers: authHeaders() });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || r.statusText);
    filesBox.replaceChildren();
    const files = Array.isArray(data.files) ? data.files : [];
    if (!files.length) {
      filesBox.appendChild(el("div", "sub", t("models.civitai.noFiles")));
    }
    for (const f of files) {
      const row = el("div", "disc-file");
      const fmt = (f.metadata || {}).format || "?";
      row.appendChild(el("span", "quant", fmt));
      const sizeKb = f.sizeKB || 0;
      row.appendChild(el("span", "mono", (sizeKb / (1024 * 1024)).toFixed(2) + " GB"));
      row.appendChild(civitaiScanBadge(f.virusScanResult));
      row.appendChild(el("span", "fname", f.name || String(f.id)));
      const pull = el("button", "btn-secondary", t("models.disc.pullButton"));
      pull.onclick = () => {
        $("pull-spec").value = `civitai:${versionId}:${f.id}`;
        pendingLegacyPull = !f.legacy ? null
          : { spec: $("pull-spec").value, name: f.name || String(f.id),
              virus: f.virusScanResult, pickle: f.pickleScanResult };
        $("pull-name").value = (f.name || `civitai-${versionId}`).replace(/\.[^.]+$/, "");
        const nameInput = $("pull-name");
        if (typeof nameInput.scrollIntoView === "function") {
          nameInput.scrollIntoView({ behavior: "smooth", block: "center" });
        }
        nameInput.focus();
        nameInput.select();
        toast(t("models.civitai.pullHint"));
      };
      row.appendChild(pull);
      filesBox.appendChild(row);
    }
  } catch (e) {
    filesBox.replaceChildren(el("div", "sub", t("models.disc.filesFailed", { message: e.message })));
  } finally {
    if (btn) btn.disabled = false;
  }
}

// Only the newest search may write the results box: each search aborts the one
// before it and takes a new generation number, and a reply checks it still holds
// the latest number before touching the page.
let _discSearchGen = 0;
let _discSearchAbort = null;

function _discBeginSearch() {
  if (_discSearchAbort) _discSearchAbort.abort();
  _discSearchAbort = new AbortController();
  return { gen: ++_discSearchGen, signal: _discSearchAbort.signal };
}

function _discCancelSearch() {
  _discBeginSearch();
  _discSearchAbort = null;
  const btn = $("disc-search");
  if (btn) btn.disabled = false;
}

export async function discoverSearch() {
  if (discSource() === "civitai") return _discoverSearchCivitai();
  const box = $("disc-results");
  const formats = discFormats();
  const types = discTypes();
  if (!formats.length || !types.length) {
    _discCancelSearch();
    box.replaceChildren(el("div", "sub", t(formats.length ? "models.disc.selectType" : "models.disc.selectFormat")));
    $("disc-vram").textContent = "";
    hideHfHint();
    return;
  }
  const { gen, signal } = _discBeginSearch();
  box.replaceChildren(el("div", "sub", t("models.disc.searchingHf")));
  $("disc-search").disabled = true;
  try {
    const q = $("disc-query").value.trim();
    const r = await fetch("/api/discover/search?q=" + encodeURIComponent(q)
                          + "&formats=" + encodeURIComponent(formats.join(","))
                          + "&types=" + encodeURIComponent(types.join(",")),
                          { headers: authHeaders(), signal });
    const data = await r.json();
    if (gen !== _discSearchGen) return;
    if (!r.ok) throw new Error(data.detail || r.statusText);
    // One GPU probe drives both the basis caption and the per-row split hint.
    const allGpus = await _gpuInfo();
    if (gen !== _discSearchGen) return;
    const gpuInfo = formats.includes("hf") ? allGpus : ggufGpuInfo(allGpus);
    $("disc-vram").textContent = data.vram.total
      ? vramBasisCaption(data.vram.fit_total || data.vram.total, gpuInfo)
      : t("models.disc.noGpuVram");
    // Show the HF-runtime hint only when HF is actually being searched and the
    // runtime is missing (backend flag comes from the server probe).
    if (formats.includes("hf") && data.hf_backend_available === false) showHfHint();
    else hideHfHint();
    box.replaceChildren();
    if (!data.results.length) {
      box.appendChild(el("div", "sub", t("models.disc.noResultsHf")));
      return;
    }
    // A persistent legend for the dashed "MoE?" pill, shown once and only when
    // a result on screen carries that inferred-not-confirmed signal.
    if (data.results.some((m) => m.moe === "likely")) {
      box.appendChild(el("div", "sub moe-legend", t("models.disc.moeLegend")));
    }
    for (const m of data.results) box.appendChild(discRepoRow(m, gpuInfo.index_space === "driver" ? [] : gpuInfo.gpus));
  } catch (e) {
    if (gen !== _discSearchGen) return;
    box.replaceChildren(el("div", "sub", t("models.disc.searchFailed", { message: e.message })));
  } finally {
    if (gen === _discSearchGen) $("disc-search").disabled = false;
  }
}

async function _discoverSearchCivitai() {
  const box = $("disc-results");
  const types = discCivitaiTypes();
  if (!types.length) {
    _discCancelSearch();
    box.replaceChildren(el("div", "sub", t("models.disc.selectType")));
    $("disc-vram").textContent = "";
    return;
  }
  hideHfHint();
  const { gen, signal } = _discBeginSearch();
  box.replaceChildren(el("div", "sub", t("models.disc.searchingCivitai")));
  $("disc-search").disabled = true;
  try {
    const q = $("disc-query").value.trim();
    const nsfw = discCivitaiNsfw();
    const r = await fetch("/api/discover/search?q=" + encodeURIComponent(q)
                          + "&source=civitai"
                          + "&types=" + encodeURIComponent(types.join(","))
                          + "&nsfw=" + (nsfw ? "true" : "false"),
                          { headers: authHeaders(), signal });
    const data = await r.json();
    if (gen !== _discSearchGen) return;
    if (!r.ok) throw new Error(data.detail || r.statusText);
    $("disc-vram").textContent = "";
    box.replaceChildren();
    const results = Array.isArray(data.results) ? data.results : [];
    if (!results.length) {
      box.appendChild(el("div", "sub", t("models.disc.noResultsCivitai")));
      return;
    }
    for (const m of results) box.appendChild(discCivitaiRow(m));
  } catch (e) {
    if (gen !== _discSearchGen) return;
    box.replaceChildren(el("div", "sub", t("models.disc.searchFailed", { message: e.message })));
  } finally {
    if (gen === _discSearchGen) $("disc-search").disabled = false;
  }
}

export async function discoverFiles(repo, filesBox, btn, gpus, detectedType) {
  if (filesBox.childElementCount) {            // toggle collapse
    filesBox.replaceChildren();
    return;
  }
  btn.disabled = true;
  filesBox.replaceChildren(el("div", "sub", t("models.disc.loadingFiles")));
  if (!Array.isArray(gpus)) gpus = await _splitGpus();   // not supplied by the caller
  const leftOut = gpus.some((g) => g.left_out) ? ggufGpuInfo(await _gpuInfo()) : null;
  gpus = gpus.filter((g) => !g.left_out);
  try {
    const r = await fetch("/api/discover/files?repo=" + encodeURIComponent(repo),
                          { headers: authHeaders() });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || r.statusText);
    filesBox.replaceChildren();
    if (leftOut && data.vram?.total) {
      filesBox.appendChild(el("div", "sub",
        vramBasisCaption(data.vram.fit_total || data.vram.total, leftOut)));
    }
    const showMmproj = localStorage.getItem("localm.showMmprojFiles") === "true";
    let filesToShow = data.files;
    if (showMmproj && data.mmprojs && data.mmprojs.length > 0) {
      filesToShow = filesToShow.concat(data.mmprojs);
    }
    
    for (const f of filesToShow) {
      const row = el("div", "disc-file");
      row.appendChild(el("span", "quant", f.quant || "?"));
      const desc = `${(f.size_bytes / GIB).toFixed(1)} GB` +
        (f.n_parts > 1 ? ` (${f.n_parts} parts)` : "");
      row.appendChild(el("span", "mono", desc));
      if (f.fit) {
        const fitBadge = el("span", "fit " + f.fit, t(FIT_TEXT[f.fit]));
        fitBadge.title = t("models.fit.estimateTitle");
        row.appendChild(fitBadge);
      }
      // "fits"/"tight" already account for a configured split, so no split hint.
      const splitHint = (f.fit === "fits" || f.fit === "tight")
        ? "" : splitFitHint(f.vram_bytes ?? f.size_bytes, gpus);
      if (splitHint) row.appendChild(el("span", "sub split-hint", splitHint));
      row.appendChild(el("span", "fname", f.file));
      const pull = el("button", "btn-secondary", t("models.disc.pullButton"));
      pull.onclick = () => {
        // Prefill the pull form; the user confirms (and can set an alias)
        // before anything downloads. The suggested alias mirrors the server's
        // default name (file name without .gguf).
        $("pull-spec").value = `${repo}:${f.file}`;
        $("pull-name").value = f.file.replace(/\.gguf$/i, "");
        // Only a REGULAR file's pull carries a type hint, never one drawn from
        // data.mmprojs (the same object reference, merged in by the "show mmproj
        // files" toggle above): the search Type checkboxes have no mmproj entry.
        // The hint resolves at click time from the repo's detected type and
        // those checkboxes.
        const isMmproj = Array.isArray(data.mmprojs) && data.mmprojs.includes(f);
        const typeHint = isMmproj ? null : resolveTypeHint(detectedType);
        pendingPullTypeHint = typeHint
          ? { spec: `${repo}:${f.file}`, type: typeHint } : null;

        // Populate the mmproj dropdown
        const mmprojSelect = $("pull-mmproj");
        mmprojSelect.replaceChildren();
        const noOption = el("option", "", t("models.pull.noVisionProjector"));
        noOption.value = "";
        mmprojSelect.appendChild(noOption);
        
        if (data.mmprojs && data.mmprojs.length > 0) {
          mmprojSelect.style.display = "inline-block";
          
          // Guess the best mmproj by filename-token overlap.
          let bestMatch = "";
          let bestScore = 0;
          
          for (const m of data.mmprojs) {
            const opt = el("option", "", m.file);
            opt.value = `${repo}:${m.file}`;
            mmprojSelect.appendChild(opt);
            
            const fTokens = f.file.toLowerCase().replace(".gguf", "").split("-");
            const mTokens = m.file.toLowerCase().replace(".gguf", "").split("-");
            let score = 0;
            for (const t of fTokens) {
              if (mTokens.includes(t)) score++;
            }
            if (score > bestScore) {
              bestScore = score;
              bestMatch = opt.value;
            }
          }
          if (bestMatch && !f.file.toLowerCase().includes("mmproj")) {
            mmprojSelect.value = bestMatch;
          }
        } else {
          mmprojSelect.style.display = "none";
        }

        const nameInput = $("pull-name");
        // scrollIntoView is absent in some environments (e.g. jsdom); guard so
        // this never throws where it is unimplemented.
        if (typeof nameInput.scrollIntoView === "function") {
          nameInput.scrollIntoView({ behavior: "smooth", block: "center" });
        }
        nameInput.focus();
        nameInput.select();
        toast(t("models.disc.pullFileHint"));
      };
      row.appendChild(pull);
      filesBox.appendChild(row);
    }
  } catch (e) {
    filesBox.replaceChildren(el("div", "sub", t("models.disc.filesFailed", { message: e.message })));
  } finally {
    btn.disabled = false;
  }
}

$("disc-search").onclick = discoverSearch;
$("disc-query").addEventListener("keydown", (e) => {
  if (e.key === "Enter") discoverSearch();
});

// Values are catalog key names; t() resolves them at each call below.
const DISC_SOURCE_PLACEHOLDER = {
  hf: "models.disc.placeholder.hf",
  civitai: "models.disc.placeholder.civitai",
};

function applyDiscSource() {
  const source = discSource();
  const hfBar = $("disc-hf-filters"), civitaiBar = $("disc-civitai-filters");
  if (hfBar) hfBar.style.display = source === "hf" ? "" : "none";
  if (civitaiBar) civitaiBar.style.display = source === "civitai" ? "" : "none";
  const q = $("disc-query");
  if (q) q.placeholder = t(DISC_SOURCE_PLACEHOLDER[source]);
  hideHfHint();
  _discCancelSearch();
  const box = $("disc-results");
  if (box) box.replaceChildren();
  const vram = $("disc-vram");
  if (vram) vram.textContent = "";
}
if ($("disc-source")) {
  $("disc-source").addEventListener("change", applyDiscSource);
  applyDiscSource();
}

// Mirror a filter checkbox's state onto its chip label as an `.on` class, which
// is what style.css colours.
function _syncChip(box) {
  const chip = box.closest(".disc-chip");
  if (chip) chip.classList.toggle("on", box.checked);
}

// Restore + persist a search filter checkbox (all default on). Keeps its chip in
// sync, and re-runs the search on change when results are already showing.
function _bindDiscToggle(box, key) {
  if (!box) return;
  const saved = localStorage.getItem(key);
  if (saved !== null) box.checked = saved === "true";
  _syncChip(box);
  box.addEventListener("change", () => {
    localStorage.setItem(key, box.checked ? "true" : "false");
    _syncChip(box);
    const results = $("disc-results");
    if (results && results.childElementCount) discoverSearch();
  });
}
_bindDiscToggle($("disc-fmt-gguf"), "localm.discFmtGguf");
_bindDiscToggle($("disc-fmt-hf"), "localm.discFmtHf");
// The explicit model-TYPE checkboxes, persisted per type (keyed by value, e.g.
// localm.discType.vae).
for (const box of document.querySelectorAll(".disc-type")) {
  _bindDiscToggle(box, "localm.discType." + box.value);
}
for (const box of document.querySelectorAll(".disc-civitai-type")) {
  _bindDiscToggle(box, "localm.discCivitaiType." + box.value);
}
// NSFW and legacy-formats are NOT persisted like the type/format chips above -
// both must start off every session (ADR-0015: off by default, an explicit
// per-search choice), never remembered from a prior search.
if ($("disc-civitai-nsfw")) {
  _syncChip($("disc-civitai-nsfw"));
  $("disc-civitai-nsfw").addEventListener("change", () => {
    _syncChip($("disc-civitai-nsfw"));
    const results = $("disc-results");
    if (results && results.childElementCount) discoverSearch();
  });
}
if ($("disc-civitai-legacy")) _syncChip($("disc-civitai-legacy"));

// Curated model shortcuts (`localm pull <alias>`, see MODEL_SHORTCUTS in
// model_manager/registry.py) - a fixed local list, so it works with
// net_mode=off. Picking one prefills the Add box with the resolved repo:file,
// not the bare alias.
//
// Fetched from refreshModelsPage() above, not eagerly at module load: this is an
// authenticated read (MODELS_READ) and must not run before the boot path
// confirms this client is authed. onchange fires no request of its own and is
// wired here unconditionally. Returns whether the shortcuts loaded. The caller
// clears _pullShortcutsLoaded when this returns false.
async function _loadPullShortcuts() {
  const sel = $("pull-shortcut");
  if (!sel) return true;
  try {
    const r = await fetch("/api/models/shortcuts", { headers: authHeaders() });
    if (!r.ok) return false;
    const data = await r.json();
    const shortcuts = Array.isArray(data.shortcuts) ? data.shortcuts : [];
    // Appended as one fragment; a mid-loop throw leaves `sel` unmodified.
    const frag = document.createDocumentFragment();
    for (const s of shortcuts) {
      const opt = el("option", null, `${s.alias} (${s.size || t("models.sizeUnknown")})`);
      opt.value = s.spec;
      opt.dataset.alias = s.alias;
      frag.appendChild(opt);
    }
    sel.appendChild(frag);
    return true;
  } catch {
    // Best-effort convenience list - the spec field still works typed by hand.
    return false;
  }
}

if ($("pull-shortcut")) {
  $("pull-shortcut").onchange = (e) => {
    const opt = e.target.selectedOptions[0];
    if (!opt || !opt.value) return;
    $("pull-spec").value = opt.value;
    $("pull-name").value = opt.dataset.alias || "";
    e.target.selectedIndex = 0;   // revert to the placeholder
  };
}

/** True when *text* reads as a path on disk (absolute, home-relative or
 *  dot-relative), not a Hugging Face spec or a URL. */
export function looksLikeLocalPath(text) {
  const s = String(text || "").trim();
  return /^([A-Za-z]:[\\/]|[\\/]|~[\\/]?|\.{1,2}[\\/])/.test(s);
}

// Pick a folder on this machine and drop its path into the spec field; the
// /api/models/pull endpoint accepts a local folder/file path.
document.addEventListener("click", async (e) => {
  if (e.target && e.target.id === "pull-browse") {
    const spec = $("pull-spec");
    if (!spec) return;
    await capsLoaded;
    if (caps.fsAccess !== "host") { toast(t("models.pull.browseNoHost"), true); return; }
    const dir = await pickDirectory(t("models.pull.browseDialogTitle"),
                                    looksLikeLocalPath(spec.value) ? spec.value.trim() : "");
    if (dir) spec.value = dir;
  }
});

// Restart the server in place from Settings: the backend unloads the model, then
// re-execs the same process, so it comes back on the same port.
if ($("server-restart")) {
  $("server-restart").onclick = () => {
    confirmDanger(t("settings.server.restartTitle"), t("settings.server.restartBody"),
      t("settings.server.restartConfirm"), async () => {
        if (!(await okToQuit())) return;
        const before = window.fetchWhoami ? await window.fetchWhoami() : null;
        try {
          const r = await fetch("/v1/server/restart",
                                { method: "POST", headers: authHeaders() });
          const said = await r.json().catch(() => ({}));
          if (!r.ok) throw new Error(said.detail || r.statusText);
          toast(t("settings.server.restartingToast"));
          // The reconnect overlay polls /whoami's instance_id until a NEW
          // process answers, rather than reloading on a bounded count of
          // reachable polls that the still-shutting-down old process can
          // satisfy on its own.
          if (window.onServerUnreachable) {
            window.__localmAskedRestart = true;
            setTimeout(() => onServerUnreachable({
              priorInstanceId: before && before.instance_id, wait: said.wait
            }), 800);
          }
        } catch (e) { toast(t("settings.server.restartFailed", { message: e.message }), true); }
      });
  };
}

// Shut the server down cleanly from Settings; the backend unloads the model
// before exit.
if ($("server-shutdown")) {
  $("server-shutdown").onclick = () => {
    confirmDanger(t("settings.server.shutdownTitle"), t("settings.server.shutdownBody"),
      t("settings.server.shutdownConfirm"), async () => {
        if (!(await okToQuit())) return;
        try {
          const r = await fetch("/v1/server/shutdown",
                                { method: "POST", headers: authHeaders() });
          if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
          toast(t("settings.server.shuttingDownToast"));
          // Show the shut down overlay while the server goes away.
          if (window.onServerUnreachable) {
            window.__localmAskedRestart = true;
            setTimeout(() => onServerUnreachable({ reason: "shutdown" }), 800);
          }
        } catch (e) { toast(t("settings.server.shutdownFailed", { message: e.message }), true); }
      });
  };
}

// The GUI form of `localm ps` / `localm stop <id>`. /api/instances returns every
// live instance on this machine, this one included and flagged `self`; the card
// below filters `self` out client-side. A row with `same_install: false` belongs
// to another install and gets a label instead of a Stop button.
//
// Guarded by a generation counter and written with one replaceChildren(), same
// as refreshModelsPage above: a stale in-flight fetch never overwrites a newer
// render, and the box never sits empty across an await.
let _instancesRenderGen = 0;

export async function refreshInstancesCard() {
  const box = $("instances-list");
  if (!box) return;
  const myGen = ++_instancesRenderGen;
  let rows;
  const loading = el("div", "sub", t("settings.instances.loading"));
  if (!box.firstChild) box.replaceChildren(loading);
  try {
    const r = await fetch("/api/instances", { headers: authHeaders() });
    if (myGen !== _instancesRenderGen) return;
    if (!r.ok) { box.replaceChildren(); return; }   // e.g. a read-only key: hide
    const data = await r.json().catch(() => ({ instances: [] }));
    rows = (data.instances || []).filter((i) => !i.self);
  } catch {
    loading.remove();
    return;   // transient error - leave the card as it was
  }
  if (myGen !== _instancesRenderGen) return;

  if (!rows.length) {
    box.replaceChildren(emptyState("folder", t("settings.instances.emptyTitle"),
      t("settings.instances.emptyBody")));
    return;
  }

  const table = el("table", "data-table");
  const thead = el("thead");
  const hr = el("tr");
  for (const label of [t("settings.instances.colDirectory"), t("settings.instances.colSurface"),
    t("settings.instances.colAddress"), t("settings.instances.colStatus"), ""]) {
    hr.appendChild(el("th", "", label));
  }
  thead.appendChild(hr);
  const tbody = el("tbody");
  for (const inst of rows) {
    const tr = el("tr");
    tr.appendChild(el("td", "", inst.root_dir || t("settings.instances.notReported")));
    tr.appendChild(el("td", "", inst.mode || "?"));
    tr.appendChild(el("td", "", inst.address || ""));
    tr.appendChild(el("td", "",
      inst.alive ? t("settings.instances.live") : t("settings.instances.noAnswer")));
    const actionsTd = el("td");
    if (inst.same_install === false) {
      const note = el("span", "instances-foreign", t("settings.instances.otherInstall"));
      note.title = t("settings.instances.otherInstallTitle");
      actionsTd.appendChild(note);
      tr.appendChild(actionsTd);
      tbody.appendChild(tr);
      continue;
    }
    const stopBtn = el("button", "btn-secondary btn-danger", t("settings.instances.stop"));
    stopBtn.onclick = () => {
      const dir = inst.root_dir || t("settings.instances.unknownDir");
      confirmDanger(t("settings.instances.stopTitle"),
        t("settings.instances.stopBody", { address: inst.address, dir }),
        t("settings.instances.stop"), async () => {
          stopBtn.disabled = true;
          const saving = `/api/instances/${encodeURIComponent(inst.instance_id)}/saving`;
          if (!(await okToQuit(saving))) { stopBtn.disabled = false; return; }
          try {
            const resp = await fetch(
              `/api/instances/${encodeURIComponent(inst.instance_id)}/stop`,
              { method: "POST", headers: authHeaders() });
            const d = await resp.json().catch(() => ({}));
            if (!resp.ok) throw new Error(d.detail || resp.statusText);
            if (d.status === "stale") {
              toast(t("settings.instances.staleToast", { pid: d.pid ?? inst.pid }));
            } else {
              toast(t("settings.instances.stoppedToast",
                { name: inst.root_dir || inst.instance_id }));
            }
            refreshInstancesCard();
          } catch (e) {
            toast(t("settings.instances.stopFailed", { message: e.message }), true);
            stopBtn.disabled = false;
          }
        });
    };
    actionsTd.appendChild(stopBtn);
    tr.appendChild(actionsTd);
    tbody.appendChild(tr);
  }
  table.appendChild(thead);
  table.appendChild(tbody);
  box.replaceChildren(table);
  fitTable(box);
}
window.refreshInstancesCard = refreshInstancesCard;
window.setShowScanMarks = (on, unsafe) => setScanMarkSettings({ show_scan_marks: on, show_unsafe_flag: unsafe });

// File a bug report from Settings. "Save report" writes an editable markdown
// report to the data folder (safe snapshot, optional log tail - never secrets or
// chat). "Send to maintainer", shown only when capabilities.bugreport_upload
// names an upload endpoint, saves the report the same way and shows its full
// text; nothing is sent until "Send this report" is pressed, and what is sent
// is that saved text, checked by its digest. A failed upload is reported as a
// failure; the file is still saved.
// The most recent saved report's markdown + filename, for "Download report".
let _lastBugReport = null;
// The saved report on review: { filename, sha256, where }.
let _reviewedBugReport = null;
// Whether bug-upload was hidden before the review panel hid it.
let _bugUploadWasHidden = null;

function _showBugActions({ retry, download }) {
  const r = $("bug-retry"), d = $("bug-download");
  if (r) r.hidden = !retry;
  if (d) d.hidden = !download;
}

const _BUG_FILES = { freeze: "freeze-lists.txt", log: "log.txt" };
// What an emptied section says in the saved report.
const _BUG_REMOVED = "(removed by the reporter)";

// The report on review as its sections: each heading fixed, the text under it
// editable; the title's words in a one-line box.
function _renderBugSections(sections) {
  const box = $("bug-preview");
  if (!box) return;
  box.replaceChildren(...(sections || []).map((s) => {
    const part = el("div", "bug-section");
    part.appendChild(el("div", "bug-section-head", s.heading));
    if (s.heading.startsWith("# ")) {
      const line = document.createElement("input");
      line.type = "text";
      line.value = s.text;
      line.setAttribute("aria-label", s.heading.replace(/^#+ /, ""));
      line.addEventListener("input", () => _countBugSections(sections));
      part.appendChild(line);
    } else {
      part.appendChild(el("div", "sub", t("settings.bug.place." + s.place)));
      const area = document.createElement("textarea");
      area.value = s.text;
      area.rows = Math.min(12, s.text.split("\n").length + 1);
      area.setAttribute("aria-label", s.heading.replace(/^#+ /, ""));
      area.addEventListener("input", () => _countBugSections(sections));
      part.appendChild(area);
    }
    return part;
  }));
  _countBugSections(sections);
}

// The text of every section as the boxes hold it, in order.
function _bugSectionTexts(sections) {
  const parts = $("bug-preview") ? [...$("bug-preview").children] : [];
  return sections.map((s, i) => {
    const box = parts[i] && parts[i].querySelector("textarea, input");
    return box ? box.value : s.text;
  });
}

// The lines above the sections: what becomes public, under which names, and
// how long it is.
function _countBugSections(sections) {
  const texts = _bugSectionTexts(sections);
  let issue = 0, files = 0;
  const names = new Set();
  sections.forEach((s, i) => {
    const length = s.heading.length + 1 + texts[i].length;
    if (_BUG_FILES[s.place]) {
      files += length;
      if (texts[i].trim() && texts[i].trim() !== _BUG_REMOVED) names.add(_BUG_FILES[s.place]);
    } else issue += length;
  });
  const help = $("bug-review-help"), chars = $("bug-review-chars");
  if (help) {
    const files = [...names].join(" " + t("settings.bug.and") + " ");
    const key = names.size > 1 ? "reviewHelpFiles" : names.size ? "reviewHelpFile" : "reviewHelpIssue";
    help.textContent = t("settings.bug." + key, { files });
  }
  if (chars) chars.textContent = t("settings.bug.chars", { chars: issue + files, issue, files });
}

// The report as the boxes hold it, as one markdown text.
function _bugReviewText(rep) {
  const texts = _bugSectionTexts(rep.sections);
  return rep.sections.map((s, i) => {
    if (s.heading.startsWith("# ")) return s.heading + " " + texts[i] + "\n";
    const body = s.fenced ? "```\n" + texts[i] + "\n```" : texts[i];
    return body ? s.heading + "\n" + body + "\n" : s.heading + "\n";
  }).join("\n");
}

// Show (the sections) or close (null) the review panel. While it is open the
// "Send to maintainer" button is hidden, so the card has one primary button.
function _showBugReview(sections) {
  const panel = $("bug-review"), upBtn = $("bug-upload");
  if (sections != null) {
    _renderBugSections(sections);
    if (panel) panel.hidden = false;
    if (upBtn && _bugUploadWasHidden === null) {
      _bugUploadWasHidden = upBtn.hidden;
      upBtn.hidden = true;
    }
  } else {
    _showBugSendAnyway(false);
    _showBugDropFiles(false);
    if (panel) panel.hidden = true;
    showReviewFiles(null);
    if ($("bug-preview")) $("bug-preview").replaceChildren();
    if (upBtn && _bugUploadWasHidden !== null) upBtn.hidden = _bugUploadWasHidden;
    _bugUploadWasHidden = null;
  }
}

// The "Send anyway" offer under the review panel, for a send refused because
// Network access is off.
function _showBugSendAnyway(show) {
  const box = $("bug-anyway");
  if (box) box.hidden = !show;
}

// The offer to send without the log and freeze lists, for a server that cannot
// take files.
function _showBugDropFiles(show) {
  const button = $("bug-drop-files"), confirm = $("bug-confirm-send");
  if (button) button.hidden = !show;
  if (confirm) confirm.hidden = show;
}

// Empty the boxes that go as files, then send.
function dropBugFilesAndSend() {
  const rep = _reviewedBugReport;
  if (!rep) return;
  const parts = [...$("bug-preview").children];
  rep.sections.forEach((s, i) => {
    const area = parts[i] && parts[i].querySelector("textarea");
    if (area && _BUG_FILES[s.place]) area.value = "";
  });
  _countBugSections(rep.sections);
  sendReviewedBugReport(false, rep);
}

// Lock or unlock every box of the report on review.
function _lockBugSections(locked) {
  for (const box of $("bug-preview") ? $("bug-preview").querySelectorAll("textarea, input") : [])
    box.readOnly = locked;
}

function _clearBugFields() {
  clearBugAttachments();
  $("bug-desc").value = "";
  if ($("bug-expected")) $("bug-expected").value = "";
  if ($("bug-happened")) $("bug-happened").value = "";
}

// Download the last saved report as a .md.
function downloadBugReport() {
  if (!_lastBugReport || !_lastBugReport.markdown) return;
  const text = _reviewedBugReport ? _bugReviewText(_reviewedBugReport) : _lastBugReport.markdown;
  const blob = new Blob([text], { type: "text/markdown" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = _lastBugReport.filename || "bug-report.md";
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// Save a report. With review true, show its full text with a "Send this
// report" button; it is never uploaded here.
export async function submitBugReport(review) {
  const desc = ($("bug-desc").value || "").trim();
  const expected = (($("bug-expected") && $("bug-expected").value) || "").trim();
  const happened = (($("bug-happened") && $("bug-happened").value) || "").trim();
  // Either "what were you doing" or "what happened" alone is enough to save,
  // mirroring the server's own "description or what_happened" check.
  if (!desc && !happened) { toast(t("settings.bug.describeFirst"), true); return; }
  const blocked = bugAttachmentsBlocked();
  if (blocked) { toast(blocked, true); offerBugLeaveOut(() => submitBugReport(review)); return; }
  const includeLog = !!($("bug-include-log") && $("bug-include-log").checked);
  const saveBtn = $("bug-send"), upBtn = $("bug-upload");
  if (saveBtn) saveBtn.disabled = true;
  if (upBtn) upBtn.disabled = true;
  _showBugActions({ retry: false, download: false });   // fresh attempt: reset
  _showBugReview(null);
  _reviewedBugReport = null;
  // Browser context; the env snapshot and server state are added server-side.
  // Sanitized + capped on the server; rendered as plain text, never executed.
  const client = {
    userAgent: navigator.userAgent,
    page: location.hash || location.pathname,
    viewport: window.innerWidth + "x" + window.innerHeight,
    console: (window.__localmClientLog || []).slice(-40),
  };
  const out = $("bug-result");
  try {
    const r = await fetch("/api/bug-report", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify({ description: desc, what_i_expected: expected,
        what_happened: happened, include_log: includeLog, client,
        attachment_ids: bugAttachmentIds() }),
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || r.statusText);
    const where = data.path || data.filename || t("settings.bug.unnamedReport");
    const sentFiles = stagedFiles();
    const filesNote = data.files_folder
      ? " " + t("settings.bug.filesFolder", { folder: data.files_folder }) : "";
    clearBugAttachments();
    // Stash the saved report so "Download report" can hand it to the tester.
    _lastBugReport = data.report_markdown
      ? { markdown: data.report_markdown, filename: data.filename || "bug-report.md" }
      : null;
    _showBugActions({ retry: false, download: !!_lastBugReport });
    if (review && data.sections && data.report_sha256 && data.filename) {
      _reviewedBugReport = { filename: data.filename, sha256: data.report_sha256, where,
        sections: data.sections };
      _showBugReview(data.sections);
      showReviewFiles(sentFiles);
      _showBugSendAnyway(data.can_send_anyway === true);
      if (out) {
        out.hidden = false;
        out.textContent = t("settings.bug.reviewPrompt", { where }) + filesNote;
      }
      return;
    }
    if (out) {
      out.hidden = false;
      if (review) {
        showInlineError(out, t("settings.bug.reviewUnavailable", { where }));
      } else {
        const maintainerSuffix = data.maintainer
          ? t("settings.bug.maintainerSuffix", { maintainer: data.maintainer }) : "";
        out.textContent = t("settings.bug.saved", { where }) + maintainerSuffix + filesNote;
      }
    }
    if (!review && data.saved) _clearBugFields();
    toast(t("settings.bug.savedToast"));
  } catch (e) {
    toast(t("settings.bug.fileFailed", { message: e.message }), true);
  } finally {
    if (saveBtn) saveBtn.disabled = false;
    if (upBtn) upBtn.disabled = false;
  }
}

// Send the report on review: the saved file that was shown, named by its
// filename and digest. isRetry marks the one automatic rate-limit retry, which
// passes the report that was confirmed as rep; it is sent only while that
// report is still the one on review. anyway is the "Send anyway" choice: this
// one report is sent while Network access is off.
export async function sendReviewedBugReport(isRetry = false, rep = _reviewedBugReport,
  anyway = false) {
  if (!rep || rep !== _reviewedBugReport) return;
  const buttons = ["bug-confirm-send", "bug-cancel-send", "bug-retry", "bug-send", "bug-upload",
    "bug-send-anyway", "bug-drop-files"].map((id) => $(id)).filter(Boolean);
  for (const b of buttons) b.disabled = true;
  _lockBugSections(true);
  _showBugSendAnyway(false);
  _showBugDropFiles(false);
  const out = $("bug-result");
  try {
    if (!await _saveBugEdits(rep, out)) return;
    const payload = { filename: rep.filename, sha256: rep.sha256 };
    if (anyway) payload.send_anyway = true;
    const r = await fetch("/api/bug-report/send", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify(payload),
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || r.statusText);
    // Rate limited: with auto-retry on (the default), count down and retry the
    // send ONCE; with it off, fall through to a plain notice.
    const autoRetry = !$("bug-autoretry") || $("bug-autoretry").checked;
    if (data.rate_limited && !isRetry && autoRetry) {
      const secs = Math.max(1, parseInt(data.retry_after, 10) || 30);
      await countdownRetryBugReport(secs, out, rep, anyway);
      return;
    }
    const sent = !!data.uploaded;
    const uploadFailed = !sent && data.upload_error && !data.rate_limited;
    const refused = ["not_filed", "network_off", "parts_unsupported", "too_long"].includes(data.upload_stage);
    _showBugDropFiles(!sent && data.upload_stage === "parts_unsupported");
    _showBugActions({ retry: !sent && !refused, download: !sent && !!_lastBugReport });
    _showBugSendAnyway(!sent && data.upload_stage === "network_off" && data.can_send_anyway === true);
    if (out) {
      out.hidden = false;
      if (sent) {
        out.textContent = t("settings.bug.sent") +
          (data.issue_url ? t("settings.bug.trackingIssue", { url: data.issue_url }) : "") +
          (data.inline ? " " + t("settings.bug.sentInline") : "");
      } else if (data.rate_limited) {
        out.textContent = t("settings.bug.savedRateLimited", { where: rep.where });
      } else {
        // Name where it failed (the diagnosed message) and that the report is
        // kept, so it can be retried, downloaded or emailed.
        const message = data.upload_message || data.upload_error;
        const whereSuffix = rep.where ? t("settings.bug.whereSuffix", { where: rep.where }) : "";
        const maintainer = data.maintainer || t("settings.bug.defaultMaintainer");
        const text = t("settings.bug.couldNotSend", { message, whereSuffix, maintainer });
        if (uploadFailed) out.textContent = text;
        else showInlineError(out, text);
      }
    }
    if (sent) {
      _reviewedBugReport = null;
      _showBugReview(null);
      _clearBugFields();
      toast(t("settings.bug.sentToast"));
    } else if (data.rate_limited) {
      toast(t("settings.bug.rateLimitedToast"), true);
    } else if (uploadFailed) {
      toast(t("settings.bug.couldNotSendToast",
        { message: data.upload_message || data.upload_error }), true);
    }
  } catch (e) {
    toast(t("settings.bug.fileFailed", { message: e.message }), true);
  } finally {
    for (const b of buttons) b.disabled = false;
    _lockBugSections(false);
  }
}

// Save the boxes' text when it was changed. True when rep now names exactly
// what the boxes show; false when the text must be read again first.
async function _saveBugEdits(rep, out) {
  const texts = _bugSectionTexts(rep.sections);
  if (texts.every((text, i) => text === rep.sections[i].text)) return true;
  const r = await fetch("/api/bug-report/edit", {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify({ filename: rep.filename, sha256: rep.sha256, texts }),
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || r.statusText);
  Object.assign(rep, { filename: data.filename, sha256: data.report_sha256,
    where: data.path || data.filename, sections: data.sections });
  _lastBugReport = { markdown: data.report_markdown, filename: data.filename };
  // A closed review has no boxes to show the saved text in.
  if ($("bug-review") && $("bug-review").hidden) return false;
  // The boxes show the saved text, which is what gets sent.
  _renderBugSections(rep.sections);
  if (!data.text_changed) return true;
  if (out) {
    out.hidden = false;
    out.textContent = t("settings.feedback.editChanged", { where: rep.where });
  }
  return false;
}

// Close the review panel without sending. The saved report stays on disk.
function cancelBugReview() {
  const rep = _reviewedBugReport;
  if (rep && _lastBugReport) {
    // What the boxes hold is what Download gives and what stays saved.
    _lastBugReport = { markdown: _bugReviewText(rep), filename: _lastBugReport.filename };
    _saveBugEdits(rep, null).catch((e) =>
      toast(t("settings.bug.fileFailed", { message: e.message }), true));
  }
  _reviewedBugReport = null;
  _showBugReview(null);
  _showBugActions({ retry: false, download: !!_lastBugReport });
  const out = $("bug-result");
  if (out && rep) {
    out.hidden = false;
    out.textContent = t("settings.bug.notSent", { where: rep.where });
  }
}

// Show a live countdown in the bug-report result line, then auto-retry sending
// rep once (isRetry=true, so it never loops), with the same anyway choice. When
// rep is no longer the report on review, nothing is sent and the result line
// says so.
async function countdownRetryBugReport(secs, out, rep, anyway = false) {
  for (let s = secs; s > 0; s--) {
    if (out) {
      out.hidden = false;
      out.textContent = t("settings.bug.retryingIn", { secs: s });
    }
    await new Promise((res) => setTimeout(res, 1000));
  }
  if (rep !== _reviewedBugReport) {
    if (out) out.textContent = t("settings.bug.notSent", { where: rep.where });
    return;
  }
  if (out) out.textContent = t("settings.bug.retrying");
  await sendReviewedBugReport(true, rep, anyway);
}

// Settings "Recent errors": the last errors this page showed (client-log.js),
// newest first, each with Copy and "Report this error". Report fills the bug
// report form above with the error and opens it; nothing is saved or sent until
// the user presses one of that form's own buttons.

function _recentErrorWhen(entry) {
  try { return new Date(entry.time).toLocaleString(); } catch { return ""; }
}

/** Add *entry* (from recentGuiErrors()) to the bug report form and show it: the
 *  error text goes into "What happened" (appended below text already there, never
 *  twice), and "What were you doing" is filled only when empty. An open review is
 *  left as it is. Never saves or sends. */
export function reportGuiErrorEntry(entry) {
  const happened = $("bug-happened"), desc = $("bug-desc");
  if (!happened || !entry) return;
  const current = happened.value.trim();
  if (!current) happened.value = entry.text;
  else if (!current.includes(entry.text)) happened.value = current + "\n\n" + entry.text;
  if (desc && !desc.value.trim()) {
    desc.value = t("settings.recentErrors.reportDescription", {
      page: entry.page || "-", time: _recentErrorWhen(entry) });
  }
  if (typeof window.showView === "function") window.showView("settings");
  if (typeof window.gotoSettingsSection === "function") window.gotoSettingsSection("sec-bugreport");
  (desc || happened).focus();
}

/** Open Settings at the "Recent errors" card. */
export function openRecentErrors() {
  if (typeof window.showView === "function") window.showView("settings");
  if (typeof window.gotoSettingsSection === "function") window.gotoSettingsSection("sec-recent-errors");
}
window.openRecentErrors = openRecentErrors;

/** Render the "Recent errors" card from *list* (newest first). */
export function renderRecentErrors(list = recentGuiErrors()) {
  const box = $("recent-errors-list");
  if (!box) return;
  // The entry and button that hold keyboard focus, to restore after the rebuild.
  const focused = document.activeElement;
  const focusedRow = focused && box.contains(focused) ? focused.closest(".recent-error") : null;
  const focusedAt = focusedRow ? {
    row: [...box.children].indexOf(focusedRow),
    button: [...focusedRow.querySelectorAll("button")].indexOf(focused),
  } : null;
  box.replaceChildren();
  for (const entry of list) {
    const li = el("li", "recent-error");
    const meta = el("div", "recent-error-meta sub");
    const bits = [_recentErrorWhen(entry), entry.page, entry.source].filter(Boolean);
    meta.textContent = bits.join("  ·  ");
    if (entry.count > 1) meta.textContent += "  " + t("toast.repeatCount", { count: entry.count });
    const text = el("div", "recent-error-text", entry.text);
    const actions = el("div", "actions");
    const copy = el("button", "btn-secondary", t("settings.recentErrors.copy"));
    copy.type = "button";
    copy.onclick = () => copyTextWithFeedback(copy, entry.text,
      t("settings.recentErrors.copy"), t("settings.recentErrors.copied"));
    const report = el("button", "btn-secondary", t("settings.recentErrors.report"));
    report.type = "button";
    report.onclick = () => reportGuiErrorEntry(entry);
    const dismiss = el("button", "btn-secondary recent-error-dismiss", "\u00d7");
    dismiss.type = "button";
    dismiss.title = t("settings.recentErrors.dismiss");
    dismiss.setAttribute("aria-label", t("settings.recentErrors.dismiss"));
    dismiss.onclick = () => dismissRecentGuiError(entry);
    actions.append(copy, report, dismiss);
    li.append(meta, text, actions);
    box.appendChild(li);
  }
  const empty = $("recent-errors-empty");
  if (empty) empty.hidden = list.length > 0;
  const clear = $("recent-errors-clear");
  if (clear) clear.disabled = list.length === 0;
  if (focusedAt) {
    const rows = box.children;
    const row = rows[Math.min(focusedAt.row, rows.length - 1)];
    if (row) row.querySelectorAll("button")[focusedAt.button]?.focus();
    else if (empty) empty.focus();
  }
}

onRecentGuiErrorsChange(renderRecentErrors);
renderRecentErrors();
document.addEventListener("localm:language", () => renderRecentErrors());
if ($("recent-errors-clear")) $("recent-errors-clear").onclick = () => clearRecentGuiErrors();

initBugAttachments();
if ($("bug-send")) $("bug-send").onclick = () => submitBugReport(false);
if ($("bug-upload")) $("bug-upload").onclick = () => submitBugReport(true);
if ($("bug-confirm-send")) $("bug-confirm-send").onclick = () => sendReviewedBugReport();
if ($("bug-cancel-send")) $("bug-cancel-send").onclick = () => cancelBugReview();
if ($("bug-retry")) $("bug-retry").onclick = () => sendReviewedBugReport();
if ($("bug-send-anyway")) $("bug-send-anyway").onclick = () =>
  sendReviewedBugReport(false, _reviewedBugReport, true);
if ($("bug-download")) $("bug-download").onclick = () => downloadBugReport();
if ($("bug-drop-files")) $("bug-drop-files").onclick = () => dropBugFilesAndSend();

// Release notes longer than this (characters or lines) start collapsed behind
// "Show all".
const UPDATE_NOTES_SHORT_CHARS = 400;
const UPDATE_NOTES_SHORT_LINES = 6;

function _setUpdateNotesCollapsed(box, more, collapsed) {
  box.classList.toggle("collapsed", collapsed);
  more.textContent = t(collapsed ? "settings.update.notesShowAll" : "settings.update.notesShowLess");
  more.setAttribute("aria-expanded", String(!collapsed));
}

/** Render the offered release's *notes* (remote Markdown) into #update-notes
 *  through renderMarkdown, the DOMPurify-sanitized path chat and the changelog
 *  use. Empty or non-string notes hide the box. Notes longer than
 *  UPDATE_NOTES_SHORT_CHARS characters or UPDATE_NOTES_SHORT_LINES lines start
 *  collapsed behind a "Show all" toggle. */
export function renderUpdateNotes(notes) {
  const box = $("update-notes");
  if (!box) return;
  const more = $("update-notes-more"), moreRow = $("update-notes-actions");
  const text = typeof notes === "string" ? notes.trim() : "";
  box.replaceChildren();
  box.classList.remove("collapsed");
  if (moreRow) moreRow.hidden = true;
  if (!text) { box.hidden = true; return; }
  renderMarkdown(box, text, { imageScope: "update-notes", document: true });
  box.hidden = false;
  const long = text.length > UPDATE_NOTES_SHORT_CHARS
    || text.split("\n").length > UPDATE_NOTES_SHORT_LINES;
  if (long && more && moreRow) {
    _setUpdateNotesCollapsed(box, more, true);
    more.onclick = () => _setUpdateNotesCollapsed(box, more, !box.classList.contains("collapsed"));
    moreRow.hidden = false;
  }
}

// Repaint the Show all / Show less label for the current state in the new language.
document.addEventListener("localm:language", () => {
  const box = $("update-notes"), more = $("update-notes-more"), moreRow = $("update-notes-actions");
  if (box && more && moreRow && !moreRow.hidden) {
    _setUpdateNotesCollapsed(box, more, box.classList.contains("collapsed"));
  }
});

/** The line about the graphics card below an update that is offered. */
function _drawUpdateCardLine() {
  $("update-card-line")?.remove();
  const line = el("div", "sub", setupCardUpdateLine());
  line.id = "update-card-line";
  if (line.textContent && $("update-apply")?.hidden === false) $("update-status")?.after(line);
}
for (const again of [onSetupCard, onLanguageReload]) again(() => { _drawUpdateCardLine(); _renderVersionInfo(); });

// Updates: a check-only auto-surface (a throttled startup check in app.js calls
// __localmUpdateCheck) plus an explicit "Update now". The apply runs only on
// that click; the server rolls back and reports on failure.
export async function updateCheck() {
  const out = $("update-status"), applyBtn = $("update-apply");
  const checkBtn = $("update-check");
  if (out) { out.hidden = false; out.textContent = t("settings.update.checking"); }
  renderUpdateNotes("");
  setBusy(checkBtn, true);
  try {
    const r = await fetch("/api/update/check", { headers: authHeaders() });
    const d = await r.json().catch(() => ({}));
    if (out) out.hidden = false;
    if (!r.ok) throw new Error(d.detail || r.statusText);
    if (d.error) { showInlineError(out, t("settings.update.checkFailed", { message: updateText(d.error) })); return; }
    if (!d.available) { if (out) out.textContent = t("settings.update.notConfigured"); return; }
    if (d.newer && d.asset && d.asset.id) {
      if (out) out.textContent = t("settings.update.available",
        { latest: d.latest, current: d.current });
      renderUpdateNotes(d.notes);
      if (applyBtn) applyBtn.hidden = false;
    } else if (d.newer) {
      if (out) out.textContent = t("settings.update.availableNoAsset", { latest: d.latest });
      if (applyBtn) applyBtn.hidden = true;
    } else if (d.comparable === false) {
      // is_newer() returns False both for a genuine tie or older release and for
      // a tag it could not parse as a version at all (nightly, stable,
      // release-5). Keyed like cli/maintenance.py's .get("comparable", True):
      // strict === false, so an absent key means comparable. The wording carries
      // no "up to date" substring.
      if (out) out.textContent = t("settings.update.uncomparable",
        { latest: d.latest, current: d.current });
      if (applyBtn) applyBtn.hidden = true;
    } else {
      if (out) out.textContent = t("settings.update.upToDate", { current: d.current });
      if (applyBtn) applyBtn.hidden = true;
    }
  } catch (e) {
    if (out) out.hidden = false;
    showInlineError(out, t("settings.update.checkFailed", { message: updateText(e.message) }));
  } finally {
    _drawUpdateCardLine();
    setBusy(checkBtn, false);
  }
}
window.__localmUpdateCheck = updateCheck;

// What an applied update did to the native runtime and the other components,
// and which parts of the current version an older one keeps, as text appended
// to the status line.
function _updateExtras(d) {
  let text = "";
  if (d.runtime_note) text += "  " + t("settings.update.runtimeNote", { note: d.runtime_note });
  if (d.components_note) text += "  " + t("settings.update.componentsNote", { note: d.components_note });
  const kept = Array.isArray(d.kept_for_updates) ? d.kept_for_updates : [];
  if (kept.length) text += "  " + t("settings.update.keptForUpdates", { parts: kept.join("; ") });
  if (d.git_clone === true) text += "  " + t("settings.update.gitClone");
  return text;
}

/** Raise the reconnect overlay after an applied update that restarts the
 *  server; with *before* (the /whoami answer read before the apply) it waits
 *  for a process with a different instance id. */
function _overlayAfterUpdate(d, before) {
  if (!d.restarting || !window.onServerUnreachable) return;
  window.__localmAskedRestart = true;
  setTimeout(() => onServerUnreachable({ priorInstanceId: before && before.instance_id,
    wait: d.wait }), d.data_backup ? 6000 : 800);
}

// The server names the other processes of LocaLM an update restarts or ends; the same
// request again is the agreement to that.
async function _agreeToProcesses(d, out) {
  const ok = await confirmDangerAsync(t("settings.update.processesTitle"), updateText(d.error),
    t("settings.update.processesConfirm"));
  if (!ok && out) out.textContent = t("settings.update.notInstalled");
  return ok;
}

export async function updateApply() {
  const out = $("update-status"), btn = $("update-apply");
  if (btn) btn.disabled = true;
  if (!(await okToQuit())) { if (btn) btn.disabled = false; return; }
  if (out) { out.hidden = false; out.textContent = t("settings.update.downloading"); }
  try {
    const before = window.fetchWhoami ? await window.fetchWhoami() : null;
    const r = await fetch("/api/update/apply", { method: "POST", headers: authHeaders() });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d.detail || r.statusText);
    if (d.needs_confirmation === "processes") {
      if (await _agreeToProcesses(d, out)) return await updateApply();
      return;
    }
    if (d.applied) {
      const version = d.version || "";
      if (out) {
        out.textContent = (d.restarting
          ? t("settings.update.updatedRestarting", { version })
          : t("settings.update.updatedPlain", { version })) + _updateExtras(d);
      }
      if (btn) btn.hidden = true;
      _overlayAfterUpdate(d, before);
    } else if (d.error) {
      showInlineError(out, t("settings.update.failedRolledBack", { error: updateText(d.error) }));
    } else {
      if (out) out.textContent = updateText(d.reason) || t("settings.update.nothingToApply");
    }
  } catch (e) { showInlineError(out, t("settings.update.applyFailed", { message: updateText(e.message) })); }
  finally { if (btn) btn.disabled = false; }
}
if ($("update-check")) $("update-check").onclick = updateCheck;
if ($("update-apply")) $("update-apply").onclick = updateApply;

// Choose a version: the GUI form of `localm update --list` / `--to <version>`.
// The server re-derives the build and signature from the proxy; a build whose
// signature does not verify comes back as needs_confirmation, and is installed
// only when the user confirms a warning that names the reason.
let _updateReleases = [];
let _updateCurrent = "";

function _selectedRelease() {
  const sel = $("update-version-select");
  return sel ? _updateReleases.find((r) => r.version === sel.value) || null : null;
}

function _renderVersionInfo() {
  const info = $("update-version-info"), btn = $("update-install-version");
  const rel = _selectedRelease();
  if (btn) btn.disabled = !(rel && rel.installable);
  if (!info) return;
  if (!rel) { info.textContent = ""; return; }
  const lines = [];
  if (rel.published_at) lines.push(t("settings.update.versionPublished", { date: String(rel.published_at).slice(0, 10) }));
  if (!rel.installable) lines.push(t("settings.update.versionNotInstallable", { reason: updateText(rel.reason) }));
  for (const w of rel.warnings || []) lines.push(updateText(w));
  if (rel.installable && rel.direction !== "older" && setupCardUpdateLine()) lines.push(setupCardUpdateLine());
  info.textContent = lines.join(" · ");
}

export async function updateListVersions() {
  const picker = $("update-version-picker"), sel = $("update-version-select");
  const out = $("update-version-status"), btn = $("update-versions");
  if (btn) btn.disabled = true;
  if (out) { out.hidden = false; out.textContent = t("settings.update.versionsLoading"); }
  try {
    const r = await fetch("/api/update/releases", { headers: authHeaders() });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d.detail || r.statusText);
    if (!d.available) { if (out) out.textContent = t("settings.update.notConfigured"); return; }
    if (d.error) { showInlineError(out, t("settings.update.versionsFailed", { message: updateText(d.error) })); return; }
    _updateReleases = Array.isArray(d.releases) ? d.releases : [];
    _updateCurrent = d.current || "";
    if (!_updateReleases.length) {
      if (picker) picker.hidden = true;
      if (out) out.textContent = t("settings.update.versionsNone", { current: d.current || "" });
      return;
    }
    if (sel) {
      sel.textContent = "";
      for (const rel of _updateReleases) {
        const tag = t(`settings.update.direction.${rel.direction}`);
        const label = rel.version + "  (" + tag + (rel.prerelease ? ", " + t("settings.update.prerelease") : "") + ")";
        const opt = el("option", "", label);
        opt.value = rel.version;
        opt.disabled = !rel.installable;
        sel.appendChild(opt);
      }
      const first = _updateReleases.find((x) => x.installable && x.direction !== "same");
      if (first) sel.value = first.version;
      sel.onchange = _renderVersionInfo;
    }
    if (picker) picker.hidden = false;
    if (out) out.textContent = t("settings.update.versionsCurrent", { current: d.current || "" });
    _renderVersionInfo();
  } catch (e) {
    if (out) out.hidden = false;
    showInlineError(out, t("settings.update.versionsFailed", { message: updateText(e.message) }));
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function _postSelectedVersion(rel, extra) {
  const out = $("update-version-status"), btn = $("update-install-version");
  if (btn) btn.disabled = true;
  if (!(await okToQuit())) { if (btn) btn.disabled = false; return; }
  if (out) { out.hidden = false; out.textContent = t("settings.update.installing", { version: rel.version }); }
  try {
    const before = window.fetchWhoami ? await window.fetchWhoami() : null;
    const r = await fetch("/api/update/apply", {
      method: "POST",
      headers: { ...authHeaders(), "Content-Type": "application/json" },
      body: JSON.stringify({ version: rel.version, ...extra }),
    });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d.detail || r.statusText);
    if (d.needs_confirmation === "unverified" && !extra.allow_unverified) {
      if (out) out.textContent = t("settings.update.unverifiedStatus", { version: rel.version, reason: updateText(d.reason) });
      const ok = await confirmDangerAsync(
        t("settings.update.unverifiedTitle", { version: rel.version }),
        t("settings.update.unverifiedBody", { reason: updateText(d.reason).replace(/\.$/, "") }),
        t("settings.update.unverifiedConfirm"));
      if (!ok) { if (out) out.textContent = t("settings.update.notInstalled"); return; }
      return await _postSelectedVersion(rel, { allow_unverified: true, sha256: d.sha256 });
    }
    if (d.needs_confirmation === "processes") {
      if (await _agreeToProcesses(d, out)) return await _postSelectedVersion(rel, extra);
      return;
    }
    if (d.applied) {
      const version = d.version || rel.version;
      if (out) {
        out.textContent = (d.restarting
          ? t("settings.update.installedRestarting", { version })
          : t("settings.update.updatedPlain", { version }))
          + (d.data_backup ? "  " + t("settings.update.dataBackup", { path: d.data_backup }) : "")
          + _updateExtras(d);
      }
      if (btn) btn.hidden = true;
      _overlayAfterUpdate(d, before);
    } else if (d.error) {
      showInlineError(out, t("settings.update.failedRolledBack", { error: updateText(d.error) }));
    } else {
      if (out) out.textContent = updateText(d.reason) || t("settings.update.nothingToApply");
    }
  } catch (e) {
    showInlineError(out, t("settings.update.applyFailed", { message: updateText(e.message) }));
  } finally {
    if (btn) btn.disabled = false;
  }
}

export async function updateInstallVersion() {
  const rel = _selectedRelease();
  if (!rel || !rel.installable) return;
  const current = _updateCurrent;
  const key = rel.direction === "older" ? "downgrade" : (rel.direction === "same" ? "reinstall" : "install");
  const ok = await confirmDangerAsync(
    t(`settings.update.${key}Title`, { version: rel.version }),
    t(`settings.update.${key}Body`, { version: rel.version, current }),
    t(`settings.update.${key}Confirm`));
  if (!ok) return;
  await _postSelectedVersion(rel, {});
}

if ($("update-versions")) $("update-versions").onclick = updateListVersions;
if ($("update-install-version")) $("update-install-version").onclick = updateInstallVersion;

// Roll back: the GUI form of `localm update --rollback`. Probes first - the GET
// is read-only and never performs the rollback - so the control appears only
// when a backup exists. The server owner-gates the POST and restarts itself
// afterwards (routes/admin.py).
export async function updateRollbackCheck() {
  const block = $("app-rollback-block"), out = $("update-rollback-status");
  if (!block) return;
  try {
    const r = await fetch("/api/update/rollback", { headers: authHeaders() });
    const d = await r.json().catch(() => ({}));
    if (!r.ok || !d.available) { block.hidden = true; return; }
    block.hidden = false;
    if (out) {
      out.hidden = false;
      const version = d.version || t("settings.rollback.unknownBuild");
      const runningSuffix = d.current
        ? t("settings.rollback.runningSuffix", { current: d.current }) : "";
      out.textContent = t("settings.rollback.availableBase", { version }) + runningSuffix + ".";
    }
  } catch (e) {
    // Unconfirmed: stay hidden rather than offer a rollback that may not exist,
    // and log it to the console instead of raising a banner.
    block.hidden = true;
    console.warn("could not check for a rollback backup:", e);
  }
}
window.__localmRollbackCheck = updateRollbackCheck;

// One POST of the rollback, with the confirmations an install of the version the last
// update replaced asks for (processes it ends, a build that does not verify), as
// _postSelectedVersion asks them. The reply, or null when the user declined.
async function _postRollback(out, extra) {
  const r = await fetch("/api/update/rollback", {
    method: "POST",
    headers: { ...authHeaders(), "Content-Type": "application/json" },
    body: JSON.stringify(extra),
  });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(d.detail || r.statusText);
  if (d.needs_confirmation === "unverified" && !extra.allow_unverified) {
    const version = d.version || "";
    if (out) out.textContent = t("settings.update.unverifiedStatus", { version, reason: updateText(d.reason) });
    const ok = await confirmDangerAsync(
      t("settings.update.unverifiedTitle", { version }),
      t("settings.update.unverifiedBody", { reason: updateText(d.reason).replace(/\.$/, "") }),
      t("settings.update.unverifiedConfirm"));
    if (!ok) { if (out) out.textContent = t("settings.update.notInstalled"); return null; }
    return await _postRollback(out, { allow_unverified: true, sha256: d.sha256 });
  }
  if (d.needs_confirmation === "processes") {
    if (!(await _agreeToProcesses(d, out))) return null;
    return await _postRollback(out, extra);
  }
  return d;
}

export async function updateRollback() {
  const out = $("update-rollback-status"), btn = $("update-rollback");
  confirmDanger(t("settings.rollback.confirmTitle"), t("settings.rollback.confirmBody"),
    t("settings.rollback.confirmLabel"), async () => {
      if (btn) btn.disabled = true;
      if (!(await okToQuit())) { if (btn) btn.disabled = false; return; }
      if (out) { out.hidden = false; out.textContent = t("settings.rollback.rollingBack"); }
      const before = window.fetchWhoami ? await window.fetchWhoami() : null;
      try {
        const d = await _postRollback(out, {});
        if (!d) { if (btn) btn.disabled = false; return; }
        if (!d.applied && !d.rolled_back) {
          throw new Error(d.error || d.reason || t("settings.update.notInstalled"));
        }
        if (out) {
          out.textContent = t("settings.rollback.rolledBackTo",
            { version: d.version || t("settings.rollback.unknownBuild") });
        }
        // Not re-enabled: the server is re-execing and the reconnect overlay
        // takes over from here.
        if (btn) btn.hidden = true;
        if (window.onServerUnreachable) {
          window.__localmAskedRestart = true;
          setTimeout(() => onServerUnreachable({
            priorInstanceId: before && before.instance_id, wait: d.wait }), 800);
        }
      } catch (e) {
        showInlineError(out, t("settings.rollback.failed", { message: updateText(e.message) }));
        if (btn) btn.disabled = false;
      }
    });
}
if ($("update-rollback")) $("update-rollback").onclick = updateRollback;

// The backup an older localm's update left that is kept because it cannot be proven to
// be this install's: the GUI form of `localm update --remove-old-backup`. The block
// shows only while there is one (GET /api/update/old-backup).
export async function oldBackupCheck() {
  const block = $("app-old-backup-block"), text = $("update-old-backup-text");
  if (!block) return;
  try {
    const r = await fetch("/api/update/old-backup", { headers: authHeaders() });
    const d = await r.json().catch(() => ({}));
    if (!r.ok || !d.kept) { block.hidden = true; return; }
    block.hidden = false;
    const size = Math.max(1, Math.round((d.bytes || 0) / (1024 * 1024)));
    if (text) {
      text.textContent = t("settings.oldBackup.text", { version: d.version || "", size });
      text.dataset.version = d.version || "";
    }
  } catch (e) {
    block.hidden = true;
    console.warn("could not read the backup of an earlier update:", e);
  }
}
window.__localmOldBackupCheck = oldBackupCheck;

export async function oldBackupRemove() {
  const out = $("update-old-backup-status"), btn = $("update-old-backup-remove");
  const version = ($("update-old-backup-text") && $("update-old-backup-text").dataset.version) || "";
  confirmDanger(t("settings.oldBackup.confirmTitle"), t("settings.oldBackup.confirmBody", { version }),
    t("settings.oldBackup.confirmLabel"), async () => {
      if (btn) btn.disabled = true;
      if (out) { out.hidden = false; out.textContent = t("settings.oldBackup.removing"); }
      try {
        const r = await fetch("/api/update/old-backup/remove", { method: "POST", headers: authHeaders() });
        const d = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(d.detail || r.statusText);
        if (!d.removed) throw new Error(d.error || r.statusText);
        if (out) out.textContent = t("settings.oldBackup.removed");
        if (btn) btn.hidden = true;
      } catch (e) {
        showInlineError(out, t("settings.oldBackup.failed", { message: e.message }));
        if (btn) btn.disabled = false;
      }
    });
}
if ($("update-old-backup-remove")) $("update-old-backup-remove").onclick = oldBackupRemove;

// Installed parts: the GUI form of `localm update --repair`. The block shows
// only when a part of the install differs from the installed version. With *files* the
// server also looks for lost files of packages, which takes seconds; else it says what it knows.
export async function updatePartsCheck(files = false) {
  const block = $("app-parts-block"), list = $("update-parts-list");
  if (!block) return;
  try {
    const r = await fetch(files ? "/api/update/parts?files=1" : "/api/update/parts", { headers: authHeaders() });
    const d = await r.json().catch(() => ({}));
    if (files && !r.ok) return;
    const steps = (r.ok && d.last_steps) || [];
    const differs = r.ok && d.consistent === false;
    const kept = r.ok && d.runtime_to_update;
    if (!differs && !steps.length && !kept) { block.hidden = true; return; }
    block.hidden = false;
    const item = (text) => {
      const li = document.createElement("li");
      li.textContent = text;
      return li;
    };
    for (const id of ["update-parts-help", "update-repair-actions"]) {
      if ($(id)) $(id).hidden = !differs;
    }
    if (list) list.replaceChildren(...(differs ? d.problems || [] : []).map((p) => item(partsText(p))));
    const notes = steps.map((s) => partsText(s.note));
    const away = kept && t(kept.driver ? "said.runtimeNoDriver" : "said.runtimeCardAway", { backend: kept.backend, name: kept.build });
    if (away && !notes.some((note) => note.includes(away))) notes.push(`${away} ${t(kept.driver ? "said.runtimeDriverBack" : "said.runtimeCardBack")}`);
    if ($("update-parts-steps-head")) $("update-parts-steps-head").hidden = !notes.length;
    if ($("update-parts-steps")) $("update-parts-steps").replaceChildren(...notes.map(item));
    if (kept && mayDo("settings")) $("update-parts-steps")?.appendChild(_updateKeptRuntime());
  } catch (e) {
    if (!files) block.hidden = true;
    console.warn("could not read the installed parts:", e);
  }
}
window.__localmPartsCheck = updatePartsCheck;
onLanguageReload(() => { if ($("app-parts-block")?.hidden === false) updatePartsCheck(); });

let _keptUpdating = false;

/** The button that updates the runtime an update kept. */
function _updateKeptRuntime() {
  const btn = el("button", "btn-secondary", t("settings.parts.updateRuntime"));
  btn.disabled = _keptUpdating;
  btn.onclick = async () => {
    btn.disabled = _keptUpdating = true;
    $("runtime-update-status")?.scrollIntoView?.({ block: "center" });
    // No backend named: the installed one, and the recorded choice stays.
    await runtimeProvision("", "");
    _keptUpdating = false;
    await updatePartsCheck();
  };
  return btn;
}

export async function updateRepair() {
  const out = $("update-repair-status"), btn = $("update-repair");
  if (btn) btn.disabled = true;
  if (!(await okToQuit())) { if (btn) btn.disabled = false; return; }
  if (out) { out.hidden = false; out.textContent = t("settings.parts.repairing"); }
  const before = window.fetchWhoami ? await window.fetchWhoami() : null;
  try {
    const r = await fetch("/api/update/repair", { method: "POST", headers: authHeaders() });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d.detail || r.statusText);
    if (!d.repaired) throw new Error(d.error || r.statusText);
    if (d.restarting) {
      if (out) out.textContent = t("settings.parts.repaired");
      if (btn) btn.hidden = true;
      if (window.onServerUnreachable) {
        window.__localmAskedRestart = true;
        setTimeout(() => onServerUnreachable({
          priorInstanceId: before && before.instance_id, wait: d.wait }), 800);
      }
    } else {
      if (out) out.textContent = t("settings.parts.repairedNoRestart");
      if (btn) btn.disabled = false;
      await updatePartsCheck();
    }
  } catch (e) {
    showInlineError(out, t("settings.parts.failed", { message: updateText(e.message) }));
    if (btn) btn.disabled = false;
  }
}
if ($("update-repair")) $("update-repair").onclick = updateRepair;

// Integrity: the GUI form of `localm integrity`. Shows the last result of this
// server, lists each differing file, and offers Repair and Keep my changes.
export function renderIntegrity(state) {
  const status = $("integrity-status"), list = $("integrity-list");
  if (!status) return;
  const r = state && state.result;
  const item = (text) => {
    const li = document.createElement("li");
    li.textContent = text;
    return li;
  };
  const items = [];
  let differs = false;
  if (state && state.running) {
    status.textContent = t("settings.integrity.running");
  } else if (!r) {
    status.textContent = t(state && state.pending ? "settings.integrity.pending" : "settings.integrity.notChecked");
  } else if (!r.available) {
    status.textContent = t("settings.integrity.unavailable", { reason: updateText(r.reason) });
  } else {
    const rt = r.runtime || {};
    differs = r.count > 0;
    status.textContent = differs
      ? t("settings.integrity.differ", { count: r.count, version: r.version })
      : (r.kept || []).length
        ? t("settings.integrity.allMatchKept", { version: r.version, kept: r.kept.length })
        : t("settings.integrity.allMatch", { version: r.version });
    for (const path of r.differ || []) items.push(t("settings.integrity.itemDiffer", { path }));
    for (const path of r.missing || []) items.push(t("settings.integrity.itemMissing", { path }));
    for (const path of [...(rt.differ || []), ...(rt.missing || [])]) {
      items.push(t("settings.integrity.itemRuntime", { path }));
    }
    for (const path of [...(r.unreadable || []), ...(rt.unreadable || [])]) {
      items.push(t("settings.integrity.itemUnreadable", { path }));
    }
    for (const path of r.kept || []) items.push(t("settings.integrity.itemKept", { path }));
    if (rt.error) items.push(t("settings.integrity.runtimeListUnreadable", { reason: rt.error }));
    else if (rt.present && !rt.listed) items.push(t("settings.integrity.runtimeUnlisted"));
    if ((rt.differ || []).length || (rt.missing || []).length) items.push(t("settings.integrity.runtimeHint"));
  }
  if (list) list.replaceChildren(...items.map(item));
  const releaseFiles = r && r.available && ((r.differ || []).length + (r.missing || []).length) > 0;
  const rtFiles = r && r.available && r.runtime
    && ((r.runtime.differ || []).length + (r.runtime.missing || []).length) > 0;
  if ($("integrity-repair")) $("integrity-repair").hidden = !(releaseFiles || rtFiles);
  if ($("integrity-repair-stops")) $("integrity-repair-stops").hidden = !rtFiles;
  if ($("integrity-keep")) $("integrity-keep").hidden = !releaseFiles;
  return differs;
}

async function _integrityState() {
  const r = await fetch("/api/integrity", { headers: authHeaders() });
  const d = (await r.json().catch(() => null)) || {};
  if (!r.ok) throw new Error(d.detail || r.statusText);
  return d;
}

// Seconds between reads of the startup check's result while it has not run yet.
const INTEGRITY_POLL_MS = 15000;
const INTEGRITY_POLL_MAX = 40;
let _integrityPolling = false;

// Read the check's state for Settings, and once the startup check has a result that
// finds differing files, show the notice (when its setting is on) once per result.
export async function integrityCheckState(polls = 0) {
  if (!$("integrity-status")) return;
  let state;
  try {
    state = await _integrityState();
  } catch (e) {
    console.warn("could not read the integrity check:", e);
    return;
  }
  const differs = renderIntegrity(state);
  if ((state.pending || state.running) && polls < INTEGRITY_POLL_MAX) {
    if (polls === 0 && _integrityPolling) return;
    _integrityPolling = true;
    setTimeout(() => integrityCheckState(polls + 1), INTEGRITY_POLL_MS);
    return;
  }
  _integrityPolling = false;
  if (differs && state.notice) {
    const key = "localm.integrityNoticeShown";
    const seen = String(state.result.at);
    let shown = null;
    try { shown = sessionStorage.getItem(key); } catch { /* no storage: show it */ }
    if (shown !== seen) {
      toast(t("settings.integrity.notice", { count: state.result.count, version: state.result.version }));
      try { sessionStorage.setItem(key, seen); } catch { /* shown again next load */ }
    }
  }
}
window.__localmIntegrityCheck = integrityCheckState;

async function _integrityPost(path, body, out, busyText) {
  if (out) { out.hidden = false; out.textContent = busyText; }
  const r = await fetch(path, {
    method: "POST",
    headers: { ...authHeaders(), "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(d.detail || r.statusText);
  return d;
}

export async function integrityRun(full) {
  const out = $("integrity-action-status");
  const buttons = ["integrity-check", "integrity-full"].map((id) => $(id)).filter(Boolean);
  buttons.forEach((b) => (b.disabled = true));
  try {
    renderIntegrity({ running: true });
    const result = await _integrityPost("/api/integrity/check", { full }, null, "");
    renderIntegrity({ result });
    if (out) out.hidden = true;
  } catch (e) {
    showInlineError(out, t("settings.integrity.failed", { message: updateText(e.message) }));
  } finally {
    buttons.forEach((b) => (b.disabled = false));
  }
}
if ($("integrity-check")) $("integrity-check").onclick = () => integrityRun(false);
if ($("integrity-full")) $("integrity-full").onclick = () => integrityRun(true);

export async function integrityRepair() {
  const out = $("integrity-action-status"), btn = $("integrity-repair");
  if (btn) btn.disabled = true;
  try {
    const d = await _integrityPost("/api/integrity/repair", {}, out, t("settings.integrity.repairing"));
    const rt = d.runtime;
    const lines = [];
    if (!d.repaired) {
      if (!(rt && rt.needed)) throw new Error(d.error || t("settings.integrity.notRepairedAny"));
      lines.push(t("settings.integrity.failed", { message: updateText(d.error) || t("settings.integrity.notRepairedAny") }));
    } else if ((d.files || []).length || (d.failed || []).length || !(rt && rt.needed)) {
      lines.push(t("settings.integrity.repaired", { count: (d.files || []).length }));
    }
    for (const f of d.failed || []) lines.push(t("settings.integrity.notRepaired", { path: f.path, reason: updateText(f.reason) }));
    if (rt && rt.needed && rt.repaired) {
      lines.push(t("settings.integrity.runtimeRepaired",
        { backend: rt.backend || "", build: rt.build || "", count: (rt.files || []).length }));
      if (rt.note) lines.push(rt.note);
    } else if (rt && rt.needed) {
      lines.push(t("settings.integrity.runtimeNotRepaired", { error: rt.error || "", fix: pageText(rt.fix) }));
    }
    if (out) out.textContent = pageText(lines.join(" "));
    if (d.result) renderIntegrity({ result: d.result });
  } catch (e) {
    showInlineError(out, t("settings.integrity.failed", { message: updateText(e.message) }));
  } finally {
    if (btn) btn.disabled = false;
  }
}
if ($("integrity-repair")) $("integrity-repair").onclick = integrityRepair;

export async function integrityKeep() {
  const out = $("integrity-action-status"), btn = $("integrity-keep");
  if (btn) btn.disabled = true;
  try {
    const d = await _integrityPost("/api/integrity/keep", {}, out, t("settings.integrity.keeping"));
    if (out) out.textContent = t("settings.integrity.kept", { count: (d.kept || []).length });
    renderIntegrity({ result: d.result });
  } catch (e) {
    showInlineError(out, t("settings.integrity.failed", { message: updateText(e.message) }));
  } finally {
    if (btn) btn.disabled = false;
  }
}
if ($("integrity-keep")) $("integrity-keep").onclick = integrityKeep;

// The GUI form of `localm make-launcher --force`. Always passes force=true, so a
// launcher already on disk is rebuilt rather than returning an idempotent no-op.
// A single blocking POST: make_launcher() runs in seconds and reports a
// structured result rather than streaming progress, so there is no job.
export async function rebuildLauncher() {
  const out = $("rebuild-launcher-status"), btn = $("rebuild-launcher");
  setBusy(btn, true);
  if (out) { out.hidden = false; out.textContent = t("settings.launcher.rebuilding"); }
  try {
    const r = await fetch("/api/app/rebuild-launcher?force=true",
                          { method: "POST", headers: authHeaders() });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d.detail || r.statusText);
    // notes carries a human-readable surface even on a success (e.g. "could not
    // stamp the exe icon"), so it is shown either way.
    const notes = (d.notes || []).join(" ");
    if (out) {
      out.textContent = d.ok
        ? t("settings.launcher.rebuilt") +
          (d.path ? t("settings.launcher.pathSuffix", { path: d.path }) : "") +
          (notes ? t("settings.launcher.notesParenSuffix", { notes }) : ".")
        : t("settings.launcher.couldNotRebuild") +
          (notes ? t("settings.launcher.notesColonSuffix", { notes }) : ".");
    }
  } catch (e) {
    showInlineError(out, t("settings.launcher.failed", { message: e.message }));
  } finally {
    setBusy(btn, false);
  }
}
if ($("rebuild-launcher")) $("rebuild-launcher").onclick = rebuildLauncher;

// The inference runtime: the native llama.cpp binaries `localm setup-llama`
// provisions, separate from the "Updates" card above (the Python source tree).
// Check is read-only (GET /api/runtime/check); provisioning streams a job (POST
// /api/runtime/update). This block is the GUI's whole form of
// `localm setup-llama`: install a runtime, switch backend, or choose a build.

// The last SUCCESSFUL /api/runtime/check payload, or null when none has
// succeeded yet. Lets the button be re-labelled the instant the selection
// changes with no round trip, and tells "switch" apart from "install".
let runtimeCheckState = null;

// setup_llama.provision.BUILD_UNUSABLE_EXIT: the build does not work on this machine.
const RUNTIME_UNUSABLE = 79;

/** The raw GET /api/runtime/check call: no DOM, throws on a non-OK response.
 *  The one place that talks to the endpoint, used by the Settings runtime
 *  card below. */
export async function fetchRuntimeCheck() {
  const r = await fetch("/api/runtime/check", { headers: authHeaders() });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(d.detail || r.statusText);
  return d;
}

/** The raw POST /api/runtime/update call: no DOM, returns the new job's id.
 *  Shared the same way as fetchRuntimeCheck above. */
export async function postRuntimeUpdate(backend, tag, rollback) {
  const body = {};
  if (backend) body.backend = backend;
  if (rollback) body.rollback = true;
  else if (tag) body.tag = tag;
  const r = await fetch("/api/runtime/update", {
    method: "POST", headers: authHeaders(), body: JSON.stringify(body),
  });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(d.detail || r.statusText);
  return d.job_id;
}

/** What pressing the button will do, given the current selection and the last
 *  check. Pure, so the wording is testable without a DOM.
 *
 *  A null *state* means no check has succeeded, so "switch" versus "install" is
 *  not knowable and the label stays neutral. */
export function runtimeApplyLabel(wanted, tag, state) {
  const installed = state && state.installed ? state.backend : null;
  if (wanted === "auto") {
    return installed ? t("settings.runtime.labelReinstallAuto") : t("settings.runtime.labelInstallAuto");
  }
  if (wanted && installed && wanted !== installed) {
    return t("settings.runtime.labelSwitchTo", { backend: wanted });
  }
  if (wanted && installed) return t("settings.runtime.labelReinstall", { backend: wanted });
  if (wanted) return t("settings.runtime.labelInstall", { backend: wanted });
  if (tag) return t("settings.runtime.labelInstallBuild", { tag });
  return installed ? t("settings.runtime.labelUpdate") : t("settings.runtime.labelInstallRuntime");
}

/** Show or hide the action button, and label it for what it would do now.
 *  Called after every check and on every change to the two controls. */
export function syncRuntimeApply() {
  const btn = $("runtime-update-apply");
  if (!btn) return;
  const sel = $("runtime-backend"), tagEl = $("runtime-tag");
  const wanted = sel ? sel.value.trim() : "";
  const tag = tagEl ? tagEl.value.trim() : "";
  btn.textContent = runtimeApplyLabel(wanted, tag, runtimeCheckState);
  // An explicit choice is actionable whatever the check said, including when
  // the check failed outright.
  if (wanted || tag) { btn.hidden = false; return; }
  if (!runtimeCheckState) { btn.hidden = true; return; }
  if (!runtimeCheckState.installed) { btn.hidden = false; return; }
  btn.hidden = !runtimeCheckState.newer;
}

/** The runtime-card line for a /api/runtime/check payload whose recorded
 *  choice is not the installed backend, or null when they agree. Pure. */
export function runtimeChoiceText(d) {
  if (!d || !d.installed || !d.requested || d.requested === d.backend) return null;
  return d.requested_reason
    ? t("settings.runtime.choiceNotInUse",
        { requested: d.requested, installed: d.backend, reason: d.requested_reason })
    : t("settings.runtime.choiceNotInUseNoReason",
        { requested: d.requested, installed: d.backend });
}

/** Show or hide the "your choice is not in use" row and its Retry / Keep
 *  buttons, from the last check. */
export function syncRuntimeChoice() {
  const box = $("runtime-choice");
  if (!box) return;
  const d = runtimeCheckState;
  const text = runtimeChoiceText(d);
  box.hidden = !text;
  if (!text) return;
  const textEl = $("runtime-choice-text");
  if (textEl) textEl.textContent = text;
  const retry = $("runtime-choice-retry"), keep = $("runtime-choice-keep");
  if (retry) {
    retry.textContent = t("settings.runtime.choiceRetry", { requested: d.requested });
    retry.onclick = () => runtimeProvision(d.requested, "");
  }
  if (keep) {
    keep.textContent = t("settings.runtime.choiceKeep", { installed: d.backend });
    keep.onclick = () => runtimeKeepInstalled(d.backend);
  }
}

/** POST /api/runtime/keep: keep the installed backend and forget the recorded
 *  choice, then re-check. */
export async function runtimeKeepInstalled(installed) {
  const out = $("runtime-update-status");
  try {
    const r = await fetch("/api/runtime/keep", { method: "POST", headers: authHeaders() });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d.detail || r.statusText);
    if (out) { out.hidden = false; out.textContent = t("settings.runtime.choiceKept", { installed }); }
  } catch (e) {
    if (out) {
      out.hidden = false;
      showInlineError(out, t("settings.runtime.choiceKeepFailed", { installed, message: e.message }));
    }
    return;
  }
  runtimeUpdateCheck();
  refreshBackendInfo();
}

// The last /api/backend payload, null until one arrived.
let backendInfo = null;

/** The judged row (`builds` of an /api/backend payload) of backend *key*, or
 *  null when the payload has none. Pure. */
export function runtimeBuild(data, key) {
  return ((data && data.builds) || []).find((b) => b.key === key) || null;
}

/** Whether *build* is the sycl build installed on Intel graphics older than the
 *  ones it is made for: it counts as one that runs here. */
function keepsOlderSycl(data, build) {
  return build.reason === "intel-older" && build.key === data.installed;
}

/** The sentence saying what *build* (a `builds` row of *data*) is for on this
 *  machine, in the page's language. */
export function runtimeBuildText(data, build) {
  const best = data.builds.find((b) => b.verdict === "best");
  const card = build.card || (build.maker
    ? t("settings.runtime.unnamedCard", { maker: build.maker }) : t("settings.runtime.noCardName"));
  const reason = keepsOlderSycl(data, build) ? "intel-older-installed" : build.reason;
  const text = t(`settings.runtime.reason.${reason}`, { card, first: best ? best.key : "", needs: build.needs });
  return build.found ? text + t("settings.runtime.foundSuffix", { found: build.found }) : text;
}

/** Word and group the Backend select for this machine from an /api/backend
 *  payload: the card above it, the builds that run here, then the ones for other
 *  hardware, in the payload's order; without headings when the card could not be
 *  read. The selection stays. A payload without `builds` changes nothing. */
export function syncRuntimeBuilds(data) {
  const sel = $("runtime-backend"), cardEl = $("runtime-card");
  if (!sel || !data || !(data.builds || []).length) return;
  const unread = data.gpu_state === "unknown";
  const cards = [...(data.cards || []), ...(data.unnamed_cards || [])
    .map((maker) => t("settings.runtime.unnamedCard", { maker }))];
  if (cardEl) {
    cardEl.hidden = !unread && !cards.length;
    cardEl.textContent = unread ? t("settings.runtime.cardUnread")
      : t(cards.length > 1 ? "settings.runtime.cards" : "settings.runtime.card",
        { card: cards.join(", ") });
  }
  const chosen = sel.value;
  const options = new Map([...sel.options].map((o) => [o.value, o]));
  const groups = { runs: document.createElement("optgroup"), other: document.createElement("optgroup") };
  groups.runs.label = t("settings.runtime.groupRuns");
  groups.other.label = t("settings.runtime.groupOther");
  for (const build of data.builds) {
    const opt = options.get(build.key);
    if (!opt) continue;
    const installed = build.key === data.installed, marks = [];
    if (build.key === data.requested && !installed) marks.push(t("settings.runtime.markChosen"));
    if (installed) marks.push(t("settings.runtime.markInstalled"));
    if (build.verdict === "best" && !unread) marks.push(t("settings.runtime.markRecommended"));
    opt.textContent = `${build.key} - ${runtimeBuildText(data, build)}`
      + (marks.length ? ` (${marks.join(", ")})` : "");
    const other = build.verdict === "other" && !keepsOlderSycl(data, build);
    (other ? groups.other : unread ? sel : groups.runs).append(opt);
  }
  sel.querySelectorAll("optgroup").forEach((g) => g.replaceWith(...g.children));
  for (const g of [groups.runs, groups.other]) if (g.children.length) sel.append(g);
  sel.value = chosen;
}
/** Word the Backend select again, then the button for what is picked in it. */
function syncRuntimeCard() {
  syncRuntimeBuilds(backendInfo);
  syncRuntimeApply();
}
window.addEventListener("localm:backend-info", (e) => {
  backendInfo = e.detail;
  syncRuntimeCard();
});
document.addEventListener("localm:language", syncRuntimeCard);

/** Run *proceed* after confirming a build made for other hardware than this
 *  machine's, or straight away when /api/backend judges it otherwise (or cannot
 *  be read). */
async function confirmBackendHardware(wanted, proceed) {
  let data = null;
  try {
    const r = await fetch("/api/backend", { headers: authHeaders() });
    if (r.ok) data = await r.json();
  } catch { /* unreadable: treated as unknown hardware */ }
  const build = runtimeBuild(data, wanted);
  if (!build || build.verdict !== "other" || keepsOlderSycl(data, build)) { proceed(); return; }
  confirmDanger(
    t("settings.runtime.mismatchTitle", { wanted }),
    t("settings.runtime.mismatchBody", { wanted, why: runtimeBuildText(data, build) }),
    t("settings.runtime.mismatchConfirm", { wanted }), proceed);
}

/** Offer in the Backend select only the backends a check lists as installable
 *  here (its `backends`), plus the "keep the installed backend" option. A
 *  selected backend that is not offered goes back to that option. A check
 *  without a `backends` list offers every backend. */
export function syncRuntimeBackendOptions(backends) {
  const sel = $("runtime-backend");
  if (!sel) return;
  const offered = Array.isArray(backends) ? new Set(backends) : null;
  for (const opt of sel.options) {
    const off = !!(opt.value && offered && !offered.has(opt.value));
    opt.hidden = off;
    opt.disabled = off;
  }
  if (sel.selectedOptions[0] && sel.selectedOptions[0].disabled) sel.value = "";
}

export async function runtimeUpdateCheck() {
  const out = $("runtime-update-status"), checkBtn = $("runtime-update-check");
  if (out) { out.hidden = false; out.textContent = t("settings.runtime.checking"); }
  setBusy(checkBtn, true);
  try {
    const d = await fetchRuntimeCheck();
    runtimeCheckState = d;
    syncRuntimeBackendOptions(d.backends);
    if (d.job && !runtimeJobFollowed) followRuntimeJob(d.job);
    if (out) {
      if (!d.installed) {
        out.textContent = t("settings.runtime.notInstalled");
      } else {
        const current = d.current || t("settings.runtime.unrecordedBuild");
        const pinnedSuffix = d.pinned ? t("settings.runtime.pinnedSuffix", { pinned: d.pinned }) : "";
        const override = backendOverrideNote(d.in_use, d.in_use_source, d.backend);
        out.textContent = (d.newer
          ? t("settings.runtime.availableBuild", { backend: d.backend, target: d.target, current })
          : t("settings.runtime.upToDate", { backend: d.backend, current })) + pinnedSuffix
          + (override ? " " + override : "");
      }
    }
  } catch (e) {
    runtimeCheckState = null;
    if (out) out.hidden = false;
    showInlineError(out, t("settings.runtime.checkFailed", { message: e.message }));
  } finally {
    setBusy(checkBtn, false);
  }
  syncRuntimeApply();
  syncRuntimeRollback();
  syncRuntimeChoice();
}

/** Show or hide the Roll back button, from the last check's "previous" field. */
export function syncRuntimeRollback() {
  const btn = $("runtime-rollback"), out = $("runtime-rollback-status");
  const prev = runtimeCheckState && runtimeCheckState.installed
    ? runtimeCheckState.previous : null;
  if (btn) btn.hidden = !prev;
  if (out) {
    out.hidden = !prev;
    if (prev) out.textContent = t("settings.runtime.previousBuild", { previous: prev });
  }
}

/** POST the provision and stream its job. *backend* and *tag* are sent only when
 *  non-empty, so an untouched card re-provisions whatever is installed.
 *  *rollback* sends {rollback: true} instead of a tag, for the Roll back
 *  button. */
export async function runtimeProvision(backend, tag, rollback) {
  const out = $("runtime-update-status"), btn = $("runtime-update-apply");
  const rbBtn = $("runtime-rollback");
  const log = $("runtime-update-log");
  setBusy(btn, true);
  setBusy(rbBtn, true);
  if (out) {
    out.hidden = false;
    out.textContent = rollback
      ? t("settings.runtime.rollingBack") : t("settings.runtime.provisioning");
  }
  if (log) { log.style.display = ""; log.textContent = ""; }
  let jobId;
  try {
    jobId = await postRuntimeUpdate(backend, tag, rollback);
  } catch (e) {
    if (out) {
      out.textContent = rollback
        ? t("settings.runtime.rollbackFailed", { message: e.message })
        : t("settings.runtime.updateFailed", { message: e.message });
    }
    setBusy(btn, false);
    setBusy(rbBtn, false);
    if (log) log.style.display = "none";
    return;
  }
  await followRuntimeJob(jobId, rollback);
}

/** The one button beside the runtime job's line: *label* and what it does, or hidden. */
function runtimeAction(label, run) {
  const btn = $("runtime-update-action");
  if (!btn) return;
  btn.hidden = !label;
  btn.textContent = label || "";
  btn.onclick = run || null;
  setBusy(btn, false);
}

async function runtimeFinishNow() {
  setBusy($("runtime-update-action"), true);
  await fetch("/api/runtime/finish", { method: "POST", headers: authHeaders() }).catch(() => {});
}

/** The line for a `runtime` event of the job. Pure. */
export function runtimeJobText(ev) {
  if (ev.state === "waiting") {
    return t("settings.runtime.waiting", { models: (ev.models || []).join(", "),
      time: new Date(ev.until * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) });
  }
  if (ev.state === "loading") return t("settings.runtime.loadingAgain", { model: ev.model });
  if (ev.state === "not_loaded") return t("settings.runtime.notLoaded", { model: ev.model, error: ev.error });
  return t("settings.runtime.replacing");
}

let runtimeJobFollowed = null;

/** Show the runtime job *jobId* until it ends: its log, what it waits for and how it ended. */
async function followRuntimeJob(jobId, rollback) {
  const out = $("runtime-update-status"), btn = $("runtime-update-apply");
  const rbBtn = $("runtime-rollback");
  const log = $("runtime-update-log");
  const before = runtimeCheckState;
  runtimeJobFollowed = jobId;
  setBusy(btn, true);
  setBusy(rbBtn, true);
  if (log) { log.style.display = ""; log.textContent = ""; }
  const tail = [];
  let notLoaded = null;
  const end = await streamJob(jobId, (line, raw) => {
    if (log) { log.textContent += line + "\n"; log.scrollTop = log.scrollHeight; }
    // A short tail, not just the last line: setup-llama's failure messages wrap
    // across several printed lines.
    keepReason(tail, raw);
  }, null, null, (ev) => {
    if (ev.type !== "runtime") return;
    if (ev.state === "not_loaded") notLoaded = runtimeJobText(ev);
    if (out) { out.hidden = false; out.textContent = runtimeJobText(ev); }
    runtimeAction(ev.state === "waiting" ? t("settings.runtime.finishNow") : "", runtimeFinishNow);
  });
  runtimeJobFollowed = null;
  runtimeAction("");
  const ok = !!(end && end.status === "done");
  if (out) {
    out.textContent = ok
      ? (rollback ? t("settings.runtime.rolledBack") : t("settings.runtime.provisioned"))
      : (failureText(tail) || t("settings.runtime.didNotFinish"));
  }
  setBusy(btn, false);
  setBusy(rbBtn, false);
  if (ok) {
    // The request has been carried out, so clear the selection.
    if ($("runtime-backend")) $("runtime-backend").value = "";
    if ($("runtime-tag")) $("runtime-tag").value = "";
    await runtimeUpdateCheck();   // re-checks; settles the update, rollback and choice rows
    const choice = runtimeChoiceText(runtimeCheckState);
    if (out) {
      // A choice that was not used replaces the line; otherwise the outcome
      // stays first and the re-check's line follows it.
      const done = rollback ? t("settings.runtime.rolledBack") : t("settings.runtime.provisioned");
      out.textContent = notLoaded || choice || `${done} ${out.textContent}`;
    }
    const now = runtimeCheckState;
    if (notLoaded && before && before.installed && now && now.backend !== before.backend) {
      runtimeAction(t("settings.runtime.backTo", { backend: before.backend }),
                    () => runtimeProvision(before.backend, ""));
    }
    refreshBackendInfo();
  } else {
    syncRuntimeApply();     // failed: keep the retry affordance, correctly labelled
    syncRuntimeRollback();
    const wanted = $("runtime-backend") ? $("runtime-backend").value.trim() : "";
    if (end && end.returncode === RUNTIME_UNUSABLE && wanted && wanted !== "vulkan"
        && before && before.backend !== "vulkan") {
      runtimeAction(t("settings.runtime.labelInstall", { backend: "vulkan" }),
                    () => runtimeProvision("vulkan", ""));
    }
  }
}

export function runtimeUpdateApply() {
  const sel = $("runtime-backend"), tagEl = $("runtime-tag");
  const wanted = sel ? sel.value.trim() : "";
  const tag = tagEl ? tagEl.value.trim() : "";
  const installed = runtimeCheckState && runtimeCheckState.installed
    ? runtimeCheckState.backend : null;
  // Only replacing a working runtime with a DIFFERENT backend confirms first; a
  // first install and a same-backend re-provision go straight through. "auto"
  // counts as different: it resolves from hardware detection and can land on
  // another backend.
  const go = () => confirmBackendHardware(wanted, () => runtimeProvision(wanted, tag));
  if (installed && wanted && wanted !== installed) {
    const target = wanted === "auto"
      ? t("settings.runtime.switchTargetAuto")
      : t("settings.runtime.switchTargetNamed", { wanted });
    confirmDanger(
      t("settings.runtime.switchTitle"),
      t("settings.runtime.switchBody", { installed, target }),
      t("settings.runtime.switchConfirm"), go);
    return;
  }
  go();
}
/** Roll back the INSTALLED backend to its previous recorded build. Always
 *  confirms first. */
export function runtimeRollbackApply() {
  const state = runtimeCheckState;
  if (!state || !state.installed || !state.previous) return;
  confirmDanger(
    t("settings.runtime.rollbackTitle"),
    t("settings.runtime.rollbackBody", { backend: state.backend, previous: state.previous }),
    t("settings.runtime.rollbackConfirm"), () => runtimeProvision("", "", true));
}
if ($("runtime-update-check")) $("runtime-update-check").onclick = runtimeUpdateCheck;
if ($("runtime-update-apply")) $("runtime-update-apply").onclick = runtimeUpdateApply;
if ($("runtime-rollback")) $("runtime-rollback").onclick = runtimeRollbackApply;
// Re-label the moment the selection changes.
if ($("runtime-backend")) $("runtime-backend").onchange = syncRuntimeApply;
if ($("runtime-tag")) $("runtime-tag").oninput = syncRuntimeApply;

// Changelog: the RELEASED history, newest first, in the shared modal. The
// endpoint strips the in-progress [Unreleased] section before serving. Fetched
// from /api/changelog and rendered via renderMarkdown - the same
// DOMPurify(marked) path chat uses. A missing or failed fetch is shown in the
// modal, never left blank.
export async function showChangelog() {
  openModal(t("settings.changelog.title"), (body) => {
    const md = el("div", "changelog-md");
    md.textContent = t("settings.changelog.loading");
    body.appendChild(md);
    fetch("/api/changelog", { headers: authHeaders() })
      .then(async (r) => {
        const d = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(d.detail || r.statusText);
        if (!d.available) { md.textContent = t("settings.changelog.none"); return; }
        md.textContent = "";
        renderMarkdown(md, d.markdown || "", { document: true });
      })
      .catch((e) => { showInlineError(md, t("settings.changelog.failed", { message: e.message })); });
  });
}
if ($("changelog-show")) $("changelog-show").onclick = showChangelog;

// Issues: the reports this install filed, each looked up by number
// (textContent only - never raw innerHTML for proxy data).
export async function issuesRefresh() {
  const out = $("issues-list");
  if (out) out.textContent = t("settings.issues.loading");
  try {
    const r = await fetch("/api/issues", { headers: authHeaders() });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d.detail || r.statusText);
    if (!out) return;
    if (d.error) { showInlineError(out, t("settings.issues.loadError", { error: d.error })); return; }
    const list = d.issues || [];
    const allLink = () => {
      const a = document.createElement("a");
      a.href = d.issues_url || "https://github.com/Matlan1/localm/issues";
      a.target = "_blank"; a.rel = "noopener";
      a.textContent = t("settings.issues.allLink");
      return a;
    };
    // Reached only on a SUCCESSFUL fetch of an empty list; the error paths above
    // and below say "could not load" instead.
    if (!list.length) {
      out.replaceChildren(emptyState("book", t("settings.issues.emptyTitle"),
        t("settings.issues.emptyBody")), allLink());
      return;
    }
    out.textContent = "";
    for (const it of list) {
      const row = document.createElement("div");
      const head = "#" + it.number + " ";
      const title = it.title || "";
      if (it.error) {
        row.textContent = head + title + "  " + t("settings.issues.rowError", { error: it.error });
      } else {
        const closed = it.state === "closed" && it.closed_at
          ? " " + String(it.closed_at).slice(0, 10) : "";
        row.textContent = head + (it.state || "?") + closed + "  " + title;
      }
      if (it.html_url) {
        const a = document.createElement("a");
        a.href = it.html_url; a.target = "_blank"; a.rel = "noopener";
        a.textContent = t("settings.issues.openSuffix");
        row.appendChild(a);
      }
      out.appendChild(row);
    }
    if (d.persisted === false) {
      const note = document.createElement("div");
      note.textContent = t("settings.issues.sessionOnly");
      out.appendChild(note);
    }
    out.appendChild(allLink());
  } catch (e) { showInlineError(out, t("settings.issues.loadFailed", { message: e.message })); }
}
if ($("issues-refresh")) $("issues-refresh").onclick = issuesRefresh;

// Settings > Feedback and Suggestion: one text box each. "Send to maintainer"
// saves the text (with the localm version, nothing else) and shows it in an
// editable box; nothing is sent until "Send" is pressed, and what is sent is a
// saved text, named by its file and digest. An edited text is saved first and
// sent only when the saved text is what was edited; otherwise the saved text is
// shown for review again. Without an upload endpoint the cards only save.
const _feedbackCards = [];

/** Offer sending (true) or only saving (false) on the Feedback and Suggestion cards. */
export function setFeedbackUpload(available) {
  for (const card of _feedbackCards) card.setUpload(available);
}
window.setFeedbackUpload = setFeedbackUpload;

function initFeedbackCard(kind) {
  const at = (part) => $(`${kind}-${part}`);
  const text = at("text"), result = at("result"), save = at("save"), upload = at("upload");
  if (!text) return;
  const files = createAttachmentArea(kind, `sec-${kind}`);
  files.init();
  // The saved text on review ({ filename, sha256, where, shown }) and whether
  // sending is offered. ``shown`` is the text the review box was filled with.
  let reviewed = null;
  let canUpload = false;
  const buttons = ["save", "upload", "confirm", "cancel", "send-anyway"].map(at);
  let working = false;
  const busy = (on) => {
    working = on;
    for (const b of buttons) b.disabled = on;
    text.readOnly = on || !!reviewed;
    at("preview").readOnly = on;
    if (at("attach-pick")) at("attach-pick").disabled = on || !!reviewed;
  };
  const say = (message) => { result.hidden = false; result.textContent = message; };
  const layout = () => {
    at("review").hidden = !reviewed;
    save.hidden = canUpload || !!reviewed;
    upload.hidden = !canUpload || !!reviewed;
    text.readOnly = working || !!reviewed;
    if (at("attach-pick")) at("attach-pick").disabled = working || !!reviewed;
  };
  const close = () => {
    reviewed = null;
    files.showReview(null);
    at("preview").value = "";
    at("anyway").hidden = true;
    layout();
  };

  const submit = async (review) => {
    const body = text.value.trim();
    if (reviewed) return;
    if (!body) { toast(t("settings.feedback.empty"), true); return; }
    const blocked = files.blocked();
    if (blocked) { toast(blocked, true); files.offerLeaveOut(() => submit(review)); return; }
    busy(true);
    try {
      const r = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...authHeaders() },
        body: JSON.stringify({ kind, text: body, attachment_ids: files.ids() }),
      });
      const data = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(data.detail || r.statusText);
      const where = data.path || data.filename || t("settings.bug.unnamedReport");
      const sentFiles = files.files();
      const filesNote = data.files_folder
        ? " " + t("settings.bug.filesFolder", { folder: data.files_folder }) : "";
      files.clear();
      if (review && data.report_markdown && data.report_sha256 && data.filename) {
        reviewed = { filename: data.filename, sha256: data.report_sha256, where,
          shown: data.report_markdown };
        at("preview").value = data.report_markdown;
        files.showReview(sentFiles);
        say(t("settings.feedback.reviewPrompt", { where }) + filesNote);
      } else if (review) {
        result.hidden = false;
        showInlineError(result, t("settings.bug.reviewUnavailable", { where }));
      } else {
        say(t("settings.bug.saved", { where }) + (data.maintainer
          ? t("settings.bug.maintainerSuffix", { maintainer: data.maintainer }) : "") + filesNote);
        text.value = "";
      }
    } catch (e) {
      toast(t("settings.feedback.failed", { message: e.message }), true);
    } finally {
      busy(false);
      layout();
    }
  };

  // Save the edited review text; ``reviewed`` and the box then hold the saved
  // text. Returns true when the saved text is what was edited, false when it must
  // be reviewed again. Throws when the save failed.
  // The draft on review is replaced: the server deletes it once the edit is saved.
  const saveEdit = async (edited) => {
    const earlier = reviewed;
    const r = await fetch("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify({ kind, text: edited, edited: true,
        replaces: { filename: earlier.filename, sha256: earlier.sha256 } }),
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || r.statusText);
    if (data.replaced === false) {
      toast(t("settings.feedback.earlierKept", { where: earlier.where,
        message: data.replace_error || "" }), true);
    }
    if (!data.report_markdown || !data.report_sha256 || !data.filename) {
      throw new Error(t("settings.bug.reviewUnavailable", {
        where: data.path || data.filename || t("settings.bug.unnamedReport") }));
    }
    const where = data.path || data.filename;
    reviewed = { filename: data.filename, sha256: data.report_sha256, where,
      shown: data.report_markdown };
    at("preview").value = data.report_markdown;
    files.refreshReview(data.report_markdown);
    if (data.text_changed !== false) {
      say(t("settings.feedback.editChanged", { where }));
      return false;
    }
    return true;
  };

  const send = async (anyway) => {
    let rep = reviewed;
    if (!rep) return;
    busy(true);
    at("anyway").hidden = true;
    result.textContent = "";
    try {
      const edited = at("preview").value;
      if (edited !== rep.shown) {
        if (!edited.trim()) { toast(t("settings.feedback.empty"), true); return; }
        if (!(await saveEdit(edited))) return;
        rep = reviewed;
      }
      const payload = { filename: rep.filename, sha256: rep.sha256 };
      if (anyway) payload.send_anyway = true;
      const r = await fetch("/api/bug-report/send", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...authHeaders() },
        body: JSON.stringify(payload),
      });
      const data = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(data.detail || r.statusText);
      if (data.uploaded) {
        close();
        text.value = "";
        say(t("settings.bug.sent")
          + (data.issue_url ? t("settings.bug.trackingIssue", { url: data.issue_url }) : ""));
        toast(t("settings.feedback.sentToast"));
        return;
      }
      if (data.rate_limited) {
        say(t("settings.feedback.savedRateLimited", { where: rep.where }));
        return;
      }
      at("anyway").hidden = !(data.upload_stage === "network_off" && data.can_send_anyway === true);
      result.hidden = false;
      showInlineError(result, t("settings.feedback.couldNotSend", {
        message: data.upload_message || data.upload_error, where: rep.where,
        maintainer: data.maintainer || t("settings.bug.defaultMaintainer") }));
    } catch (e) {
      toast(t("settings.bug.couldNotSendToast", { message: e.message }), true);
    } finally {
      busy(false);
    }
  };

  save.onclick = () => submit(false);
  upload.onclick = () => submit(true);
  at("confirm").onclick = () => send(false);
  at("send-anyway").onclick = () => send(true);
  at("cancel").onclick = () => {
    const where = reviewed && reviewed.where;
    close();
    if (where) say(t("settings.feedback.notSent", { where }));
  };
  _feedbackCards.push({ setUpload: (available) => { canUpload = available; layout(); } });
  if (window.__localmFeedbackUpload) _feedbackCards.at(-1).setUpload(true);
}
initFeedbackCard("feedback");
initFeedbackCard("suggestion");

if ($("feedback-link")) $("feedback-link").onclick = () => {
  if (typeof window.showView === "function") window.showView("settings");
  if (typeof window.gotoSettingsSection === "function") window.gotoSettingsSection("sec-bugreport");
};

// Export all logs of this instance to a folder the user picks with the shared
// directory-picker modal, then POST the chosen path to /api/logs/export.
if ($("logs-export")) {
  $("logs-export").onclick = async () => {
    const dest = await pickDirectory(t("settings.logs.pickTitle"));
    if (!dest) return;                       // dismissed
    const btn = $("logs-export");
    setBusy(btn, true);
    try {
      const r = await fetch("/api/logs/export", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...authHeaders() },
        body: JSON.stringify({ dest }),
      });
      const data = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(data.detail || r.statusText);
      const out = $("logs-result");
      if (out) {
        out.hidden = false;
        out.textContent = data.copied
          ? tn("settings.logs.exported", data.copied, { dest: data.dest })
          : t("settings.logs.none");
        // A partial export names which files failed.
        if (data.warning) out.textContent += `  (${pageText(data.warning)})`;
      }
      if (data.copied) toast(tn("settings.logs.exportedToast", data.copied), !!data.warning);
    } catch (e) {
      toast(t("settings.logs.failed", { message: e.message }), true);
    } finally {
      setBusy(btn, false);
    }
  };
}

// Upload files from this device or a phone into <home>/uploads/, where models
// and tools can read them. The POST is multipart: the JSON Content-Type is
// stripped so the browser sets multipart/form-data with its own boundary, while
// the auth + CSRF headers stay. CONFIG_WRITE-gated server-side. The list is
// built with textContent, never innerHTML.
export async function refreshUploadsList() {
  const list = $("upload-list");
  if (!list) return;
  try {
    const r = await fetch("/api/uploads", { headers: authHeaders() });
    if (!r.ok) { list.replaceChildren(); return; }   // e.g. a read-only key: hide
    const data = await r.json().catch(() => ({ items: [] }));
    list.replaceChildren();
    // The empty state for a readable but empty list, distinct from the
    // read-only-key early return above, which leaves the list blank.
    if (!(data.items || []).length) {
      list.appendChild(emptyState("attach", t("settings.uploads.emptyTitle"),
        t("settings.uploads.emptyBody")));
      return;
    }
    for (const it of (data.items || [])) {
      const li = document.createElement("li");
      const span = document.createElement("span");
      span.className = "upload-name";
      span.textContent = `${it.name}  ·  ${fmtBytes(it.bytes)}`;
      const del = document.createElement("button");
      del.className = "btn-secondary upload-del";
      del.textContent = t("settings.uploads.remove");
      del.onclick = () => confirmDanger(t("settings.uploads.removeTitle", { name: it.name }),
        t("settings.uploads.removeBody"), t("settings.uploads.remove"), () => deleteUpload(it.name));
      li.appendChild(span);
      li.appendChild(del);
      list.appendChild(li);
    }
  } catch { /* leave the list as-is on a transient error */ }
}
window.refreshUploadsList = refreshUploadsList;

export async function deleteUpload(name) {
  try {
    const r = await fetch("/api/uploads/" + encodeURIComponent(name),
      { method: "DELETE", headers: authHeaders() });
    if (!r.ok) {
      const d = await r.json().catch(() => ({}));
      throw new Error(d.detail || r.statusText);
    }
    toast(t("settings.uploads.removedToast", { name }));
    refreshUploadsList();
  } catch (e) {
    toast(t("settings.uploads.removeFailed", { message: e.message }), true);
  }
}
window.deleteUpload = deleteUpload;

if ($("upload-choose")) {
  $("upload-choose").onclick = () => $("upload-input").click();
}
if ($("upload-input")) {
  $("upload-input").onchange = () => {
    const files = Array.from($("upload-input").files || []);
    const label = $("upload-selected");
    if (label) {
      label.textContent = files.length
        ? tn("settings.uploads.selectedLabel", files.length,
          { names: files.map((f) => f.name).join(", ") })
        : "";
    }
  };
}

if ($("upload-send")) {
  $("upload-send").onclick = async () => {
    const input = $("upload-input");
    const files = input && input.files ? Array.from(input.files) : [];
    if (!files.length) { toast(t("settings.uploads.chooseFirst"), true); return; }
    const fd = new FormData();
    for (const f of files) fd.append("file", f, f.name);
    const headers = authHeaders();
    delete headers["Content-Type"];   // let the browser set the multipart boundary
    const btn = $("upload-send");
    setBusy(btn, true);
    try {
      const r = await fetch("/api/upload", { method: "POST", headers, body: fd });
      const data = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(data.detail || r.statusText);
      const n = (data.uploaded || []).length;
      const out = $("upload-result");
      if (out) {
        out.hidden = false;
        out.textContent = tn("settings.uploads.uploadedResult", n,
          { dir: data.dir || t("settings.uploads.unnamedDir") });
      }
      input.value = "";
      const label = $("upload-selected");
      if (label) label.textContent = "";
      toast(tn("settings.uploads.uploadedToast", n));
      if (n < files.length) toast(tn("settings.uploads.skippedToast", files.length - n), true);
      refreshUploadsList();
    } catch (e) {
      toast(t("settings.uploads.uploadFailed", { message: e.message }), true);
    } finally {
      setBusy(btn, false);
    }
  };
}

// The download in flight (null when none): its job id, the request that
// started it, and what the user asked to do to it. "pause" keeps the
// partially downloaded data so Resume continues from it; "cancel" deletes it.
let activePull = null;

// True for a spec that names a path on this machine (the server registers it in
// place rather than downloading it).
function specIsHostPath(spec) {
  const s = String(spec || "").trim();
  return /^([A-Za-z]:|[\\/]|~)/.test(s) || s.split(/[\\/]/).includes("..");
}
// The pull whose start request is still on its way (null when none). Pause or
// Cancel clicked in that window is recorded here and applied to the job as soon
// as its id is known.
let startingPull = null;
// The request of the last pull that was paused, so Resume can send it again.
let pausedPull = null;

function setPullButtons(state) {
  $("pull-pause").hidden = state !== "running";
  $("pull-resume").hidden = state !== "paused";
  $("pull-cancel").hidden = state === "idle";
}

async function discardPartialPull(payload) {
  if (payload.fromInterrupted) {
    const view = await findInterrupted(payload.spec, payload.name);
    if (!view) return { ok: true, removed: 0, kept: null };
    const res = await deleteInterrupted(view.id);
    return { ...res, kept: null };
  }
  try {
    const r = await fetch("/api/models/pull/discard", {
      method: "POST", headers: authHeaders(),
      body: JSON.stringify({ spec: payload.spec, name: payload.name || null }),
    });
    if (!r.ok) {
      const data = await r.json().catch(() => ({}));
      throw new Error(data.detail || r.statusText);
    }
    const data = await r.json().catch(() => ({}));
    return { ok: true, removed: Number(data.removed_bytes) || 0, kept: data.kept || null };
  } catch (e) {
    toast(t("models.pull.discardFailed", { message: e.message }), true);
    return { ok: false, removed: 0, kept: null };
  }
}

// The status line after a cancel, from what the discard actually removed.
function cancelledStatusText(discard) {
  if (!discard.ok) return t("models.pull.cancelledNotDeletedStatus");
  if (discard.kept) {
    return t(discard.removed > 0 ? "models.pull.cancelledKeptTempStatus"
                                 : "models.pull.cancelledKeptStatus");
  }
  return t(discard.removed > 0 ? "models.pull.cancelledStatus"
                               : "models.pull.cancelledNothingStatus");
}

async function postPull(payload) {
  const r = await fetch("/api/models/pull", {
    method: "POST", headers: authHeaders(),
    body: JSON.stringify(payload),
  });
  const data = await r.json().catch(() => null);
  if (!r.ok) throw new Error((data && data.detail) || `HTTP ${r.status} ${r.statusText}`.trim());
  if (!data) throw new Error(t("models.pull.badReply"));
  return data;
}

// Runs a pull and shows its progress. *start* posts the request and resolves to
// {job_id}, or to null when nothing was started; it defaults to POST
// /api/models/pull with *payload*.
async function runPull(payload, start = () => postPull(payload)) {
  const sha256Input = $("pull-sha256");
  const storeInput = $("pull-store");
  pausedPull = null;
  $("pull-start").disabled = true;
  const log = $("pull-log");
  log.style.display = "block";
  log.textContent = "";
  const prog = $("pull-progress");
  const bar = $("pull-bar");
  const pct = $("pull-pct");
  // A live (indeterminate) bar from the start, so a job that fails before
  // emitting any progress still shows as running.
  prog.style.display = "block";
  bar.classList.remove("failed");
  bar.classList.add("indeterminate");
  bar.style.width = "35%";
  pct.textContent = t("models.pull.starting");
  if ($("pull-file")) { $("pull-file").hidden = true; $("pull-file").textContent = ""; }
  setPullButtons("running");
  startingPull = { intent: null };
  const samples = [];   // rolling {t, downloaded} window, used when the server sends no rate
  let last = { downloaded: 0, total: 0, pct: null };
  try {
    const data = await start();
    const early = startingPull ? startingPull.intent : null;
    startingPull = null;
    if (!data) {
      prog.style.display = "none";
      log.style.display = "none";
      setPullButtons("idle");
      return;
    }
    const mine = { id: data.job_id, payload, intent: early };
    activePull = mine;
    if (early) cancelJob(data.job_id);
    const end = await streamJob(data.job_id, (line) => {
      log.textContent += line + "\n";
      log.scrollTop = log.scrollHeight;
    }, (ev) => {
      // For a multi-file (split GGUF) download, show which file is in flight.
      const fileLine = $("pull-file");
      if (fileLine) {
        if (ev.count > 1) {
          fileLine.hidden = false;
          fileLine.textContent = ev.name
            ? t("models.pull.fileOf", { index: ev.index, count: ev.count, name: ev.name })
            : t("models.pull.fileOfBare", { index: ev.index, count: ev.count });
        } else {
          fileLine.hidden = true;
        }
      }
      if (ev.phase === "import") {
        let line = ev.detail || t("models.pull.starting");
        if (ev.pct != null && ev.total) {
          bar.classList.remove("indeterminate");
          bar.style.width = ev.pct + "%";
          line += `  ·  ${ev.pct.toFixed(0)}%  ·  ${fmtBytes(ev.downloaded)} / ${fmtBytes(ev.total)}`;
          if (ev.rate) line += `  ·  ${fmtBytes(ev.rate)}/s`;
        } else {
          bar.classList.add("indeterminate");
          bar.style.width = "100%";
        }
        pct.textContent = line;
        return;
      }
      if (ev.phase === "verify") {
        bar.classList.remove("indeterminate");
        if (ev.pct != null) {
          bar.style.width = ev.pct + "%";
          pct.textContent = t("models.pull.verifying", { pct: Math.round(ev.pct) });
        }
        return;
      }
      last = { downloaded: ev.downloaded, total: ev.total, pct: ev.pct };
      if (ev.pct != null && ev.total) {
        bar.classList.remove("indeterminate");
        bar.style.width = ev.pct + "%";
        // Speed and ETA come from the server, measured on the bytes received;
        // a rolling window over the byte counts is the fallback.
        let bytesPerSec = ev.rate;
        let etaSec = ev.eta;
        if (bytesPerSec == null) {
          samples.push({ t: Date.now(), downloaded: ev.downloaded });
          if (samples.length > 10) samples.shift();
          ({ bytesPerSec, etaSec } = downloadRate(samples, ev.total));
        }
        let extra = "";
        if (bytesPerSec) extra += `  ·  ${fmtBytes(bytesPerSec)}/s`;
        else if (ev.rate === 0 && ev.downloaded > 0) extra += `  ·  ${t("models.pull.stalled")}`;
        if (etaSec != null) extra += `  ·  ETA ${fmtDuration(etaSec)}`;
        if (ev.saved != null) extra += `  ·  ${t("models.pull.saved", { bytes: fmtBytes(ev.saved) })}`;
        pct.textContent =
          `${ev.pct.toFixed(0)}%  ·  ${fmtBytes(ev.downloaded)} / ${fmtBytes(ev.total)}${extra}`;
      } else {
        // Unknown total - busy bar with a running byte count
        bar.classList.add("indeterminate");
        bar.style.width = "100%";
        let extra = ev.rate ? `  ·  ${fmtBytes(ev.rate)}/s` : "";
        pct.textContent = t("models.pull.downloading", { bytes: fmtBytes(ev.downloaded) }) + extra;
      }
    });
    const intent = mine.intent;
    activePull = null;
    if (end.status === "done") {
      bar.classList.remove("indeterminate");
      bar.style.width = "100%";
      pct.textContent = t("models.pull.done");
      toast(t(specIsHostPath(payload.spec) ? "models.pull.registeredToast"
                                            : "models.pull.finishedToast"));
      $("pull-spec").value = "";
      $("pull-name").value = "";
      if (sha256Input) sha256Input.value = "";
      if (storeInput) storeInput.value = "";
      pendingPullTypeHint = null;
      setPullButtons("idle");
      refreshModelsPage();
    } else if (end.status === "cancelled" && intent !== "cancel") {
      // Paused here, or stopped from the Activity list: the partial download stays
      // on disk and Resume sends the same request.
      bar.classList.remove("indeterminate");
      if (last.pct != null) bar.style.width = last.pct + "%";
      pct.textContent = t("models.pull.pausedStatus");
      pausedPull = payload;
      setPullButtons("paused");
    } else if (end.status === "cancelled") {
      const discard = await discardPartialPull(payload);
      bar.classList.remove("indeterminate");
      bar.style.width = "0%";
      pct.textContent = cancelledStatusText(discard);
      toast(t("models.pull.cancelledToast"));
      setPullButtons("idle");
    } else if (end.status === "disconnected") {
      // streamJob gave up reconnecting, or the job was already gone. Not a job
      // failure: a dropped SSE connection does not stop the pull, so the bar is
      // left as-is rather than painted red or completed.
      pct.textContent = t("models.pull.disconnectedStatus");
      toast(t("models.pull.disconnectedToast"), true);
    } else {
      // Surface the failure: red bar, and the inputs kept for a
      // retry.
      bar.classList.remove("indeterminate");
      bar.classList.add("failed");
      setPullButtons("idle");
      pct.textContent = t("models.pull.failedStatus");
      toast(t("models.pull.failedToast"), true);
    }
  } catch (e) {
    activePull = null;
    startingPull = null;
    bar.classList.remove("indeterminate");
    bar.classList.add("failed");
    setPullButtons("idle");
    pct.textContent = t("models.pull.failedStatusShort");
    toast(t("models.pull.failedException", { message: e.message }), true);
  } finally {
    $("pull-start").disabled = false;
    $("pull-pause").disabled = false;
    $("pull-cancel").disabled = false;
    loadInterrupted();
  }
}

function renderInterruptedCard() {
  const card = $("interrupted-card");
  if (!card) return;
  const rows = renderInterrupted($("interrupted-list"));
  const dismissed = interruptedState().downloads.some((d) => d.dismissed);
  card.hidden = rows === 0 && !dismissed;
  const intro = card.querySelector(".sub");
  if (intro) intro.hidden = rows === 0;
}
onInterruptedChange(renderInterruptedCard);

// Resume from the interrupted-downloads list runs in this card's progress
// display, with its Pause and Cancel.
setResumeHandler(async (view, start) => {
  if (activePull) throw new Error(t("models.interrupted.busy"));
  const payload = { spec: view.spec, name: view.name || null, fromInterrupted: true };
  await runPull(payload, start);
});

$("pull-start").onclick = async () => {
  const spec = $("pull-spec").value.trim();
  if (!spec) { toast(t("models.pull.enterSpec"), true); return; }
  if (spec.startsWith("-")) {
    toast(t("models.pull.specNoDash"), true);
    return;
  }
  const name = $("pull-name").value.trim();
  const mmprojInput = $("pull-mmproj");
  const mmproj = mmprojInput && mmprojInput.style.display !== "none" ? mmprojInput.value : null;
  const sha256Input = $("pull-sha256");
  const sha256 = sha256Input ? sha256Input.value.trim() : "";
  const storeInput = $("pull-store");
  const store = storeInput && storeInput.value ? storeInput.value : null;

  const payload = { spec, name: name || null };
  if (mmproj) payload.mmproj = mmproj;
  if (sha256) payload.sha256 = sha256;
  if (store) payload.store = store;
  // Attach the type hint only while the spec still matches exactly what it was
  // prefilled for; a hand-edited spec falls back to auto-detect.
  if (pendingPullTypeHint && pendingPullTypeHint.spec === spec) {
    payload.model_type = pendingPullTypeHint.type;
    payload.type_is_hint = true;
  }
  if (pendingLegacyPull && pendingLegacyPull.spec === spec) {
    const go = await confirmDangerAsync(
      t("models.civitai.legacyTitle", { name: pendingLegacyPull.name }),
      t("models.civitai.legacyBody", { check: civitaiCheckText(pendingLegacyPull) }),
      t("models.civitai.legacyConfirm"));
    if (!go) return;
    payload.legacy_formats = true;
  }
  if (spec.startsWith("civitai:")) {
    $("pull-start").disabled = true;
    try {
      const place = await comfyPlace({ spec, legacy_formats: !!payload.legacy_formats });
      if (place && !await chooseComfyPlace(place)) return;
    } catch (e) {
      toast(t("models.pull.failedException", { message: e.message }), true);
      return;
    } finally {
      $("pull-start").disabled = false;
    }
  }
  await runPull(payload);
};

$("pull-pause").onclick = async () => {
  if (!activePull) {
    if (startingPull && !startingPull.intent) {
      startingPull.intent = "pause";
      $("pull-pause").disabled = true;
      $("pull-cancel").disabled = true;
    }
    return;
  }
  activePull.intent = "pause";
  $("pull-pause").disabled = true;
  await cancelJob(activePull.id);
  $("pull-pause").disabled = false;
};

$("pull-cancel").onclick = async () => {
  if (!activePull && startingPull) {
    startingPull.intent = "cancel";
    $("pull-pause").disabled = true;
    $("pull-cancel").disabled = true;
  } else if (activePull) {
    activePull.intent = "cancel";
    $("pull-cancel").disabled = true;
    await cancelJob(activePull.id);
    $("pull-cancel").disabled = false;
  } else if (pausedPull) {
    const payload = pausedPull;
    pausedPull = null;
    const discard = await discardPartialPull(payload);
    $("pull-pct").textContent = cancelledStatusText(discard);
    $("pull-bar").style.width = "0%";
    setPullButtons("idle");
  }
};

$("pull-resume").onclick = async () => {
  if (!pausedPull) return;
  const payload = pausedPull;
  if (payload.fromInterrupted) {
    const view = await findInterrupted(payload.spec, payload.name);
    if (view) {
      await runPull(payload, () => startResume(view));
      return;
    }
    toast(t("models.interrupted.recordGone"), true);
    return;
  }
  await runPull(payload);
};


// Per-tab counts. The tab's own label is left alone and the number rides in a
// trailing span, so the text read by dataset.type is untouched. A type with
// nothing registered shows no number rather than a "0"; "All" carries the total.
//
// Other counts every model whose type has no tab of its own, and All counts what
// All actually SHOWS, not the registry total. With the merge toggle off the
// numbers partition the registry exactly (every model is on All or on Other);
// with it on, Other is a subset of All.
export function syncTabCounts(models) {
  const nav = $("models-tab-nav");
  if (!nav) return;
  const tabbed = typesWithOwnTab();
  const counts = new Map();
  let otherCount = 0;
  for (const m of models || []) {
    const t = modelTypeOf(m);
    counts.set(t, (counts.get(t) || 0) + 1);
    if (!tabbed.has(t)) otherCount++;
  }
  const total = (models || []).length;
  const mergeOther = localStorage.getItem(SHOW_OTHER_KEY) === "true";
  for (const btn of nav.querySelectorAll(".tab-btn")) {
    const n = btn.dataset.type === "all"
      ? (mergeOther ? total : total - otherCount)
      : (btn.dataset.type === OTHER_TAB
         ? otherCount
         : (counts.get(btn.dataset.type) || 0));
    let slot = btn.querySelector(".tab-count");
    if (!slot) {
      slot = el("span", "tab-count");
      btn.appendChild(slot);
    }
    slot.textContent = n ? String(n) : "";
  }
}

// Bind tab click handlers
const tabNav = $("models-tab-nav");
if (tabNav) {
  for (const btn of tabNav.querySelectorAll(".tab-btn")) {
    btn.onclick = () => {
      for (const b of tabNav.querySelectorAll(".tab-btn")) {
        b.classList.remove("active");
      }
      btn.classList.add("active");
      currentTypeFilter = btn.dataset.type;
      refreshModelsPage();
    };
  }
}

// Installed-models search box: filters as the user types (debounced, since each
// render re-reads the registry), Escape or the Clear button empties it.
const searchInput = $("models-search");
const searchClear = $("models-search-clear");
if (searchInput) {
  let searchTimer = null;
  const applySearch = (immediate) => {
    currentSearchQuery = searchInput.value;
    if (searchClear) searchClear.hidden = searchInput.value === "";
    clearTimeout(searchTimer);
    if (immediate) refreshModelsPage();
    else searchTimer = setTimeout(refreshModelsPage, 120);
  };
  const clearSearch = () => {
    searchInput.value = "";
    applySearch(true);
    searchInput.focus();
  };
  searchInput.addEventListener("input", () => applySearch(false));
  searchInput.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && searchInput.value !== "") {
      e.preventDefault();
      clearSearch();
    }
  });
  if (searchClear) searchClear.addEventListener("click", clearSearch);
}

// Both display toggles: reflect the stored value on load, write it back on
// change, re-render. The render reads localStorage directly, never this
// element's .checked.
function _bindModelsViewToggle(id, key) {
  const box = $(id);
  if (!box) return;
  box.checked = localStorage.getItem(key) === "true";
  box.addEventListener("change", (e) => {
    localStorage.setItem(key, e.target.checked ? "true" : "false");
    refreshModelsPage();
  });
}
_bindModelsViewToggle("models-show-other", SHOW_OTHER_KEY);
_bindModelsViewToggle("models-group-by-type", GROUP_BY_TYPE_KEY);

// Turn a ComfyUI ScanResult (added / skipped / method) into a human toast. The
// scanner's `method` field carries the reason an empty scan found nothing
// ("none (comfy_workdir not configured)", "none (models folder not found under
// {path})"), which is decoded here instead of a bare "Added 0". The internal
// "folder-walk" / "hybrid" method jargon stays out of the visible text.
export function scanResultMessage(data) {
  const added = data.added || 0;
  const skipped = data.skipped || 0;
  const method = String(data.method || "");
  if (method.startsWith("none")) {
    if (method.includes("comfy_workdir not configured")) {
      return t("models.scan.noWorkdir");
    }
    const under = "models folder not found under ";
    const i = method.indexOf(under);
    if (i !== -1) {
      const path = method.slice(i + under.length).replace(/\)\s*$/, "");
      return t("models.scan.folderNotFoundAt", { path });
    }
    // Any other "none (...)" reason.
    return t("models.scan.noneOtherReason");
  }
  if (added === 0 && skipped === 0) {
    // A real scan (folder-walk / hybrid) that turned up nothing: the folders
    // exist but held no models.
    return t("models.scan.emptyButRan");
  }
  return t("models.scan.result", { added, skipped });
}

// Bind Scan button click handler
const scanBtn = $("models-scan-btn");
if (scanBtn) {
  scanBtn.onclick = async () => {
    scanBtn.disabled = true;
    const prog = $("scan-progress");
    const bar = $("scan-bar");
    const pct = $("scan-pct");
    // Live (indeterminate) bar from the start: registering ComfyUI's
    // found_files.items() has no total until the directory walk finishes, then
    // it flips to a real "N of M" once registration starts.
    if (prog) {
      prog.style.display = "block";
      bar.classList.remove("failed");
      bar.classList.add("indeterminate");
      bar.style.width = "35%";
    }
    if (pct) pct.textContent = t("models.scan.scanning");
    let lastLine = null;
    let finalResult = null;
    try {
      const r = await fetch("/api/models/scan", {
        method: "POST",
        headers: authHeaders(),
      });
      const data = await r.json().catch(() => ({}));
      if (!r.ok) {
        if (bar) { bar.classList.remove("indeterminate"); bar.classList.add("failed"); }
        if (pct) pct.textContent = t("models.scan.failedStatus");
        toast(data.detail || t("models.scan.failedFallback"), true);
        return;
      }
      const end = await streamJob(data.job_id, (line) => { lastLine = line; }, (ev) => {
        if (ev.phase === "done") {
          finalResult = { added: ev.added || 0, skipped: ev.skipped || 0, method: ev.method || "" };
          return;
        }
        if (ev.total && bar && pct) {
          bar.classList.remove("indeterminate");
          bar.style.width = (ev.done / ev.total * 100) + "%";
          pct.textContent = t("models.scan.registering",
            { done: ev.done, total: ev.total, name: ev.name ? `: ${ev.name}` : "" });
        }
      });
      if (end.status === "done") {
        if (bar) { bar.classList.remove("indeterminate"); bar.style.width = "100%"; }
        if (pct) pct.textContent = t("models.pull.done");
        toast(finalResult ? scanResultMessage(finalResult) : t("models.scan.completeFallback"));
        refreshModelsPage();
      } else if (end.status === "disconnected") {
        // A lost SSE connection is not a job failure, so the bar is left as-is
        // rather than painted red.
        if (pct) pct.textContent = t("models.scan.disconnectedStatus");
        toast(t("models.scan.disconnectedToast"), true);
      } else {
        if (bar) { bar.classList.remove("indeterminate"); bar.classList.add("failed"); }
        if (pct) pct.textContent = t("models.scan.failedStatus");
        toast(lastLine || t("models.scan.failedFallback"), true);
      }
    } catch (e) {
      if (bar) { bar.classList.remove("indeterminate"); bar.classList.add("failed"); }
      if (pct) pct.textContent = t("models.scan.failedStatus");
      toast(t("models.scan.failedException", { message: e.message }), true);
    } finally {
      scanBtn.disabled = false;
    }
  };
}

// The guided "Import from ComfyUI..." flow (Add-a-model card). Unlike the Scan
// button above, which always scans whatever comfy_workdir Settings holds, this
// imports from ANY ComfyUI folder as a one-off - previewing counts per category
// before anything registers - without touching the comfy_workdir setting.
// Friendly labels for the dry-run preview breakdown; mirrors
// localm.model_manager.registry.MODEL_TYPES (keep in sync), minus "llm"/"mmproj"
// which a ComfyUI scan never produces.
// Values are catalog key names; t() resolves them at the render site below.
export const IMPORT_TYPE_LABELS = {
  "diffusion-unet": "models.importComfy.type.diffusionUnet",
  "text-encoder": "models.importComfy.type.textEncoder",
  vae: "models.importComfy.type.vae",
  lora: "models.importComfy.type.lora",
  upscaler: "models.importComfy.type.upscaler",
  controlnet: "models.importComfy.type.controlnet",
  "textual-inversion": "models.importComfy.type.textualInversion",
  segmentation: "models.importComfy.type.segmentation",
  unknown: "models.importComfy.type.unknown",
};

// localm's own managed ComfyUI install path, or null if there isn't one (not
// installed, or this key lacks config:read). A failed or 403 fetch just means
// the quick-fill option does not appear; the Browse flow is unaffected.
async function fetchManagedComfyPath() {
  try {
    const r = await fetch("/api/comfy/managed-status", { headers: authHeaders() });
    if (!r.ok) return null;
    const d = await r.json().catch(() => ({}));
    return d && d.installed && d.path ? d.path : null;
  } catch {
    return null;
  }
}

// A dry-run preview response with a "none (...)" method (no folder configured or
// found) reuses the humanized reasons scanResultMessage decodes for the
// real-scan case. Returns null when the preview is a normal (possibly empty)
// result the caller should render counts for.
export function importComfyPreviewMessage(data) {
  const method = String((data && data.method) || "");
  if (method.startsWith("none")) {
    return scanResultMessage({ added: 0, skipped: 0, method });
  }
  return null;
}

export function openImportComfyModal(initialPath = "") {
  openModal(t("models.importComfy.modalTitle"), (body) => {
    const wrap = el("div", "import-comfy");

    const pathRow = el("div", "row");
    const pathInput = document.createElement("input");
    pathInput.type = "text";
    pathInput.placeholder = t("models.importComfy.pathPlaceholder");
    pathInput.value = initialPath;
    const browseBtn = el("button", "btn-secondary", t("models.importComfy.browseButton"));
    browseBtn.type = "button";
    // pickDirectory() opens its OWN modal, and this app has a single shared
    // #modal/#modal-body (openModal() replaces its content, it does not stack),
    // so the picker destroys this modal's DOM, pathInput included. Re-open this
    // modal fresh with the picked path rather than writing into a detached node.
    // A cancelled pick re-opens it with the path that was typed.
    browseBtn.onclick = async () => {
      const typed = pathInput.value.trim();
      const dir = await pickDirectory(t("models.importComfy.pickerTitle"), typed);
      openImportComfyModal(dir || typed);
    };
    pathRow.append(pathInput, browseBtn);
    wrap.appendChild(pathRow);

    // Quick-fill for localm's own managed ComfyUI - hidden until the async
    // status check resolves, and stays hidden if there is none.
    const managedRow = el("div", "row");
    managedRow.style.display = "none";
    const managedBtn = el("button", "btn-secondary", t("models.importComfy.useManagedButton"));
    managedBtn.type = "button";
    managedRow.appendChild(managedBtn);
    wrap.appendChild(managedRow);
    fetchManagedComfyPath().then((path) => {
      if (!path) return;
      managedBtn.onclick = () => { pathInput.value = path; };
      managedRow.style.display = "flex";
    });

    const previewBox = el("div", "sub import-comfy-preview");
    wrap.appendChild(previewBox);

    // Live "registering model N of M" text while Import's background job runs -
    // hidden the rest of the time.
    const progressBox = el("div", "sub import-comfy-progress");
    progressBox.style.display = "none";
    wrap.appendChild(progressBox);

    const actions = el("div", "actions");
    const previewBtn = el("button", "btn-secondary", t("models.importComfy.previewButton"));
    previewBtn.type = "button";
    const importBtn = el("button", "btn-primary", t("models.importComfy.importButton"));
    importBtn.type = "button";
    importBtn.disabled = true;
    actions.append(previewBtn, importBtn);
    wrap.appendChild(actions);
    body.appendChild(wrap);

    // The folder the last successful, non-empty preview covered. Import reuses
    // it rather than re-reading the possibly since-edited input.
    let previewedWorkdir = null;

    previewBtn.onclick = async () => {
      const workdir = pathInput.value.trim();
      if (!workdir) { toast(t("models.importComfy.chooseFolderFirst"), true); return; }
      previewedWorkdir = null;
      importBtn.disabled = true;
      previewBtn.disabled = true;
      previewBox.replaceChildren(el("span", "", t("models.importComfy.scanning")));
      try {
        const r = await fetch("/api/models/scan", {
          method: "POST", headers: authHeaders(),
          body: JSON.stringify({ workdir, dry_run: true }),
        });
        const data = await r.json().catch(() => ({}));
        if (!r.ok) {
          previewBox.replaceChildren(el("span", "", pageText(data.detail) || t("models.importComfy.previewFailedFallback")));
          return;
        }
        const errMsg = importComfyPreviewMessage(data);
        if (errMsg) {
          previewBox.replaceChildren(el("span", "", errMsg));
          return;
        }
        previewBox.replaceChildren();
        const counts = data.counts || {};
        const total = data.total_new || 0;
        if (!total) {
          previewBox.appendChild(el("span", "", data.already_registered
            ? t("models.importComfy.allAlreadyRegistered", { count: data.already_registered })
            : t("models.importComfy.noneFound")));
          return;
        }
        previewBox.appendChild(el("div", "", t("models.importComfy.foundNew", { count: total })));
        const list = el("ul", "import-comfy-counts");
        for (const [type, n] of Object.entries(counts)) {
          const label = IMPORT_TYPE_LABELS[type] ? t(IMPORT_TYPE_LABELS[type]) : type;
          list.appendChild(el("li", "", `${label}: ${n}`));
        }
        previewBox.appendChild(list);
        if (data.already_registered) {
          previewBox.appendChild(el("div", "sub",
            t("models.importComfy.alreadyRegisteredSkipped", { count: data.already_registered })));
        }
        previewedWorkdir = workdir;
        importBtn.disabled = false;
      } catch (e) {
        previewBox.replaceChildren(el("span", "", t("models.importComfy.previewException", { message: e.message })));
      } finally {
        previewBtn.disabled = false;
      }
    };

    importBtn.onclick = async () => {
      if (!previewedWorkdir) return;
      importBtn.disabled = true;
      progressBox.style.display = "block";
      progressBox.textContent = t("models.importComfy.starting");
      let lastLine = null;
      let finalResult = null;
      try {
        const r = await fetch("/api/models/scan", {
          method: "POST", headers: authHeaders(),
          body: JSON.stringify({ workdir: previewedWorkdir, dry_run: false }),
        });
        const data = await r.json().catch(() => ({}));
        if (!r.ok) {
          toast(data.detail || t("models.importComfy.importFailedFallback"), true);
          importBtn.disabled = false;
          progressBox.style.display = "none";
          return;
        }
        const end = await streamJob(data.job_id, (line) => { lastLine = line; }, (ev) => {
          // The final progress event (phase "done") carries the added / skipped
          // / method fields scanResultMessage() renders.
          if (ev.phase === "done") {
            finalResult = { added: ev.added || 0, skipped: ev.skipped || 0, method: ev.method || "" };
            return;
          }
          if (ev.total) {
            progressBox.textContent = t("models.scan.registering",
              { done: ev.done, total: ev.total, name: ev.name ? `: ${ev.name}` : "" });
          }
        });
        if (end.status === "done") {
          toast(finalResult ? scanResultMessage(finalResult) : t("models.importComfy.finished"));
          $("modal").style.display = "none";
          refreshModelsPage();
        } else if (end.status === "disconnected") {
          // A lost stream is not necessarily a lost job.
          progressBox.textContent = t("models.importComfy.disconnectedProgress");
          toast(t("models.importComfy.disconnectedToast"), true);
          importBtn.disabled = false;
        } else {
          progressBox.style.display = "none";
          toast(lastLine || t("models.importComfy.importFailedFallback"), true);
          importBtn.disabled = false;
        }
      } catch (e) {
        toast(t("models.importComfy.importException", { message: e.message }), true);
        importBtn.disabled = false;
        progressBox.style.display = "none";
      }
    };
  });
}

if ($("models-import-comfy-btn")) {
  // Not a bare `= openImportComfyModal` assignment: a DOM onclick handler is
  // called with the click's MouseEvent as its first argument, which would land
  // in openImportComfyModal's initialPath parameter instead of its "" default.
  $("models-import-comfy-btn").onclick = () => openImportComfyModal();
}

// What an Unload all response released and left loaded: n counts the chat
// models in unloaded_models plus the embedding, reranker and speech models and
// media runtimes in unloaded_other (or 1 for embedder_unloaded from a server
// without that list); skipped lists what stayed loaded because it was in use;
// forceable is the part of skipped a forced retry can stop (a media runtime in
// media_left_running is never stopped by force); failed lists the media
// runtimes whose stop did not take, which are not counted in skipped.
function unloadAllCounts(data) {
  const other = Array.isArray(data.unloaded_other)
    ? data.unloaded_other.length : (data.embedder_unloaded ? 1 : 0);
  const n = (data.unloaded_models || []).length + other;
  const media = (data.media_left_running && typeof data.media_left_running === "object")
    ? data.media_left_running : {};
  const failed = Object.keys(media).filter((k) => media[k] === "failed");
  const skipped = (Array.isArray(data.skipped_in_use) ? data.skipped_in_use : [])
    .filter((k) => !failed.includes(k));
  const forceable = skipped.filter((k) => !Object.prototype.hasOwnProperty.call(media, k));
  return { n, skipped, forceable, failed };
}

function unloadAllMessage(n, skipped, failed = []) {
  const stopFailed = failed.length
    ? t("models.unloadAll.mediaStopFailed", { names: failed.join(", ") }) : "";
  let msg;
  if (n && skipped.length) {
    msg = t("models.unloadAll.someStillGenerating", { n, skipped: skipped.length });
  } else if (n) {
    msg = t("models.unloadAll.allUnloaded", { n });
  } else if (skipped.length) {
    msg = t("models.unloadAll.stillGenerating", { skipped: skipped.length });
  } else {
    return stopFailed || t("models.unloadAll.nothingLoaded");
  }
  return stopFailed ? `${msg}. ${stopFailed}` : msg;
}

// Bind Unload-all button click handler
const unloadAllBtn = $("models-unload-all-btn");
if (unloadAllBtn) {
  unloadAllBtn.onclick = async () => {
    unloadAllBtn.disabled = true;
    try {
      const r = await fetch("/api/models/unload", {
        method: "POST", headers: authHeaders(), body: JSON.stringify({}),
      });
      const data = await r.json().catch(() => ({}));
      if (!r.ok) { toast(data.detail || t("models.unload.failed"), true); return; }
      const { n, skipped, forceable, failed } = unloadAllCounts(data);
      toast(unloadAllMessage(n, skipped, failed), failed.length > 0);
      refreshModelsPage();
      refreshPerfEstimate();
      // Offer to force through whatever force can stop - the owner's
      // action is final, mirroring the per-row unload's own confirm/force
      // contract.
      if (forceable.length) {
        const confirmed = await confirmDangerAsync(
          t("models.unloadAll.confirmTitle"),
          t("models.unloadAll.confirmBody", { skipped: forceable.length }),
          t("models.unloadAll.confirmLabel"));
        if (confirmed) {
          const r2 = await fetch("/api/models/unload", {
            method: "POST", headers: authHeaders(),
            body: JSON.stringify({ force: true }),
          });
          const data2 = await r2.json().catch(() => ({}));
          if (!r2.ok) { toast(data2.detail || t("models.unload.failed"), true); return; }
          const after = unloadAllCounts(data2);
          toast(unloadAllMessage(after.n, after.skipped, after.failed), after.failed.length > 0);
          refreshModelsPage();
          refreshPerfEstimate();
        }
      }
    } catch (e) {
      toast(t("models.unloadAll.failedException", { message: e.message }), true);
    } finally {
      unloadAllBtn.disabled = false;
    }
  };
}

// The table is painted from a fetched /api/models response, not marked up in
// index.html, so it is redrawn when the interface language changes.
// applyDiscSource() re-derives the search placeholder. The three Settings
// lists redrawn alongside it are fetched the same way (onViewShown, dispatch.js).
onLanguageReload(() => {
  if (mayDo("readModels")) {
    refreshModelsPage();
    applyDiscSource();
  }
  if (!mayDo("readSettings")) return;
  refreshInstancesCard();
  refreshUploadsList();
  runtimeUpdateCheck();
});


initModelRemoval(() => refreshModelsPage());

/** Show the Remove window for the model *name*. *btn* shows the progress. */
export function removeModelWithConfirm(name, btn) {
  return openRemoveWindow([name], btn);
}
window.removeModelWithConfirm = removeModelWithConfirm;

/** Open Settings at the inference runtime card and install the runtime, or
 *  repair the installed one. */
export function installRuntimeFromElsewhere() {
  if (typeof window.showView === "function") window.showView("settings");
  if (typeof window.gotoSettingsSection === "function") window.gotoSettingsSection("sec-updates");
  const status = $("runtime-update-status");
  if (status && typeof status.scrollIntoView === "function") {
    status.hidden = false;
    status.scrollIntoView({ block: "center" });
  }
  return runtimeProvision("", "");
}
window.installRuntimeFromElsewhere = installRuntimeFromElsewhere;
