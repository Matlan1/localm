// SPDX-License-Identifier: AGPL-3.0-or-later
/* localm GUI - shared gallery engine for the three Studio pages.

   Images, Music and Video present the same library: a grid of generated
   artifacts you can select in bulk, open for detail, and act on (download,
   copy path, rename, move, delete, reuse the settings that made it). The grid
   and its interactions live here; each page passes its own preview builders.

   Object-URL lifetime: fetchImageURL() mints a blob: URL per call and never
   revokes one. Every URL minted here is revoked once the element that needed
   it has loaded, or when the element goes away. */

"use strict";

import { lsSetScoped } from "./chat.js";
import { $, authHeaders, confirmDanger, copyText, el, fetchImageURL, openModal, promptText, toast, keepPage } from "./helpers.js";
import { onLanguageReload, t, tn } from "./i18n.js";
import { emptyState, iconEl } from "./icons.js";
import { pickDirectory } from "./picker.js";
import { NOT_ASKED, mayDo } from "./remedies.js";
import { pluginReadable } from "./settings-perf.js";

/* Every fetch below spells its path as a template literal starting with "/"
   (`/api/${cfg.slug}/...`, never `${cfg.api}/...`). */

export const GRID_DEFAULT = 24;

/** Mint a blob: URL and revoke it once *node* has loaded it (or failed).
 *  `event` is whichever load-ish event that element type actually fires. */
async function urlFor(path, node, event) {
  const url = await fetchImageURL(path);
  if (node) {
    const done = () => URL.revokeObjectURL(url);
    node.addEventListener(event, done, { once: true });
    node.addEventListener("error", done, { once: true });
  }
  return url;
}

/* Toast the reason when a media element fails to load, and run onFail.

   Call this on any media element BEFORE assigning src. */
export function reportMediaLoadFailure(player, failedKey, onFail) {
  player.addEventListener("error", () => {
    const err = player.error;
    const why = {
      1: t("mediaGallery.playError.aborted"),
      2: t("mediaGallery.playError.network"),
      3: t("mediaGallery.playError.decode"),
      4: t("mediaGallery.playError.refused"),
    }[err && err.code] || t("mediaGallery.playError.unknown");
    toast(t(failedKey, { why }), true);
    if (onFail) onFail();
  });
}

/** Build one gallery. Returns { refresh, render, state } - `refresh` is what
 *  the page and the tab dispatcher call. */
export function createGallery(cfg) {
  const state = { items: [], held: [], selected: new Set(), showAll: false };

  const fileURL = (name, node, event) =>
    urlFor(`/api/${cfg.slug}/file/${encodeURIComponent(name)}`, node, event);

  async function apiDelete(name) {
    const r = await fetch(`/api/${cfg.slug}/file/${encodeURIComponent(name)}`, {
      method: "DELETE", headers: authHeaders() });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  }

  async function apiMove(name, dest) {
    const r = await fetch(`/api/${cfg.slug}/file/${encodeURIComponent(name)}/move`, {
      method: "POST", headers: authHeaders(), body: JSON.stringify({ dest }) });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || r.statusText);
    return data.path;
  }

  async function apiRename(name, newName) {
    const r = await fetch(`/api/${cfg.slug}/file/${encodeURIComponent(name)}/rename`, {
      method: "POST", headers: authHeaders(),
      body: JSON.stringify({ new_name: newName }) });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || r.statusText);
    return data.name;
  }

  async function download(name) {
    // Revoked on a 30s timer rather than on an element's load event: the
    // browser reads the URL asynchronously after the synchronous click().
    const url = await fetchImageURL(`/api/${cfg.slug}/file/${encodeURIComponent(name)}`);
    const a = document.createElement("a");
    a.href = url;
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  }

  const ctx = { slug: cfg.slug, fileURL, apiDelete, apiMove, apiRename,
                download, refresh, closeModal, reportMediaLoadFailure };

  function closeModal() { $("modal").style.display = "none"; }

  async function refresh() {
    if (cfg.beforeRefresh) cfg.beforeRefresh();
    const grid = $(cfg.gridId);
    if (!grid) return;
    try {
      const r = await fetch(`/api/${cfg.slug}/history`, { headers: authHeaders() });
      if (!r.ok) {
        // Show the failure in the grid instead of leaving it blank.
        grid.replaceChildren(emptyState("warning",
          t("mediaGallery.loadFailed", { plural: t(`${cfg.itemKey}.other`) }),
          t("mediaGallery.loadFailedHttp", { status: r.status })));
        return;
      }
      const data = await r.json();
      state.items = data[cfg.listKey] || [];
      state.held = data.held || [];
    } catch (e) {
      grid.replaceChildren(emptyState("warning",
        t("mediaGallery.loadFailed", { plural: t(`${cfg.itemKey}.other`) }),
        `${(e && e.message) || e}`));
      return;
    }
    // Drop selections for items that no longer exist
    const names = new Set(state.items.map((i) => i.name));
    for (const n of state.selected) if (!names.has(n)) state.selected.delete(n);
    render();
  }

  function render() {
    const grid = $(cfg.gridId);
    if (!grid) return;
    releaseDetailURL();
    grid.replaceChildren();
    renderHeld();
    renderBulkBar();
    if (!state.items.length) {
      grid.appendChild(emptyState(cfg.emptyIcon, t(cfg.emptyTitleKey), t(cfg.emptyHintKey)));
      return;
    }
    const shown = state.showAll ? state.items : state.items.slice(0, GRID_DEFAULT);
    for (const item of shown) grid.appendChild(buildCard(item));
    if (state.items.length > GRID_DEFAULT) {
      const toggle = el("button", "btn-secondary media-show-all",
        state.showAll ? t("mediaGallery.showFewer")
                      : t("mediaGallery.showAll", { count: state.items.length }));
      toggle.onclick = () => { state.showAll = !state.showAll; render(); };
      grid.appendChild(toggle);
    }
  }

  /** The results privacy mode does not keep, under the page's result area: each
   *  can be opened, downloaded, moved or removed; none is in the History grid. */
  function renderHeld() {
    const after = $(cfg.heldAfterId);
    if (!after) return;
    let box = $(cfg.heldAfterId + "-held");
    if (!state.held.length) { if (box) box.remove(); return; }
    if (!box) {
      box = el("div", "media-held");
      box.id = cfg.heldAfterId + "-held";
      after.after(box);
    }
    const cards = el("div", "media-grid");
    for (const item of state.held) cards.appendChild(buildCard(item));
    const discard = el("button", "btn-secondary btn-danger", t("mediaGallery.held.discardAll"));
    discard.type = "button";
    discard.onclick = () => confirmDanger(t("mediaGallery.held.discardAllTitle"),
      t("mediaGallery.confirmDeleteBulk.body"), t("mediaGallery.held.discardAll"), async () => {
        let failed = 0;
        for (const item of [...state.held]) {
          try { await apiDelete(item.name); }
          catch (e) { failed++; toast(`${item.name}: ${e.message}`, true); }
        }
        if (!failed) toast(t("mediaGallery.held.discarded"));
        refresh();
      });
    const actions = el("div", "actions");
    actions.appendChild(discard);
    box.replaceChildren(el("div", "sub", t("mediaGallery.held.note")), cards, actions);
  }

  function buildCard(item) {
    const thumb = el("div", "thumb" + (cfg.cardClass ? " " + cfg.cardClass : ""));

    thumb.appendChild(cfg.buildPreview(item, ctx));

    // selection checkbox (top-left) - selected cards stay marked
    const sel = document.createElement("input");
    sel.type = "checkbox";
    sel.className = "thumb-sel";
    sel.checked = state.selected.has(item.name);
    thumb.classList.toggle("selected", sel.checked);
    sel.onclick = (e) => {
      e.stopPropagation();
      if (sel.checked) state.selected.add(item.name);
      else state.selected.delete(item.name);
      thumb.classList.toggle("selected", sel.checked);
      renderBulkBar();
    };
    if (!item.held) thumb.appendChild(sel);

    // hover quick actions (top-right)
    const acts = el("div", "thumb-acts");
    const dl = el("button", "download");
    dl.appendChild(iconEl("download"));
    dl.title = t("mediaGallery.download");
    dl.onclick = (e) => {
      e.stopPropagation();
      download(item.name).catch((err) => toast(t("mediaGallery.downloadFailed", { message: err.message }), true));
    };
    const del = el("button", "danger");
    del.appendChild(iconEl("trash"));
    del.title = t("mediaGallery.deleteFromDisk");
    del.onclick = (e) => {
      e.stopPropagation();
      confirmDelete(item);
    };
    acts.append(dl, del);
    thumb.appendChild(acts);

    thumb.appendChild(el("div", "cap", cfg.caption(item)));
    thumb.onclick = () => showDetail(item);
    return thumb;
  }

  function confirmDelete(item, alsoClose) {
    confirmDanger(t("mediaGallery.confirmDeleteOne.title", { name: item.name }),
      t("mediaGallery.confirmDeleteOne.body"),
      t("mediaGallery.delete"), async () => {
        try {
          await apiDelete(item.name);
          toast(t("mediaGallery.deletedOne", { name: item.name }));
          if (alsoClose) closeModal();
          refresh();
        } catch (err) { toast(t("mediaGallery.deleteFailed", { message: err.message }), true); }
      });
  }

  /** Bulk actions bar - appears above the grid while a selection exists. */
  function renderBulkBar() {
    const bar = $(cfg.bulkId);
    if (!bar) return;
    const n = state.selected.size;
    bar.style.display = n ? "flex" : "none";
    bar.replaceChildren();
    if (!n) return;
    bar.appendChild(el("span", "count", tn("mediaGallery.bulkSelected", n)));

    const move = el("button", "btn-secondary", t("mediaGallery.moveToFolder"));
    move.onclick = async () => {
      const dest = await pickDirectory(
        t("mediaGallery.bulkMoveTitle", { n, item: tn(cfg.itemKey, n) }),
        localStorage.getItem(cfg.moveDestKey) || "");
      if (!dest) return;
      let moved = 0, failed = 0;
      for (const name of [...state.selected]) {
        try { await apiMove(name, dest); moved++; }
        catch (e) { failed++; toast(`${name}: ${e.message}`, true); }
      }
      lsSetScoped(cfg.moveDestKey, dest);
      toast(t("mediaGallery.movedCount", { moved, plural: tn(cfg.itemKey, moved) })
        + (failed ? t("mediaGallery.andFailedSuffix", { failed }) : ""));
      state.selected.clear();
      refresh();
    };

    const del = el("button", "btn-secondary btn-danger", t("mediaGallery.deleteLower"));
    del.onclick = () => {
      confirmDanger(t("mediaGallery.confirmDeleteBulk.title", { n, item: tn(cfg.itemKey, n) }),
        t("mediaGallery.confirmDeleteBulk.body"), t("mediaGallery.delete"), async () => {
          let deleted = 0, failed = 0;
          for (const name of [...state.selected]) {
            try { await apiDelete(name); deleted++; }
            catch (e) { failed++; toast(`${name}: ${e.message}`, true); }
          }
          toast(t("mediaGallery.deletedCount", { deleted, plural: tn(cfg.itemKey, deleted) })
            + (failed ? t("mediaGallery.andFailedSuffix", { failed }) : ""));
          state.selected.clear();
          refresh();
        });
    };

    const clear = el("button", "btn-secondary", t("mediaGallery.clearSelection"));
    clear.onclick = () => { state.selected.clear(); render(); };

    bar.append(move, del, clear);
  }

  function showDetail(item) {
    openModal(item.name, (body) => {
      cfg.buildDetailPreview(item, body, ctx);

      const actions = el("div", "actions");
      for (const btn of (cfg.extraActions ? cfg.extraActions(item, ctx) : [])) {
        actions.appendChild(btn);
      }

      if (cfg.reuse && item.meta && Object.keys(item.meta).length) {
        const reuse = el("button", "btn-secondary", t("mediaGallery.reuseSettings"));
        reuse.title = t("mediaGallery.reuseSettingsTitle", { noun: tn(cfg.itemKey, 1) });
        reuse.onclick = () => {
          keepPage();
          cfg.reuse(item);
          closeModal();
          toast(t("mediaGallery.reuseToast"));
        };
        actions.appendChild(reuse);
      }

      const dl = el("button", "btn-secondary", t("mediaGallery.downloadLower"));
      dl.onclick = () =>
        download(item.name).catch((e) => toast(t("mediaGallery.downloadFailed", { message: e.message }), true));
      actions.appendChild(dl);

      const copyPath = el("button", "btn-secondary", t("mediaGallery.copyPath"));
      copyPath.title = item.path || "";
      copyPath.onclick = async () => {
        const ok = await copyText(item.path || item.name);
        toast(ok ? t("mediaGallery.pathCopied") : t("chat.copyBlocked"), !ok);
      };
      actions.appendChild(copyPath);

      const rename = el("button", "btn-secondary", t("mediaGallery.rename"));
      rename.onclick = async () => {
        // promptText() reuses the shared #modal and replaces this detail
        // view's content, so every path except success re-opens the view.
        const newName = await promptText(t("mediaGallery.renamePromptLabel"), item.name);
        if (!newName || newName.trim() === item.name) { showDetail(item); return; }
        try {
          const name = await apiRename(item.name, newName.trim());
          toast(t("mediaGallery.renamed", { name }));
          closeModal();
          refresh();
        } catch (e) {
          toast(e.message || t("mediaGallery.renameFailed"), true);
          showDetail(item);
        }
      };
      actions.appendChild(rename);

      const move = el("button", "btn-secondary", t("mediaGallery.moveToFolder"));
      move.onclick = async () => {
        const dest = await pickDirectory(
          t("mediaGallery.moveSingleTitle", { noun: tn(cfg.itemKey, 1) }),
          localStorage.getItem(cfg.moveDestKey) || "");
        // pickDirectory() reuses the shared #modal, so a cancel or a failure
        // re-opens this detail view.
        if (!dest) { showDetail(item); return; }
        try {
          const path = await apiMove(item.name, dest);
          lsSetScoped(cfg.moveDestKey, dest);
          toast(t("mediaGallery.movedTo", { path }));
          closeModal();
          refresh();
        } catch (e) {
          toast(t("mediaGallery.moveFailed", { message: e.message }), true);
          showDetail(item);
        }
      };
      actions.appendChild(move);

      const del = el("button", "btn-secondary btn-danger", t("mediaGallery.deleteLower"));
      del.onclick = () => confirmDelete(item, true);
      actions.appendChild(del);

      body.appendChild(actions);

      if (item.meta && Object.keys(item.meta).length) {
        for (const [k, v] of Object.entries(item.meta)) {
          const row = el("div", "log-entry");
          row.appendChild(el("span", "t", k));
          row.appendChild(document.createTextNode(
            typeof v === "string" ? v : JSON.stringify(v)));
          body.appendChild(row);
        }
      }
    });
  }

  // The grid, bulk bar and empty state are painted from fetched data, not
  // marked up in index.html, so they are re-fetched and redrawn when the
  // interface language changes.
  onLanguageReload(() => { if (pluginReadable(cfg.slug === "imagine" ? "image" : cfg.slug)) refresh(); });

  return { refresh, render, showDetail, state, ctx };
}

/* ---- preview builders, one per medium ---------------------------------- */

/* Replace an unshowable preview with a warning icon and a reason. The card
   itself stays, keeping its checkbox, metadata and actions. */
function previewFailed(wrap, why) {
  wrap.replaceChildren();
  wrap.classList.add("thumb-failed");
  wrap.appendChild(iconEl("warning", "audio-ic"));
  wrap.appendChild(el("div", "audio-tags", why));
}

/** Image: the file IS the thumbnail. */
export function imagePreview(item, ctx) {
  const wrap = el("div", "thumb-face");
  const img = document.createElement("img");
  img.addEventListener("error", () => previewFailed(wrap, t("mediaGallery.previewUnavailable")));
  ctx.fileURL(item.name, img, "load")
    .then((url) => (img.src = url))
    .catch(() => previewFailed(wrap, t("mediaGallery.imageLoadFailed")));
  wrap.appendChild(img);
  return wrap;
}

/** Video: a first frame painted by the browser. `preload="metadata"` fetches
 *  enough to decode, then seeks just past zero. Muted and playsinline. */
export function videoPreview(item, ctx) {
  const wrap = el("div", "thumb-face");
  const v = document.createElement("video");
  v.preload = "metadata";
  v.muted = true;
  v.playsInline = true;
  v.addEventListener("loadedmetadata", () => {
    // Assigning a non-finite currentTime throws, so only seek on a finite,
    // non-zero duration.
    if (Number.isFinite(v.duration) && v.duration > 0) {
      try { v.currentTime = Math.min(0.1, v.duration / 2); } catch { /* keep frame 0 */ }
    }
  });
  v.addEventListener("error", () => previewFailed(wrap, t("mediaGallery.previewUnavailable")));
  ctx.fileURL(item.name, v, "loadeddata")
    .then((url) => (v.src = url))
    .catch(() => previewFailed(wrap, t("mediaGallery.clipLoadFailed")));
  wrap.appendChild(v);
  wrap.appendChild(el("span", "thumb-badge", durationLabel(item) || t("mediaGallery.clipBadgeFallback")));
  return wrap;
}

/** Music: the card shows the track's tags plus a play control that plays it
 *  inline. */
export function musicPreview(item, ctx) {
  const wrap = el("div", "thumb-face thumb-audio");
  wrap.appendChild(iconEl("music", "audio-ic"));
  const tags = item.meta?.tags || item.name;
  wrap.appendChild(el("div", "audio-tags", tags));

  let player = null;
  const play = el("button", "audio-play");
  play.type = "button";
  play.title = t("mediaGallery.playTrack");
  play.appendChild(iconEl("play", "btn-ic"));
  const stop = () => {
    if (!player) return;
    player.pause();
    if (player.dataset.url) {
      URL.revokeObjectURL(player.dataset.url);
      _cardURLs.delete(player.dataset.url);
    }
    player.remove();
    player = null;
    play.replaceChildren(iconEl("play", "btn-ic"));
    play.title = t("mediaGallery.playTrack");
  };
  play.onclick = async (e) => {
    e.stopPropagation();               // the card itself opens the detail view
    if (player) { stop(); return; }
    play.disabled = true;
    try {
      const url = await fetchImageURL(
        `/api/${ctx.slug}/file/${encodeURIComponent(item.name)}`);
      player = document.createElement("audio");
      player.controls = true;
      player.autoplay = true;
      player.dataset.url = url;
      player.dataset.downloadName = item.name;
      _cardURLs.add(url);
      player.className = "audio-inline";
      player.onclick = (ev) => ev.stopPropagation();
      reportMediaLoadFailure(player, "music.playFailed", stop);
      player.src = url;
      wrap.appendChild(player);
      play.replaceChildren(iconEl("stop", "btn-ic"));
      play.title = t("mediaGallery.stopTrack");
    } catch (err) {
      toast(t("mediaGallery.trackLoadFailed", { message: err.message }), true);
    } finally {
      play.disabled = false;
    }
  };
  wrap.appendChild(play);

  const badge = durationLabel(item);
  if (badge) wrap.appendChild(el("span", "thumb-badge", badge));
  return wrap;
}

/** "2:05" from a track's duration, "5s" from a clip's, else "". */
export function durationLabel(item) {
  const m = item.meta || {};
  const secs = Number(m.duration_seconds ?? m.seconds);
  if (!Number.isFinite(secs) || secs <= 0) return "";
  if (secs < 60) return `${Math.round(secs)}s`;
  return `${Math.floor(secs / 60)}:${String(Math.round(secs % 60)).padStart(2, "0")}`;
}

/* The detail modal's blob: URL. At most one is live: it is released when the
   next one is minted and when any gallery re-renders. */
let _detailURL = null;

/* blob: URLs of the inline card players, released on the next render. */
const _cardURLs = new Set();

export function releaseDetailURL() {
  if (_detailURL) { URL.revokeObjectURL(_detailURL); _detailURL = null; }
  for (const u of _cardURLs) URL.revokeObjectURL(u);
  _cardURLs.clear();
}

/** Modal preview for a playable medium: a real, controllable player. *playFailedKey*
 *  and *loadFailedKey* are the catalog keys of the sentences for a file that does
 *  not play or cannot be fetched. */
export function playerDetail(tag, playFailedKey, loadFailedKey) {
  return (item, body, ctx) => {
    const player = document.createElement(tag);
    player.controls = true;
    player.style.width = "100%";
    player.dataset.downloadName = item.name;
    ctx.reportMediaLoadFailure(player, playFailedKey);
    fetchImageURL(`/api/${ctx.slug}/file/${encodeURIComponent(item.name)}`)
      .then((url) => {
        releaseDetailURL();
        _detailURL = url;
        player.src = url;
      })
      .catch((e) => toast(t(loadFailedKey, { message: e.message }), true));
    body.appendChild(player);
  };
}

/* ---- a running job started elsewhere (the chat's /generate-* commands) ---- */

/** The newest running job of *kind* ("imagine", "music", "video") that this
 *  caller may see, from GET /api/activity, or null when there is none or the
 *  list cannot be read. */
export async function runningJobOf(kind) {
  try {
    const r = await fetch("/api/activity", { headers: authHeaders() });
    if (!r.ok) return null;
    const ops = ((await r.json()) || {}).operations || [];
    const running = ops.filter((o) => o && o.kind === kind && o.status === "running" && o.id);
    running.sort((a, b) => (b.created_at || 0) - (a.created_at || 0));
    return running[0] || null;
  } catch {
    return null;
  }
}

/** A page's one followed job. `run(work)` marks the page busy for *work* (an
 *  async function) and returns its result; `adopt(kind, follow)` follows the
 *  newest running job of *kind* through `follow(jobId)` when the page follows
 *  none, so a job started from the chat shows on its page too. A job id is
 *  adopted at most once per page load. */
export function createJobFollower() {
  let busy = false;
  let looking = false;
  const followed = new Set();
  async function run(work) {
    busy = true;
    try { return await work(); } finally { busy = false; }
  }
  async function adopt(kind, follow) {
    if (busy || looking) return;
    looking = true;
    let job;
    try { job = await runningJobOf(kind); } finally { looking = false; }
    if (!job || busy || followed.has(job.id)) return;
    followed.add(job.id);
    await run(() => follow(job.id));
  }
  return { run, adopt, get busy() { return busy; } };
}

/* ---- per-plugin "reload chat model after generating" toggle ------------- */

/* POST /v1/media/config/<plugin> {"reload_after": bool} writes the per-plugin
   key, which takes precedence over the legacy global reload_llm_after_imagine.
   A plugin with no per-plugin value falls back to that global. */

/* Binding makes no network request: it only attaches the change handler. The
   value is read in each gallery's beforeRefresh, once its page is opened and
   bootAuthProbe has confirmed this client is authed. */
export function bindReloadToggle(plugin, checkboxId) {
  const box = $(checkboxId);
  if (!box) return;

  box.onchange = async () => {
    const value = box.checked;
    try {
      const r = await fetch(`/v1/media/config/${plugin}`, {
        method: "POST", headers: authHeaders(),
        body: JSON.stringify({ reload_after: value }),
      });
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
      toast(value ? t("mediaGallery.reloadOn") : t("mediaGallery.reloadOff"));
    } catch (e) {
      toast(t("mediaGallery.saveSettingFailed", { message: e.message }), true);
      box.checked = !value;      // revert: the write failed
    }
  };
}

/** Re-read the RESOLVED value (per-plugin override, else the legacy global). */
export async function refreshReloadToggle(plugin, checkboxId) {
  const box = $(checkboxId);
  if (!box) return;
  try {
    const r = mayDo("readSettings") ? await fetch("/v1/media/config", { headers: authHeaders() }) : NOT_ASKED;
    if (!r.ok) return;                       // leave the last known state alone
    const data = await r.json();
    const entry = (data.plugins || []).find((p) => p.plugin === plugin);
    const field = (entry?.fields || []).find((f) => f.key === "reload_after");
    if (field && typeof field.value === "boolean") box.checked = field.value;
  } catch { /* ignored - keep the current state */ }
}
