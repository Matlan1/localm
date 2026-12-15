// SPDX-License-Identifier: AGPL-3.0-or-later
// Files attached to a bug report, feedback or suggestion in Settings: pick, drop or
// paste a file, the server cleans it and returns what the report will carry, the list
// shows that result, and the saved text is built from the staged ids. A picture can be
// blacked out by hand. Each card has its own area (createAttachmentArea); the bug
// report's is the one the named exports below act on.

import { $, authHeaders, el, fmtBytes, toast } from "./helpers.js";
import { t } from "./i18n.js";

const SAFE_IMAGE_SRC = /^data:image\/(?:png|jpeg);base64,[A-Za-z0-9+/]*={0,2}$/;
const TEXT_PREVIEW_CHARS = 1200;

let _capability = { text: true, images: false, reason: "", max_files: 5 };
let _capabilityRead = null;

/** Read what the server can carry once; every area shares the answer. */
function _readCapability() {
  if (!_capabilityRead) {
    _capabilityRead = (async () => {
      try {
        const r = await fetch("/api/bug-report/attachments/capability", { headers: authHeaders() });
        if (r.ok) _capability = { ..._capability, ...(await r.json()) };
      } catch (_e) {
        // An unreadable capability answer leaves the defaults in place.
      }
    })();
  }
  return _capabilityRead;
}

function _readBuffer(file) {
  if (typeof file.arrayBuffer === "function") return file.arrayBuffer();
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error);
    reader.readAsArrayBuffer(file);
  });
}

function _b64(buffer) {
  const bytes = new Uint8Array(buffer);
  let bin = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  }
  return btoa(bin);
}

async function _postFile(name, data_b64, group) {
  const r = await fetch("/api/bug-report/attachments", {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify({ name, data_b64, group }),
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || r.statusText);
  return data;
}

function _loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new window.Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(t("settings.bug.attach.imageUnreadable")));
    img.src = src;
  });
}

/** The hand-drawn blackout editor for the picture *item*; *onApply* gets the drawn rects. */
function _openBlackoutEditor(item, onApply) {
  if (!item || !SAFE_IMAGE_SRC.test(item.preview)) return;
  const overlay = el("div", "bug-attach-editor");
  overlay.setAttribute("role", "dialog");
  overlay.setAttribute("aria-modal", "true");
  overlay.setAttribute("aria-label", t("settings.bug.attach.blackoutTitle", { name: item.name }));
  const help = el("div", "sub", t("settings.bug.attach.blackoutHelp"));
  const stage = el("div", "bug-attach-editor-stage");
  const img = new window.Image();
  img.alt = item.name;
  img.src = item.preview;
  const layer = el("div", "bug-attach-editor-layer");
  stage.append(img, layer);
  const rects = [];
  const marks = [];
  let start = null;
  let live = null;
  const point = (ev) => {
    const box = img.getBoundingClientRect();
    return { x: Math.min(Math.max(ev.clientX - box.left, 0), box.width),
             y: Math.min(Math.max(ev.clientY - box.top, 0), box.height), box };
  };
  const place = (node, a, b) => {
    node.style.left = Math.min(a.x, b.x) + "px";
    node.style.top = Math.min(a.y, b.y) + "px";
    node.style.width = Math.abs(a.x - b.x) + "px";
    node.style.height = Math.abs(a.y - b.y) + "px";
  };
  layer.addEventListener("pointerdown", (ev) => {
    start = point(ev);
    live = el("div", "bug-attach-mark");
    layer.append(live);
    place(live, start, start);
  });
  layer.addEventListener("pointermove", (ev) => {
    if (start && live) place(live, start, point(ev));
  });
  const finish = (ev) => {
    if (!start || !live) return;
    const end = point(ev);
    const box = end.box;
    const sx = (img.naturalWidth || box.width) / (box.width || 1);
    const sy = (img.naturalHeight || box.height) / (box.height || 1);
    const w = Math.abs(end.x - start.x) * sx;
    const h = Math.abs(end.y - start.y) * sy;
    if (w >= 2 && h >= 2) {
      rects.push({ x: Math.min(start.x, end.x) * sx, y: Math.min(start.y, end.y) * sy, w, h });
      marks.push(live);
    } else {
      live.remove();
    }
    start = null;
    live = null;
  };
  layer.addEventListener("pointerup", finish);
  const buttons = el("div", "actions");
  const apply = el("button", "btn-primary", t("settings.bug.attach.blackoutApply"));
  const undo = el("button", "btn-secondary", t("settings.bug.attach.blackoutUndo"));
  const cancel = el("button", "btn-secondary", t("settings.bug.attach.blackoutCancel"));
  for (const b of [apply, undo, cancel]) b.type = "button";
  undo.onclick = () => { rects.pop(); const m = marks.pop(); if (m) m.remove(); };
  cancel.onclick = () => overlay.remove();
  apply.onclick = async () => {
    apply.disabled = true;
    if (rects.length) await onApply(rects);
    overlay.remove();
  };
  buttons.append(apply, undo, cancel);
  overlay.append(help, stage, buttons);
  document.body.append(overlay);
  apply.focus();
}

/** One card's attachment area. *prefix* names its elements (``<prefix>-attach-list``,
 *  ``-attach-warning``, ``-attach-pick``, ``-attach-input``, ``-attach-hint`` and the
 *  review box ``<prefix>-review-pictures``); *cardId* is the card that takes drops and
 *  pastes. The staged files are { id, name, kind, mime, bytes, redactions, note,
 *  sendable, reason, preview }, in the order they were added. */
export function createAttachmentArea(prefix, cardId) {
  let staged = [];
  const at = (part) => $(`${prefix}-${part}`);

  const area = {
    ids() {
      return staged.map((f) => f.id);
    },

    /** The message naming the staged files that cannot be sent yet, or "" when every one can. */
    blocked() {
      const names = staged.filter((f) => !f.sendable).map((f) => f.name);
      return names.length ? t("settings.bug.attach.blockedToast", { name: names.join(", ") }) : "";
    },

    staged() {
      return staged.slice();
    },

    /** The staged pictures as { name, src }, for the review panel; only safe data URLs. */
    pictures() {
      return staged.filter((f) => f.kind === "image" && SAFE_IMAGE_SRC.test(f.preview || ""))
        .map((f) => ({ name: f.name, src: f.preview }));
    },

    /** Show *pictures* ({ name, src }) in the review box, or hide it. */
    showReview(pictures) {
      const box = at("review-pictures");
      if (!box) return;
      box.replaceChildren();
      const safe = (pictures || []).filter((p) => SAFE_IMAGE_SRC.test(p.src || ""));
      if (!safe.length) { box.hidden = true; return; }
      box.append(el("div", "sub", t("settings.bug.reviewPictures")));
      for (const p of safe) {
        const img = el("img", "bug-attach-thumb");
        img.alt = p.name;
        img.src = p.src;
        box.append(img);
      }
      box.hidden = false;
    },

    clear() {
      staged = [];
      area.render();
    },

    /** Stage one File (or Blob with a name): the server cleans it, the list shows it. */
    async stageFile(file) {
      const name = file.name || "pasted-image.png";
      if (staged.length >= (_capability.max_files || 5)) {
        toast(t("settings.bug.attach.failed",
          { name, message: t("settings.bug.attach.tooMany", { max: _capability.max_files }) }), true);
        return null;
      }
      try {
        const data = await _postFile(name, _b64(await _readBuffer(file)), prefix);
        staged.push(data);
        area.render();
        return data;
      } catch (e) {
        toast(t("settings.bug.attach.failed", { name, message: e.message }), true);
        return null;
      }
    },

    async stageFiles(files) {
      for (const file of Array.from(files || [])) await area.stageFile(file);
    },

    async remove(id) {
      staged = staged.filter((f) => f.id !== id);
      area.render();
      try {
        await fetch("/api/bug-report/attachments/" + encodeURIComponent(id),
          { method: "DELETE", headers: authHeaders() });
      } catch (e) {
        toast(t("settings.bug.attach.failed", { name: id, message: e.message }), true);
      }
    },

    /** Replace the staged picture *id* with a copy whose *rects* ({x, y, w, h} in the
     *  picture's own pixels) are black. The copy goes through the server's cleaning like
     *  any other picture, and the old one is dropped. *io* lets a test supply loadImage
     *  and makeCanvas. */
    async blackout(id, rects, io = {}) {
      const item = staged.find((f) => f.id === id);
      if (!item || item.kind !== "image" || !SAFE_IMAGE_SRC.test(item.preview)) return null;
      const loadImage = io.loadImage || _loadImage;
      const makeCanvas = io.makeCanvas || (() => document.createElement("canvas"));
      const img = await loadImage(item.preview);
      const canvas = makeCanvas();
      canvas.width = img.naturalWidth || img.width;
      canvas.height = img.naturalHeight || img.height;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(img, 0, 0);
      ctx.fillStyle = "#000";
      for (const r of rects) ctx.fillRect(r.x, r.y, r.w, r.h);
      const url = canvas.toDataURL("image/png");
      const base = item.name.replace(/\.[^.]+$/, "");
      try {
        const data = await _postFile(base + ".png", url.slice(url.indexOf(",") + 1), prefix);
        const index = staged.findIndex((f) => f.id === id);
        if (index >= 0) staged[index] = data;
        const stale = index >= 0 ? id : data.id;
        await fetch("/api/bug-report/attachments/" + encodeURIComponent(stale),
          { method: "DELETE", headers: authHeaders() });
        area.render();
        return index >= 0 ? data : null;
      } catch (e) {
        toast(t("settings.bug.attach.failed", { name: item.name, message: e.message }), true);
        return null;
      }
    },

    row(f) {
      const row = el("div", "bug-attach-row");
      row.setAttribute("role", "listitem");
      const head = el("div", "bug-attach-name");
      head.append(el("strong", "", f.name), el("span", "sub", " " + fmtBytes(f.bytes)));
      row.append(head);
      const facts = [f.note];
      if (f.redactions) facts.push(t("settings.bug.attach.replaced", { n: f.redactions }));
      row.append(el("div", "sub", facts.filter(Boolean).join(". ")));
      if (f.kind === "image" && SAFE_IMAGE_SRC.test(f.preview || "")) {
        const img = el("img", "bug-attach-thumb");
        img.alt = f.name;
        img.src = f.preview;
        row.append(img);
      } else if (f.kind === "text") {
        const text = f.preview || "";
        const pre = el("pre", "bug-attach-text",
          text.length > TEXT_PREVIEW_CHARS ? text.slice(0, TEXT_PREVIEW_CHARS) + "\n..." : text);
        row.append(pre);
      }
      if (!f.sendable) {
        const why = el("div", "sub warn", t("settings.bug.attach.notSendable", { reason: f.reason }));
        why.setAttribute("role", "alert");
        row.append(why);
      }
      const actions = el("div", "actions");
      if (f.kind === "image") {
        const b = el("button", "btn-secondary", t("settings.bug.attach.blackout"));
        b.type = "button";
        b.onclick = () => _openBlackoutEditor(f, (rects) => area.blackout(f.id, rects));
        actions.append(b);
      }
      const rm = el("button", "btn-secondary", t("settings.bug.attach.remove"));
      rm.type = "button";
      rm.setAttribute("aria-label", t("settings.bug.attach.removeLabel", { name: f.name }));
      rm.onclick = () => area.remove(f.id);
      actions.append(rm);
      row.append(actions);
      return row;
    },

    render() {
      const list = at("attach-list");
      if (list) list.replaceChildren(...staged.map(area.row));
      const warn = at("attach-warning");
      if (warn) warn.hidden = staged.length === 0;
    },

    /** Wire the picker, the drop area and paste on the card, and read what the server
     *  can carry. */
    async init() {
      const pick = at("attach-pick"), input = at("attach-input"), card = $(cardId);
      if (!pick || !input || !card) return;
      pick.onclick = () => input.click();
      input.onchange = async () => {
        const files = Array.from(input.files || []);
        input.value = "";
        await area.stageFiles(files);
      };
      card.addEventListener("dragover", (ev) => {
        if (ev.dataTransfer && Array.from(ev.dataTransfer.types || []).includes("Files")) ev.preventDefault();
      });
      card.addEventListener("drop", async (ev) => {
        const files = ev.dataTransfer && ev.dataTransfer.files;
        if (!files || !files.length) return;
        ev.preventDefault();
        await area.stageFiles(files);
      });
      card.addEventListener("paste", async (ev) => {
        const files = ev.clipboardData && ev.clipboardData.files;
        if (!files || !files.length) return;
        ev.preventDefault();
        await area.stageFiles(files);
      });
      await _readCapability();
      const hint = at("attach-hint");
      if (hint) hint.textContent = t("settings.bug.attach.hint", { max: _capability.max_files });
      area.render();
    },
  };
  return area;
}

const _bugArea = createAttachmentArea("bug", "sec-bugreport");

export function bugAttachmentIds() { return _bugArea.ids(); }
export function bugAttachmentsBlocked() { return _bugArea.blocked(); }
export function stagedBugAttachments() { return _bugArea.staged(); }
export function stagedPictures() { return _bugArea.pictures(); }
export function showReviewPictures(pictures) { return _bugArea.showReview(pictures); }
export function clearBugAttachments() { return _bugArea.clear(); }
export function stageFile(file) { return _bugArea.stageFile(file); }
export function stageFiles(files) { return _bugArea.stageFiles(files); }
export function removeBugAttachment(id) { return _bugArea.remove(id); }
export function applyBlackout(id, rects, io) { return _bugArea.blackout(id, rects, io); }
export function renderBugAttachments() { return _bugArea.render(); }
export function initBugAttachments() { return _bugArea.init(); }
