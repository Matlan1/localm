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

const MAX_FILES = 5;

let _blackoutIo = {};
/** Supply loadImage and makeCanvas to every blackout (a test's stand-ins). */
export function setBlackoutIo(io) { _blackoutIo = io || {}; }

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

async function _postFile(name, data_b64, group, replaces) {
  const body = { name, data_b64, group };
  if (replaces) body.replaces = replaces;
  const r = await fetch("/api/bug-report/attachments", {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify(body),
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

const FILE_LINE = /^- .+ \((?:image\/(?:png|jpeg)|text\/plain), \d+ bytes, sha256 ([0-9a-f]{64}), uploaded when the report is sent\)$/;
const LINE_BREAK = /\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]/;

/** The digests of the files a report text still lists: a whole line of the exact file-line
 *  shape, the rule the sender applies. */
export function listedFileDigests(markdown) {
  const out = new Set();
  for (const line of String(markdown || "").split(LINE_BREAK)) {
    const m = FILE_LINE.exec(line);
    if (m) out.add(m[1]);
  }
  return out;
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
  const opener = document.activeElement;
  const onKey = (ev) => { if (ev.key === "Escape") close(); };
  const close = () => {
    document.removeEventListener("keydown", onKey, true);
    overlay.remove();
    if (opener && typeof opener.focus === "function" && document.contains(opener)) opener.focus();
  };
  undo.onclick = () => { rects.pop(); const m = marks.pop(); if (m) m.remove(); };
  cancel.onclick = close;
  apply.onclick = async () => {
    apply.disabled = true;
    const done = rects.length ? await onApply(rects) : true;
    if (done) close();
    else apply.disabled = false;
  };
  buttons.append(apply, undo, cancel);
  overlay.append(help, stage, buttons);
  document.body.append(overlay);
  document.addEventListener("keydown", onKey, true);
  apply.focus();
}

/** One card's attachment area. *prefix* names its elements (``<prefix>-attach-list``,
 *  ``-attach-warning``, ``-attach-pick``, ``-attach-input``, ``-attach-hint`` and the
 *  review box ``<prefix>-review-pictures``); *cardId* is the card that takes drops and
 *  pastes. The staged files are { id, name, kind, mime, bytes, redactions, note,
 *  sendable, reason, preview }, in the order they were added. */
export function createAttachmentArea(prefix, cardId) {
  let staged = [];
  let reviewed = [];
  let restoring = null;
  let leaveOutRetry = null;
  const removed = new Set();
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

    /** After a send was refused because a file cannot be sent: show one button that leaves
     *  those files out and runs *retry* (the action the person pressed) again. */
    offerLeaveOut(retry) {
      leaveOutRetry = retry;
      area.render();
    },

    /** The staged files as { name, kind, src | text, sha256 }, for the review panel: a
     *  picture with its safe data URL, a text file with its cleaned text. */
    files() {
      return staged.flatMap((f) => {
        if (f.kind === "image" && SAFE_IMAGE_SRC.test(f.preview || "")) {
          return [{ name: f.name, kind: "image", src: f.preview, sha256: f.sha256 }];
        }
        if (f.kind === "text") return [{ name: f.name, kind: "text", text: f.preview || "", sha256: f.sha256 }];
        return [];
      });
    },

    /** Show *files* (from files()) in the review box, or hide it. */
    showReview(files) {
      reviewed = files || [];
      area.drawReview(reviewed);
    },

    /** Show only the files of the review box whose digest is still named in *markdown*,
     *  the report text as it now stands, since a file whose line was removed is not sent. */
    refreshReview(markdown) {
      const listed = listedFileDigests(markdown);
      reviewed = reviewed.filter((p) => p.sha256 && listed.has(p.sha256));
      area.drawReview(reviewed);
    },

    drawReview(files) {
      const box = at("review-files");
      if (!box) return;
      box.replaceChildren();
      const shown = (files || []).filter((p) => (p.kind === "text" ? typeof p.text === "string"
        : SAFE_IMAGE_SRC.test(p.src || "")));
      if (!shown.length) { box.hidden = true; return; }
      box.append(el("div", "sub", t("settings.bug.reviewFiles")));
      for (const p of shown) {
        if (p.kind === "text") {
          const details = el("details", "bug-review-file");
          details.append(el("summary", "", p.name), el("pre", "bug-attach-text", p.text));
          box.append(details);
        } else {
          const img = el("img", "bug-attach-thumb");
          img.alt = p.name;
          img.src = p.src;
          box.append(img);
        }
      }
      box.hidden = false;
    },

    clear() {
      staged = [];
      area.render();
    },

    /** Stage one File (or Blob with a name): the server cleans it, the list shows it. */
    async stageFile(file) {
      await area.ensureRestored();
      const name = file.name || "pasted-image.png";
      if (staged.length >= MAX_FILES) {
        toast(t("settings.bug.attach.failed",
          { name, message: t("settings.bug.attach.tooMany", { max: MAX_FILES }) }), true);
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
      removed.add(id);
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
     *  any other picture, and the server drops the old one in the same step; when the copy
     *  is refused the old picture stays staged and null is returned. *io* lets a test
     *  supply loadImage and makeCanvas. */
    async blackout(id, rects, io = _blackoutIo) {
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
        const data = await _postFile(base + ".png", url.slice(url.indexOf(",") + 1), prefix, id);
        const index = staged.findIndex((f) => f.id === id);
        if (index < 0) {
          await fetch("/api/bug-report/attachments/" + encodeURIComponent(data.id),
            { method: "DELETE", headers: authHeaders() });
          return null;
        }
        staged[index] = data;
        area.render();
        return data;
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
      } else if (f.checked === false) {
        row.append(el("div", "sub", t("settings.bug.attach.notChecked")));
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
      const list2 = at("attach-list");
      const unsendable = staged.filter((f) => !f.sendable);
      if (!unsendable.length) leaveOutRetry = null;
      if (list2 && leaveOutRetry) {
        const bar = el("div", "actions");
        const go = el("button", "btn-primary", t("settings.bug.attach.leaveOut"));
        go.type = "button";
        go.onclick = async () => {
          const retry = leaveOutRetry;
          leaveOutRetry = null;
          for (const f of unsendable) await area.remove(f.id);
          if (retry) await retry();
        };
        bar.append(go);
        list2.append(bar);
      }
    },

    /** Show again the files this card's group still has staged on the server, after a page
     *  reload, once: when the person first points at or focuses the card or adds a file, so
     *  nothing is requested while the page loads. A request to this localm server only that
     *  does not contact the bug-report server. */
    ensureRestored() {
      if (!restoring) restoring = area.restore();
      return restoring;
    },

    async restore() {
      try {
        const r = await fetch("/api/bug-report/attachments?group=" + encodeURIComponent(prefix),
          { headers: authHeaders() });
        if (!r.ok) return;
        const data = await r.json().catch(() => ({}));
        if (Array.isArray(data.files)) {
          const here = new Set(staged.map((f) => f.id));
          staged = [...data.files.filter((f) => !removed.has(f.id) && !here.has(f.id)), ...staged];
        }
      } catch (e) {
        console.warn("staged files could not be listed", e.message);
      }
      area.render();
    },

    /** Wire the picker, the drop area and paste on the card. Nothing is requested until the
     *  person points at or focuses the card or adds a file. */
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
      const show = () => {
        const hint = at("attach-hint");
        if (hint) hint.textContent = t("settings.bug.attach.hint", { max: MAX_FILES });
        area.render();
      };
      document.addEventListener("localm:language", show);
      show();
      card.addEventListener("focusin", () => area.ensureRestored());
      card.addEventListener("pointerenter", () => area.ensureRestored());
    },
  };
  return area;
}

const _bugArea = createAttachmentArea("bug", "sec-bugreport");

export function bugAttachmentIds() { return _bugArea.ids(); }
export function bugAttachmentsBlocked() { return _bugArea.blocked(); }
export function offerBugLeaveOut(retry) { return _bugArea.offerLeaveOut(retry); }
export function stagedBugAttachments() { return _bugArea.staged(); }
export function stagedFiles() { return _bugArea.files(); }
export function showReviewFiles(files) { return _bugArea.showReview(files); }
export function clearBugAttachments() { return _bugArea.clear(); }
export function stageFile(file) { return _bugArea.stageFile(file); }
export function stageFiles(files) { return _bugArea.stageFiles(files); }
export function removeBugAttachment(id) { return _bugArea.remove(id); }
export function applyBlackout(id, rects, io) { return _bugArea.blackout(id, rects, io); }
export function renderBugAttachments() { return _bugArea.render(); }
export function initBugAttachments() { return _bugArea.init(); }
