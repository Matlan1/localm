// SPDX-License-Identifier: AGPL-3.0-or-later
/* The memory window: the memories one by one, with adding, editing, deleting and its
 * way back, suggestions, learning from the open conversation, and the download of the
 * search model. */

import { currentConv, saveConversations } from "./chat.js";
import { $, authHeaders, cancelJob, el, openModal, streamJob, toast } from "./helpers.js";
import { currentLanguage, t, tn } from "./i18n.js";
import { iconEl } from "./icons.js";
import { memory, memoryConversation, memoryRefusal, privateChatHeader, refreshMemory } from "./settings-perf.js";

/** Characters and lines from which on only the first lines of a memory are shown. */
const LONG_CHARS = 280;
const LONG_LINES = 3;

/** The window that is open or was last open. */
let win = null;
/** The download of the search model, kept while the window is closed:
 *  {state: "running" | "stopped" | "failed", job, done, total, why}. */
let download = null;
/** True once "Not now" was pressed on this page. */
let offerDismissed = false;

const isOpen = (w) => w === win && w.root.isConnected && $("modal").style.display !== "none";

/** Sends one request to /api/memory + *path* and returns the answer. Throws the reason of
 *  a refusal in the language of the page, with its `status`. */
async function send(method, path, body) {
  const r = await fetch("/api/memory" + path, {
    method, headers: authHeaders(privateChatHeader()),
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) {
    const e = r.status === 413 && !data.too_long
      ? new Error(t("memory.window.full")) : memoryRefusal(data, r);
    e.status = r.status;
    throw e;
  }
  return data;
}

/** How long ago the epoch seconds *ts* are, in whole days, weeks, months or years. */
export function memoryAge(ts) {
  if (!(ts > 0)) return "";
  const day = (d) => Date.UTC(d.getFullYear(), d.getMonth(), d.getDate()) / 864e5;
  const days = Math.max(0, day(new Date()) - day(new Date(ts * 1000)));
  const [n, unit] = days < 7 ? [days, "day"] : days < 30 ? [Math.floor(days / 7), "week"]
    : days < 365 ? [Math.floor(days / 30), "month"] : [Math.floor(days / 365), "year"];
  return new Intl.RelativeTimeFormat(currentLanguage(), { numeric: "auto" }).format(-n, unit);
}

const number = (n) => Number(n).toLocaleString(currentLanguage());
const megabytes = (n) => number(Math.round(n / 1e6));
const isLong = (text) => text.length > LONG_CHARS || text.split("\n").length > LONG_LINES;

/** The line below the memory *item*: who it is from and since when. */
function originLine(w, item) {
  const when = memoryAge(item.created);
  const key = item.kind === "episodic" ? "summary" : item.source === "synth" ? "learned"
    : item.source === "import" ? "imported" : "fromYou";
  let line = t("memory.window." + key, { when });
  if (w.fresh.has(item.id)) line = t("memory.window.new", { line });
  return isLong(item.text) ? t("memory.window.long", { line, count: number(item.text.length) }) : line;
}

function button(label, className, onclick, act) {
  const b = el("button", className, label);
  b.type = "button";
  b.onclick = onclick;
  b.dataset.act = act;
  return b;
}
const main = (label, fn, act) => button(label, "btn-primary mem-btn", fn, act);
const other = (label, fn, act) => button(label, "btn-secondary mem-btn", fn, act);
const quiet = (label, fn, act) => button(label, "btn-secondary mem-text", fn, act);

/** A question or a suggestion with its buttons. */
function aside(children, buttons, id) {
  const box = el("div", "mem-ask");
  if (id) box.id = id;
  const row = el("div", "mem-buttons");
  row.append(...buttons);
  box.append(...children, row);
  return box;
}

/** The row of the memory *id*, or of the deleted one with *attr* "gone". */
const rowOf = (w, id, attr = "id") =>
  [...w.root.querySelectorAll(`[data-${attr}]`)].find((r) => r.dataset[attr] === id);

/** Brings the memory *id* into view and, with *focus*, puts the focus on its first button. */
function show(w, id, focus = true) {
  const row = rowOf(w, id);
  if (!row) return;
  if (row.scrollIntoView) row.scrollIntoView({ block: "nearest" });
  const first = focus && row.querySelector("button");
  if (first) first.focus({ preventScroll: true });
}

/* ---- the boxes for typing ---- */

/** The box *key* ("new" or the id of a memory) of the window *w*, made with *text* when it
 *  is not there yet. It stays the same element until it is saved or cancelled. */
function openBox(w, key, text = "", example = "") {
  if (w.boxes.has(key)) return w.boxes.get(key);
  const node = el("div", "mem-box");
  const ta = el("textarea");
  ta.value = text;
  ta.rows = Math.min(16, Math.max(4, Math.ceil(text.length / 70) + 1));
  ta.placeholder = example;
  ta.setAttribute("aria-label", t(key === "new" ? "memory.window.add" : "memory.window.edit"));
  const error = el("div", "mem-error");
  error.setAttribute("role", "alert");
  const count = el("span", "mem-count");
  const save = main(t("settings.save"), () => saveBox(w, key), "save");
  const row = el("div", "mem-buttons");
  row.append(save);
  const foot = el("div", "mem-foot");
  foot.append(count, row);
  node.append(ta, error, foot);
  const limit = Math.max(memory.limit, text.length);
  const box = { node, ta, error, row, start: text, busy: false, cancel: null };
  box.check = () => {
    const n = ta.value.trim().length;
    count.textContent = n ? t("memory.window.count", { count: number(n), limit: number(memory.limit) })
      : t("memory.window.upTo", { limit: number(memory.limit) });
    count.classList.toggle("over", n > limit);
    save.disabled = box.busy || !n || n > limit;
  };
  box.changed = () => ta.value.trim() !== box.start.trim();
  ta.oninput = box.check;
  box.check();
  w.boxes.set(key, box);
  return box;
}

/** Puts "Cancel" before "Save" in the box *key* once. */
function withCancel(w, key) {
  const box = w.boxes.get(key);
  if (!box.cancel) {
    box.cancel = other(t("common.modal.cancel"), () => {
      w.boxes.delete(key);
      draw(w);
      show(w, key);
    }, "cancel");
    box.row.prepend(box.cancel);
  }
  return box;
}

/** Moves what was typed for memories that are gone into the box for a new one. Returns
 *  whether there was any. */
function rescueTyped(w) {
  let moved = false;
  for (const [key, box] of [...w.boxes]) {
    if (key === "new" || memory.items.some((i) => i.id === key)) continue;
    w.boxes.delete(key);
    if (!box.changed()) continue;
    const fresh = openBox(w, "new");
    fresh.ta.value = [fresh.ta.value.trim(), box.ta.value.trim()].filter(Boolean).join("\n\n");
    fresh.check();
    moved = true;
  }
  return moved;
}

async function saveBox(w, key) {
  const box = w.boxes.get(key);
  const text = box.ta.value.trim();
  if (!text || box.busy) return;
  box.busy = true;
  box.error.textContent = "";
  box.check();
  let id = key;
  try {
    if (key === "new") {
      const data = await send("POST", "/append", { text });
      id = data.id;
      say(w, data.status === "exists" ? t("memory.window.exists") : "");
    } else {
      await send("PATCH", "/" + encodeURIComponent(key), { text });
      say(w, "");
      const own = memory.corrections.find((c) => c.target_id === key && w.ownWords.has(c.id));
      if (own) await send("POST", `/corrections/${encodeURIComponent(own.id)}/reject`);
    }
    w.boxes.delete(key);
  } catch (e) {
    box.busy = false;
    box.check();
    if (e.status !== 404 || key === "new") {
      box.error.textContent = t("memory.couldNotSave", { message: e.message });
      if (isOpen(w)) box.ta.focus(); else toast(box.error.textContent, true);
      return;
    }
  }
  await reload(w);
  show(w, id);
}

/** Runs *action* unless another change of the memories in the window *w* is under way, so a
 *  second click does nothing. */
async function once(w, action) {
  if (w.changing) return;
  w.changing = true;
  try { await action(); } finally { w.changing = false; }
}

/* ---- deleting ---- */

const remove = (w, item) => once(w, async () => {
  w.deleting = "";
  try {
    const data = await send("DELETE", "/" + encodeURIComponent(item.id));
    if (data.item && memory.writable) w.deleted.push({ item: data.item, next: data.next || null });
    say(w, data.suggestions_lost ? t("memory.suggestionsLost") : "");
  } catch (e) {
    say(w, t("memory.window.notDeleted", { message: e.message }), true);
  }
  await reload(w);
  const gone = rowOf(w, item.id, "gone");
  if (gone) gone.querySelector("button").focus();
});

/** Puts the deleted memory *gone* back before the next one that is still there. */
const putBack = (w, gone) => once(w, async () => {
  const entries = inOrder(w);
  const after = entries.slice(entries.findIndex((e) => e.gone === gone) + 1).find((e) => e.item);
  try {
    await send("POST", "/back", { ...gone.item, next: after ? after.id : null });
    w.deleted.splice(w.deleted.indexOf(gone), 1);
    say(w, "");
  } catch (e) {
    say(w, t("memory.window.notBack", { message: e.message }), true);
  }
  await reload(w);
  show(w, gone.item.id);
});

/* ---- suggestions ---- */

const answer = (w, suggestion, accept) => once(w, async () => {
  try {
    await send("POST", `/corrections/${encodeURIComponent(suggestion.id)}/${accept ? "accept" : "reject"}`);
    say(w, "");
  } catch (e) {
    say(w, t("memory.updateFailed", { message: e.message }), true);
  }
  await reload(w);
});

/** The sentences of the texts *before* and *after* in which they differ, with "..." where
 *  something is left out; short texts whole. */
export function changedPassage(before, after) {
  if (!isLong(before) && !isLong(after)) return [before, after];
  const sentences = (text) => text.match(/[^.!?\n]*(?:[.!?]+(?=\s|$)|\n|$|[.!?])\s*/g).filter(Boolean);
  const a = sentences(before), b = sentences(after);
  let start = 0, end = 0;
  while (start < a.length && start < b.length && a[start] === b[start]) start++;
  while (end < a.length - start && end < b.length - start && a[a.length - 1 - end] === b[b.length - 1 - end]) end++;
  const cut = (list) => {
    const part = list.slice(start, list.length - end).join("").trim();
    return part ? [start ? "..." : "", part, end ? "..." : ""].filter(Boolean).join(" ") : "...";
  };
  return [cut(a), cut(b)];
}

function suggestionNode(w, c) {
  const gone = c.action === "delete";
  const parts = [el("div", "", t(gone ? "memory.window.noLongerTrue" : "memory.window.soundedDifferent"))];
  if (!gone) {
    const [before, after] = changedPassage(c.target_text || "", c.proposed_text || "");
    parts.push(el("div", "mem-old", before), el("div", "mem-new", after));
  }
  const buttons = [
    main(t(gone ? "memory.window.delete" : "memory.window.change"), () => answer(w, c, true), "accept"),
    other(t("memory.window.keep"), () => answer(w, c, false), "keep")];
  if (!w.boxes.has(c.target_id)) {
    buttons.push(other(t("memory.window.editMyself"), () => {
      w.ownWords.add(c.id);
      edit(w, memory.items.find((i) => i.id === c.target_id));
    }, "own"));
  }
  return aside(parts, buttons);
}

/* ---- learning from conversations ---- */

/** The marks of the user turns of *messages* that the button has read, those in an archive
 *  of earlier messages included. */
export function memoryMarks(messages) {
  const marks = new Set();
  for (const m of messages || []) {
    for (const mark of Array.isArray(m.memoryRead) ? m.memoryRead : []) marks.add(mark);
    if (Array.isArray(m.compacted)) for (const mark of memoryMarks(m.compacted)) marks.add(mark);
  }
  return [...marks];
}

/** Keeps *marks* in the conversation *conv*, with its last user message. */
function keepMarks(conv, marks) {
  const last = conv && (conv.messages || []).findLast((m) => m.role === "user");
  if (!last || !marks.length) return;
  last.memoryRead = [...new Set([...(last.memoryRead || []), ...marks])];
  saveConversations(conv);
}

/** Lets the model read what is new in the open conversation, or in the saved ones when it
 *  is empty, part by part until nothing is left, "Stop" is pressed or the window is
 *  closed. With *again* everything is read once more. */
async function learn(w, again = false) {
  if (w.learning) return;
  const conv = currentConv();
  w.asking = "";
  if (conv && conv.tabOnly) { say(w, t("memory.tabOnly")); draw(w); return; }
  const messages = memoryConversation(conv);
  const read = again ? [] : memoryMarks(conv && conv.messages);
  const known = new Set(memory.items.map((i) => i.id));
  const run = w.learning = { stop: false };
  let added = 0, rounds = 0, asks = false, failure = "", last = {};
  say(w, t("memory.synth.running"));
  draw(w);
  try {
    do {
      last = await send("POST", "/consolidate", { messages, read, again });
      asks = last.status === "ask";
      if (asks) break;
      rounds += 1;
      const marks = Array.isArray(last.read) ? last.read : [];
      read.push(...marks);
      keepMarks(conv, marks);
      added += last.added || 0;
      if (!last.more || !marks.length || last.archive_failed) break;
      say(w, t("memory.window.readingOn", { count: number(added) }));
      await reload(w);
    } while (!run.stop && isOpen(w));
  } catch (e) {
    failure = t("memory.synth.failed", { message: e.message });
  }
  w.learning = null;
  await refreshMemory();
  const fresh = memory.items.filter((i) => !known.has(i.id));
  for (const i of fresh) w.fresh.add(i.id);
  const nothingRead = asks && !rounds, byItself = fresh.some((i) => i.source === "synth");
  if (failure) say(w, failure, true);
  else if (nothingRead && byItself) say(w, t("memory.window.alreadyLearned"));
  else if (nothingRead && !again) {
    say(w, "");
    w.asking = messages.length ? "memory.window.readAgainAsk" : "memory.window.readAgainAskSaved";
  } else {
    const note = last.archive_failed ? t("memory.synth.archiveFailed")
      : last.evicted_user ? tn("memory.synth.evicted", last.evicted_user) : "";
    const said = last.status === "skipped"
      ? t(last.reason === "privacy" ? "memory.synth.privacy" : "memory.synth.nothingNew")
      : added ? tn("memory.synth.added", added) : last.more ? "" : t("memory.synth.noFacts");
    const rest = last.more && !last.archive_failed ? t("memory.window.stopped") : "";
    say(w, last.reason === "archive" ? note : [said, rest, note].filter(Boolean).join(" "), !!last.archive_failed);
  }
  draw(w);
  if (isOpen(w) && fresh.length) show(w, fresh[0].id, false);
}

/* ---- the search model ---- */

/** Follows the download *job* until it ends. */
async function follow(job, done = 0) {
  const mine = download = { state: "running", job, done, total: memory.embedderBytes, why: "" };
  redraw();
  let line = "";
  const end = await streamJob(job, (text) => { line = String(text || "").trim() || line; }, (ev) => {
    if (ev.total) Object.assign(mine, { done: ev.done || 0, total: ev.total });
    if (!mine.bar || !mine.bar.isConnected) return;
    mine.bar.value = mine.total ? mine.done / mine.total : 0;
    mine.text.textContent = downloadText(mine);
  });
  await refreshMemory();
  if (end.status === "done") {
    download = null;
    const text = t("memory.embedder.ready");
    if (win && isOpen(win)) say(win, text); else toast(text);
  } else if (end.status === "cancelled") {
    Object.assign(mine, { state: "stopped", done: memory.embedderPartial || mine.done });
  } else {
    Object.assign(mine, { state: "failed", why: line.replace(/^error:\s*/i, "") });
    if (!(win && isOpen(win))) toast(downloadText(mine), true);
  }
  redraw();
}

/** Starts the download of the search model, or goes on with a stopped one. */
async function startDownload() {
  offerDismissed = false;
  download = { state: "running", job: "", done: memory.embedderPartial, total: memory.embedderBytes, why: "" };
  redraw();
  try {
    const r = await fetch("/api/rag/embedding/download", { method: "POST", headers: authHeaders() });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || r.statusText);
    if (data.job_id) { await follow(data.job_id, memory.embedderPartial); return; }
    download = null;
    await refreshMemory();
  } catch (e) {
    download = { state: "failed", job: "", done: 0, total: 0, why: e.message };
  }
  redraw();
}

/** Finds a download that another window or an earlier load of the page started. */
async function findDownload() {
  if (download || !memory.canDownloadEmbedder) return;
  try {
    const r = await fetch("/api/activity", { headers: authHeaders() });
    const data = r.ok ? await r.json() : {};
    const job = (data.operations || []).find((o) => o.kind === "embedding-model-download" && o.status === "running");
    if (job && !download) await follow(job.id);
  } catch { /* the offer stays */ }
}

/** Why the download failed, in plain words where the reason is a known one. */
function downloadReason(said) {
  const inner = /^embedding model .*? download failed \((.*)\); lexical-only$/s.exec(said);
  const why = (inner ? inner[1] : said).trim().replace(/[.\s]+$/, "");
  if (/getaddrinfo|name resolution|connect|timed? ?out|max retries|unreachable|network is/i.test(why)) return t("memory.window.noConnection");
  if (/no space|disk full|errno 28/i.test(why)) return t("memory.window.noSpace");
  return why;
}

function downloadText(d) {
  const sizes = { done: megabytes(d.done), total: megabytes(d.total) };
  if (d.state === "running") return t(d.total ? "memory.window.downloading" : "memory.window.downloadStarts", sizes);
  if (d.state === "stopped") return t("memory.window.downloadStopped", sizes);
  const why = downloadReason(d.why);
  return why ? t("memory.window.downloadFailed", { why }) : t("memory.window.downloadFailedPlain");
}

/** The offer of the search model or the state of its download, null when there is none. An
 *  empty memory shows only a running download. */
function offerNode(w) {
  const partial = memory.canDownloadEmbedder && memory.embedderPartial > 0 && memory.embedderBytes > 0;
  const d = download || (partial
    ? { state: "stopped", done: memory.embedderPartial, total: memory.embedderBytes } : null);
  const running = d && d.state === "running";
  if (!memory.writable || (!running && !memory.items.length)) return null;
  if (!d && memory.embedderMissing && !memory.canDownloadEmbedder) {
    const hint = el("p", "mem-intro", t("memory.embedder.setupHint", { model: memory.embedderMissing }));
    hint.id = "mem-embed-setup-hint";
    return hint;
  }
  if (!running && (offerDismissed || !(d || memory.canDownloadEmbedder))) return null;
  const node = el("div", "mem-offer");
  node.id = "mem-offer";
  const side = el("div");
  const text = el("span", "", d ? downloadText(d) : t("memory.window.offer"));
  side.append(el("b", "", t("memory.window.offerTitle")), " ", text);
  const buttons = el("div", "mem-buttons");
  if (running) {
    const bar = el("progress", "mem-bar");
    bar.max = 1;
    bar.value = d.total ? d.done / d.total : 0;
    bar.setAttribute("aria-label", t("memory.window.offerTitle"));
    Object.assign(d, { bar, text });
    side.append(bar);
    const stop = other(t("memory.window.stop"), () => { stop.disabled = true; cancelJob(d.job); }, "stop-download");
    stop.disabled = !d.job;
    buttons.append(stop);
  } else {
    const label = d ? t(d.state === "stopped" ? "memory.window.goOn" : "memory.window.tryAgain")
      : memory.embedderBytes ? t("memory.window.download", { size: megabytes(memory.embedderBytes) })
        : t("memory.window.downloadPlain");
    buttons.append(main(label, startDownload, "download"),
                   other(t("memory.window.notNow"), () => { offerDismissed = true; draw(w); }, "later"));
  }
  side.append(buttons);
  node.append(iconEl("search"), side);
  return node;
}

/* ---- the window ---- */

/** Says *text* in the window, or as a passing message when the window is closed. */
function say(w, text, bad = false) {
  if (text && !isOpen(w)) { toast(text, bad); return; }
  w.note = text;
  w.bad = bad;
  if (w.noteNode) {
    w.noteNode.textContent = text;
    w.noteNode.classList.toggle("bad", bad);
  }
}

async function reload(w) {
  if (!await refreshMemory()) { say(w, t("memory.window.notRead"), true); return; }
  w.read = true;
  if (rescueTyped(w)) say(w, t("memory.window.goneWhileEditing"), true);
  draw(w);
}

const redraw = () => { if (win && isOpen(win)) draw(win); };

function edit(w, item) {
  if (!item) return;
  const box = openBox(w, item.id, item.text);
  draw(w);
  box.ta.focus();
}

function add(w) {
  const box = openBox(w, "new");
  draw(w);
  if (box.node.scrollIntoView) box.node.scrollIntoView({ block: "nearest" });
  box.ta.focus();
}

function memoryNode(w, item) {
  const row = el("div", "mem-row");
  row.dataset.id = item.id;
  const side = el("div", "mem-side");
  const actions = el("div", "mem-actions");
  if (w.boxes.has(item.id)) {
    side.append(withCancel(w, item.id).node);
  } else {
    const long = isLong(item.text), whole = w.whole.has(item.id);
    side.append(el("div", "mem-text-body" + (long && !whole ? " cut" : ""), item.text));
    const line = el("div", "mem-line" + (w.fresh.has(item.id) ? " fresh" : ""), originLine(w, item));
    if (long) {
      const more = button(t(whole ? "memory.window.showLess" : "memory.window.showAll"), "btn-secondary mem-link", () => {
        if (whole) w.whole.delete(item.id); else w.whole.add(item.id);
        draw(w);
      }, "all");
      more.setAttribute("aria-expanded", String(whole));
      line.append(" ", more);
    }
    side.append(line);
    if (memory.writable) actions.append(quiet(t("memory.window.edit"), () => edit(w, item), "edit"));
    if (w.deleting !== item.id) {
      actions.append(quiet(t("memory.window.delete"), () => {
        if (memory.writable) { remove(w, item); return; }
        w.deleting = item.id;
        draw(w);
        rowOf(w, item.id).querySelector('[data-act="really"]').focus();
      }, "delete"));
    } else {
      side.append(aside([el("div", "", t("memory.window.deleteAsk"))], [
        main(t("memory.window.delete"), () => remove(w, item), "really"),
        other(t("common.modal.cancel"), () => { w.deleting = ""; draw(w); show(w, item.id); }, "cancel")]));
    }
  }
  if (memory.writable) {
    for (const c of memory.corrections) if (c.target_id === item.id) side.append(suggestionNode(w, c));
  }
  row.append(side);
  if (actions.childNodes.length) row.append(actions);
  return row;
}

function goneNode(w, gone) {
  const row = el("div", "mem-row mem-gone");
  row.dataset.gone = gone.item.id;
  row.append(el("div", "mem-side", t("memory.window.deleted", { text: gone.item.text.replace(/\s+/g, " ") })),
             button(t("memory.window.undo"), "btn-secondary mem-link", () => putBack(w, gone), "undo"));
  return row;
}

/** The memories and, in their places, the deleted ones: {id, item} or {id, gone}. */
function inOrder(w) {
  const entries = memory.items.map((item) => ({ id: item.id, item }));
  for (const gone of [...w.deleted].reverse()) {
    const at = entries.findIndex((e) => e.id === gone.next);
    entries.splice(at < 0 ? entries.length : at, 0, { id: gone.item.id, gone });
  }
  return entries;
}

/** The rows in their order, memories with a suggestion first. */
function rows(w) {
  const suggested = new Set(memory.writable ? memory.corrections.map((c) => c.target_id) : []);
  const place = (e) => (e.item && suggested.has(e.id) ? 0 : 1);
  return inOrder(w).sort((a, b) => place(a) - place(b))
    .map((e) => (e.item ? memoryNode(w, e.item) : goneNode(w, e.gone)));
}

/** The line with the number of memories, and the buttons for all of them. */
function headNode(w) {
  const n = memory.items.length, head = el("div", "mem-head");
  const suggestions = memory.writable ? memory.corrections.length : 0;
  const counted = [tn("memory.window.memories", n, { shown: number(n) }),
                   suggestions ? tn("memory.window.suggestions", suggestions) : ""];
  head.append(el("span", "mem-count", n ? counted.filter(Boolean).join(", ") : t("memory.window.none")));
  if (!memory.writable) return head;
  const buttons = el("div", "mem-buttons");
  if (w.learning) {
    const stop = other(t("memory.window.stop"), () => { w.learning.stop = stop.disabled = true; }, "stop");
    stop.disabled = w.learning.stop;
    buttons.append(stop);
  } else {
    const go = other(t("memory.synth.button"), () => learn(w), "learn");
    go.title = t("memory.synth.title");
    buttons.append(go);
  }
  if (n) buttons.append(other(t("memory.window.add"), () => add(w), "add"));
  head.append(buttons);
  return head;
}

/** The row with the box for a new memory, null when it is not open. In an empty memory it
 *  is always open. */
function newNode(w) {
  const empty = !memory.items.length;
  if (!memory.writable) return null;
  if (empty) openBox(w, "new", "", t("memory.window.example"));
  if (!w.boxes.has("new")) return null;
  const row = el("div", "mem-row"), side = el("div", "mem-side");
  if (empty) side.append(el("p", "mem-intro", t("memory.window.addHint")));
  side.append((empty ? w.boxes.get("new") : withCancel(w, "new")).node);
  row.append(side);
  return row;
}

/** Draws the window *w* from `memory` and its own state. The boxes for typing, the place in
 *  the list and the focus stay as they are. */
function draw(w) {
  if (!isOpen(w)) return;
  const held = w.root.contains(document.activeElement) ? document.activeElement : null;
  const heldRow = held && held.closest("[data-id]");
  const top = w.body.scrollTop;
  w.noteNode = el("div", "mem-note" + (w.bad ? " bad" : ""), w.note);
  w.noteNode.setAttribute("role", "status");
  const list = el("div", "mem-list");
  list.append(...(w.read ? [newNode(w), ...rows(w)] : []).filter(Boolean));
  w.root.replaceChildren(...(w.read ? [
    w.leaving && aside([el("div", "", t("memory.window.unsaved"))], [
      main(t("memory.window.keepWriting"), () => { w.leaving = false; draw(w); }, "stay"),
      other(t("memory.window.discard"), close, "discard")], "mem-unsaved"),
    el("p", "mem-intro", t("memory.window.intro")),
    !memory.writable && el("p", "mem-privacy", t(memory.recall ? "memory.window.privacyGiven" : "memory.window.privacyNotGiven")),
    memory.writable && !memory.recall && el("p", "mem-privacy", t("memory.window.recallOff")),
    offerNode(w), headNode(w), w.noteNode,
    w.asking && aside([el("div", "", t(w.asking))], [
      main(t("memory.window.readAgain"), () => learn(w, true), "again"),
      other(t("common.modal.cancel"), () => { w.asking = ""; draw(w); }, "cancel")], "mem-ask-again"),
    list] : [w.noteNode]).filter(Boolean));
  w.body.scrollTop = top;
  if (!held) return;
  const inside = (heldRow && rowOf(w, heldRow.dataset.id)) || w.root;
  const same = held.isConnected ? held : held.dataset.act && inside.querySelector(`[data-act="${held.dataset.act}"]`);
  if (same) same.focus({ preventScroll: true });
}

function close() {
  $("modal").style.display = "none";
}

/** Closes the window; asks first while something typed is not saved. */
function leave(w) {
  if (![...w.boxes.values()].some((b) => b.changed())) { close(); return; }
  w.leaving = true;
  draw(w);
  w.body.scrollTop = 0;
  w.root.querySelector('[data-act="stay"]').focus();
}

/** Opens the memory window on a fresh copy of the memories. */
export async function openMemoryModal() {
  const read = await refreshMemory();
  const w = win = {
    root: el("div", "mem-window"), body: null, noteNode: null, note: "", bad: false, read,
    boxes: new Map(), deleted: [], whole: new Set(), fresh: new Set(), ownWords: new Set(),
    deleting: "", learning: null, asking: "", leaving: false, changing: false,
  };
  openModal(t("memory.modal.title"), (body) => {
    w.body = body;
    body.append(w.root);
  }, () => leave(w));
  if (!read) say(w, t("memory.window.notRead"), true);
  draw(w);
  findDownload();
}
