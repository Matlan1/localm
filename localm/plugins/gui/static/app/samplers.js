// SPDX-License-Identifier: AGPL-3.0-or-later
/* localm GUI - the optional samplers (DRY, XTC, min-p, ...): one panel that stands in
   the chat drawer and in Settings. A button opens the list; what is chosen becomes a
   row with its values. */
"use strict";

// --- ES module imports ---
import { el } from "./helpers.js";
import { t } from "./i18n.js";
import { iconEl } from "./icons.js";

/** The samplers in list order. `fields` are the names of sampler_values.py, the one
 *  that switches the sampler on first; `off` is its value that switches it off
 *  (null: the setting is not set). */
export const SAMPLERS = [
  { id: "dry", off: 0, fields: ["dry_multiplier", "dry_base", "dry_allowed_length",
                                "dry_penalty_last_n", "dry_sequence_breakers"] },
  { id: "xtc", off: 0, fields: ["xtc_probability", "xtc_threshold"] },
  { id: "min_p", off: null, fields: ["min_p"] },
  { id: "dynatemp", off: 0, fields: ["dynatemp_range", "dynatemp_exponent"] },
  { id: "typical", off: 1, fields: ["typical_p"] },
  { id: "top_n_sigma", off: -1, fields: ["top_n_sigma"] },
  { id: "mirostat", off: 0, fields: ["mirostat", "mirostat_tau", "mirostat_eta"] },
  { id: "adaptive", off: -1, fields: ["adaptive_target", "adaptive_decay"] },
];

/** The entries of the list, in groups. `set` replaces the start value. */
const SAMPLER_LIST = [
  [null, [{ id: "dry" }, { id: "xtc" }]],
  ["chat.samplers.group.more", [{ id: "min_p" }, { id: "dynatemp" }, { id: "typical" },
                                { id: "top_n_sigma" }]],
  ["chat.samplers.group.steady", [{ id: "mirostat", set: 2 }, { id: "mirostat", set: 1 },
                                  { id: "adaptive" }]],
];

/** Limits and steps of the number boxes. `list`: texts, `choice`: a select. */
const SAMPLER_FIELDS = {
  dry_multiplier: { min: 0, step: 0.1 },
  dry_base: { step: 0.05 },
  dry_allowed_length: { min: 0, step: 1, whole: true },
  dry_penalty_last_n: { min: -1, step: 1, whole: true },
  dry_sequence_breakers: { list: true },
  xtc_probability: { min: 0, max: 1, step: 0.05 },
  xtc_threshold: { min: 0, max: 1, step: 0.05 },
  min_p: { min: 0, max: 1, step: 0.01 },
  dynatemp_range: { min: 0, step: 0.1 },
  dynatemp_exponent: { min: 0, step: 0.1 },
  typical_p: { min: 0, max: 1, step: 0.05 },
  top_n_sigma: { step: 0.1 },
  mirostat: { choice: [2, 1] },
  mirostat_tau: { min: 0, step: 0.5 },
  mirostat_eta: { min: 0, step: 0.01 },
  adaptive_target: { max: 1, step: 0.05 },
  adaptive_decay: { min: 0, max: 0.99, step: 0.01 },
};

const SAMPLER_FIELD_NAMES = SAMPLERS.flatMap((s) => s.fields);
// The samplers mirostat takes the place of.
const NOT_WITH_MIROSTAT = ["top_n_sigma", "typical", "xtc", "dynatemp", "adaptive"];
const SAMPLER_CODE_MODEL = /coder|codestral|devstral|codellama|starcode|code-/i;

const samplerTitle = (id) => t(`chat.samplers.${id}.title`);
const samplerFieldLabel = (name) => t(`chat.samplers.field.${name}`);

/** Breakers as one line: separated by spaces, a line break as \n, a tab as \t, a space
 *  as \s and any other blank character by its number, such as \u00a0. */
export function breakersToText(list) {
  const as = { "\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t", " ": "\\s" };
  return (Array.isArray(list) ? list : []).map(
    (item) => String(item).replace(/[\\\s]/g, (c) => as[c]
      || "\\u" + c.charCodeAt(0).toString(16).padStart(4, "0"))).join("  ");
}

/** The breakers written in *text*, each once. One of more than 40 bytes is left out,
 *  and so is everything after the 64th. */
export function textToBreakers(text) {
  const as = { n: "\n", r: "\r", t: "\t", s: " " };
  const items = String(text ?? "").split(/\s+/).filter(Boolean)
    .map((item) => item.replace(/\\(?:u([0-9a-f]{4})|(.))/gi, (whole, code, c) => (code
      ? String.fromCharCode(parseInt(code, 16)) : as[c] ?? (c === "\\" ? "\\" : whole))))
    .filter((item) => new TextEncoder().encode(item).length <= 40);
  return [...new Set(items)].slice(0, 64);
}

function samplerText(name, value) {
  if (value === null || value === undefined) return "";
  return SAMPLER_FIELDS[name].list ? breakersToText(value) : String(value);
}

/** The value *text* stands for in field *name*, within its limits; *otherwise* for
 *  a blank box or one that holds no number. */
function samplerValue(name, text, otherwise) {
  const f = SAMPLER_FIELDS[name];
  if (f.list) return textToBreakers(text);
  const raw = String(text ?? "").trim();
  let n = raw === "" ? NaN : Number(raw);
  if (!Number.isFinite(n)) return otherwise;
  if (f.whole) n = Math.trunc(n);
  if (f.min !== undefined) n = Math.max(f.min, n);
  if (f.max !== undefined) n = Math.min(f.max, n);
  return n;
}

/** True when *value* as the main value of sampler *s* switches it on. */
function samplerOn(s, value) {
  if (value === null || value === undefined || value === "") return false;
  if (s.id === "min_p") return true;
  const n = Number(value);
  if (s.id === "typical") return n < 1;
  return s.id === "adaptive" ? n >= 0 : n > 0;
}

/** What the reply's response header (or `localm_headers` chunk) *r* says about the
 *  samplers, `{used, skipped}`, or null. */
export function parseSamplerHeader(r) {
  try {
    const raw = r.headers && typeof r.headers.get === "function"
      ? r.headers.get("X-Localm-Samplers") : null;
    const got = raw ? JSON.parse(raw) : null;
    if (!got || !Array.isArray(got.used)) return null;
    return { used: got.used, skipped: got.skipped || {} };
  } catch { return null; }
}

/** The report for a finished reply that came without one although *sent* (request
 *  fields) switched samplers on: the localm that answered does not know them. Null
 *  when none was switched on. */
export function unreportedSamplers(sent) {
  const skipped = {};
  for (const s of SAMPLERS) {
    if (sent && s.id !== "min_p" && samplerOn(s, sent[s.fields[0]])) skipped[s.id] = "peer";
  }
  return Object.keys(skipped).length ? { used: [], skipped } : null;
}

/** The words for the *reason* a sampler was not used. */
function samplerWhy(reason) {
  if (SAMPLERS.some((s) => s.id === reason)) {
    return t("chat.samplers.why.together", { name: samplerTitle(reason) });
  }
  if (SAMPLER_FIELD_NAMES.includes(reason)) {
    return t("chat.samplers.why.offBy", { label: samplerFieldLabel(reason) });
  }
  const known = {
    temperature: "chat.samplers.why.temperature", coding: "chat.samplers.why.coding",
    format: "chat.samplers.why.format", model: "chat.samplers.why.model",
    runtime: "chat.samplers.why.runtime", peer: "chat.samplers.why.peer",
  }[reason];
  return known ? t(known) : String(reason);
}

let _samplerPanelSeq = 0;

/** A panel in *box*. *settings*: the rows are the saved values themselves; otherwise
 *  they are the chat's own values, with the saved ones shown beside them.
 *  *onChange* runs after every change by the person; *penalty* returns the repeat
 *  penalty in force and *format* whether a grammar binds the reply. Returns the panel's functions:
 *  config(cfg), set(values, {keepFocus}), entries(), values(), body(), report(rep). */
export function samplerPanel(box, { settings = false, onChange = () => {}, penalty = null,
                                       format = () => false } = {}) {
  const seq = ++_samplerPanelSeq;
  let saved = {};        // values of Settings by name
  let start = {};        // start values by name
  let given = {};        // texts by name: the chat's own values, or the settings shown
  let report = null;     // {used, skipped} of the last reply
  let shape = null;      // which rows stand, to rebuild only when that changes
  const rows = new Map();   // id -> { node, head, note, inputs }

  const holder = el("div", "smp-rows");
  const extra = el("div", "smp-note");
  extra.hidden = true;
  const open = el("button", "btn-secondary smp-open");
  open.type = "button";
  open.append(iconEl("plus"), document.createTextNode(" " + t("chat.samplers.open")));
  const list = el("div", "smp-list");
  list.id = `smp-list-${seq}`;
  list.hidden = true;
  open.setAttribute("aria-controls", list.id);
  open.setAttribute("aria-expanded", "false");
  box.classList.add("smp-panel");
  box.hidden = true;
  box.replaceChildren(holder, extra, open, list);

  /** The texts *values* holds under the sampler names. */
  const textsOf = (values) => Object.fromEntries(SAMPLER_FIELD_NAMES
    .filter((n) => values && values[n] !== undefined && values[n] !== null)
    .map((n) => [n, String(values[n])]));

  const main = (s) => s.fields[0];
  const stored = (name) => (saved[name] !== undefined ? saved[name] : start[name]);

  /** "chat", "saved" or "off" for a sampler with a row, else null. */
  function kind(s) {
    const name = main(s);
    if (name in given) {
      const value = given[name] === "" && !settings ? start[name] : given[name];
      // 0 takes a saved min-p out of this chat.
      const zero = s.id === "min_p" && !settings && Number(value) === 0 && Number(saved[name]) > 0;
      if (samplerOn(s, value) && !zero) return "chat";
      if (settings) return null;
      return samplerOn(s, saved[name]) ? "off" : "chat";
    }
    return !settings && samplerOn(s, saved[name]) ? "saved" : null;
  }

  /** True for a row of the chat whose own value keeps the sampler off. */
  const isZero = (s) => kind(s) === "chat" && !samplerOn(s, given[main(s)] || start[main(s)]);
  /** kind(s), or null when the row's own value keeps the sampler off. */
  const runs = (s) => (isZero(s) ? null : kind(s));

  /** The id of the sampler that keeps *s* from running beside it, or null. */
  function beatenBy(s) {
    const mirostat = runs(SAMPLERS.find((x) => x.id === "mirostat"));
    if (s.id !== "mirostat") {
      const mine = NOT_WITH_MIROSTAT.includes(s.id) ? runs(s) : null;
      return ["chat", "saved"].includes(mine) && (mirostat === "chat"
        || (mirostat === "saved" && mine === "saved")) ? "mirostat" : null;
    }
    if (mirostat !== "saved") return null;
    const own = SAMPLERS.find((x) => NOT_WITH_MIROSTAT.includes(x.id) && runs(x) === "chat");
    return own ? own.id : null;
  }

  function toggleList(show) {
    list.hidden = !show;
    open.setAttribute("aria-expanded", String(show));
    if (show) paintList();
  }

  let listed = null;     // what the open list was drawn from

  function paintList() {
    const on = SAMPLERS.filter((s) => runs(s) === "chat").map((s) => s.id);
    const from = shapeNow() + on;
    if (from === listed) return;
    listed = from;
    const focused = list.contains(document.activeElement);
    list.replaceChildren();
    if (focused) open.focus();
    for (const [heading, entries] of SAMPLER_LIST) {
      const free = entries.filter((e) => !["chat", "saved"].includes(
        kind(SAMPLERS.find((s) => s.id === e.id))));
      if (!free.length) continue;
      if (heading) list.append(el("div", "smp-group", t(heading)));
      for (const e of free) {
        const key = e.set === 1 ? "mirostat1" : e.id;
        const own = e.set || e.id === "min_p";   // a shorter name than the row's
        const pick = el("button", "smp-pick");
        pick.type = "button";
        pick.append(el("b", "", own ? t(`chat.samplers.${key}.pick`) : samplerTitle(key)), " ",
                    el("span", "", t(`chat.samplers.${key}.does`)));
        const against = e.id === "mirostat" ? on.find((id) => NOT_WITH_MIROSTAT.includes(id))
          : (NOT_WITH_MIROSTAT.includes(e.id) && on.includes("mirostat") ? "mirostat" : null);
        if (against) {
          pick.disabled = true;
          pick.append(el("span", "smp-against",
                         t("chat.samplers.why.together", { name: samplerTitle(against) })));
        }
        pick.onclick = () => add(e);
        list.append(pick);
      }
    }
  }

  function add(entry) {
    const s = SAMPLERS.find((x) => x.id === entry.id);
    for (const name of s.fields) {
      if (!settings || name === main(s) || !(name in given)) {
        given[name] = samplerText(name, name === main(s) ? (entry.set ?? start[name])
          : stored(name));
      }
    }
    toggleList(false);
    paint();
    const row = rows.get(s.id);
    if (row) row.inputs[main(s)].focus();
    onChange();
  }

  /** Take the row of *s* away: the chat's own values go, a setting becomes off. */
  function remove(s) {
    if (settings) given[main(s)] = samplerText(main(s), s.off);
    else for (const name of s.fields) delete given[name];
    paint();
    open.focus();
    onChange();
  }

  function offHere(s) {
    for (const name of s.fields) delete given[name];
    given[main(s)] = String(s.off ?? 0);
    paint();
    onChange();
    const row = rows.get(s.id);
    if (row) (row.node.querySelector("button") || open).focus();
  }

  /** The person edited a box of *s*: a saved sampler becomes the chat's own, with all
   *  its values. */
  function edited(s) {
    const row = rows.get(s.id);
    for (const name of s.fields) given[name] = row.inputs[name].value;
    if (row.kind !== "chat") {
      row.kind = "chat";
      paintHead(s, row);
      shape = SAMPLERS.map((x) => `${x.id}:${rows.has(x.id) ? rows.get(x.id).kind : ""}`).join();
    }
    paintNotes();
    onChange();
  }

  function paintHead(s, row) {
    row.head.replaceChildren(el("b", "", samplerTitle(s.id)));
    if (row.kind !== "chat") {
      row.head.append(el("span", "job-state smp-from", t(row.kind === "saved"
        ? "chat.samplers.fromSettings" : "chat.samplers.isOff")));
    }
    const act = el("button", row.kind === "chat" ? "smp-x" : "btn-secondary");
    act.type = "button";
    if (row.kind === "chat") {
      act.textContent = "×";
      const label = t("chat.samplers.remove", { name: samplerTitle(s.id) });
      act.setAttribute("aria-label", label);
      act.title = label;
      act.onclick = () => remove(s);
    } else if (row.kind === "saved") {
      act.textContent = t("chat.samplers.offHere");
      act.setAttribute("aria-label", `${act.textContent}: ${samplerTitle(s.id)}`);
      act.onclick = () => offHere(s);
    } else {
      act.textContent = t("chat.samplers.useAgain");
      act.setAttribute("aria-label", `${act.textContent}: ${samplerTitle(s.id)}`);
      act.onclick = () => remove(s);
    }
    row.head.append(act);
    row.node.dataset.foldCount = row.kind === "saved" ? "0" : "1";
  }

  function fieldBox(s, name, row) {
    const f = SAMPLER_FIELDS[name];
    const wrap = el("div");
    const label = el("label", "", samplerFieldLabel(name));
    let input;
    if (f.choice) {
      input = document.createElement("select");
      for (const v of f.choice) {
        const o = el("option", "", String(v));
        o.value = String(v);
        input.append(o);
      }
    } else {
      input = document.createElement("input");
      input.type = f.list ? "text" : "number";
      if (f.list) input.spellcheck = false;
      for (const k of ["min", "max", "step"]) if (f[k] !== undefined) input[k] = String(f[k]);
      if (!f.list) input.placeholder = samplerText(name, start[name]);
    }
    input.id = `smp-${seq}-${name}`;
    label.htmlFor = input.id;
    const hint = { dry_sequence_breakers: "chat.samplers.field.breakersHint",
                   dry_penalty_last_n: "chat.samplers.field.lookBackHint" }[name];
    if (hint) input.title = t(hint);
    input.addEventListener("input", () => edited(s));
    input.addEventListener("change", () => {
      if (!f.list && !f.choice && input.value.trim() !== "") {
        input.value = String(samplerValue(name, input.value, start[name]));
      }
      edited(s);
      const before = shape;
      paint();
      if (shape === before) return;
      // Redrawn as "off in this chat": a focus lost with the box goes to its button.
      setTimeout(() => {
        const row = rows.get(s.id);
        if (row && document.activeElement === document.body) row.node.querySelector("button").focus();
      });
    });
    row.inputs[name] = input;
    wrap.append(label, input);
    return wrap;
  }

  function buildRow(s, k, wasOpen) {
    const row = { kind: k, node: el("div", "smp-row"), head: el("div", "smp-head"),
                  note: el("div", "smp-note"), inputs: {} };
    row.node.dataset.sampler = s.id;
    paintHead(s, row);
    row.node.append(row.head);
    if (k !== "off") {
      const fields = el("div", "smp-fields");
      fields.append(fieldBox(s, main(s), row));
      row.node.append(fields);
      if (s.fields.length > 1) {
        const more = el("details", "smp-details");
        more.open = wasOpen;
        const inner = el("div", "smp-fields");
        for (const name of s.fields.slice(1)) inner.append(fieldBox(s, name, row));
        more.append(el("summary", "", t("chat.samplers.details")), inner);
        row.node.append(more);
      }
    }
    row.node.append(row.note);
    return row;
  }

  const shapeNow = () => SAMPLERS.map((s) => `${s.id}:${kind(s) || ""}`).join();

  /** Draw the rows; they are rebuilt only when their set changed. With *keepFocus*
   *  the box the person is typing in keeps its text, and no row is rebuilt then. */
  function paint(keepFocus = false) {
    const typing = keepFocus && holder.contains(document.activeElement);
    if (shapeNow() !== shape && !typing) {
      const opened = new Set([...rows].filter(([, r]) => r.node.querySelector("details[open]"))
        .map(([id]) => id));
      rows.clear();
      for (const s of SAMPLERS) {
        const k = kind(s);
        if (k) rows.set(s.id, buildRow(s, k, opened.has(s.id)));
      }
      holder.replaceChildren(...[...rows.values()].map((r) => r.node));
      shape = shapeNow();
    }
    for (const [id, row] of rows) {
      const s = SAMPLERS.find((x) => x.id === id);
      for (const name of row.kind === "off" ? [] : s.fields) {
        const input = row.inputs[name];
        if (keepFocus && input === document.activeElement) continue;
        input.value = name in given ? given[name] : samplerText(name, stored(name));
      }
    }
    if (!list.hidden) paintList();
    paintNotes();
  }

  function paintNotes() {
    for (const [id, row] of rows) {
      const parts = [];
      const s = SAMPLERS.find((x) => x.id === id);
      const beaten = beatenBy(s);
      const now = beaten || (row.kind === "saved" && format() ? "format" : isZero(s) ? main(s) : null);
      // A saved sampler that gives way to one of this chat is not edited here.
      for (const input of Object.values(row.inputs)) input.disabled = row.kind === "saved" && !!beaten;
      if (now) parts.push(t("chat.samplers.notUsedNow", { why: samplerWhy(now) }));
      else if (!settings && report && row.kind !== "off") {
        if (report.used.includes(id)) parts.push(t("chat.samplers.used"));
        else if (report.skipped[id]) {
          parts.push(t("chat.samplers.notUsed", { why: samplerWhy(report.skipped[id]) }));
        }
      }
      if (id === "min_p") parts.push(t("chat.samplers.min_p.hint"));
      const strength = id === "dry" && penalty ? penalty() : 1;
      if (strength > 1) {
        parts.push(t("chat.samplers.dry.hint", { penalty: strength }));
      }
      row.note.textContent = parts.join(" ");
      row.note.hidden = !parts.length;
    }
    const others = settings || !report ? []
      : report.used.filter((id) => !rows.has(id) && SAMPLERS.some((s) => s.id === id));
    extra.hidden = !others.length;
    extra.textContent = others.length
      ? t("chat.samplers.alsoUsed", { names: others.map(samplerTitle).join(", ") }) : "";
  }

  open.onclick = () => toggleList(list.hidden);
  box.addEventListener("keydown", (e) => {
    if (e.key !== "Escape" || list.hidden) return;
    e.stopPropagation();
    toggleList(false);
    open.focus();
  });

  return {
    /** The settings *cfg* (GET /v1/config): saved values and, in `sampler_start`,
     *  the start values. */
    config(cfg) {
      start = cfg.sampler_start || start;
      saved = Object.fromEntries(SAMPLER_FIELD_NAMES.filter((n) => n in cfg)
        .map((n) => [n, cfg[n]]));
      box.hidden = !cfg.sampler_start;
      if (settings) {
        given = Object.fromEntries(SAMPLER_FIELD_NAMES.map((n) => [n, samplerText(n, stored(n))]));
        given.min_p = samplerText("min_p", saved.min_p);
      }
      paint(true);
    },
    /** Show the values *values* holds under the sampler names. */
    set(values, { keepFocus = false } = {}) {
      given = textsOf(values);
      paint(keepFocus);
    },
    /** The chat's own values as texts, `[name, text]`, in a fixed order. */
    entries: () => SAMPLER_FIELD_NAMES.filter((n) => n in given).map((n) => [n, given[n]]),
    /** The settings shown, by name, in the form PATCH /v1/config takes. */
    values: () => Object.fromEntries(SAMPLERS.flatMap((s) => s.fields.map((n) => [n,
      samplerValue(n, given[n], n === main(s) ? s.off : start[n])]))),
    /** The request fields for the chat's own values: every value of a sampler that has
     *  a row, the off value of one that is switched off, nothing of one that cannot run
     *  beside another. With *values* they are made from those stored texts, and the rows
     *  shown stay as they are. */
    body(values = null) {
      const shown = given;
      if (values) given = textsOf(values);
      try {
        const out = {};
        for (const s of SAMPLERS) {
          if (!(main(s) in given)) continue;
          if (kind(s) !== "chat") { out[main(s)] = s.off ?? 0; continue; }
          if (beatenBy(s)) continue;
          for (const n of s.fields) {
            out[n] = samplerValue(n, given[n] ?? samplerText(n, stored(n)), start[n]);
          }
        }
        return out;
      } finally {
        given = shown;
      }
    },
    write(name, value) { given[name] = samplerText(name, value); paint(); },
    report(next) { report = next || null; paintNotes(); },
    /** Draw everything again, in the language now in force. */
    repaint() {
      shape = listed = null;
      open.lastChild.textContent = " " + t("chat.samplers.open");
      paint();
    },
    refreshNotes: paintNotes,
  };
}

/** The panel of the chat drawer; null until the page has mounted it. */
export let chatSamplers = null;

/** Names and short descriptions of all samplers, for a text search. */
export function samplerSearchText() {
  return [...SAMPLERS.map((s) => `${samplerTitle(s.id)} ${t(`chat.samplers.${s.id}.does`)}`),
          "min-p typical-p dynatemp"].join(" ");
}

/** Mount the drawer's panel in *box*. *onChange* stores the chat's values, *onConfig*
 *  runs after settings were read (true the first time) and *model* returns the name of
 *  the model in use. */
export function mountChatSamplers(box, { onChange, onConfig, model }) {
  const field = document.getElementById("p-repeat-penalty");
  const grammar = document.getElementById("p-grammar");
  let general = 1;
  chatSamplers = samplerPanel(box, {
    onChange,
    format: () => grammar.value.trim() !== "",
    penalty: () => (field.value.trim() === "" && SAMPLER_CODE_MODEL.test(model() || "")
      ? 1 : Number(field.value.trim() || general)),
  });
  const take = chatSamplers.config;
  chatSamplers.config = (cfg) => {
    const first = box.hidden;
    general = Number(cfg.repeat_penalty) || 1;
    take(cfg);
    onConfig(first);
  };
  for (const f of [field, grammar]) f.addEventListener("input", chatSamplers.refreshNotes);
  document.addEventListener("localm:language", chatSamplers.repaint);
  return chatSamplers;
}

/** Show in the drawer what became of the samplers in the last text reply of
 *  *messages*. */
export function showSamplerReport(messages) {
  if (!chatSamplers) return;
  const last = [...(messages || [])].reverse()
    .find((m) => m.role === "assistant" && (m.model || m.samplers));
  chatSamplers.report(last ? last.samplers : null);
}
