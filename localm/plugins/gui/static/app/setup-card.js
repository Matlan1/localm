// SPDX-License-Identifier: AGPL-3.0-or-later
/* localm GUI - the setup for another graphics card.
 *
 * What GET /api/setup-card says becomes one card above the failed loads in Chat and
 * Models, a line in Settings (Inference runtime) and the words of an answer that failed
 * for it. The page only draws the last answer; the server knows how far a setup is.
 */
"use strict";

// --- ES module imports ---
import { $, authHeaders, confirmDangerAsync, el, okToQuit, toast } from "./helpers.js";
import { currentLanguage, hasKey, onLanguageReload, t, tn } from "./i18n.js";
import { NOT_ASKED, mayDo, partsText } from "./remedies.js";

const POLL_MS = 2000;
const IDLE_MS = 30000;
// The mark of this tab that a setup was asked for here and its end was not told yet.
const ASKED = "localm.setupCard.restart";

let _setup = null;
let _timer = null;
const _drawers = new Set();

/** Call *draw* after every change of the state. */
export function onSetupCard(draw) {
  _drawers.add(draw);
}

/** Read the state and show it; again soon while a setup runs or the server still looks, else
 *  after a while, unless the tab is hidden or the page locked. A read that fails keeps what is shown. */
export async function pollSetupCard() {
  clearTimeout(_timer);
  let next = null;
  try {
    const r = mayDo("readModels") ? await fetch("/api/setup-card", { headers: authHeaders() }) : NOT_ASKED;
    if (r.ok) next = await r.json();
  } catch { /* transient */ }
  if (next) {
    const before = setupCardKey() + setupCardUpdateLine();
    _setup = next;
    if (setupCardKey() + setupCardUpdateLine() !== before) _drawers.forEach((draw) => draw());
    for (const log of document.querySelectorAll(".setup-card-log")) {
      if (log.textContent !== next.running?.log) log.textContent = next.running?.log || "";
    }
    _sayDone();
  }
  if (_setup && !document.hidden && !window.__localmLocked) {
    const soon = _setup.running || !_setup.judged || _setup.exchanging || _setup.comparing;
    _timer = setTimeout(pollSetupCard, soon ? POLL_MS : IDLE_MS);
  }
}

/** All that is drawn of the state, as text, but for the last lines of the setup's output,
 *  which are written into the card that is there. */
export function setupCardKey() {
  const kind = setupCardKind();
  return (kind && JSON.stringify([kind, _setup.later, _setup.owner, _words(kind)]))
    + (_setup?.moved?.length ? JSON.stringify([_setup.moved, _setup.choose, _setup.others]) : "")
    + (_setup?.alone ? JSON.stringify(_setup.alone) : "");
}

function _sayDone() {
  if (!_setup.judged || _setup.exchanging || _setup.running || _setup.ready.length) return;
  try {
    if (!sessionStorage.getItem(ASKED)) return;
    sessionStorage.removeItem(ASKED);
  } catch { return; }
  if (_setup.last?.status === "done" && !_setup.needed) toast(t("setupCard.done", { card: _card() }));
}

/** What stands below an update that exchanges the runtime for this card, "" for none. */
export function setupCardUpdateLine() {
  return _setup?.needed?.update_brings ? t("setupCard.updateBrings", { card: _card() }) : "";
}

/** What there is to show: "running", "ready", "failed", "offer", "driver" (a card has none,
 *  which no setup changes) or "" for nothing. */
export function setupCardKind() {
  const s = _setup;
  if (!s || !s.judged || s.exchanging) return "";
  if (s.running) return "running";
  if (s.last?.status === "failed" && (s.needed || s.ready.length)) return "failed";
  if (s.ready.length) return "ready";
  return s.needed?.made_for || s.needed?.torch_for ? "offer" : s.driver ? "driver" : "";
}

const _card = () => (_setup.card === "graphics card" ? t("setupCard.graphicsCard") : _setup.card);
const _part = (part) => t(`setupCard.part.${part}`);
const _upper = (text) => text.charAt(0).toLocaleUpperCase(currentLanguage()) + text.slice(1);
const _list = (items) => new Intl.ListFormat(currentLanguage()).format(items);

/** The hardware *text* of the server ("an NVIDIA card", "RX 6000 cards") in this language. */
function _madeFor(text) {
  const key = `setupCard.madeFor.${text.replace(/\W+/g, "_")}`;
  if (hasKey(key)) return t(key);
  const series = /^(.+) cards$/.exec(text);
  return series ? t("setupCard.madeFor.series", { series: series[1] }) : text;
}

const _stops = () => (_setup.needed?.effect || "").startsWith("models stop");

function _why() {
  const { made_for: made, torch_for: torch, effect } = _setup.needed;
  if (!made) return t("setupCard.why.torch", { made: _madeFor(torch) });
  if (made === "Vulkan") return t("setupCard.why.cuda");
  return t(_stops() ? "setupCard.why.stops" : effect ? "setupCard.why.slow" : "setupCard.why.plain",
    { made: _madeFor(made) });
}

function _title() {
  const made = _setup.needed.made_for;
  if (made) return t(made === "Vulkan" ? "setupCard.title.cuda" : "setupCard.title.offer", { card: _card() });
  const who = _setup.needed.parts.some((p) => p.part === "pytorch")
    ? t("setupCard.huggingface") : "ComfyUI";
  return t("setupCard.title.part", { card: _card(), who });
}

function _cost() {
  const { parts, back_to_automatic: settings } = _setup.needed;
  const said = [t("setupCard.cost.downloads", { parts: _list(parts.map((p) =>
    p.gb ? t(p.part === "runtime" ? "setupCard.cost.about" : "setupCard.cost.orMore",
      { part: _part(p.part), gb: p.gb.toLocaleString(currentLanguage()) }) : _part(p.part))) })];
  if (settings.length) {
    const names = [...new Set(settings.map((key) => t(key === "main_gpu_index"
      ? "settings.perf.mainGpuLabel" : "settings.perf.splitLabel")))];
    said.push(tn("setupCard.cost.automatic", names.length, { settings: _list(names) }));
  }
  return [...said, t("setupCard.cost.stay")].join(" ");
}

/** The [title, text, small line] of the card for *kind*. */
function _words(kind) {
  const { running, ready, last } = _setup;
  if (kind === "offer") return [_title(), _why(), _cost()];
  if (kind === "driver") return [t("setupCard.title.driver"), pageText(_setup.driver), ""];
  if (kind === "running") {
    const step = running.part ? `${t("setupCard.running.step",
      { number: running.number, of: running.of, part: _part(running.part) })} ` : "";
    return [t("setupCard.title.running", { card: _card() }),
      step + t("setupCard.running.goOn"), ""];
  }
  if (kind === "ready" && last?.status === "left") {
    return [t("setupCard.title.ready"), t("setupCard.ready.left", { card: _card(), part: _part(last.part) }),
      partsText(last.detail)];
  }
  if (kind === "ready") {
    return [t("setupCard.title.ready"), t(ready.includes("pytorch") ? "setupCard.ready.minutes"
      : "setupCard.ready.seconds", { card: _card() }), ""];
  }
  // ComfyUI comes after all other parts.
  const key = last.part === "comfyui" ? "comfyui" : last.when === "prepare" && last.code !== "unusable" ? (last.backend ? "prepareRest" : "prepare") : last.backend && last.part !== "runtime" ? "exchangeRest" : "exchange";
  return [t("setupCard.title.failed", { card: _card() }), t(`setupCard.failed.${key}`,
    { part: _upper(last.part ? _part(last.part) : t("setupCard.part.runtime")) }), partsText(last.detail)];
}

async function _postSetup(body) {
  const r = await fetch("/api/setup-card", { method: "POST", body: JSON.stringify(body),
    headers: { ...authHeaders(), "Content-Type": "application/json" } });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(d.detail || r.statusText);
  return d;
}

/** What a restart ends now, as text; "" for nothing. */
function _ends() {
  const { replies, coder, jobs } = _setup.ends || {};
  return [["replies", replies], ["coder", coder], ["jobs", jobs]].filter(([, n]) => n)
    .map(([what, n]) => tn(`setupCard.ends.${what}`, n)).join(", ");
}

function _mark() {
  try { sessionStorage.setItem(ASKED, "1"); } catch { /* the end is not told */ }
}

async function _restart() {
  await pollSetupCard();
  const ends = _ends();
  if (ends && !(await confirmDangerAsync(t("setupCard.confirm.title"),
    t("setupCard.confirm.text", { ends }), t("setupCard.action.restart"), "btn-primary"))) return;
  if (!(await okToQuit())) return;
  const before = await window.fetchWhoami?.();
  const said = await _postSetup({ restart: true });
  if (said.status !== "restarting") return;
  _mark();
  window.onServerUnreachable?.({ priorInstanceId: before?.instance_id, wait: said.wait });
}

const _RUN = { setUp: () => _postSetup({}).then(_mark), restart: _restart, later: () => _postSetup({ later: true }),
  read: () => _postSetup({ moved: true }), useCard: (card) => _postSetup({ card }),
  allCards: () => _postSetup({ all_cards: true }), readAlone: () => _postSetup({ alone: true }) };

function _button(action, label, cls, value = () => undefined) {
  const b = el("button", cls, label);
  b.onclick = async () => {
    b.disabled = true;
    try {
      await _RUN[action](value());
    } catch (e) {
      toast(t(action === "useCard" || action === "allCards" ? "gpuMissing.notSaved" : "setupCard.notStarted",
        { message: e.message }), true);
    }
    b.disabled = false;
    await pollSetupCard();
  };
  return b;
}

/** The main button of what there is to show, null for none and for who may not press it. */
export function setupCardButton() {
  const kind = setupCardKind();
  if (!_setup?.owner || !kind || kind === "running" || kind === "driver") return null;
  return _button(_setup.ready.length ? "restart" : "setUp", t(kind === "failed"
    ? "loadNotice.action.tryAgain" : kind === "ready" ? "setupCard.action.restart"
      : "setupCard.action.setUp"), "btn-primary");
}

/** The card that says which numbers the chosen graphics cards have now, or which of them is
 *  missing while LocaLM goes on with the others; null for no news. */
function _movedNode() {
  if (!_setup?.moved?.length) return null;
  const card = el("div", "load-notice"), actions = el("div", "actions");
  card.dataset.setup = "moved";
  actions.appendChild(_button("read", t("common.modal.ok"), "btn-primary"));
  const gone = _setup.moved.filter((x) => "missing" in x), other = _setup.moved.filter((x) => !("missing" in x));
  if (gone.length) {
    card.append(el("h4", "", tn("gpuMissing.some.title", gone.length)),
      el("p", "load-notice-reason", tn("gpuMissing.some.text", gone.length, {
        cards: _list(gone.map(_goneCard)), others: _list((_setup.others || []).map((n) => `GPU ${n}`)) })));
  }
  if (other.length) {
    card.append(el("h4", "", t("gpuMoved.title")), ...other.map((x) => el("p", "load-notice-reason",
      t("before" in x ? "gpuMoved.card" : "gpuMoved.number", x))), el("p", "sub", t("gpuMoved.where")));
  }
  card.appendChild(actions);
  return card;
}

/** The card that says once that the main GPU is the only one used now, with a way back to all;
 *  null when it was read or does not apply. */
function _aloneNode() {
  if (!_setup?.alone) return null;
  const card = el("div", "load-notice"), actions = el("div", "actions"), { number, card: name } = _setup.alone;
  card.dataset.setup = "alone";
  actions.append(_button("readAlone", t("common.modal.ok"), "btn-primary"),
    _button("allCards", t("gpuMissing.all"), "btn-secondary"));
  card.append(el("h4", "", t("gpuAlone.title")), el("p", "load-notice-reason",
    t("gpuAlone.text", { card: name ? `${name} (GPU ${number})` : `GPU ${number}` })), actions);
  return card;
}

const _goneCard = (x) => (x.card ? `${x.card} (GPU ${x.missing})` : `GPU ${x.missing}`);
const _thereCard = (c) => `GPU ${c.number}${c.name ? `: ${c.name}` : ""}${c.total
  ? ` (${Math.round(c.total / 2 ** 30)} GB)` : ""}`;

/** The card for a computer without any of the chosen graphics cards: what is missing, and another
 *  card or all of them to use instead. null while one is there. */
function _missingNode() {
  const there = _setup?.choose, gone = (_setup?.moved || []).filter((x) => "missing" in x);
  if (!there || !gone.length) return null;
  const card = el("div", "load-notice"), actions = el("div", "actions");
  card.dataset.setup = "missing";
  card.append(el("h4", "", tn("gpuMissing.title", gone.length)), el("p", "load-notice-reason",
    tn("gpuMissing.text", gone.length, { cards: _list(gone.map(_goneCard)) })));
  if (there.length === 1) {
    actions.appendChild(_button("useCard", t("gpuMissing.useOne", {
      card: `GPU ${there[0].number}${there[0].name ? ` (${there[0].name})` : ""}` }), "btn-primary",
      () => there[0].number));
  } else {
    if (there.length) {
      const pick = el("select", "gpu-pick");
      pick.setAttribute("aria-label", t("gpuMissing.pick"));
      for (const c of there) pick.appendChild(Object.assign(el("option", "", _thereCard(c)), { value: String(c.number) }));
      actions.append(pick, _button("useCard", t("gpuMissing.use"), "btn-primary", () => Number(pick.value)));
    }
    actions.appendChild(_button("allCards", t("gpuMissing.all"), "btn-secondary"));
  }
  card.appendChild(actions);
  return card;
}

/** The card for Chat and Models, null when there is nothing to show or it was put off. */
export function setupCardNode() {
  const missing = _missingNode();
  if (missing) return missing;
  const kind = setupCardKind();
  if (!kind || (_setup.later && kind !== "running")) return _movedNode() || _aloneNode();
  const card = el("div", "load-notice");
  card.dataset.setup = kind;
  const [title, text, small] = _words(kind);
  card.append(el("h4", "", title), el("p", "load-notice-reason", text));
  if (small) card.appendChild(el("p", "sub", small));
  if (kind === "running") {
    const log = el("pre", "comfy-managed-log setup-card-log", _setup.running.log);
    log.setAttribute("aria-live", "off");
    card.appendChild(log);
  }
  const main = setupCardButton();
  if (main || (kind === "driver" && _setup.owner)) {
    const actions = el("div", "actions");
    actions.append(...(main ? [main] : []), _button("later", t(kind === "ready" ? "setupCard.action.later"
      : "setupCard.action.notNow"), "btn-secondary"));
    card.appendChild(actions);
  } else if (kind !== "running" && kind !== "driver") card.appendChild(el("p", "sub", t("loadNotice.askOwner")));
  return card;
}

/** Whether the server named an unused graphics card in *text* of a failed answer. */
export const namesUnusedCard = (text) => text.includes(" is not used: LocaLM was set up for ");

/** Why an answer failed when models stop on this card, else "". */
export function setupCardNoAnswer() {
  return setupCardKind() && _stops() ? t("setupCard.noAnswer",
    { card: _card(), made: _madeFor(_setup.needed.made_for) }) : "";
}

/** Draw the line and the button of Settings, Inference runtime. */
function _drawSettings() {
  const box = $("runtime-setup-card");
  if (!box) return;
  const kind = setupCardKind();
  box.hidden = !kind;
  if (!kind) return;
  const [title, text] = _words(kind);
  const slow = kind === "offer" && _setup.needed.made_for && _setup.needed.effect && !_stops();
  const actions = el("div", "actions");
  const main = setupCardButton();
  if (main) actions.appendChild(main);
  else if (kind !== "running" && kind !== "driver") actions.appendChild(el("p", "sub", t("loadNotice.askOwner")));
  box.replaceChildren(el("div", "key-warn", `${title}: ${slow
    ? t("setupCard.why.line", { made: _madeFor(_setup.needed.made_for) }) : text}`), actions);
}
onSetupCard(_drawSettings);
onLanguageReload(_drawSettings);
