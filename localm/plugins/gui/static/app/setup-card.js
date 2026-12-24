// SPDX-License-Identifier: AGPL-3.0-or-later
/* localm GUI - the setup for another graphics card.
 *
 * What GET /api/setup-card says becomes one card above the failed loads in Chat and
 * Models, a line in Settings (Inference runtime) and the words of an answer that failed
 * for it. Nothing about the setup is kept in the page, so every tab shows the same.
 */
"use strict";

// --- ES module imports ---
import { $, authHeaders, confirmDangerAsync, el, okToQuit, toast } from "./helpers.js";
import { currentLanguage, hasKey, t, tn } from "./i18n.js";
import { pageText } from "./remedies.js";

const POLL_MS = 2000;
// Set in this tab by "Restart now", so that the page says once that it is done.
const ASKED = "localm.setupCard.restart";

let _state = null;
let _timer = null;
const _drawers = new Set();

/** Call *draw* after every change of the state. */
export function onSetupCard(draw) {
  _drawers.add(draw);
}

/** Read the state and show it; again soon while a setup runs or the server still looks.
 *  A read that fails keeps what is shown. */
export async function pollSetupCard() {
  clearTimeout(_timer);
  let next = null;
  try {
    const r = await fetch("/api/setup-card", { headers: authHeaders() });
    if (r.ok) next = await r.json();
  } catch { /* transient */ }
  if (next) {
    const before = setupCardKey();
    _state = next;
    if (setupCardKey() !== before) _drawers.forEach((draw) => draw());
    for (const log of document.querySelectorAll(".setup-card-log")) {
      log.textContent = next.running?.log || "";
    }
    _sayDone();
  }
  if (_state && (_state.running || !_state.judged)) _timer = setTimeout(pollSetupCard, POLL_MS);
}

/** The state as text, without the last lines of the setup's output, which are written into
 *  the card that is there. */
export const setupCardKey = () => JSON.stringify(_state && { ..._state,
  running: _state.running && { ..._state.running, log: "" } });

function _sayDone() {
  if (!_state.judged || _state.exchanging) return;
  try {
    if (!sessionStorage.getItem(ASKED)) return;
    sessionStorage.removeItem(ASKED);
  } catch { return; }
  if (_state.last?.status === "done") toast(t("setupCard.done", { card: _card() }));
}

/** What there is to show: "running", "ready", "failed", "offer" or "" for nothing. */
export function setupCardKind() {
  const s = _state;
  if (!s || !s.judged || s.exchanging) return "";
  if (s.running) return "running";
  if (s.ready.length) return "ready";
  if (!s.needed) return "";
  if (s.last?.status === "failed") return "failed";
  return s.needed.made_for || s.needed.torch_for ? "offer" : "";
}

const _card = () => (_state.card === "graphics card" ? t("setupCard.graphicsCard") : _state.card);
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

const _stops = () => (_state.needed?.effect || "").startsWith("models stop");

function _why() {
  const { made_for: made, torch_for: torch, effect } = _state.needed;
  if (!made) return t("setupCard.why.torch", { made: _madeFor(torch) });
  return t(_stops() ? "setupCard.why.stops" : effect ? "setupCard.why.slow" : "setupCard.why.plain",
    { made: _madeFor(made) });
}

function _title() {
  if (_state.needed.made_for) return t("setupCard.title.offer", { card: _card() });
  const who = _state.needed.parts.some((p) => p.part === "pytorch")
    ? t("setupCard.huggingface") : "ComfyUI";
  return t("setupCard.title.part", { card: _card(), who });
}

function _cost() {
  const { parts, back_to_automatic: settings } = _state.needed;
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
  const { running, ready, last } = _state;
  if (kind === "offer") return [_title(), _why(), _cost()];
  if (kind === "running") {
    const step = running.part ? `${t("setupCard.running.step",
      { number: running.number, of: running.of, part: _part(running.part) })} ` : "";
    return [t("setupCard.title.running", { card: _card() }),
      step + t("setupCard.running.goOn"), ""];
  }
  if (kind === "ready") {
    return [t("setupCard.title.ready"), t(ready.includes("pytorch") ? "setupCard.ready.minutes"
      : "setupCard.ready.seconds", { card: _card() }), ""];
  }
  const key = last.when === "prepare" ? "prepare" : last.part === "pytorch" ? "exchangeTorch" : "exchange";
  return [t("setupCard.title.failed", { card: _card() }), t(`setupCard.failed.${key}`,
    { part: _upper(last.part ? _part(last.part) : t("setupCard.part.runtime")) }), pageText(last.detail)];
}

async function _post(body) {
  const r = await fetch("/api/setup-card", { method: "POST", body: JSON.stringify(body),
    headers: { ...authHeaders(), "Content-Type": "application/json" } });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(d.detail || r.statusText);
  return d;
}

/** What a restart ends now, as text; "" for nothing. */
function _ends() {
  const { replies, coder, jobs } = _state.ends || {};
  return [["replies", replies], ["coder", coder], ["jobs", jobs]].filter(([, n]) => n)
    .map(([what, n]) => tn(`setupCard.ends.${what}`, n)).join(", ");
}

async function _restart() {
  await pollSetupCard();
  const ends = _ends();
  if (ends && !(await confirmDangerAsync(t("setupCard.confirm.title"),
    t("setupCard.confirm.text", { ends }), t("setupCard.action.restart"), "btn-primary"))) return;
  if (!(await okToQuit())) return;
  const before = await window.fetchWhoami?.();
  if ((await _post({ restart: true })).status !== "restarting") return;
  try { sessionStorage.setItem(ASKED, "1"); } catch { /* no message at the end */ }
  window.onServerUnreachable?.({ priorInstanceId: before?.instance_id });
}

const _RUN = { setUp: () => _post({}), restart: _restart, later: () => _post({ later: true }) };

function _button(action, label, cls) {
  const b = el("button", cls, label);
  b.onclick = async () => {
    b.disabled = true;
    try {
      await _RUN[action]();
    } catch (e) {
      toast(t("setupCard.notStarted", { message: e.message }), true);
    }
    b.disabled = false;
    await pollSetupCard();
  };
  return b;
}

/** The main button of what there is to show, null for none and for who may not press it. */
export function setupCardButton() {
  const kind = setupCardKind();
  if (!_state?.owner || !kind || kind === "running") return null;
  if (kind === "ready") return _button("restart", t("setupCard.action.restart"), "btn-primary");
  return _button("setUp", t(kind === "failed" ? "loadNotice.action.tryAgain"
    : "setupCard.action.setUp"), "btn-primary");
}

/** The card for Chat and Models, null when there is nothing to show or it was put off. */
export function setupCardNode() {
  const kind = setupCardKind();
  if (!kind || (_state.later && kind !== "running")) return null;
  const card = el("div", "load-notice");
  card.dataset.setup = kind;
  const [title, text, small] = _words(kind);
  card.append(el("h4", "", title), el("p", "load-notice-reason", text));
  if (small) card.appendChild(el("p", "sub", small));
  if (kind === "running") card.appendChild(el("pre", "comfy-managed-log setup-card-log", _state.running.log));
  const main = setupCardButton();
  if (main) {
    const actions = el("div", "actions");
    actions.append(main, _button("later", t(kind === "ready" ? "setupCard.action.later"
      : "setupCard.action.notNow"), "btn-secondary"));
    card.appendChild(actions);
  } else if (!_state.owner) card.appendChild(el("p", "sub", t("loadNotice.askOwner")));
  return card;
}

/** Why an answer failed when models stop on this card, else "". */
export function setupCardNoAnswer() {
  return setupCardKind() && _stops() ? t("setupCard.noAnswer",
    { card: _card(), made: _madeFor(_state.needed.made_for) }) : "";
}

/** Draw the line and the button of Settings, Inference runtime. */
function _drawSettings() {
  const box = $("runtime-setup-card");
  if (!box) return;
  const kind = setupCardKind();
  box.hidden = !kind;
  if (!kind) return;
  const [title, text] = _words(kind);
  const slow = kind === "offer" && _state.needed.made_for && _state.needed.effect && !_stops();
  const actions = el("div", "actions");
  actions.append(...[setupCardButton()].filter(Boolean));
  box.replaceChildren(el("div", "key-warn", `${title}: ${slow
    ? t("setupCard.why.line", { made: _madeFor(_state.needed.made_for) }) : text}`), actions);
}
onSetupCard(_drawSettings);
