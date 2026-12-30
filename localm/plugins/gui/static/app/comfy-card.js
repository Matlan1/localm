// SPDX-License-Identifier: AGPL-3.0-or-later
/* localm GUI - the card "ComfyUI is not running" of the Images, Music and Video pages.
   A job that finds no ComfyUI sends a comfy_missing event (localm/media/comfy_client.py,
   ComfyNotRunning) ahead of its text line; the card says it with the buttons that help. */
"use strict";

// --- ES module imports ---
import { authHeaders, el, streamJob, toast } from "./helpers.js";
import { t } from "./i18n.js";
import { fetchDirs, pickDirectory } from "./picker.js";
import { mayDo, pageText } from "./remedies.js";

/** What each reason offers, in order; "=" stands before the setting to open. */
const OFFERS = {
  held: ["again"],
  unsettled: ["own", "again"],
  ownStopped: ["=comfy_target", "again"],
  redirect: ["=api_url"],
  noStart: ["folder", "own", "again"],
  ended: ["=launch_cmd", "again"],
  stopped: ["again"],
  cannotStart: ["=launch_cmd"],
  tooSlow: ["again", "=comfy_launch_timeout"],
};
/** Offers that only the owner may take; the others need the right for settings, "again" none. */
const FOR_OWNER = ["folder", "=api_url", "=launch_cmd"];
/** Names the page whose card began a setup, for the time after a reload. */
const MARK = "localm.comfySetup";
const _comfyMark = (media) => {
  try {
    if (media) sessionStorage.setItem(MARK, media);
    else if (media === null) sessionStorage.removeItem(MARK);
    return sessionStorage.getItem(MARK);
  } catch { return null; }
};

async function _ask(url, method = "GET", body = undefined) {
  const r = await fetch(url, { method, headers: authHeaders(), body: body && JSON.stringify(body) });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw Object.assign(new Error(data.detail || r.statusText), { status: r.status });
  return data;
}
/** The card that counts on each page: the one of its newest job. */
const _newest = {};
const _own = () => _ask("/api/comfy/managed-status").catch(() => null);

/** The card of one job on the page of *media* ("image", "music", "video") under its *log*.
 *  *again* starts the same job once more; without it the card has no such button. onEvent and
 *  show take the job's events and raw lines, offer() draws the card when the job is over. */
export function createComfyCard(media, log, again = null) {
  let found = null;
  let actions;
  log.parentElement.querySelector(".comfy-card")?.remove();
  if (_comfyMark() === media) _comfyMark(null);
  const card = el("div", "load-notice comfy-card");
  _newest[media] = card;
  const counts = () => _newest[media] === card;
  card.style.marginTop = "12px";
  card.setAttribute("role", "status");

  const say = (key, gaps) => card.appendChild(el("p", "", t(key, gaps)));
  const begin = (key) => {
    card.replaceChildren(el("h4", "", t(key)));
    actions = el("div", "actions");
    if (counts()) log.after(card);
  };
  const button = (key, run) => {
    const made = el("button", "btn-secondary", t(key));
    made.type = "button";
    made.onclick = async () => {
      made.disabled = true;
      try { await run(); } catch (e) { toast(pageText(e.message), true); } finally { made.disabled = false; }
    };
    actions.appendChild(made);
  };
  const restart = () => {
    if (!counts()) return;
    if (again) { card.remove(); again(); return; }
    begin("comfyCard.ready");
    say("comfyCard.pressGenerate");
  };
  const useOwn = async (own) => {
    if (!counts()) return;
    if (own.target !== "own") await _ask("/v1/config", "PATCH", { comfy_target: "own" });
    restart();
  };

  /** Set LocaLM's own ComfyUI up or repair it, or follow the setup that runs already; then restart().
   *  A card that a newer job has replaced writes, changes and starts nothing any more. */
  const setUp = async (own) => {
    let job = null;
    if (own.state !== "installing") {
      try {
        job = (await _ask(`/api/comfy/${own.state === "corrupt" ? "repair" : "setup"}`, "POST")).job_id;
      } catch (e) {
        const now = e.status === 409 ? await _own() : null;
        if (now?.installed) { await useOwn(now); return; }
        if (now?.state !== "installing") throw e;
      }
    }
    job ||= ((await _ask("/api/activity")).operations || [])
      .find((op) => op.kind === "comfy-setup" && op.status === "running")?.id;
    begin("comfyCard.settingUp");
    say("comfyCard.download");
    if (!job) say("settings.comfy.noLiveOutput");
    if (!job || !counts()) return;
    _comfyMark(media);
    log.style.display = "block";
    log.textContent = "";
    const end = await streamJob(job, (line) => {
      if (!counts()) return;
      log.textContent += line + "\n";
      log.scrollTop = log.scrollHeight;
    });
    if (!counts()) return;
    if (end.status === "disconnected") { say("settings.comfy.noLiveOutput"); return; }
    _comfyMark(null);
    if (end.status === "done") await useOwn(own);
    else await unfinished();
  };
  const unfinished = () => {
    found = { reason: "unsettled", starters: [] };
    return draw();
  };

  const chooseFolder = async (warning) => {
    const folder = await pickDirectory(t("comfyCard.folder"), found.folder || "");
    if (!folder) return;
    const { files = [], dirs = [] } = await fetchDirs(folder, true, false, true);
    const held = new Set(files.map((name) => name.toLowerCase()));
    // The rule of discover_launch_cmd (localm/media/comfy_client.py).
    const missing = !found.starters.some((name) => held.has(name))
      && !(held.has("main.py") && dirs.some((name) => name === "venv" || name === ".venv"));
    warning.textContent = missing ? t("comfyCard.folderEmpty", { folder, files: found.starters.join(", ") }) : "";
    if (missing) return;
    await _ask(`/v1/media/config/${media}`, "POST", { workdir: folder });
    if (again) { restart(); return; }
    card.remove();
    toast(t("settings.toast.saved"));
  };

  const draw = async () => {
    const offers = OFFERS[found.reason];
    const own = offers.includes("own") && mayDo("settings") ? await _own() : null;
    const noStart = found.reason === "noStart";
    // Without the owner's facts the event has no command and no address to show.
    const hidden = found.reason === "cannotStart" ? !found.command
      : (found.reason === "held" || found.reason === "redirect") && !found.api_url;
    const why = !noStart ? (hidden ? `${found.reason}Hidden` : found.reason)
      : found.folder ? "noFile" : found.no_file ? "noFileHidden" : mayDo("settings") ? "noStart" : "noStartHere";
    begin(`comfyCard.title.${media}`);
    say(`comfyCard.why.${why}`, { ...found, url: found.api_url, count: found.seconds });
    const warning = el("p", "load-notice-reason");
    const allowed = offers.filter((offer) => offer === "again" || mayDo(FOR_OWNER.includes(offer) ? "owner" : "settings"));
    for (const offer of allowed) {
      if (offer === "again" && again) button("loadNotice.action.tryAgain", restart);
      if (offer === "folder") button("comfyCard.folder", () => chooseFolder(warning));
      if (offer[0] === "=") {
        button("comfyCard.settings", () => window.gotoSetting(offer.slice(1), FOR_OWNER.includes(offer) ? media : ""));
      }
      if (offer !== "own" || !own) continue;
      if (own.target !== "own") say("comfyCard.switches");
      if (own.installed) {
        if (noStart) button("comfyCard.use", () => useOwn(own));
        else button("comfyCard.settings", () => window.gotoSetting("comfy_target"));
      } else {
        if (own.state === "corrupt") say("settings.comfy.repairBody");
        say("comfyCard.download");
        button(own.state === "corrupt" ? "settings.comfy.repair" : "settings.comfy.setup", () => setUp(own));
      }
    }
    if (allowed.length < offers.length && allowed.every((offer) => offer === "again")) say("loadNotice.askOwner");
    card.append(warning, actions);
    const lines = !noStart ? [[found.holder, found.pid && `PID ${found.pid}`].filter(Boolean).join(", "), pageText(found.detail)].filter(Boolean)
      : [found.api_url && t("comfyCard.asked", { url: found.api_url }), ...(mayDo("owner")
        ? [t("comfyCard.files", { files: found.starters.join(", ") }), t("comfyCard.elsewhere")] : [])].filter(Boolean);
    if (!lines.length) return;
    const box = el("details", "think-block");
    box.style.marginTop = "10px";
    const inside = el("div");
    for (const line of lines) inside.appendChild(el("p", "load-notice-reason", line));
    box.append(el("summary", "", t("settings.diagnostics.scanDetails")), inside);
    card.appendChild(box);
  };

  return {
    onEvent(ev) {
      if (!ev || ev.type !== "comfy_missing" || !OFFERS[ev.reason]) return;
      found = { starters: [], ...ev, reason: ev.own && ev.reason !== "tooSlow" ? "ownStopped" : ev.reason };
    },
    show: (line) => !found || line !== found.text,
    async offer() {
      if (!found || !counts()) return;
      if (!log.textContent.trim()) log.style.display = "none";
      await draw();
    },
    async resume() {
      const own = await _own();
      if (own?.state === "installing") await setUp(own);
      else if (own?.installed) await useOwn(own);
      else if (own) await unfinished();
    },
  };
}

/** After a reload: the setup that this page's card began is shown to its end and starts no job. */
export function resumeComfySetup(media, log) {
  if (_comfyMark() === media && !log.parentElement.querySelector(".comfy-card")) createComfyCard(media, log).resume();
}
