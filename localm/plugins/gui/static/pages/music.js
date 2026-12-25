// SPDX-License-Identifier: AGPL-3.0-or-later
/* localm GUI - Music page. The library (grid, selection, bulk actions, detail
   modal, rename/move/delete) comes from app/media-gallery.js; this file adds
   the medium-specific bits. Cards are text-forward, with no thumbnail. */

"use strict";

import { $, authHeaders, checkModelsBeforeGenerate, createMissingModelOffer, dismissErrorToast, fetchImageURL, fmtBytes, jobStatusWord, revealFilledAdvanced, streamJob, toast } from "../app/helpers.js";
import { t } from "../app/i18n.js";
import { bindReloadToggle, createGallery, createJobFollower, musicPreview, playerDetail, reportMediaLoadFailure, refreshReloadToggle } from "../app/media-gallery.js";
import { createMusicModelPicker, mountEnhanceButton } from "../app/native-models.js";
import { createComfyCard, resumeComfySetup } from "../app/comfy-card.js";
import { createNativeWorkflowCard, nwfNumber, nwfSetField } from "../app/native-workflows.js";
import { chatPageModelChoice } from "../app/slash.js";
import { hideStop, showStop } from "./images.js";
import { modelOverrides } from "./workflow.js";
import { clearWorkflowFields, collectWorkflowFields, refreshWorkflowFields, workflowPanelHooks } from "../app/workflow-fields.js";

/* ================================================================ */
/*  Music library                                                    */
/* ================================================================ */

const musicJobs = createJobFollower();

const musicGallery = createGallery({
  slug: "music",
  listKey: "tracks",
  itemKey: "music.item",
  gridId: "music-history",
  heldAfterId: "music-result",
  bulkId: "music-bulk",
  moveDestKey: "localm.musicMoveDest",
  emptyIcon: "music",
  emptyTitleKey: "music.empty.title",
  emptyHintKey: "music.empty.hint",
  cardClass: "thumb-track",

  beforeRefresh: () => {
    refreshMusicBackend();
    refreshReloadToggle("music", "music-reload-llm");
    musicJobs.adopt("music", (jobId) => runMusicJob(async () => jobId, false))
      .then(() => { if (!musicJobs.busy) resumeComfySetup("music", $("music-log")); });
  },

  buildPreview: musicPreview,
  buildDetailPreview: playerDetail("audio", "music.playFailed", "mediaGallery.trackLoadFailed"),
  caption: (item) => item.name,

  reuse: (item) => reuseMusicItem(item),
});

/* Fill the Music page's fields from a track's saved settings (the "reuse" action). */
export function reuseMusicItem(item) {
  const m = item.meta || {};
  $("music-tags").value = m.tags || "";
  $("music-lyrics").value = m.lyrics || "";
  $("music-duration").value = m.duration_seconds ?? "";
  $("music-seed").value = m.seed ?? "";
  $("music-steps").value = (m.acestep_v1?.oss_steps || []).length ? "" : (m.steps ?? "");
  $("music-cfg").value = m.cfg ?? "";
  if ($("music-shift")) $("music-shift").value = m.shift ?? "";
  if ($("music-v1-sampler")) fillV1Fields(m);
  // Most of these fields live behind this page's Advanced fold; open it when
  // they are filled.
  revealFilledAdvanced($("view-music"));
}

export const refreshMusicHistory = musicGallery.refresh;

bindReloadToggle("music", "music-reload-llm");

/* Which backend generates (from /api/music/backend). The native backend has no
   ComfyUI workflow, so the Workflow card is hidden and its model picks are not
   sent while it is active; the note under the Generate heading says which
   backend runs. */
export const musicBackend = { active: null, choice: null, data: null };

/* The ACE-Step v1 sampling fields: shown while the native backend runs an ACE-Step v1
   checkpoint (the picker's DiT choice, or the settings' default DiT). */
const V1_NUMBERS = [["lyrics_strength", "music-v1-lyrics-strength"]];
const V1_OPTION_NUMBERS = [["omega", "music-v1-omega"], ["guidance_interval", "music-v1-interval"],
                           ["guidance_decay", "music-v1-decay"], ["min_guidance", "music-v1-min-guidance"],
                           ["text_guidance", "music-v1-text-guidance"],
                           ["lyric_guidance", "music-v1-lyric-guidance"]];
const V1_OPTION_FLAGS = [["erg_tag", "music-v1-erg-tag"], ["erg_lyric", "music-v1-erg-lyric"],
                         ["erg_diffusion", "music-v1-erg-diffusion"]];

const V1_DURATION = { min: "3", max: "240" };
let pageDuration = null;

function setV1Visible(v1) {
  renderBackendNote();
  const show = v1 && musicBackend.active === "native";
  const duration = $("music-duration");
  if (duration) {
    if (pageDuration === null) pageDuration = { min: duration.min, max: duration.max };
    const limits = show ? V1_DURATION : pageDuration;
    duration.min = limits.min;
    duration.max = limits.max;
  }
  for (const node of document.querySelectorAll("#view-music .music-v1-only")) node.hidden = !show;
  refreshV1Inert();
  const values = musicBackend.active === "native" ? musicModelPicker.values() : null;
  for (const [id, name, key] of [["music-steps", "steps", "music.stepsPlaceholder"],
                                 ["music-cfg", "cfg", "music.cfgPlaceholder"],
                                 ["music-shift", "shift", ""]]) {
    const input = $(id);
    if (!input) continue;
    const suffix = show ? "V1" : (musicBackend.active === "native" ? "Native" : "");
    input.dataset.i18nPlaceholder = values || !key ? "nativeWorkflows.modelDefault" : `${key}${suffix}`;
    input.placeholder = values ? t("video.defaultPlaceholder", { value: values[name] })
      : t(input.dataset.i18nPlaceholder);
  }
}

export const musicModelPicker = createMusicModelPicker({ mountId: "music-native-models", onChange: setV1Visible });

/* The ACE-Step v1 sampling inputs the page holds, as request fields; empty fields and
   fields left at the default are left out. Nothing for another engine. */
export function musicV1Fields() {
  if (!musicModelPicker.isV1()) return {};
  const out = {};
  const sampler = $("music-v1-sampler").value;
  if (sampler) out.sampler_name = sampler;
  for (const [field, id] of V1_NUMBERS) {
    const v = nwfNumber(id);
    if (v !== null && !$(id).disabled) out[field] = v;
  }
  const opts = {};
  const guidanceType = $("music-v1-guidance-type");
  if (guidanceType.value && !guidanceType.disabled) opts.guidance_type = guidanceType.value;
  for (const [field, id] of V1_OPTION_NUMBERS) {
    const v = nwfNumber(id);
    if (v !== null && !$(id).disabled) opts[field] = v;
  }
  for (const [field, id] of V1_OPTION_FLAGS) {
    if (!$(id).checked && !$(id).disabled) opts[field] = false;
  }
  const oss = $("music-v1-oss-steps").value.trim();
  if (oss) opts.oss_steps = oss;
  if (Object.keys(opts).length) out.acestep_v1 = opts;
  return out;
}

const V1_DEFAULTS = { steps: 60, guidance: 15, scheduler: "euler", guidance_interval: 0.5,
                      guidance_decay: 0, text_guidance: 0, lyric_guidance: 0, erg_lyric: true };
const V1_GUIDED_ONLY = ["guidance_type", "guidance_decay", "min_guidance", "text_guidance", "lyric_guidance"];
const V1_ERG = ["erg_tag", "erg_lyric", "erg_diffusion"];
const V1_FIELD_IDS = {
  lyrics_strength: "music-v1-lyrics-strength", steps: "music-steps", guidance: "music-cfg", omega: "music-v1-omega",
  guidance_type: "music-v1-guidance-type", guidance_interval: "music-v1-interval",
  guidance_decay: "music-v1-decay", min_guidance: "music-v1-min-guidance",
  text_guidance: "music-v1-text-guidance", lyric_guidance: "music-v1-lyric-guidance",
  erg_tag: "music-v1-erg-tag", erg_lyric: "music-v1-erg-lyric", erg_diffusion: "music-v1-erg-diffusion",
};

/* The ACE-Step v1 inputs its sampler ignores under the others, as {field: rule}; the rule is
   the key of the explaining sentence "musicV1.inert.<rule>". *given* holds the values set
   (API field names; an ERG switch only as false); with *all* every input counts as set; *lyricsBlank*
   is true when the song has no lyrics. Mirrors
   SamplerOptions.inert_fields. */
export function v1InertFields(given, all = false, lyricsBlank = false) {
  const set = (k) => given[k] !== undefined && given[k] !== null;
  const val = (k) => (set(k) ? given[k] : V1_DEFAULTS[k]);
  const names = new Set(all ? [...Object.keys(V1_FIELD_IDS)]
    : Object.keys(given).filter((k) => set(k) && (!V1_ERG.includes(k) || given[k] === false)));
  const oss = (Array.isArray(given.oss_steps) ? given.oss_steps : String(given.oss_steps || "").split(","))
    .map((n) => String(n).trim()).filter(Boolean);
  const steps = oss.length || Number(val("steps"));
  const guidanceOn = ![0, 1].includes(Number(val("guidance")));
  const interval = Number(val("guidance_interval"));
  const start = Math.floor(steps * ((1 - interval) / 2));
  const end = guidanceOn ? Math.floor(steps * (interval / 2 + 0.5)) : 0;
  const text = Number(val("text_guidance")), lyric = Number(val("lyric_guidance"));
  const out = {};
  const mark = (fields, rule) => { for (const f of fields) if (names.has(f) && !(f in out)) out[f] = rule; };
  if (lyricsBlank) mark(["lyrics_strength"], "lyrics_blank");
  if (oss.length) mark(["steps"], "steps_list");
  if (val("scheduler") === "pingpong") mark(["omega"], "omega_pingpong");
  if (!guidanceOn) {
    mark([...V1_GUIDED_ONLY, "guidance_interval", ...V1_ERG], "guidance_off");
  } else if (end <= start) {
    mark(["guidance", ...V1_GUIDED_ONLY, ...V1_ERG], "no_guided_steps");
  } else if (text > 1 && lyric > 1) {
    mark(["guidance", "guidance_type", "guidance_decay", "min_guidance"], "double");
  } else {
    if (text > 0 || lyric > 0) mark(["text_guidance", "lyric_guidance"], "pair");
    if (end - start <= 1) mark(["min_guidance", "guidance_decay"], "single_step");
    if (Number(val("guidance_decay")) <= 0) mark(["min_guidance"], "decay_needed");
  }
  if (val("erg_lyric") === false) mark(["erg_tag"], "erg_lyric_off");
  return out;
}

/* The values the ACE-Step v1 controls hold, as :func:`v1InertFields` reads them. */
function v1GivenValues() {
  const given = {};
  for (const [field, id] of Object.entries(V1_FIELD_IDS)) {
    const node = $(id);
    if (!node) continue;
    if (V1_ERG.includes(field)) { if (!node.checked) given[field] = false; continue; }
    if (node.tagName === "SELECT") { if (node.value) given[field] = node.value; continue; }
    const v = nwfNumber(id);
    if (v !== null) given[field] = v;
  }
  const sampler = $("music-v1-sampler");
  if (sampler && sampler.value) given.scheduler = sampler.value;
  const oss = $("music-v1-oss-steps");
  if (oss && oss.value.trim()) given.oss_steps = oss.value.trim();
  return given;
}

/* Disable the controls whose value the ACE-Step v1 sampler would ignore (with the reason as
   their tooltip) and list the ignored values that are set under the controls; every control
   is enabled again for another engine. */
function refreshV1Inert() {
  const note = $("music-v1-inert-note");
  const active = musicBackend.active === "native" && musicModelPicker.isV1();
  const given = active ? v1GivenValues() : {};
  const blank = $("music-lyrics").value.trim() === "";
  const disabled = active ? v1InertFields(given, true, blank) : {};
  for (const [field, id] of Object.entries(V1_FIELD_IDS)) {
    const node = $(id);
    if (!node) continue;
    const rule = disabled[field];
    node.disabled = !!rule && rule !== "pair";
    node.title = node.disabled ? t(`musicV1.inert.${rule}`) : "";
  }
  if (!note) return;
  const rules = [...new Set(Object.values(active ? v1InertFields(given, false, blank) : {}))];
  note.textContent = rules.map((r) => t(`musicV1.inert.${r}`)).join(" ");
  note.hidden = !rules.length;
}

/* Fill the ACE-Step v1 fields from a track's saved settings (the "reuse" action). */
function fillV1Fields(meta) {
  const opts = meta.acestep_v1 || {};
  $("music-v1-sampler").value = opts.scheduler && opts.scheduler !== "euler" ? opts.scheduler : "";
  $("music-v1-guidance-type").value = opts.guidance_type && opts.guidance_type !== "apg" ? opts.guidance_type : "";
  const fill = (id, v, def) => { $(id).value = v === undefined || v === def ? "" : v; };
  fill("music-v1-lyrics-strength", meta.lyrics_strength, 1);
  fill("music-v1-omega", opts.omega, 10);
  fill("music-v1-interval", opts.guidance_interval, 0.5);
  fill("music-v1-decay", opts.guidance_decay, 0);
  fill("music-v1-min-guidance", opts.min_guidance, 3);
  fill("music-v1-text-guidance", opts.text_guidance, 0);
  fill("music-v1-lyric-guidance", opts.lyric_guidance, 0);
  for (const [field, id] of V1_OPTION_FLAGS) $(id).checked = opts[field] !== false;
  $("music-v1-oss-steps").value = (opts.oss_steps || []).join(", ");
  refreshV1Inert();
}

$("view-music").addEventListener("input", refreshV1Inert);
$("view-music").addEventListener("change", refreshV1Inert);

/* The native workflow card: presets of the ACE-Step parts and the settings below. */
export const musicWorkflowCard = createNativeWorkflowCard({
  media: "music", mountId: "music-native-workflows", picker: musicModelPicker, logId: "music-log",
  fields: {
    read: () => ({
      duration_seconds: nwfNumber("music-duration"), steps: nwfNumber("music-steps"),
      cfg: nwfNumber("music-cfg"), shift: nwfNumber("music-shift"), seed: nwfNumber("music-seed"),
    }),
    apply: (p) => {
      if (p.tags) nwfSetField("music-tags", p.tags);
      if (p.lyrics !== undefined) nwfSetField("music-lyrics", p.lyrics);
      if (p.duration_seconds !== undefined) nwfSetField("music-duration", p.duration_seconds);
      for (const [key, id] of [["steps", "music-steps"], ["cfg", "music-cfg"],
                               ["shift", "music-shift"], ["seed", "music-seed"]]) {
        nwfSetField(id, p[key]);
      }
      revealFilledAdvanced($("view-music"));
    },
  },
});

mountEnhanceButton({ media: "music", fieldId: "music-tags" });

function renderBackendNote() {
  const note = $("music-backend-note");
  if (!note) return;
  const data = musicBackend.data || {};
  let text = "";
  if (musicBackend.active === "native") {
    const n = data.native || {};
    const missing = n.missing || [];
    if (musicModelPicker.isV1()) {
      text = t("music.backendNativeV1");
    } else if (missing.length) {
      const size = missing.reduce((sum, m) => sum + (m.size_bytes || 0), 0);
      const all = Object.keys(n.models || {}).length;
      text = missing.length < all
        ? t("music.backendNativeSomeMissing",
          { count: missing.length, total: all, size: fmtBytes(size) })
        : t("music.backendNativeMissing", { size: fmtBytes(size) });
    } else {
      const rt = n.runtime || {};
      text = t("music.backendNative", {
        runtime: rt.installed ? (rt.backend || rt.choice) : t("music.backendRuntimeOnFirstUse"),
      });
    }
  } else if (musicBackend.active === "comfy") {
    text = t("music.backendComfy");
  }
  note.textContent = text;
  note.hidden = !text;
}

/* Read the active ComfyUI workflow's own inputs (a reference audio loader and
   any field the user shows) into this page; the encoder values show for
   ComfyUI only. */
export async function refreshMusicWorkflowFields() {
  const native = musicBackend.active === "native";
  for (const node of document.querySelectorAll("#view-music .music-comfy-only")) {
    node.hidden = native;
  }
  if (native) {
    clearWorkflowFields("music", "music-workflow-fields");
    return;
  }
  await refreshWorkflowFields("music", "music-workflow-fields");
}
workflowPanelHooks.music = refreshMusicWorkflowFields;

export async function refreshMusicBackend() {
  let data;
  try {
    const r = await fetch("/api/music/backend", { headers: authHeaders() });
    if (!r.ok) return;
    data = await r.json();
  } catch { return; }
  musicBackend.active = data.active || null;
  musicBackend.choice = data.choice || null;
  musicBackend.data = data;
  const native = musicBackend.active === "native";
  renderBackendNote();
  const card = $("music-workflow-card");
  if (card) card.hidden = native;
  const workflows = $("music-native-workflow-card");
  if (workflows) {
    workflows.hidden = !native;
    if (native) musicWorkflowCard.refresh();
  }
  for (const node of document.querySelectorAll("#view-music .music-native-only")) {
    node.hidden = !native;
  }
  const picker = $("music-native-models");
  if (picker) {
    picker.hidden = !native;
    if (native) musicModelPicker.refresh();
  }
  setV1Visible(native && musicModelPicker.isV1());
  refreshMusicWorkflowFields();
}

/* ================================================================ */
/*  Generation                                                       */
/* ================================================================ */

$("music-generate").onclick = async () => {
  const tags = $("music-tags").value.trim();
  if (!tags) { toast(t("music.enterTags"), true); return; }
  dismissErrorToast(t("music.enterTags"));
  const body = { tags };
  const lyrics = $("music-lyrics").value.trim();
  if (lyrics) body.lyrics = lyrics;
  const durationEl = $("music-duration");
  const durationRaw = durationEl.value.trim();
  const duration = Number(durationRaw);
  const minDuration = Number(durationEl.min) || 1, maxDuration = Number(durationEl.max) || 3600;
  if (durationRaw === "" || !Number.isFinite(duration) || duration < minDuration || duration > maxDuration) {
    toast(t("music.durationRange", { min: minDuration, max: maxDuration }), true);
    return;
  }
  dismissErrorToast(t("music.durationRange", { min: minDuration, max: maxDuration }));
  body.duration_seconds = duration;
  for (const [field, id] of [["seed", "music-seed"], ["steps", "music-steps"],
                             ["cfg", "music-cfg"]]) {
    const v = $(id).value.trim();
    if (v !== "" && !Number.isNaN(Number(v)) && !$(id).disabled) body[field] = Number(v);
  }
  if (musicBackend.active === null) await refreshMusicBackend();
  const native = musicBackend.active === "native";
  if (native && musicWorkflowCard.pending) {
    $("music-generate").disabled = true;
    let ready;
    try { ready = await musicWorkflowCard.prepare(); } finally { $("music-generate").disabled = false; }
    if (!ready) return;
  }
  const picked = musicModelFields(native);
  const nativeChoice = native ? picked : {};
  Object.assign(body, picked);
  if (native) {
    const shift = nwfNumber("music-shift");
    if (shift !== null) body.shift = shift;
    Object.assign(body, musicV1Fields());
  }
  if (!native) {
    const bpm = $("music-bpm").value.trim();
    if (bpm !== "" && !Number.isNaN(Number(bpm))) body.bpm = Number(bpm);
    for (const [field, id] of [["keyscale", "music-key"], ["timesignature", "music-time-signature"],
                               ["language", "music-language"]]) {
      const v = $(id).value.trim();
      if (v) body[field] = v;
    }
    const fields = collectWorkflowFields("music");
    if (fields.error) { toast(fields.error, true); return; }
    Object.assign(body, fields);
  }
  await musicJobs.run(() => runMusicJob(async (log) => {
    const proceed = await checkModelsBeforeGenerate("music", log,
      native ? nativeChoice : { model_overrides: body.model_overrides });
    if (!proceed) return null;
    const r = await fetch("/api/music", {
      method: "POST", headers: authHeaders(), body: JSON.stringify(body),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || r.statusText);
    return data.job_id;
  }));
};

/* The model fields Generate sends: the native picker's components on the
   native backend, the workflow panel's model picks on ComfyUI (none when
   nothing was picked). */
function musicModelFields(native) {
  if (native) return musicModelPicker.choice();
  const picks = JSON.parse(JSON.stringify(modelOverrides.music || {}));
  return picks && Object.keys(picks).length ? { model_overrides: picks } : {};
}

/* The model fields of this page's pick for the chat's /generate-music, read
   against the active backend and the registered models; null when this page's Generate would refuse
   (an applied workflow's main model is still not registered). */
export async function musicPageModelChoice() {
  await refreshMusicBackend();
  const native = musicBackend.active === "native";
  if (native) {
    await musicModelPicker.refresh();
    if (musicWorkflowCard.pending && !(await musicWorkflowCard.prepare())) return null;
  }
  return musicModelFields(native);
}
chatPageModelChoice.music = musicPageModelChoice;

/* Run one music job on this page: *start(log)* resolves to the job id to
   follow (null when nothing was started); its log lines and the track fill
   the page, and the end status is toasted. */
async function runMusicJob(start, mayRepeat = true) {
  $("music-generate").disabled = true;
  const log = $("music-log");
  log.style.display = "block";
  log.textContent = "";
  $("music-result").replaceChildren();
  const comfy = createComfyCard("music", log, mayRepeat && (() => musicJobs.run(() => runMusicJob(start))));
  try {
    const jobId = await start(log);
    if (!jobId) return;
    showStop("music-stop", jobId);
    const missing = createMissingModelOffer(log);
    const end = await streamJob(jobId, (line, raw) => {
      if (!missing.show(line) || !comfy.show(raw)) return;
      log.textContent += line + "\n";
      log.scrollTop = log.scrollHeight;
    }, undefined, undefined, (ev) => { missing.onEvent(ev); comfy.onEvent(ev); });
    if (end.status === "done" && end.result) {
      toast(t("music.generatedToast"));
      const player = document.createElement("audio");
      player.controls = true;
      player.style.width = "100%";
      reportMediaLoadFailure(player, "music.playFailed");
      player.dataset.downloadName = end.result;
      player.src = await fetchImageURL(
        "/api/music/file/" + encodeURIComponent(end.result));
      $("music-result").appendChild(player);
      refreshMusicHistory();
    } else {
      toast(t("music.generationStatus", { status: jobStatusWord(end.status) }), end.status !== "cancelled");
      await missing.offer();
      await comfy.offer();
    }
  } catch (e) {
    toast(t("music.generationFailed", { message: e.message }), true);
  } finally {
    $("music-generate").disabled = false;
    hideStop("music-stop");
  }
}
