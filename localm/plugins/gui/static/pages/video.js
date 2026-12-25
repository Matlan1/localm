// SPDX-License-Identifier: AGPL-3.0-or-later
/* localm GUI - Video page. The library (grid, selection, bulk actions, detail
   modal, rename/move/delete) comes from app/media-gallery.js; this file adds
   the medium-specific bits. */

"use strict";

import { MIB, $, authHeaders, checkModelsBeforeGenerate, createJobPreview, createMissingModelOffer, dismissErrorToast, fetchImageURL, fmtBytes, jobStatusWord, revealFilledAdvanced, streamJob, toast } from "../app/helpers.js";
import { t } from "../app/i18n.js";
import { bindReloadToggle, createGallery, createJobFollower, playerDetail, reportMediaLoadFailure, videoPreview, refreshReloadToggle } from "../app/media-gallery.js";
import { createNativeGenControls, createNativeModelPicker, mountEnhanceButton } from "../app/native-models.js";
import { createComfyCard, resumeComfySetup } from "../app/comfy-card.js";
import { createNativeWorkflowCard, nwfNumber, nwfSetField, nwfSetSelect } from "../app/native-workflows.js";
import { chatPageModelChoice } from "../app/slash.js";
import { hideStop, showStop } from "./images.js";
import { modelOverrides } from "./workflow.js";
import { clearWorkflowFields, collectWorkflowFields, refreshWorkflowFields, workflowFieldsState, workflowTakesRole, workflowPanelHooks } from "../app/workflow-fields.js";

/* ================================================================ */
/*  Video library                                                    */
/* ================================================================ */

const videoJobs = createJobFollower();

const videoGallery = createGallery({
  slug: "video",
  listKey: "videos",
  itemKey: "video.item",
  gridId: "video-history",
  heldAfterId: "video-result",
  bulkId: "video-bulk",
  moveDestKey: "localm.videoMoveDest",
  emptyIcon: "video",
  emptyTitleKey: "video.empty.title",
  emptyHintKey: "video.empty.hint",

  beforeRefresh: () => {
    refreshVideoBackend();
    refreshReloadToggle("video", "video-reload-llm");
    videoJobs.adopt("video", (jobId) => runVideoJob(async () => jobId, false))
      .then(() => { if (!videoJobs.busy) resumeComfySetup("video", $("video-log")); });
  },

  buildPreview: videoPreview,
  buildDetailPreview: playerDetail("video", "video.playFailed", "video.loadFailed"),
  caption: (item) => (item.meta?.prompt
    ? item.meta.prompt.slice(0, 60)
    : `${item.name} · ${(item.size_bytes / MIB).toFixed(1)} MB`),

  reuse: async (item) => {
    const m = item.meta || {};
    $("video-prompt").value = m.prompt || "";
    $("video-negative").value = m.negative_prompt || "";
    $("video-image").value = m.input_image || "";
    $("video-end-image").value = (m.input_files || {}).end_image || m.end_image || "";
    $("video-seconds").value = m.seconds ?? "";
    $("video-fps").value = m.fps <= Number($("video-fps").max) ? m.fps : "";
    $("video-width").value = m.width ?? "";
    $("video-height").value = m.height ?? "";
    $("video-seed").value = m.seed ?? "";
    $("video-steps").value = m.steps ?? "";
    $("video-cfg").value = m.cfg ?? "";
    if ($("video-flow-shift")) $("video-flow-shift").value = m.flow_shift ?? "";
    if ($("video-high-noise-steps")) $("video-high-noise-steps").value = m.high_noise_steps ?? "";
    if (m.backend === "native") {
      // A clip made with the recommended set names the set, not a registered
      // model; that leaves the picker on its default (the recommended set).
      const model = m.model ? await videoModelPicker.matchModel(m.model) : "";
      videoModelPicker.setModels({ ...(m.components || {}), model });
      videoModelPicker.setLoras(m.loras || []);
      videoGen.set(m);
    }
    // Most of these fields live behind this page's Advanced fold; open it when
    // they are filled.
    revealFilledAdvanced($("view-video"));
  },
});

export const refreshVideoHistory = videoGallery.refresh;

bindReloadToggle("video", "video-reload-llm");

/* Which backend generates (from /api/video/backend). The native backend takes
   no workflow model picks; the note under the Generate heading says which
   backend runs and which model it uses, and the placeholders show what an
   empty box means for the backend that will run. */
export const videoBackend = { active: null, choice: null, native: {} };

/* Built-in engine: each box, and its value in a model's defaults. */
const NATIVE_DEFAULTS = [["video-fps", "fps"], ["video-width", "width"],
                         ["video-height", "height"], ["video-steps", "steps"],
                         ["video-cfg", "cfg_scale"], ["video-flow-shift", "flow_shift"]];

/* Show the values of the picked model in the empty boxes: from *data* (the model
   picker's answer), else of the starter model when none is set. */
function showNativeDefaults(data) {
  if (videoBackend.active !== "native") return;
  const { model, recommended = {} } = videoBackend.native;
  let values = !model || model === recommended.name ? recommended : {};
  if (data && data.preview) values = data.preview.defaults || {};
  for (const [id, key] of NATIVE_DEFAULTS) {
    const value = values[key] ?? null;
    $(id).placeholder = value === null ? t("nativeWorkflows.modelDefault")
      : t("video.defaultPlaceholder", { value });
  }
}

export const videoModelPicker = createNativeModelPicker(
  { media: "video", prefix: "video", mountId: "video-native-models", onData: showNativeDefaults });

const videoGen = createNativeGenControls({ prefix: "video" });

/* The Start and End image fields by the workflow input role they fill. */
const VIDEO_IMAGE_FIELDS = { start_image: "video-image", end_image: "video-end-image" };

/* Mark the image fields an applied workflow takes (*inputs*: roles) with a
   placeholder saying so, and clear the mark on the others. */
function markWorkflowImages(inputs) {
  for (const [role, id] of Object.entries(VIDEO_IMAGE_FIELDS)) {
    const node = $(id);
    if (!node) continue;
    const wanted = inputs.includes(role);
    node.dataset.workflowInput = wanted ? "1" : "";
    node.placeholder = wanted ? t("video.workflowImagePlaceholder") : t("video.startImagePlaceholder");
  }
}

/* The native workflow card: presets of models and the settings below. */
export const videoWorkflowCard = createNativeWorkflowCard({
  media: "video", mountId: "video-native-workflows", picker: videoModelPicker, logId: "video-log",
  fields: {
    read: () => ({
      negative_prompt: $("video-negative").value.trim() || null,
      seconds: nwfNumber("video-seconds"), fps: Math.round(nwfNumber("video-fps") ?? 0) || null,
      width: nwfNumber("video-width"), height: nwfNumber("video-height"),
      steps: nwfNumber("video-steps"), cfg: nwfNumber("video-cfg"),
      flow_shift: nwfNumber("video-flow-shift"),
      high_noise_steps: nwfNumber("video-high-noise-steps"), seed: nwfNumber("video-seed"),
      sample_method: $("video-sampler")?.value || null, scheduler: $("video-scheduler")?.value || null,
    }),
    inputs: () => Object.entries(VIDEO_IMAGE_FIELDS)
      .filter(([, id]) => $(id) && ($(id).value.trim() || $(id).dataset.workflowInput === "1"))
      .map(([role]) => role),
    apply: (p, inputs = []) => {
      markWorkflowImages(inputs);
      if (p.prompt) nwfSetField("video-prompt", p.prompt);
      if (p.negative_prompt !== undefined) nwfSetField("video-negative", p.negative_prompt);
      for (const [key, id] of [["width", "video-width"], ["height", "video-height"],
                               ["steps", "video-steps"], ["cfg", "video-cfg"], ["fps", "video-fps"],
                               ["flow_shift", "video-flow-shift"],
                               ["high_noise_steps", "video-high-noise-steps"],
                               ["seed", "video-seed"]]) {
        nwfSetField(id, p[key]);
      }
      if (p.seconds !== undefined) nwfSetField("video-seconds", p.seconds);
      nwfSetSelect($("video-sampler"), p.sample_method || "");
      nwfSetSelect($("video-scheduler"), p.scheduler || "");
      revealFilledAdvanced($("view-video"));
    },
  },
});

mountEnhanceButton({
  media: "video", fieldId: "video-prompt",
  familyOf: () => ({ family: videoModelPicker.family(), label: videoModelPicker.familyLabel() }),
});

const videoLivePreview = createJobPreview("video-preview");

const COMFY_PLACEHOLDERS = [["video-fps", "video.fpsPlaceholderWorkflow"],
                            ["video-width", "video.widthPlaceholder"],
                            ["video-height", "video.heightPlaceholder"],
                            ["video-steps", "video.stepsPlaceholder"],
                            ["video-cfg", "video.cfgPlaceholder"]];

export async function refreshVideoBackend() {
  let data;
  try {
    const r = await fetch("/api/video/backend", { headers: authHeaders() });
    if (!r.ok) return;
    data = await r.json();
  } catch { return; }
  videoBackend.active = data.active || null;
  videoBackend.choice = data.choice || null;
  const native = videoBackend.active === "native";
  const n = data.native || {};
  videoBackend.native = n;
  const rec = n.recommended || {};
  const note = $("video-backend-note");
  if (note) {
    let text = "";
    if (native) {
      text = n.model
        ? t("video.backendNative", { model: n.model, runtime: n.runtime || t("images.backendRuntimeOnFirstUse") })
        : t("video.backendNativeNoModel", { name: rec.name || "", size: fmtBytes(rec.size_bytes || 0) });
    } else if (videoBackend.active === "comfy") {
      text = t("video.backendComfy");
    }
    note.textContent = text;
    note.hidden = !text;
  }
  const picker = $("video-native-models");
  if (picker) {
    picker.hidden = !native;
    if (native) videoModelPicker.refresh().then(() => videoGen.populate(videoModelPicker.data));
  }
  for (const node of document.querySelectorAll("#view-video .video-native-only")) {
    node.hidden = !native;
  }
  const comfyCard = $("video-workflow-card");
  if (comfyCard) comfyCard.hidden = native;
  const workflows = $("video-native-workflow-card");
  if (workflows) {
    workflows.hidden = !native;
    if (native) videoWorkflowCard.refresh();
  }
  if (native) {
    showNativeDefaults(videoModelPicker.data);
  } else {
    for (const [id, key] of COMFY_PLACEHOLDERS) $(id).placeholder = t(key);
  }
  const comfyLoras = $("video-comfy-loras");
  if (comfyLoras) comfyLoras.hidden = native;
  if (native) {
    clearWorkflowFields("video", "video-workflow-fields");
    setEndImageAvailable(true, "", t("video.endImageNative"));
  } else {
    refreshVideoWorkflowFields();
    videoModelPicker.lorasInto(comfyLoras);
  }
}

/* ================================================================ */
/*  Generation                                                       */
/* ================================================================ */

/* Loaders the page's Start and End image fields cover. */
const VIDEO_ROLE_COVERED = (m) => m.role === "start_image" || m.role === "end_image";

/* Enable or disable the End image field, with *why* (disabled) or *note*
   (enabled) shown under it. */
function setEndImageAvailable(available, why = "", note = "") {
  const input = $("video-end-image");
  const hint = $("video-end-image-hint");
  if (!input || !hint) return;
  input.disabled = !available;
  hint.textContent = available ? note : why;
  hint.hidden = !hint.textContent;
}

/* Read the active ComfyUI workflow's own inputs into this page. */
export async function refreshVideoWorkflowFields() {
  if (videoBackend.active === "native") return;
  const followRoles = (readFailed = false) => {
    const state = workflowFieldsState.video;
    if (state?.roles?.end_image === null) {
      // Not known without ComfyUI: the field stays usable.
      const why = readFailed ? t("video.endImageReadFailed") : t("video.endImageUnknown");
      setEndImageAvailable(true, "", state.pending ? "" : why);
      return;
    }
    setEndImageAvailable(workflowTakesRole("video", "end_image"), t("video.endImageNoInput"));
  };
  const data = await refreshWorkflowFields("video", "video-workflow-fields", VIDEO_ROLE_COVERED,
                                           followRoles);
  if (data === undefined) return;
  if (data === null) {
    // The field keeps the state the last answered read gave it.
    const why = t("video.endImageReadFailed");
    setEndImageAvailable(!$("video-end-image").disabled, why, why);
    return;
  }
  followRoles(Boolean(data.readFailed));
}
workflowPanelHooks.video = refreshVideoWorkflowFields;

$("video-generate").onclick = async () => {
  const promptText = $("video-prompt").value.trim();
  if (!promptText) { toast(t("video.enterPrompt"), true); return; }
  dismissErrorToast(t("video.enterPrompt"));
  const body = { prompt: promptText };
  const negative = $("video-negative").value.trim();
  if (negative) body.negative_prompt = negative;
  const image = $("video-image").value.trim();
  if (image) body.input_image = image;
  const endImage = $("video-end-image").disabled ? "" : $("video-end-image").value.trim();
  if (endImage) body.end_image = endImage;
  for (const [field, id] of [["seconds", "video-seconds"], ["fps", "video-fps"],
                             ["width", "video-width"], ["height", "video-height"],
                             ["seed", "video-seed"], ["steps", "video-steps"],
                             ["cfg", "video-cfg"]]) {
    const v = $(id).value.trim();
    if (v !== "" && !Number.isNaN(Number(v))) body[field] = Number(v);
  }
  const native = videoBackend.active === "native";
  if (!native) {
    const fields = collectWorkflowFields("video", { start_image: image, end_image: endImage });
    if (fields.error) { toast(fields.error, true); return; }
    Object.assign(body, fields);
  }
  if (native && videoWorkflowCard.pending) {
    $("video-generate").disabled = true;
    let ready;
    try { ready = await videoWorkflowCard.prepare(); } finally { $("video-generate").disabled = false; }
    if (!ready) return;
  }
  const picked = videoModelFields(native);
  const nativeChoice = native ? picked : {};
  Object.assign(body, picked);
  if (native) {
    Object.assign(body, videoGen.body());
    const shift = nwfNumber("video-flow-shift");
    if (shift !== null) body.flow_shift = shift;
    const highSteps = nwfNumber("video-high-noise-steps");
    if (highSteps !== null) body.high_noise_steps = highSteps;
  }
  await videoJobs.run(() => runVideoJob(async (log) => {
    const proceed = await checkModelsBeforeGenerate("video", log,
      { model_overrides: native ? undefined : body.model_overrides,
        native_models: nativeChoice.native_models });
    if (!proceed) return null;
    if (native) refreshVideoBackend();
    const r = await fetch("/api/video", {
      method: "POST", headers: authHeaders(), body: JSON.stringify(body),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || r.statusText);
    return data.job_id;
  }));
};

/* The model fields Generate sends: the native picker's models and LoRAs on the
   native backend; on ComfyUI the workflow panel's model picks and the LoRAs
   (each left out when empty). */
function videoModelFields(native) {
  if (native) return videoModelPicker.choice();
  const picks = JSON.parse(JSON.stringify(modelOverrides.video || {}));
  const { loras } = videoModelPicker.choice();
  return { ...(picks && Object.keys(picks).length ? { model_overrides: picks } : {}),
           ...(loras ? { loras } : {}) };
}

/* The model fields of this page's pick for the chat's /generate-video, read
   against the active backend and the registered models; null when this
   page's Generate would refuse (an applied workflow's main model is still
   not registered). */
export async function videoPageModelChoice() {
  await refreshVideoBackend();
  const native = videoBackend.active === "native";
  if (native) {
    await videoModelPicker.refresh();
    if (videoWorkflowCard.pending && !(await videoWorkflowCard.prepare())) return null;
  }
  return videoModelFields(native);
}
chatPageModelChoice.video = videoPageModelChoice;

/* Run one video job on this page: *start(log)* resolves to the job id to
   follow (null when nothing was started); its log lines, live preview and
   result fill the page, and the end status is toasted. */
async function runVideoJob(start, mayRepeat = true) {
  $("video-generate").disabled = true;
  videoLivePreview.clear();
  const log = $("video-log");
  log.style.display = "block";
  log.textContent = "";
  $("video-result").replaceChildren();
  const comfy = createComfyCard("video", log, mayRepeat && (() => videoJobs.run(() => runVideoJob(start))));
  try {
    const jobId = await start(log);
    if (!jobId) return;
    showStop("video-stop", jobId);
    const missing = createMissingModelOffer(log);
    const end = await streamJob(jobId, (line, raw) => {
      if (!missing.show(line) || !comfy.show(raw)) return;
      log.textContent += line + "\n";
      log.scrollTop = log.scrollHeight;
    }, undefined, videoLivePreview.show, (ev) => { missing.onEvent(ev); comfy.onEvent(ev); });
    videoLivePreview.clear();
    if (end.status === "done" && end.result) {
      toast(t("video.generatedToast"));
      const player = document.createElement("video");
      player.controls = true;
      player.style.width = "100%";
      reportMediaLoadFailure(player, "video.playFailed");
      player.dataset.downloadName = end.result;
      player.src = await fetchImageURL(
        "/api/video/file/" + encodeURIComponent(end.result));
      $("video-result").appendChild(player);
      refreshVideoHistory();
    } else {
      toast(t("video.generationStatus", { status: jobStatusWord(end.status) }), end.status !== "cancelled");
      await missing.offer();
      await comfy.offer();
    }
  } catch (e) {
    toast(t("video.generationFailed", { message: e.message }), true);
  } finally {
    $("video-generate").disabled = false;
    videoLivePreview.clear();
    hideStop("video-stop");
  }
}
