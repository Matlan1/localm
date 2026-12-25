// SPDX-License-Identifier: AGPL-3.0-or-later
/* localm GUI - model pickers for the native media backends (Images, Video,
   Music pages). The choice applies to the next generation only and is sent
   as `native_models` (and `loras` for image/video); "Settings default" and
   "Automatic" send nothing for that slot, so Settings and the automatic
   component pick decide. The choice is remembered per page in localStorage. */

"use strict";

import { authHeaders, el, fmtBytes, offerNativeDownloads, toast } from "./helpers.js";
import { t } from "./i18n.js";
import { modelCache, refreshModels } from "./models-sidebar.js";
import { pageText } from "./remedies.js";

const NM_SLOT_KEYS = {
  clip_l: "nativeModels.slot.clipL",
  clip_g: "nativeModels.slot.clipG",
  t5xxl: "nativeModels.slot.t5xxl",
  llm: "nativeModels.slot.llm",
  vae: "nativeModels.slot.vae",
  clip_vision: "nativeModels.slot.clipVision",
  llm_vision: "nativeModels.slot.llmVision",
};
const NM_MUSIC_KEYS = {
  dit: "nativeModels.music.dit",
  text_encoder: "nativeModels.music.textEncoder",
  vae: "nativeModels.music.vae",
  lm: "nativeModels.music.lm",
  vocoder: "nativeModels.music.vocoder",
};
const NM_MAX_LORAS = 8;

function nmLoad(key, fallback) {
  try {
    const raw = localStorage.getItem(key);
    const v = raw ? JSON.parse(raw) : null;
    return v && typeof v === "object" ? v : fallback;
  } catch { return fallback; }
}

function nmSave(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* storage unavailable */ }
}

/** Replaces *from* with *to* wherever *choice* ({slot: name} models and
 * {name} LoRAs) names it. Returns true when anything changed. */
function nmRenamed(choice, from, to) {
  let changed = false;
  for (const [slot, name] of Object.entries(choice.models || {})) {
    if (name === from) { choice.models[slot] = to; changed = true; }
  }
  for (const lora of choice.loras || []) {
    if (lora && lora.name === from) { lora.name = to; changed = true; }
  }
  return changed;
}

function nmStem(value) {
  return String(value || "").trim().toLowerCase().replace(/\.(safetensors|gguf|ckpt|sft|pt)$/, "");
}

function nmOption(value, text) {
  const o = document.createElement("option");
  o.value = value;
  o.textContent = text;
  return o;
}

/** A <select> whose first option (value "") is *firstText*, then *items*
 * ({name, file, family_label}) grouped by family. A *current* value missing
 * from *items* is kept as an option so a saved choice is never dropped. */
export function nativeModelSelect(items, current, firstText) {
  const sel = document.createElement("select");
  sel.appendChild(nmOption("", firstText));
  const others = items.filter((it) => it.fits === false);
  const groups = new Map();
  for (const it of items.filter((x) => x.fits !== false)) {
    const g = it.family_label || "";
    if (!groups.has(g)) groups.set(g, []);
    groups.get(g).push(it);
  }
  for (const [label, list] of groups) {
    const parent = label ? document.createElement("optgroup") : sel;
    if (label) { parent.label = label; sel.appendChild(parent); }
    for (const it of list) {
      parent.appendChild(nmOption(it.name, it.file && it.file !== it.name
        ? `${it.name} (${it.file})` : it.name));
    }
  }
  for (const it of others) {
    const text = it.file && it.file !== it.name ? `${it.name} (${it.file})` : it.name;
    sel.appendChild(nmOption(it.name, t("nativeModels.otherFamily", { name: text })));
  }
  if (current && ![...sel.options].some((o) => o.value === current)) {
    sel.appendChild(nmOption(current, t("nativeModels.notRegistered", { name: current })));
  }
  sel.value = current || "";
  return sel;
}

function nmField(labelText, control) {
  const wrap = el("div", "native-model-field");
  const label = el("label", null, labelText);
  wrap.append(label, control);
  return wrap;
}

/** The image/video picker mounted in #mountId. `choice()` returns
 * `{native_models, loras}` for the request body (empty values left out). */
export function createNativeModelPicker({ media, prefix, mountId, onData }) {
  const storeKey = `localm.nativeModels.${media}`;
  let state = nmLoad(storeKey, { models: {}, loras: [] });
  if (!state.models || typeof state.models !== "object") state.models = {};
  if (!Array.isArray(state.loras)) state.loras = [];
  let data = null;
  let seq = 0;

  const persist = () => nmSave(storeKey, state);

  window.addEventListener("localm:model-renamed", (e) => {
    if (nmRenamed(state, e.detail.from, e.detail.to)) persist();
  });

  const query = () => {
    const q = new URLSearchParams();
    for (const [k, v] of Object.entries(state.models)) if (v) q.set(k, v);
    return q.toString();
  };

  async function refresh() {
    const mount = document.getElementById(mountId);
    if (!mount) return;
    const mine = ++seq;
    let r;
    try {
      r = await fetch(`/api/${prefix}/native-models?${query()}`, { headers: authHeaders() });
    } catch { return; }
    if (mine !== seq) return;
    if (r.status === 400) {
      state.models = {};
      persist();
      return refresh();
    }
    if (!r.ok) return;
    data = await r.json();
    if (mine !== seq) return;
    render(mount);
    if (onData) onData(data);
  }

  function render(mount) {
    const cur = data.current || {};
    const prev = data.preview || null;
    const box = el("div", "native-models");
    const modelSel = nativeModelSelect(data.models || [], state.models.model || "",
      cur.model ? t("nativeModels.settingsDefault", { name: cur.model })
        : t("nativeModels.settingsDefaultNone"));
    modelSel.onchange = () => {
      state.models = modelSel.value ? { model: modelSel.value } : {};
      persist();
      refresh();
    };
    box.appendChild(nmField(t("nativeModels.model"), modelSel));

    const note = el("div", "sub native-models-note");
    if (prev) {
      if (prev.family_label && prev.needs && prev.needs.length) {
        note.textContent = t("nativeModels.needs", {
          family: prev.family_label,
          parts: prev.needs.map((s) => t(NM_SLOT_KEYS[s] || s)).join(", "),
        });
      } else if (prev.kind === "checkpoint") {
        note.textContent = t("nativeModels.checkpoint", { family: prev.family_label || "" });
      } else if (prev.kind === "unknown") {
        note.textContent = t("nativeModels.unknownFamily");
      }
    }
    if (note.textContent) box.appendChild(note);

    const needs = new Set([...((prev && prev.needs) || []), ...((prev && prev.optional) || [])]);
    const slots = data.slots || {};
    const unknown = prev && prev.kind === "unknown";
    const comps = (prev && prev.components) || {};
    for (const slot of Object.keys(slots)) {
      if (!needs.has(slot) && !state.models[slot] && !unknown) continue;
      const picked = comps[slot];
      const autoText = picked && picked.auto
        ? t("nativeModels.automatic", { name: picked.name })
        : (cur[slot] && !state.models.model
          ? t("nativeModels.settingsDefault", { name: cur[slot] })
          : t("nativeModels.automaticNone"));
      const sel = nativeModelSelect(slots[slot], state.models[slot] || "", autoText);
      sel.dataset.slot = slot;
      sel.onchange = () => {
        if (sel.value) state.models[slot] = sel.value;
        else delete state.models[slot];
        persist();
        refresh();
      };
      box.appendChild(nmField(t(NM_SLOT_KEYS[slot] || slot), sel));
    }

    const high = comps.high_noise_model;
    if (high) {
      box.appendChild(el("div", "sub native-high-noise",
        t("nativeModels.highNoise", { name: high.name })));
    }

    if (prev && prev.error) {
      const err = el("div", "sub");
      const offer = prev.offer || [];
      err.append(el("span", "job-state st-error", t("nativeModels.cannotRun")), " ");
      if (offer.length) {
        const labels = (prev.missing || []).map((m) => m.label).join(", ");
        const size = offer.reduce((n, m) => n + ((m.source && m.source.size_bytes) || 0), 0);
        err.append(t("nativeModels.missingFiles", { parts: labels }), " ");
        const dl = el("button", "btn-secondary btn-sm", size
          ? t("nativeModels.downloadMissing", { size: fmtBytes(size) })
          : t("nativeModels.downloadMissingNoSize"));
        dl.onclick = async () => {
          dl.disabled = true;
          try { await offerNativeDownloads(offer, null); } finally { refresh(); }
        };
        err.appendChild(dl);
      } else {
        err.append(pageText(prev.error));
      }
      box.appendChild(err);
    }
    for (const n of (prev && prev.notes) || []) box.appendChild(el("div", "sub", n));

    box.appendChild(renderLoras(() => render(document.getElementById(mountId))));
    mount.replaceChildren(box);
  }

  /* The LoRA rows; *rerender* redraws after a row is added or removed. A video
     row also picks the stage of a two-model job (both, high or low noise). */
  function renderLoras(rerender) {
    const wrap = el("div", "native-loras");
    wrap.appendChild(el("label", null, t("nativeModels.loras")));
    const available = (data && data.loras) || [];
    state.loras.forEach((item, i) => {
      const row = el("div", "native-lora-row");
      const sel = nativeModelSelect(available, item.name || "", t("nativeModels.loraPick"));
      sel.onchange = () => { item.name = sel.value; persist(); };
      const strength = document.createElement("input");
      strength.type = "number";
      strength.step = "0.05";
      strength.min = "-4";
      strength.max = "4";
      strength.value = item.strength ?? 1;
      strength.title = t("nativeModels.strength");
      strength.oninput = () => {
        const v = Number(strength.value);
        item.strength = Number.isFinite(v) ? v : 1;
        persist();
      };
      const remove = el("button", "btn-secondary btn-sm", t("nativeModels.removeLora"));
      remove.type = "button";
      remove.onclick = () => { state.loras.splice(i, 1); persist(); rerender(); };
      row.append(sel, strength);
      if (media === "video") {
        const stage = document.createElement("select");
        stage.className = "native-lora-stage";
        stage.title = t("nativeModels.stage");
        for (const s of ["both", "high", "low"]) {
          const o = document.createElement("option");
          o.value = s;
          o.textContent = t(`nativeModels.stage.${s}`);
          stage.appendChild(o);
        }
        stage.value = item.stage || "both";
        stage.onchange = () => { item.stage = stage.value; persist(); };
        row.appendChild(stage);
      }
      row.appendChild(remove);
      wrap.appendChild(row);
    });
    if (!available.length) {
      wrap.appendChild(el("div", "sub", t("nativeModels.noLoras")));
    } else if (state.loras.length < NM_MAX_LORAS) {
      const add = el("button", "btn-secondary btn-sm", t("nativeModels.addLora"));
      add.type = "button";
      add.onclick = () => {
        state.loras.push({ name: available[0].name, strength: 1 });
        persist();
        rerender();
      };
      wrap.appendChild(add);
    }
    return wrap;
  }

  function choice() {
    const models = {};
    for (const [k, v] of Object.entries(state.models)) if (v) models[k] = v;
    const loras = state.loras.filter((x) => x.name)
      .map((x) => ({ name: x.name, strength: Number.isFinite(Number(x.strength)) ? Number(x.strength) : 1,
                     ...(media === "video" && x.stage && x.stage !== "both" ? { stage: x.stage } : {}) }));
    const out = {};
    if (Object.keys(models).length) out.native_models = models;
    if (loras.length) out.loras = loras;
    return out;
  }

  function setLoras(list) {
    state.loras = (list || []).filter((x) => x && x.name).slice(0, NM_MAX_LORAS)
      .map((x) => ({ name: String(x.name), strength: Number(x.strength ?? 1),
                     ...(x.stage ? { stage: String(x.stage) } : {}) }));
    persist();
    if (data) render(document.getElementById(mountId));
  }

  function setModels(models) {
    state.models = {};
    for (const [k, v] of Object.entries(models || {})) if (v) state.models[k] = String(v);
    persist();
    return refresh();
  }

  // The registered model or LoRA whose name or file stem equals *wanted* (an
  // imported image names its model by file or display name), or "".
  async function matchOption(kind, wanted) {
    if (!data) await refresh();
    const list = (data && (kind === "lora" ? data.loras : data.models)) || [];
    const w = nmStem(wanted);
    if (!w) return "";
    const hit = list.find((x) => nmStem(x.name) === w || nmStem(x.file) === w);
    return hit ? hit.name : "";
  }

  /* Draw only the LoRA rows into *mount* (the ComfyUI side of a page). */
  async function lorasInto(mount) {
    if (!mount) return;
    if (!data) await refresh();
    const go = () => mount.replaceChildren(renderLoras(go));
    go();
  }

  return {
    refresh, choice, setLoras, setModels, lorasInto,
    matchModel: (name) => matchOption("model", name),
    matchLora: (name) => matchOption("lora", name),
    // The family of the model a job would load (from the preview), or "".
    family: () => (data && data.preview && data.preview.family) || "",
    familyLabel: () => (data && data.preview && data.preview.family_label) || "",
    get state() { return state; },
    get data() { return data; },
  };
}

/* Fill a <select> with *values* after its first (default, value "") option.
   The current value is kept when still offered; a *current* the list lacks
   is added so a restored setting is never dropped. */
function ngcFillSelect(sel, values, firstText, current) {
  if (!sel) return;
  const keep = current !== undefined ? current : sel.value;
  sel.replaceChildren(nmOption("", firstText));
  for (const v of values) sel.appendChild(nmOption(v.value, v.label));
  if (keep && ![...sel.options].some((o) => o.value === keep)) sel.appendChild(nmOption(keep, keep));
  sel.value = keep || "";
}

/* Select *value* in *sel*, adding it as an option when the list lacks it. */
function ngcSetSelect(sel, value) {
  if (!sel) return;
  if (value && ![...sel.options].some((o) => o.value === value)) {
    sel.appendChild(nmOption(value, value));
  }
  sel.value = value || "";
}

/** The sampler / scheduler / batch / hires controls of a native media page,
 * wired to the ids `<prefix>-sampler`, `-scheduler`, `-batch`, `-hires`,
 * `-hires-upscaler`, `-hires-model`, `-hires-scale`, `-hires-steps`,
 * `-hires-denoise` and `-hires-suggested` (only those present are used). Every field's empty value
 * means "the model's / backend's own default" and sends nothing; a hires
 * pass with every field empty is sent as `hires: {}` and the server fills it
 * from the model's suggestion.
 * `populate(data)` fills the dropdowns from a `/native-models` response,
 * `suggest(hires)` shows a model's hires suggestion (`preview.hires`, or null)
 * as the upscaler's default option and the scale / denoise placeholders
 * without changing any entered value; only the `-hires-suggested` button
 * replaces entered values (with the suggestion, or empties them when no
 * suggestion is known),
 * `body()` returns the request fields, `set(meta)` restores a gallery item's
 * sidecar settings. */
export function createNativeGenControls({ prefix }) {
  const node = (name) => document.getElementById(`${prefix}-${name}`);
  const number = (name) => {
    const el = node(name);
    if (!el) return null;
    const raw = String(el.value).trim();
    if (raw === "") return null;
    const n = Number(raw);
    return Number.isFinite(n) ? n : null;
  };

  let suggestion = null;
  let upscalerLabels = {};

  function syncHires() {
    const row = node("hires-model-row");
    const up = node("hires-upscaler");
    if (row && up) row.hidden = up.value !== "model";
    const scale = node("hires-scale");
    if (scale) {
      scale.placeholder = suggestion ? String(suggestion.scale) : t("images.hiresScalePlaceholder");
    }
    const denoise = node("hires-denoise");
    if (denoise) {
      const latent = !!(up && up.value.startsWith("latent"));
      const value = suggestion && (latent ? suggestion.latent_denoise : suggestion.denoise);
      denoise.placeholder = value ? String(value) : t("images.hiresDenoisePlaceholder");
    }
  }

  function suggestedText() {
    const name = suggestion && upscalerLabels[suggestion.upscaler];
    if (!name) return t("nativeModels.hiresSuggested");
    return t("nativeModels.hiresSuggestedValue", { name });
  }

  function suggest(hires) {
    suggestion = hires && typeof hires === "object" ? hires : null;
    const up = node("hires-upscaler");
    if (up && up.options.length) up.options[0].textContent = suggestedText();
    syncHires();
  }

  function populate(data) {
    if (!data) return;
    const s = data.sampling || {};
    const asItems = (names) => names.map((n) => ({ value: n, label: n }));
    ngcFillSelect(node("sampler"), asItems(s.sample_methods || []), t("nativeModels.samplerDefault"));
    ngcFillSelect(node("scheduler"), asItems(s.schedulers || []), t("nativeModels.schedulerDefault"));
    const ups = s.hires_upscalers || [];
    upscalerLabels = Object.fromEntries(ups.map((u) => [u.id, u.label]));
    suggestion = (data.preview && data.preview.hires) || null;
    ngcFillSelect(node("hires-upscaler"),
      ups.map((u) => ({ value: u.id, label: u.label })), suggestedText());
    const models = (data.upscalers || []).map((u) => ({
      value: u.name, label: u.file && u.file !== u.name ? `${u.name} (${u.file})` : u.name }));
    ngcFillSelect(node("hires-model"), models, t("nativeModels.hiresModelPick"));
    syncHires();
  }

  function body() {
    const out = {};
    const batch = number("batch");
    if (batch !== null && batch > 1) out.batch = Math.floor(batch);
    const sampler = node("sampler");
    if (sampler && sampler.value) out.sample_method = sampler.value;
    const scheduler = node("scheduler");
    if (scheduler && scheduler.value) out.scheduler = scheduler.value;
    const hires = node("hires");
    if (hires && hires.checked) {
      const h = {};
      const upscaler = node("hires-upscaler").value;
      if (upscaler) h.upscaler = upscaler;
      if (upscaler === "model") h.model = node("hires-model").value || null;
      const scale = number("hires-scale");
      if (scale !== null) h.scale = scale;
      const steps = number("hires-steps");
      if (steps !== null) h.steps = Math.floor(steps);
      const denoise = number("hires-denoise");
      if (denoise !== null) h.denoise = denoise;
      out.hires = h;
    }
    return out;
  }

  function set(meta) {
    const m = meta || {};
    ngcSetSelect(node("sampler"), m.sample_method || "");
    ngcSetSelect(node("scheduler"), m.scheduler || "");
    const hires = node("hires");
    if (!hires) return;
    const h = m.hires || null;
    hires.checked = !!h;
    ngcSetSelect(node("hires-upscaler"), (h && h.upscaler) || "");
    ngcSetSelect(node("hires-model"), (h && h.model) || "");
    const put = (name, value) => { const el = node(name); if (el) el.value = value ?? ""; };
    put("hires-scale", h ? h.scale : "");
    put("hires-steps", h && h.steps ? h.steps : "");
    put("hires-denoise", h ? h.denoise : "");
    syncHires();
  }

  function useSuggested() {
    const s = suggestion;
    ngcSetSelect(node("hires-upscaler"), s ? s.upscaler : "");
    const put = (name, value) => { const el = node(name); if (el) el.value = value ?? ""; };
    put("hires-scale", s ? s.scale : "");
    put("hires-steps", s && s.steps ? s.steps : "");
    put("hires-denoise", s ? s.denoise : "");
    syncHires();
  }

  const upscaler = node("hires-upscaler");
  if (upscaler) upscaler.addEventListener("change", syncHires);
  const suggestedButton = node("hires-suggested");
  if (suggestedButton) suggestedButton.addEventListener("click", useSuggested);
  document.addEventListener("localm:language", () => suggest(suggestion));
  return { populate, suggest, body, set, syncHires, useSuggested };
}

/** The music picker: one select per ACE-Step component. A refresh drops a
 *  remembered component the server no longer lists. */
export function createMusicModelPicker({ mountId, onChange = () => {} }) {
  const storeKey = "localm.nativeModels.music";
  let state = nmLoad(storeKey, {});
  let data = null;

  window.addEventListener("localm:model-renamed", (e) => {
    const slots = Object.fromEntries(Object.entries(state).filter(([k]) => NM_MUSIC_KEYS[k]));
    if (nmRenamed({ models: slots }, e.detail.from, e.detail.to)) {
      Object.assign(state, slots);
      nmSave(storeKey, state);
    }
  });

  async function refresh() {
    const mount = document.getElementById(mountId);
    if (!mount) return;
    try {
      const r = await fetch("/api/music/native-models", { headers: authHeaders() });
      if (!r.ok) return;
      data = await r.json();
    } catch { return; }
    const comps = data.components || {};
    if (data.components && typeof data.components === "object") {
      let dropped = false;
      for (const key of Object.keys(state)) {
        if (key === "variant") continue;
        if (!(comps[key] || []).some((it) => it.name === state[key])) {
          delete state[key];
          dropped = true;
        }
      }
      if (dropped) nmSave(storeKey, state);
    }
    render();
  }

  /** The chosen DiT's kind: "checkpoint" (an ACE-Step v1 all-in-one file, which
   *  carries its own text encoder, VAE and vocoder), "parts" (an ACE-Step v1
   *  transformer, which takes its UMT5 text encoder, DCAE and vocoder in their slots
   *  and has no planner) or "" (ACE-Step 1.5, which has no separate vocoder). */
  function ditKind() {
    if (!data) return "";
    if (!state.dit) {
      if (data.current_kind !== undefined) return data.current_kind;
      return data.current_engine === "acestep-v1" ? "checkpoint" : "";
    }
    const dits = (data.components && data.components.dit) || [];
    const it = dits.find((x) => x.name === state.dit);
    if (!it || it.engine !== "acestep-v1") return "";
    return it.whole ? "checkpoint" : "parts";
  }

  function v1Chosen() {
    return ditKind() !== "";
  }

  /** The models slot *key* offers for the chosen DiT kind *kind*: the v1 parts for an
   *  ACE-Step v1 model, the ACE-Step 1.5 parts otherwise. */
  function slotItems(key, kind) {
    const all = ((data && data.components) || {})[key] || [];
    if (key === "dit") return all;
    return all.filter((it) => (it.engine === "acestep-v1") === (kind !== ""));
  }

  /** The DiT row whose turbo or base variant must be chosen (an ACE-Step 1.5
   *  .safetensors without its config.json), or null. */
  function variantRow() {
    if (!data) return null;
    const dits = (data.components && data.components.dit) || [];
    const name = state.dit || (data.current || {}).dit || "";
    const row = dits.find((x) => x.name === name);
    return row && row.variant_needed ? row : null;
  }

  /** The steps, CFG and shift the chosen ACE-Step 1.5 model works with; null before the
   *  list is read and for an ACE-Step v1 model. */
  function values() {
    if (!data || !data.values || v1Chosen()) return null;
    const cur = data.current || {};
    const row = state.dit && ((data.components || {}).dit || []).find((x) => x.name === state.dit);
    let turbo = row ? row.turbo : data.current_turbo;
    if (variantRow()) {
      const own = !state.dit || state.dit === cur.dit ? data.current_variant : "";
      const variant = state.variant || own;
      if (variant) turbo = variant === "turbo";
    }
    return data.values[turbo === false ? "base" : "turbo"];
  }

  /** Why slot *key* takes no model for the chosen DiT kind *kind*, or "". */
  function slotOff(key, kind) {
    if (key === "dit") return "";
    if (kind === "checkpoint") return t("nativeModels.music.insideCheckpoint");
    if (kind === "parts" && key === "lm") return t("nativeModels.music.v1NoPlanner");
    if (kind === "" && key === "vocoder") return t("nativeModels.music.v15NoVocoder");
    return "";
  }

  function render() {
    const mount = document.getElementById(mountId);
    if (!mount || !data) return;
    const comps = data.components || {};
    const box = el("div", "native-models");
    const cur = data.current || {};
    const kind = ditKind();
    for (const key of Object.keys(NM_MUSIC_KEYS)) {
      const items = slotItems(key, kind);
      if (state[key] && !items.some((it) => it.name === state[key])) {
        delete state[key];
        nmSave(storeKey, state);
      }
      const sel = nativeModelSelect(items, state[key] || "",
        cur[key] ? t("nativeModels.settingsDefault", { name: cur[key] })
          : t("nativeModels.musicDefault"));
      sel.dataset.slot = key;
      sel.onchange = () => {
        if (sel.value) state[key] = sel.value; else delete state[key];
        if (key === "dit") delete state.variant;
        nmSave(storeKey, state);
        if (key === "dit") render();
      };
      const off = slotOff(key, kind);
      if (off) {
        sel.disabled = true;
        sel.title = off;
      }
      box.appendChild(nmField(t(NM_MUSIC_KEYS[key]), sel));
    }
    if (kind === "checkpoint") {
      box.appendChild(el("div", "sub native-models-v1-note", t("nativeModels.music.insideCheckpoint")));
    }
    const dits = comps.dit || [];
    const chosen = state.dit ? dits.find((x) => x.name === state.dit)
      : { missing: data.current_missing, convert: data.current_convert };
    if (chosen && chosen.missing && chosen.missing.length) {
      box.appendChild(el("div", "sub native-models-v1-missing",
        t("nativeModels.music.v1Missing", { parts: chosen.missing.join(", ") })));
    }
    if (chosen && chosen.convert) {
      box.appendChild(el("div", "sub native-models-convert", t("nativeModels.music.convertNote")));
    }
    const needs = variantRow();
    if (needs) {
      const sel = document.createElement("select");
      sel.dataset.slot = "variant";
      sel.appendChild(nmOption("", t("nativeModels.musicDefault")));
      sel.appendChild(nmOption("turbo", t("nativeModels.music.variantTurbo")));
      sel.appendChild(nmOption("base", t("nativeModels.music.variantBase")));
      if (!state.variant && needs.variant_guess && !data.current_variant) {
        state.variant = needs.variant_guess;
        nmSave(storeKey, state);
      }
      sel.value = state.variant || "";
      sel.onchange = () => {
        if (sel.value) state.variant = sel.value; else delete state.variant;
        nmSave(storeKey, state);
        onChange(ditKind() !== "");
      };
      box.appendChild(nmField(t("nativeModels.music.variant"), sel));
      box.appendChild(el("div", "sub native-models-variant-note", t("nativeModels.music.variantNeeded")));
    }
    onChange(kind !== "");
    const unsupported = data.unsupported || [];
    if (unsupported.length) {
      const list = el("div", "sub native-models-unsupported");
      list.appendChild(el("div", null, t("nativeModels.music.unsupported")));
      for (const u of unsupported) {
        const file = u.file && u.file !== u.name ? ` (${u.file})` : "";
        list.appendChild(el("div", null, `${u.name}${file}: ${pageText(u.reason)}`));
      }
      box.appendChild(list);
    }
    mount.replaceChildren(box);
  }

  function choice() {
    const models = {};
    const kind = ditKind();
    for (const [k, v] of Object.entries(state)) {
      if (v && NM_MUSIC_KEYS[k] && !slotOff(k, kind)
          && (!data || slotItems(k, kind).some((it) => it.name === v))) models[k] = v;
    }
    if (state.variant && variantRow()) models.variant = state.variant;
    return Object.keys(models).length ? { native_models: models } : {};
  }

  function setModels(models) {
    state = {};
    for (const [k, v] of Object.entries(models || {})) {
      if (v && (NM_MUSIC_KEYS[k] || k === "variant")) state[k] = String(v);
    }
    nmSave(storeKey, state);
    return refresh();
  }

  return { refresh, choice, setModels, values, isV1: v1Chosen, get state() { return state; } };
}

/* ================================================================ */
/*  Enhance prompt                                                   */
/* ================================================================ */

// Image families whose text encoders read tag lists; every other image family
// reads natural language.
const PE_TAG_FAMILIES = new Set(["sd1", "sd2", "sdxl"]);
const PE_REPLY_RULES = "Reply with the rewritten prompt only: no preface, no explanation, no quotation marks, " +
  "no markdown. Keep every subject, detail and constraint the user gave; add only what the style needs.";

/** The system prompt that rewrites a short idea for *media* ("image", "video"
 *  or "music") and the model *family* ("" when unknown). */
export function enhanceSystemPrompt(media, family, label) {
  const name = label || family || "";
  if (media === "music") {
    return "You write style tags for an AI music generator (ACE-Step). Turn the user's idea into one line of " +
      "comma-separated tags: genre and sub-genre, mood, instruments, tempo as a bpm number, vocal type " +
      "(or instrumental), era and production style. At most 15 tags, no lyrics. " + PE_REPLY_RULES;
  }
  if (media === "video") {
    const target = name ? ` for the text-to-video model ${name}` : " for a text-to-video model";
    return `You rewrite short video ideas into a prompt${target}. Write one to three sentences in the present ` +
      "tense that state the subject, the motion (use concrete motion verbs), the camera movement, the lighting " +
      "and the setting. " + PE_REPLY_RULES;
  }
  if (PE_TAG_FAMILIES.has(family)) {
    return `You rewrite short image ideas into prompts for ${name || "Stable Diffusion"}, which reads tag-style ` +
      "prompts. Write one line of comma-separated phrases: subject, medium or style, composition, lighting, " +
      "colour palette, then quality terms. Do not write full sentences. " + PE_REPLY_RULES;
  }
  const target = name ? ` for ${name}` : " for a text-to-image model";
  return `You rewrite short image ideas into prompts${target}, which understands natural language. Write one or ` +
    "two descriptive sentences covering the subject, setting, composition, lighting, colour and style. " +
    "Do not use tag lists or quality keywords. " + PE_REPLY_RULES;
}

/** The enhanced prompt text from a chat reply: reasoning blocks and wrapping
 *  quotes or code fences removed. */
export function cleanEnhancedPrompt(raw) {
  let text = String(raw || "").replace(/<think>[\s\S]*?<\/think>/gi, "")
    .replace(/<think>[\s\S]*$/i, "").trim();
  const fence = text.match(/^```[a-z]*\n([\s\S]*?)\n?```$/i);
  if (fence) text = fence[1].trim();
  for (const [open, close] of [['"', '"'], ["'", "'"], ["“", "”"]]) {
    if (text.length > 1 && text.startsWith(open) && text.endsWith(close)) {
      text = text.slice(1, -1).trim();
      break;
    }
  }
  return text;
}

/** Asks the active chat model, else the resumable one (the request reloads
 *  it, and *onLoading* is called with its name first), to rewrite *prompt*.
 *  Throws an Error whose message is for the user when there is no chat model,
 *  the request fails or the reply is empty. */
export async function requestEnhancedPrompt({ media, prompt, family = "", familyLabel = "", onLoading = null }) {
  await refreshModels();
  const model = modelCache.active || modelCache.resumable || "";
  if (!model) {
    const err = new Error(t("enhance.noModel"));
    err.noChatModel = true;
    throw err;
  }
  if (!modelCache.active && onLoading) onLoading(model);
  const r = await fetch("/v1/chat/completions", {
    method: "POST",
    headers: authHeaders(),
    body: JSON.stringify({
      model,
      pin_model: true,
      messages: [
        { role: "system", content: enhanceSystemPrompt(media, family, familyLabel) },
        { role: "user", origin: "client", content: prompt },
      ],
      max_tokens: 512,
      temperature: 0.7,
      stream: false,
      chat_template_kwargs: { enable_thinking: false },
    }),
  });
  let data = null;
  try { data = await r.json(); } catch { /* reported below by status */ }
  if (r.ok && !modelCache.active) await refreshModels();
  if (!r.ok) {
    const detail = data && data.detail
      ? (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail)) : r.statusText;
    throw new Error(detail || String(r.status));
  }
  const choice = data && data.choices && data.choices[0];
  const text = cleanEnhancedPrompt(choice && choice.message && choice.message.content);
  if (!text) {
    throw new Error(t(choice && choice.finish_reason === "length" ? "enhance.truncated"
      : "enhance.empty", { model }));
  }
  return text;
}

/** Adds an "Enhance prompt" button under the textarea *fieldId*. *familyOf*
 *  returns `{family, label}` for the model that will generate. The result
 *  replaces the field's text (still editable) and Undo puts the original back.
 *  Returns the row the buttons sit in, or null when the field is missing. */
export function mountEnhanceButton({ media, fieldId, familyOf }) {
  const field = document.getElementById(fieldId);
  if (!field) return null;
  const row = el("div", "enhance-row");
  const button = el("button", "btn-secondary btn-sm", t("enhance.button"));
  button.type = "button";
  button.title = t("enhance.title");
  button.dataset.i18n = "enhance.button";
  button.dataset.i18nTitle = "enhance.title";
  const undo = el("button", "btn-secondary btn-sm", t("enhance.undo"));
  undo.type = "button";
  undo.dataset.i18n = "enhance.undo";
  undo.hidden = true;
  row.append(button, undo);
  field.insertAdjacentElement("afterend", row);

  let original = "";
  button.onclick = async () => {
    const prompt = field.value.trim();
    if (!prompt) { toast(t("enhance.enterPrompt"), true); return; }
    button.disabled = true;
    button.textContent = t("enhance.working");
    try {
      const fam = (familyOf && familyOf()) || {};
      const text = await requestEnhancedPrompt({
        media, prompt, family: fam.family || "", familyLabel: fam.label || "",
        onLoading: (name) => { button.textContent = t("enhance.loadingModel", { model: name }); } });
      original = field.value;
      field.value = text;
      field.dispatchEvent(new Event("input", { bubbles: true }));
      undo.hidden = false;
      toast(t("enhance.done"));
    } catch (e) {
      toast(t("enhance.failed", { message: e.message }), true);
      if (e.noChatModel) {
        const picker = document.getElementById("model-select");
        if (picker) picker.focus();
      }
    } finally {
      button.disabled = false;
      button.textContent = t("enhance.button");
    }
  };
  undo.onclick = () => {
    field.value = original;
    field.dispatchEvent(new Event("input", { bubbles: true }));
    undo.hidden = true;
  };
  return row;
}
