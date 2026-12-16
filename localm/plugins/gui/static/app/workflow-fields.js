// SPDX-License-Identifier: AGPL-3.0-or-later
/* localm GUI - the active ComfyUI workflow's own inputs on the Images, Music
   and Video pages: one field per image/audio/video loader the page's standard
   fields do not cover, the workflow fields the user chose to show, and an
   "Add field" picker over every other settable input. */

"use strict";

import { $, authHeaders, el, toast } from "./helpers.js";
import { t } from "./i18n.js";

const WF_PREFIX = { image: "imagine", music: "music", video: "video" };

/* The last /comfy-inputs answer per media, and the page's own role keys. */
export const workflowFieldsState = { image: null, music: null, video: null };

/* Per-media callbacks the Workflow card runs whenever it refreshes (the active
   workflow may have changed): each page re-reads that workflow's own inputs. */
export const workflowPanelHooks = { image: null, music: null, video: null };

/* Per-media count of /comfy-inputs reads started (and panels cleared): only the
   latest one's answer is painted, whatever order the answers arrive in. */
const fieldsRead = { image: 0, music: 0, video: 0 };

/** Fetch the active workflow's inputs for *media* and render them into the
 *  element *mountId*. *covered(loader)* says whether a page field already
 *  covers a loader (start and end image fields). Returns the answer, or null
 *  (also when a later read or clear of *media* has replaced this one). */
export async function refreshWorkflowFields(media, mountId, covered = () => false) {
  const mount = $(mountId);
  if (!mount || !WF_PREFIX[media]) return null;
  const read = ++fieldsRead[media];
  let data = null;
  try {
    const r = await fetch(`/api/${WF_PREFIX[media]}/comfy-inputs`, { headers: authHeaders() });
    if (r.ok) data = await r.json();
  } catch {
    data = null;
  }
  if (read !== fieldsRead[media]) return null;
  workflowFieldsState[media] = data ? { ...data, covered } : null;
  renderWorkflowFields(media, mount);
  return data;
}

/** Hide the panel of *media* (another backend runs). */
export function clearWorkflowFields(media, mountId) {
  if (media in fieldsRead) fieldsRead[media] += 1;
  workflowFieldsState[media] = null;
  const mount = $(mountId);
  if (mount) { mount.replaceChildren(); mount.hidden = true; }
}

function loaderLabel(m) {
  const fed = (m.feeds || []).map((f) => f.input_name).filter(Boolean)[0];
  return fed ? `${m.title} -> ${fed}` : m.title;
}

function fieldControl(f) {
  let input;
  if (f.type === "BOOLEAN") {
    input = el("input");
    input.type = "checkbox";
    input.checked = Boolean(f.current);
  } else if (f.type === "COMBO") {
    input = el("select");
    for (const o of f.options || []) {
      const opt = el("option", "", o);
      opt.value = o;
      input.appendChild(opt);
    }
    input.value = f.current ?? "";
  } else if (f.type === "STRING" && f.multiline) {
    input = el("textarea");
    input.rows = 2;
    input.value = f.current ?? "";
  } else {
    input = el("input");
    if (f.type === "INT" || f.type === "FLOAT") {
      input.type = "number";
      for (const k of ["min", "max", "step"]) if (f[k] !== undefined) input[k] = String(f[k]);
      if (f.type === "FLOAT" && f.step === undefined) input.step = "any";
    } else {
      input.type = "text";
    }
    input.value = f.current ?? "";
  }
  input.dataset.wfKey = f.key;
  input.dataset.wfType = f.type;
  return input;
}

async function saveShown(media, keys) {
  try {
    const r = await fetch(`/api/${WF_PREFIX[media]}/comfy-inputs/shown`, {
      method: "PUT", headers: authHeaders(), body: JSON.stringify({ keys }),
    });
    if (!r.ok) {
      const d = await r.json().catch(() => ({}));
      toast(t("workflowFields.saveFailed", { message: d.detail || r.statusText }), true);
      return false;
    }
  } catch (e) {
    toast(t("workflowFields.saveFailed", { message: e.message }), true);
    return false;
  }
  return true;
}

function setShown(media, keys) {
  const st = workflowFieldsState[media];
  if (!st) return;
  st.shown = keys;
  saveShown(media, keys);
  const mount = document.querySelector(`[data-wf-media="${media}"]`);
  if (mount) renderWorkflowFields(media, mount);
}

/** Render the panel of *media* into *mount* from workflowFieldsState. */
export function renderWorkflowFields(media, mount) {
  const st = workflowFieldsState[media];
  mount.replaceChildren();
  mount.dataset.wfMedia = media;
  if (!st) { mount.hidden = true; return; }
  const loaders = (st.media_inputs || []).filter((m) => m.required && !st.covered(m));
  const fields = st.fields || [];
  const byKey = new Map(fields.map((f) => [f.key, f]));
  const shown = (st.shown || []).filter((k) => byKey.has(k));
  mount.hidden = false;
  mount.appendChild(el("div", "wf-fields-title", t("workflowFields.title")));

  const grid = el("div", "grid2 wf-fields-grid");
  for (const m of loaders) {
    const box = el("div", "wf-field wf-loader");
    const label = el("label", "", loaderLabel(m) + (m.filled ? "" : " *"));
    const input = el("input");
    input.type = "text";
    input.spellcheck = false;
    input.dataset.wfLoader = m.node_id;
    input.dataset.wfTitle = m.title;
    input.dataset.wfFilled = m.filled ? "1" : "";
    input.placeholder = m.filled ? t("workflowFields.keepsWorkflowFile")
      : t(`workflowFields.${m.kind}Placeholder`);
    box.append(label, input);
    grid.appendChild(box);
  }
  for (const key of shown) {
    const f = byKey.get(key);
    const box = el("div", "wf-field");
    const label = el("label", "", `${f.title} - ${f.input_name}`);
    const remove = el("button", "btn-icon wf-remove", "x");
    remove.type = "button";
    remove.title = t("workflowFields.remove");
    remove.setAttribute("aria-label", t("workflowFields.remove"));
    remove.onclick = () => setShown(media, shown.filter((k) => k !== key));
    label.appendChild(remove);
    box.append(label, fieldControl(f));
    grid.appendChild(box);
  }
  mount.appendChild(grid);

  if (st.fields === null || st.fields === undefined) {
    mount.appendChild(el("div", "sub", t("workflowFields.unreachable")));
    return;
  }
  const rest = fields.filter((f) => !shown.includes(f.key));
  if (!rest.length) return;
  const add = el("button", "btn-secondary wf-add", t("workflowFields.add"));
  add.type = "button";
  const picker = el("div", "wf-picker");
  picker.hidden = true;
  const search = el("input", "wf-search");
  search.type = "search";
  search.placeholder = t("workflowFields.search");
  const list = el("div", "wf-picker-list");
  const fill = () => {
    const q = search.value.trim().toLowerCase();
    list.replaceChildren();
    let lastTitle = null;
    for (const f of rest) {
      const text = `${f.title} ${f.input_name}`.toLowerCase();
      if (q && !text.includes(q)) continue;
      if (f.title !== lastTitle) {
        list.appendChild(el("div", "wf-picker-group", f.title));
        lastTitle = f.title;
      }
      const item = el("button", "wf-picker-item", f.input_name);
      item.type = "button";
      item.dataset.wfKey = f.key;
      item.onclick = () => setShown(media, [...shown, f.key]);
      list.appendChild(item);
    }
  };
  search.oninput = fill;
  add.onclick = () => {
    picker.hidden = !picker.hidden;
    if (!picker.hidden) { fill(); search.focus(); }
  };
  picker.append(search, list);
  mount.append(add, picker);
}

/** What Generate sends for *media*: ``{images, workflow_inputs}`` from the
 *  panel, or ``{error}`` naming the first required input left empty.
 *  *roleValues* maps ``start_image``/``end_image`` to the page's own field
 *  values, checked against the loaders feeding those roles. */
export function collectWorkflowFields(media, roleValues = {}) {
  const st = workflowFieldsState[media];
  if (!st) return {};
  for (const m of st.media_inputs || []) {
    if (m.required && !m.filled && st.covered(m) && m.role && !roleValues[m.role]) {
      return { error: t("workflowFields.missing", { title: m.title }) };
    }
  }
  const mount = document.querySelector(`[data-wf-media="${media}"]`);
  const images = {};
  const workflowInputs = {};
  if (mount) {
    for (const input of mount.querySelectorAll("[data-wf-loader]")) {
      const v = input.value.trim();
      if (v) images[input.dataset.wfLoader] = v;
      else if (!input.dataset.wfFilled) {
        return { error: t("workflowFields.missing", { title: input.dataset.wfTitle }) };
      }
    }
    for (const input of mount.querySelectorAll("[data-wf-key]")) {
      if (input.classList.contains("wf-picker-item")) continue;
      const [nodeId, ...rest] = input.dataset.wfKey.split(".");
      const name = rest.join(".");
      let value;
      const type = input.dataset.wfType;
      if (type === "BOOLEAN") value = input.checked;
      else if (type === "INT" || type === "FLOAT") {
        if (input.value.trim() === "") continue;
        value = Number(input.value);
        if (Number.isNaN(value)) continue;
      } else value = input.value;
      (workflowInputs[nodeId] ||= {})[name] = value;
    }
  }
  const out = {};
  if (Object.keys(images).length) out.images = images;
  if (Object.keys(workflowInputs).length) out.workflow_inputs = workflowInputs;
  return out;
}

/** Whether the active workflow of *media* can take an image for *role*
 *  (``start_image``/``end_image``); true when unknown. */
export function workflowTakesRole(media, role) {
  const st = workflowFieldsState[media];
  return !st || !st.roles || st.roles[role] !== false;
}
