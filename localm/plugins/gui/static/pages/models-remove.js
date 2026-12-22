/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* localm GUI - removing models: the dialog (Remove, Remove and delete files, Cancel) for
   one model or a selection, and the line of models kept on disk but not listed. */

import { $, authHeaders, closeModal, confirmDangerAsync, el, openModal, streamJob, toast, whileBusy } from "../app/helpers.js";
import { t, tn } from "../app/i18n.js";

// Seconds the deleting button stays off after the dialog opens.
export const REMOVAL_DELAY_S = 3;
// Most file paths shown per model before the rest is counted.
const REMOVAL_MAX_FILES = 12;

let _removalSize = (n) => String(n);
let _removalDone = () => {};
const _removalSelected = new Set();

/** *formatSize* renders a byte count, *refresh* redraws the Models page. */
export function initModelRemoval({ formatSize, refresh }) {
  _removalSize = formatSize;
  _removalDone = refresh;
  const all = $("models-select-all");
  if (all) all.onchange = () => {
    for (const box of document.querySelectorAll("#models-table .model-select")) {
      box.checked = all.checked;
      if (all.checked) _removalSelected.add(box.dataset.model);
      else _removalSelected.delete(box.dataset.model);
    }
    syncSelection();
  };
  const btn = $("models-remove-selected");
  if (btn) btn.onclick = () => openRemoveDialog([..._removalSelected], btn);
}

async function removalPost(url, body) {
  const r = await fetch(url, { method: "POST", headers: authHeaders(), body: JSON.stringify(body) });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof data.detail === "string" ? data.detail : t("models.remove.failed"));
  return data;
}

/* ---- selection ---- */

/** The checkbox of the model *name* for its row. */
export function selectBox(name) {
  const box = el("input", "model-select");
  box.type = "checkbox";
  box.dataset.model = name;
  box.checked = _removalSelected.has(name);
  box.setAttribute("aria-label", t("models.select.one", { name }));
  box.onchange = () => {
    if (box.checked) _removalSelected.add(name);
    else _removalSelected.delete(name);
    syncSelection();
  };
  return box;
}

/** Forget selected models that are not in *names* any more, and draw the button. */
export function keepSelection(names) {
  const there = new Set(names);
  for (const n of [..._removalSelected]) if (!there.has(n)) _removalSelected.delete(n);
  syncSelection();
}

function syncSelection() {
  const btn = $("models-remove-selected");
  if (btn) {
    btn.hidden = _removalSelected.size === 0;
    btn.textContent = tn("models.select.remove", _removalSelected.size);
  }
  const all = $("models-select-all");
  if (all) {
    const boxes = [...document.querySelectorAll("#models-table .model-select")];
    const on = boxes.filter((b) => b.checked).length;
    all.disabled = boxes.length === 0;
    all.checked = boxes.length > 0 && on === boxes.length;
    all.indeterminate = on > 0 && on < boxes.length;
  }
}

/* ---- the dialog ---- */

function whyKept(m) {
  switch (m.outcome) {
    case "shared": return t("models.remove.shared", { names: m.used_by.join(", ") });
    case "outside": return t("models.remove.outside");
    case "linked": return t("models.remove.linked");
    case "missing": return t("models.remove.missing");
    case "corrupt": return t("models.remove.corrupt");
    default: return "";
  }
}

function removalFiles(files) {
  const ul = el("ul", "remove-files");
  for (const f of files.slice(0, REMOVAL_MAX_FILES)) ul.appendChild(el("li", "mono", f.path));
  if (files.length > REMOVAL_MAX_FILES) {
    const more = el("details");
    more.appendChild(el("summary", "", tn("models.remove.moreFiles", files.length - REMOVAL_MAX_FILES)));
    for (const f of files.slice(REMOVAL_MAX_FILES)) more.appendChild(el("div", "mono", f.path));
    const li = el("li");
    li.appendChild(more);
    ul.appendChild(li);
  }
  return ul;
}

function removalModel(m) {
  const box = el("div", "remove-model");
  const head = el("div", "remove-model-head");
  head.appendChild(el("strong", "", m.name));
  if (m.size) head.appendChild(el("span", "sub", _removalSize(m.size)));
  box.appendChild(head);
  const why = whyKept(m);
  if (why) box.appendChild(el("p", "sub", why));
  if (m.files.length) box.appendChild(removalFiles(m.files));
  else if (m.path) box.appendChild(el("p", "mono sub", m.path));
  if (m.files.some((f) => !f.frees_space)) box.appendChild(el("p", "sub", t("models.remove.hardLink")));
  if (m.loaded) box.appendChild(el("p", "sub", t("models.remove.loaded")));
  if (m.unknown.length) {
    box.appendChild(el("p", "sub", t("models.remove.unknown", { files: m.unknown.join(", ") })));
  }
  if (m.projector_of.length) {
    box.appendChild(el("p", "sub", t("models.remove.projectorOf", { names: m.projector_of.join(", ") })));
  }
  if (m.projector_used_by.length && m.outcome === "delete") {
    box.appendChild(el("p", "sub", t("models.remove.projectorStays", { names: m.projector_used_by.join(", ") })));
  }
  return box;
}

function removalGroup(title, models) {
  const box = el("section", "remove-group");
  if (title) box.appendChild(el("h4", "", title));
  for (const m of models) box.appendChild(removalModel(m));
  return box;
}

/** Ask what to do with the models of *plan* (POST /api/models/remove/preview). Resolves
 *  "remove", "delete" or null. "delete" is offered only when files can be deleted, and its
 *  button works REMOVAL_DELAY_S seconds after the dialog opened. */
export function askRemoval(plan) {
  const own = plan.models.filter((m) => !["outside", "linked"].includes(m.outcome));
  const other = plan.models.filter((m) => ["outside", "linked"].includes(m.outcome));
  const deletes = plan.models.filter((m) => m.outcome === "delete");
  const listed = plan.models.some((m) => m.listed);
  return new Promise((resolve) => {
    let timer = null;
    let settled = false;
    const finish = (value) => {
      if (settled) return;
      settled = true;
      clearInterval(timer);
      closeModal();
      resolve(value);
    };
    const title = plan.models.length === 1
      ? t(listed ? "models.remove.confirmTitle" : "models.remove.keptTitle", { name: plan.models[0].name })
      : tn("models.remove.confirmMany", plan.models.length);
    openModal(title, (body) => {
      const list = el("div", "remove-list");
      const both = own.length > 0 && other.length > 0;
      if (own.length) list.appendChild(removalGroup(both ? t("models.remove.groupOwn") : "", own));
      if (other.length) list.appendChild(removalGroup(t("models.remove.groupOutside"), other));
      for (const p of plan.projectors) {
        list.appendChild(el("p", "sub", t(p.outside ? "models.remove.projectorFetched"
          : "models.remove.projectorGoes", { path: p.path })));
      }
      body.appendChild(list);
      if (listed) body.appendChild(el("p", "", t("models.remove.explainKeep")));
      if (deletes.length) {
        body.appendChild(el("p", "", t(listed ? "models.remove.explainDelete"
          : "models.remove.keptExplain", { size: _removalSize(plan.size) })));
      }
      const row = el("div", "actions");
      const cancel = el("button", "btn-secondary", t("common.modal.cancel"));
      cancel.onclick = () => finish(null);
      row.appendChild(cancel);
      if (listed) {
        const keep = el("button", "btn-secondary", t("models.remove.confirmLabel"));
        keep.onclick = () => finish("remove");
        row.appendChild(keep);
      }
      if (deletes.length) {
        const label = t(listed ? "models.remove.deleteLabel" : "models.remove.deleteKeptLabel");
        const del = el("button", "btn-secondary btn-danger", `${label} (${REMOVAL_DELAY_S})`);
        del.disabled = true;
        const opened = Date.now();
        const count = () => {
          if ($("modal").style.display === "none") { finish(null); return; }
          const left = REMOVAL_DELAY_S - (Date.now() - opened) / 1000;
          del.disabled = left > 0;
          del.textContent = left > 0 ? `${label} (${Math.ceil(left)})` : label;
        };
        del.onclick = () => { if (!del.disabled) finish("delete"); };
        timer = setInterval(count, 100);
        row.appendChild(del);
      } else {
        timer = setInterval(() => { if ($("modal").style.display === "none") finish(null); }, 200);
      }
      body.appendChild(row);
      cancel.focus();
    });
  });
}

/** Show the dialog for the models *names* and do what is chosen. *btn* shows progress. */
export async function openRemoveDialog(names, btn) {
  if (!names.length) return;
  await whileBusy(btn, t("models.remove.working"), async () => {
    try {
      const plan = await removalPost("/api/models/remove/preview", { models: names });
      const choice = await askRemoval(plan);
      if (choice) await runRemoval(names, plan, choice === "delete");
    } catch (e) {
      toast(e.message || t("models.remove.failed"), true);
    }
  });
}

async function runRemoval(names, plan, deleteFiles) {
  const body = { models: names, delete_files: deleteFiles, preview_id: plan.id, unload: true };
  let data = await removalPost("/api/models/remove", body);
  if (data.status === "confirm_required") {
    const ok = await confirmDangerAsync(t("models.unload.confirmTitle"), data.detail,
      t("models.unload.confirmLabel"));
    if (!ok) { _removalDone(); return; }
    data = await removalPost("/api/models/remove", { ...body, force: true });
    if (data.status === "confirm_required") throw new Error(data.detail);
  }
  const problems = [];
  const end = await streamJob(data.job_id, (line) => {
    if (typeof line === "string" && line.startsWith("Not removed: ")) problems.push(line);
  });
  // "disconnected": the job's outcome is unknown, which is not the same as failed.
  if (end.status === "done") {
    toast(names.length === 1 ? t(deleteFiles ? "models.remove.toastDeleted" : "models.remove.toast",
      { name: names[0] }) : tn("models.remove.toastMany", names.length));
  } else if (end.status === "disconnected") {
    toast(t("models.remove.disconnected"), true);
  } else {
    toast(problems.join("\n") || t("models.remove.failed"), true);
  }
  _removalDone();
}

/* ---- kept models ---- */

/** Draw the line of models that are off the list with their files kept. */
export async function refreshKeptModels() {
  const box = $("models-kept");
  if (!box) return;
  let rows;
  try {
    const r = await fetch("/api/models/kept", { headers: authHeaders() });
    if (!r.ok) return;
    const data = await r.json();
    rows = Array.isArray(data && data.models) ? data.models : [];
  } catch { return; }
  const open = !!box.querySelector("details[open]");
  box.replaceChildren();
  box.hidden = rows.length === 0;
  if (!rows.length) return;
  const details = el("details");
  details.open = open;
  details.appendChild(el("summary", "", tn("models.kept.summary", rows.length,
    { size: _removalSize(rows.reduce((n, m) => n + (m.size || 0), 0)) })));
  for (const m of rows) {
    const row = el("div", "kept-model");
    const text = el("span", "", m.name);
    text.title = m.path;
    row.appendChild(text);
    row.appendChild(el("span", "sub mono", _removalSize(m.size)));
    const back = el("button", "btn-secondary btn-sm", t("models.kept.putBack"));
    back.onclick = () => whileBusy(back, t("models.kept.working"), async () => {
      try {
        const data = await removalPost("/api/models/kept/put-back", { model: m.name });
        toast(t("models.kept.toast", { name: data.model }));
      } catch (e) { toast(e.message, true); }
      _removalDone();
    });
    row.appendChild(back);
    if (m.deletable) {
      const del = el("button", "btn-secondary btn-sm btn-danger", t("models.remove.deleteKeptLabel"));
      del.onclick = () => openRemoveDialog([m.name], del);
      row.appendChild(del);
    }
    details.appendChild(row);
  }
  box.appendChild(details);
}
