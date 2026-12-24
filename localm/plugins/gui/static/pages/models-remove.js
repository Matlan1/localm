/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* localm GUI - removing models: the tick boxes, the window that says which files go, and
   the line of models taken off the list whose files stay. */

import { $, authHeaders, closeModal, el, fmtBytes, openModal, streamJob, toast, whileBusy } from "../app/helpers.js";
import { t, tn } from "../app/i18n.js";

const _ticked = new Set();
let _afterRemoval = () => {};

/** *refresh* redraws the Models page. */
export function initModelRemoval(refresh) {
  _afterRemoval = refresh;
  $("models-remove-selected").onclick = (e) => openRemoveWindow([..._ticked], e.currentTarget);
}

/** The tick box of the model *name* for its row. */
export function removalTick(name) {
  const box = el("input", "model-tick");
  box.type = "checkbox";
  box.checked = _ticked.has(name);
  box.setAttribute("aria-label", name);
  box.onchange = () => {
    if (box.checked) _ticked.add(name);
    else _ticked.delete(name);
    $("models-remove-selected").hidden = _ticked.size === 0;
  };
  return box;
}

/** Forget the ticked models that are not in *names*, those that can be ticked now. */
export function keepTicks(names) {
  for (const n of [..._ticked]) if (!names.includes(n)) _ticked.delete(n);
  $("models-remove-selected").hidden = _ticked.size === 0;
}

async function send(url, body) {
  const r = await fetch(url, { headers: authHeaders(),
    ...(body && { method: "POST", body: JSON.stringify(body) }) });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof data.detail === "string" ? data.detail : t("models.remove.failed"));
  return data;
}

/** One line per file of *models*, the deleted ones first. *also*: the first box is ticked. */
function fileLines(models, also) {
  const lines = { goes: new Set(), stays: new Set() };
  for (const m of models) {
    const goes = m.deletes || (also && m.choice);
    const key = goes ? "goes" : m.exists ? "stays" : "gone";
    lines[goes ? "goes" : "stays"].add(
      t(`models.remove.${key}`, { path: m.path || m.name, size: fmtBytes(m.size_bytes) }));
  }
  return [...lines.goes, ...lines.stays];
}

/** Show what removing the models of *plan* does. Resolves to the fields to send, or null. */
function askRemoval(plan) {
  const { models } = plan;
  return new Promise((resolve) => {
    const finish = (value) => {
      clearInterval(watch);
      closeModal();
      resolve(value);
    };
    const watch = setInterval(() => { if ($("modal").style.display === "none") finish(null); }, 200);
    const title = models.length === 1
      ? t("models.remove.confirmTitle", { name: models[0].name })
      : t("models.remove.confirmMany", { count: models.length });
    openModal(title, (body) => {
      const list = el("div", "remove-list");
      const also = el("input"), always = el("input");
      const draw = () => {
        list.replaceChildren(...fileLines(models, also.checked).map((line) => el("p", "", line)));
        always.disabled = !also.checked;
      };
      body.appendChild(list);
      const choices = new Set(models.filter((m) => m.choice).map((m) => m.path));
      if (choices.size) {
        for (const [box, text] of [[also, tn("models.remove.alsoDelete", choices.size)],
          [always, t("models.remove.always")]]) {
          box.type = "checkbox";
          box.checked = plan.always;
          box.onchange = draw;
          const label = el("label", "inline-check remove-choice");
          label.append(box, text);
          body.appendChild(label);
        }
      }
      draw();
      const row = el("div", "actions");
      const cancel = el("button", "btn-secondary", t("common.modal.cancel"));
      cancel.onclick = () => finish(null);
      const ok = el("button", "btn-secondary btn-danger", t("models.remove.confirmLabel"));
      ok.onclick = () => {
        const keep = always.checked && (also.checked || plan.always);
        finish({ ...(also.checked && { delete_file: true }),
          ...(choices.size && keep !== plan.always && { always: keep }) });
      };
      row.append(cancel, ok);
      body.appendChild(row);
      cancel.focus();
    });
  });
}

/** Show the window for the models *names* and remove them when it is confirmed. *btn*
 *  shows the progress. Resolves to true when they were removed. */
export async function openRemoveWindow(names, btn) {
  let removed = false;
  try {
    const choice = await askRemoval(await send("/api/models/remove", { models: names, preview: true }));
    if (!choice) return false;
    await whileBusy(btn, t("models.remove.working"), async () => {
      const { job_id } = await send("/api/models/remove", { models: names, ...choice });
      const stopped = [];
      const end = await streamJob(job_id, (line) => {
        if (/^(Nothing deleted|Not all files|'.*' (is still on the list|will be listed again))/.test(line)) {
          stopped.push(line);
        }
      });
      // "disconnected": what became of the job is not known, which is not a failure.
      if (end.status === "done") {
        removed = true;
        toast(names.length === 1 ? t("models.remove.toast", { name: names[0] })
          : t("models.remove.toastMany", { count: names.length }));
      } else {
        toast(end.status === "disconnected" ? t("models.remove.disconnected")
          : stopped.join("\n") || t("models.remove.failed"), true);
      }
      _afterRemoval();
    });
  } catch (e) {
    toast(e.message, true);
  }
  return removed;
}

/** Draw the lines for models taken off the list and a models folder that is not connected. */
export async function refreshOffList() {
  const box = $("models-off-list");
  let data;
  try { data = await send("/api/models/off-list"); } catch { return; }
  const parts = [];
  if (data.not_connected) {
    parts.push(el("p", "", t("models.folder.notConnected", { path: data.not_connected })));
  }
  if ((data.models || []).length) {
    const list = el("details");
    list.appendChild(el("summary", "", tn("models.offList.line", data.models.length)));
    for (const m of data.models) {
      const row = el("div", "off-list-model", m.name);
      const back = el("button", "btn-secondary", t("models.offList.putBack"));
      back.onclick = async () => {
        try { await send("/api/models/put-back", { key: m.key }); } catch (e) { toast(e.message, true); }
        _afterRemoval();
      };
      row.appendChild(back);
      list.appendChild(row);
    }
    parts.push(list);
  }
  box.replaceChildren(...parts);
}
