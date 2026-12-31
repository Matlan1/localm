// SPDX-License-Identifier: AGPL-3.0-or-later
/* localm GUI - Knowledge page. */
"use strict";

// --- ES module imports ---
import { chat, deleteAllServerConversations, lsSetScoped, retainConversations } from "../app/chat.js";
import { scanProblemPrefix, setScanMarkSettings, warnOnModelPick } from "../app/models-sidebar.js";
import { $, authHeaders, chooseAsync, confirmDanger, confirmDangerAsync, el, jobStatusWord, openModal, reloadApp, showInlineError, streamJob, streamJobToLog, toast } from "../app/helpers.js";
import { I18N_EN } from "../app/i18n-en.js";
import { onLanguageReload, t, tn } from "../app/i18n.js";
import { emptyState, iconEl } from "../app/icons.js";
import { fitTable } from "../app/table-fit.js";
import { pickPath } from "../app/picker.js";
import { caps, pluginReadable, refreshKbSelect } from "../app/settings-perf.js";
import { pageText } from "../app/remedies.js";

// Selectable file types: rag/extract.py EXTRACTABLE_SUFFIXES plus
// AUDIO_SUFFIXES. Files outside this set are shown greyed in the picker.
// Folders are indexed recursively, picking up any of these.
const RAG_EXTS = [
  ".txt", ".md", ".markdown", ".rst", ".log", ".csv", ".tsv", ".json", ".jsonl",
  ".yaml", ".yml", ".toml", ".ini", ".cfg", ".py", ".js", ".ts", ".jsx", ".tsx",
  ".java", ".c", ".h", ".cpp", ".hpp", ".cs", ".go", ".rs", ".rb", ".php",
  ".swift", ".kt", ".sh", ".ps1", ".bat", ".sql", ".r", ".lua", ".xml", ".css",
  ".pdf", ".docx", ".html", ".htm", ".ipynb",
  ".png", ".jpg", ".jpeg", ".webp", ".gif",
  ".zip", ".tar", ".gz", ".bz2", ".xz", ".tgz", ".tbz", ".txz",
  ".mp3", ".wav", ".ogg", ".oga", ".opus", ".flac", ".m4a", ".aac",
];

/* ================================================================ */
/*  Knowledge page                                                   */
/* ================================================================ */

/** Whether this key may change everything in the collection *coll* of the server's answer. */
const mayChangeAll = (coll) => caps.knowledge === "all" && coll.may_write !== false;
/** Whether it may add to it. */
const mayAdd = (coll) => ["all", "add"].includes(caps.knowledge) && coll.may_write !== false;
/** Whether it may change *what* in it, one of its documents or *coll* itself. */
const mayChange = (what, coll) => mayChangeAll(coll) || (mayAdd(coll) && what.own === true);

// Which call of refreshKnowledgePage() is the latest. An earlier one that is still
// waiting for its answers draws no list.
let listTurn = 0;

export async function refreshKnowledgePage() {
  const turn = ++listTurn;
  const all = caps.knowledge === "all", adds = all || caps.knowledge === "add";
  for (const id of ["kb-embed-card", "kb-rerank-card", "kb-embed-choice"]) $(id).hidden = !all;
  $("kb-new").hidden = !adds;
  refreshKbSelect();   // keep the chat drawer selector in sync
  refreshRerankPanel();
  // Fetch the embedding status once and pass it into each row.
  const embedStatus = await refreshEmbeddingPanel();
  const embedReady = !!(embedStatus && embedStatus.status === "ready");
  const box = $("kb-table");
  if (!box || turn !== listTurn) return;
  let data;
  try {
    const r = await fetch("/api/rag/collections", { headers: authHeaders() });
    if (!r.ok) throw new Error(r.statusText);
    data = await r.json();
  } catch (e) {
    if (turn === listTurn) box.replaceChildren(el("div", "sub", t("knowledge.loadFailed", { message: e.message })));
    return;
  }
  if (turn !== listTurn) return;
  box.replaceChildren();
  const collections = data.collections || [];
  if (!collections.length) {
    box.appendChild(emptyState("book", t("knowledge.empty.title"),
      t("knowledge.empty.hint")));
    return;
  }
  const table = el("table", "data-table");
  const thead = el("thead");
  const hr = el("tr");
  for (const h of [t("knowledge.col.name"), t("knowledge.col.docs"), t("knowledge.col.chunks"),
                   t("knowledge.col.retrieval"), ""]) {
    hr.appendChild(el("th", "", h));
  }
  thead.appendChild(hr);
  table.appendChild(thead);
  const tbody = el("tbody");
  for (const c of collections) {
    const tr = el("tr");
    const adding = mayAdd(c), changing = mayChangeAll(c);
    // Flag a collection that retrieves lexically only: it holds chunks but no
    // vectors while the embedding model is ready, or its stored vectors were
    // built under a different model. dim_mismatch is null when the server
    // cannot tell, so it only ever adds the badge.
    const staleVectors = c.dim_mismatch === true;
    const needsReembed = changing && ((c.n_chunks > 0 && !c.has_vectors && embedReady) || staleVectors);

    // Drag-and-drop upload directly onto the collection row
    if (adding) tr.addEventListener("dragover", (e) => {
      e.preventDefault();
      tr.classList.add("drag-over");
    });
    tr.addEventListener("dragleave", () => {
      tr.classList.remove("drag-over");
    });
    if (adding) tr.addEventListener("drop", async (e) => {
      e.preventDefault();
      tr.classList.remove("drag-over");
      const files = Array.from(e.dataTransfer.files || []);
      if (files.length) {
        await uploadAndIndexFiles(c.name, files);
      }
    });

    const nameTd = el("td", "name-cell");
    // The icon/name/badge flex line goes on this inner span, never on the td.
    const nameLine = el("span", "cell-line");
    nameTd.appendChild(nameLine);
    nameLine.appendChild(iconEl("book", "ic ic-doc"));
    nameLine.appendChild(el("span", "name", c.name));
    const who = c.access && c.access.who;
    if (who && who !== "all") {
      nameLine.appendChild(el("span", "job-state st-skipped kb-who", who === "owner" ? t("knowledge.access.badge.owner")
        : tn("knowledge.access.badge.keys", c.access.keys.filter((k) => k.may).length)));
    }
    tr.appendChild(nameTd);
    tr.appendChild(el("td", "mono shrink-cell", String(c.n_docs)));
    tr.appendChild(el("td", "mono shrink-cell", String(c.n_chunks)));
    const retrievalTd = el("td", "mono", c.has_vectors ? t("knowledge.retrieval.hybrid")
                                                        : t("knowledge.retrieval.bm25"));
    if (needsReembed) {
      const badge = el("span", "retrieval-badge job-state st-skipped", t("knowledge.badge.reembedNeeded"));
      badge.title = staleVectors
        ? t("knowledge.badge.reembed.titleStale")
        : t("knowledge.badge.reembed.titleReady")
          + (c.vector_degrade_reason ? " (" + pageText(c.vector_degrade_reason) + ")" : "");
      retrievalTd.appendChild(badge);
    }
    // c.corrupt covers a corrupt meta.json, a malformed line in chunks.jsonl,
    // or an unreconstructable roots map. Only the chunks.jsonl case carries a
    // count (c.chunks_bad_lines); the badge names it when present and uses
    // generic wording otherwise.
    if (c.corrupt) {
      const badge = el("span", "corrupt-badge job-state st-error",
        c.chunks_bad_lines > 0
          ? t("knowledge.corrupt.badge.counted", { count: c.chunks_bad_lines })
          : t("knowledge.corrupt.badge.generic"));
      badge.title = (c.chunks_bad_lines > 0
        ? t("knowledge.corrupt.counted", { count: c.chunks_bad_lines })
        : t("knowledge.corrupt.generic"))
        + (changing ? " " + t("knowledge.corrupt.clickRepair") : "");
      retrievalTd.appendChild(badge);
    }
    tr.appendChild(retrievalTd);
    const actions = el("td", "actions-cell");

    if (c.corrupt && changing) {
      const repair = el("button", "corrupt-fix", t("knowledge.repairButton"));
      repair.title = t("knowledge.repairButton.title");
      repair.onclick = () => kbRepairCollection(c.name);
      actions.appendChild(repair);
    }

    const add = el("button", "secondary", t("knowledge.addDocs"));
    add.onclick = () => kbAddDocs(c.name);
    if (adding) actions.appendChild(add);

    const reembed = el("button", needsReembed ? "warn" : "secondary", t("knowledge.reembedButton"));
    reembed.title = t("knowledge.reembedButton.title");
    reembed.onclick = () => kbReembedCollection(c.name);
    if (changing) actions.appendChild(reembed);

    const search = el("button", "secondary", t("knowledge.searchButton"));
    search.onclick = () => kbSearchModal(c.name);
    actions.appendChild(search);

    const info = el("button", "secondary", t("knowledge.infoButton"));
    info.onclick = () => kbInfoModal(c.name);
    actions.appendChild(info);

    const del = el("button", "danger", t("knowledge.deleteButton"));
    del.onclick = () => {
      confirmDanger(t("knowledge.deleteConfirm.title", { name: c.name }),
        t("knowledge.deleteConfirm.body"),
        t("knowledge.deleteConfirm.confirm"), async () => {
          let r;
          try {
            r = await fetch(
              "/api/rag/collections/" + encodeURIComponent(c.name), {
                method: "DELETE", headers: authHeaders() });
          } catch (e) {
            toast(t("knowledge.deleteFailedMsg", { message: e.message }), true);
            return;
          }
          if (r.ok) {
            if (leftOutShown[0] === c.name) paintLeftOutLine("", []);
            const { note } = await r.json().catch(() => ({}));
            toast(note ? pageText(note) : t("knowledge.deleted", { name: c.name }), !!note);
            refreshKnowledgePage();
          }
          // Show the server's reason.
          else toast(pageText((await r.json().catch(() => ({}))).detail)
                     || t("knowledge.deleteFailedMsg", { message: r.statusText || r.status }), true);
        });
    };
    if (mayChange(c, c)) actions.appendChild(del);
    tr.appendChild(actions);
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  box.appendChild(table);
  fitTable(box);
}

/* ---- Embedding model: status + one-click setup / model picker ---------- */
const INTERNAL_DEFAULT = "bge-small-en-v1.5";

function embedLabels() {
  return {
    "bge-small-en-v1.5": t("knowledge.embed.label.bgeSmall"),
    "nomic-embed-text-v1.5": t("knowledge.embed.label.nomicEmbed"),
  };
}

export async function refreshEmbeddingPanel() {
  const statusEl = $("kb-embed-status");
  const sel = $("kb-embed-model");
  if (!statusEl || !sel) return null;
  let st;
  try {
    const r = await fetch("/api/rag/embedding", { headers: authHeaders() });
    st = await r.json();
    if (!r.ok) throw new Error(st.detail || r.statusText);
  } catch (e) {
    showInlineError(statusEl, t("knowledge.embed.statusLoadFailed", { message: e.message }));
    return null;
  }
  if (st.status === "ready" && st.error) {
    // Installed, but the last use failed: semantic search is not known to work.
    statusEl.textContent = t("knowledge.embed.status.readyLastFailed", { model: st.model });
    statusEl.style.color = "var(--yellow)";
  } else if (st.status === "ready") {
    statusEl.textContent = st.dim
      ? t("knowledge.embed.status.readyDim", { model: st.model, dim: st.dim })
      : t("knowledge.embed.status.readyNoDim", { model: st.model });
    statusEl.style.color = "var(--green)";
  } else if (st.status === "unknown") {
    // embedding_model points at a filesystem path and the server withheld its
    // status from this key.
    statusEl.textContent = t("knowledge.embed.status.unknown");
    statusEl.style.color = "var(--text-dim)";
  } else {
    statusEl.textContent = t("knowledge.embed.status.notSetUp", { model: st.model });
    statusEl.style.color = "var(--yellow)";
  }
  if (st.error && !/ not auto-downloading \(net_mode=(?!off)/.test(st.error)) {
    statusEl.textContent += t("knowledge.embed.status.lastError", { error: pageText(st.error) });
    statusEl.style.color = "var(--yellow)";
  }
  if (st.gpu_fallback_reason) {
    statusEl.textContent += "  " + pageText(st.gpu_fallback_reason);
    statusEl.style.color = "var(--yellow)";
  }
  // One-time download of the configured model (not the dropdown selection),
  // shown only when the server reports can_download. Nothing is persisted.
  const dlBtn = $("kb-embed-download");
  if (dlBtn) {
    dlBtn.style.display = st.can_download ? "" : "none";
    if (st.can_download) dlBtn.textContent = t("knowledge.embed.downloadNow", { model: st.model });
  }
  // Options: the internal keys, then the user's registered models.
  const labels = embedLabels();
  const opts = [];
  const rows = new Map();
  for (const key of st.internal || []) {
    opts.push([key, labels[key] || t("knowledge.embed.optionInternalFallback", { key })]);
  }
  try {
    const md = await (await fetch("/api/models", { headers: authHeaders() })).json();
    setScanMarkSettings(md);
    for (const m of (md.models || [])) {
      if ((st.internal || []).includes(m.name)) continue;   // already listed
      if (m.model_type !== "embedding") continue;   // only embedding models can embed
      if (m.reranker === true) continue;            // a reranker scores pairs, it does not embed
      rows.set(m.name, m);
      opts.push([m.name, scanProblemPrefix(m) + t("knowledge.embed.optionFromModels", { name: m.name })]);
    }
  } catch { /* model list is optional for the picker */ }
  // A current custom path/name not otherwise listed still shows (and stays selected).
  if (st.model && !opts.some(([v]) => v === st.model)) {
    opts.unshift([st.model, t("knowledge.embed.optionCurrent", { model: st.model })]);
  }
  sel.replaceChildren();
  for (const [val, label] of opts) {
    const o = document.createElement("option");
    o.value = val;
    o.textContent = label;
    if (val === st.model) o.selected = true;
    sel.appendChild(o);
  }
  sel.onchange = () => warnOnModelPick(sel.value, rows.get(sel.value) || null, sel);
  return st;
}

const RERANKER_SPEC = "ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF:qwen3-reranker-0.6b-q8_0.gguf";

/** Download the suggested reranker through the Models page's pull route,
 *  streaming its progress into #kb-log, then repaint the Reranking card. */
export async function downloadReranker(btn) {
  const log = $("kb-log");
  paintLeftOutLine("", []);
  if (log) { log.style.display = "block"; log.textContent = ""; }
  if (btn) btn.disabled = true;
  try {
    const r = await fetch("/api/models/pull", {
      method: "POST", headers: authHeaders(),
      body: JSON.stringify({ spec: RERANKER_SPEC, name: null }),
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || r.statusText);
    const end = await streamJob(data.job_id, (line) => {
      if (!log) return;
      log.textContent += line + "\n";
      log.scrollTop = log.scrollHeight;
    });
    toast(end.status === "done" ? t("knowledge.rerank.downloaded")
      : t("knowledge.rerank.downloadStatus", { status: jobStatusWord(end.status) }),
    end.status !== "done" && end.status !== "cancelled");
  } catch (e) {
    toast(t("knowledge.rerank.downloadFailed", { message: e.message }), true);
  } finally {
    if (btn) btn.disabled = false;
    refreshRerankPanel();
  }
}

/** Paint the Reranking card from GET /api/rag/rerank: the toggle (the
 *  rag_rerank setting), the reranker list (the rag_rerank_model setting, shown
 *  with several rerankers installed or a configured name not among them) and one
 *  line saying what retrieval will do. */
export async function refreshRerankPanel() {
  const statusEl = $("kb-rerank-status");
  const box = $("kb-rerank");
  if (!statusEl || !box) return null;
  const sel = $("kb-rerank-model");
  let st;
  try {
    const r = await fetch("/api/rag/rerank", { headers: authHeaders() });
    st = await r.json();
    if (!r.ok) throw new Error(st.detail || r.statusText);
  } catch (e) {
    box.disabled = true;
    if (sel) sel.disabled = true;
    showInlineError(statusEl, t("knowledge.rerank.statusLoadFailed", { message: e.message }));
    statusEl.style.color = "var(--yellow)";
    return null;
  }
  if (sel) await paintRerankModels(sel, st);
  box.checked = !!st.enabled;
  box.disabled = st.can_change === false;
  let color = "var(--text-dim)";
  let text;
  if (!st.enabled) {
    text = t("knowledge.rerank.status.off");
  } else if (st.model) {
    text = t("knowledge.rerank.status.on", { model: st.model, n: st.candidates });
    color = "var(--green)";
  } else if (!st.configured && (st.installed || []).length > 1) {
    text = t("knowledge.rerank.status.chooseOne");
    color = "var(--yellow)";
  } else if (st.note) {
    text = t("knowledge.rerank.status.unusable", { note: st.note });
    color = "var(--yellow)";
  } else {
    text = t("knowledge.rerank.status.noneInstalled");
    color = "var(--yellow)";
  }
  statusEl.textContent = text;
  statusEl.style.color = color;
  if (st.enabled && !st.model && !st.note) {
    const dl = el("button", "btn-secondary btn-sm", t("knowledge.rerank.download"));
    dl.style.marginLeft = "8px";
    dl.onclick = () => downloadReranker(dl);
    statusEl.appendChild(dl);
  }
  return st;
}

async function paintRerankModels(sel, st) {
  const installed = st.installed || [];
  const configured = st.configured || "";
  const missing = !!configured && !installed.includes(configured);
  const listed = installed.length > 1 || missing;
  const rows = new Map();
  if (listed) {
    try {
      const md = await (await fetch("/api/models", { headers: authHeaders() })).json();
      for (const m of (md.models || [])) rows.set(m.name, m);
    } catch { /* model rows only add the scan marks */ }
  }
  const opts = [];
  if (!configured) opts.push(["", t("knowledge.rerank.choose")]);
  if (missing) opts.push([configured, t("knowledge.rerank.optionNotInstalled", { name: configured })]);
  for (const name of installed) opts.push([name, scanProblemPrefix(rows.get(name)) + name]);
  sel.replaceChildren();
  for (const [val, label] of listed ? opts : []) {
    const o = document.createElement("option");
    o.value = val;
    o.textContent = label;
    if (val === configured) o.selected = true;
    sel.appendChild(o);
  }
  sel.style.display = listed ? "" : "none";
  sel.disabled = st.can_change === false;
  sel.onchange = () => {
    warnOnModelPick(sel.value, rows.get(sel.value) || null, sel);
    if (sel.value) saveRerankSetting({ rag_rerank_model: sel.value });
  };
}

/** PATCH one reranking setting, then repaint the card from the server. */
async function saveRerankSetting(change) {
  const box = $("kb-rerank");
  const sel = $("kb-rerank-model");
  box.disabled = true;
  if (sel) sel.disabled = true;
  try {
    const r = await fetch("/v1/config", {
      method: "PATCH", headers: authHeaders(),
      body: JSON.stringify(change),
    });
    if (!r.ok) {
      const e = await r.json().catch(() => ({}));
      throw new Error(e.detail || r.statusText);
    }
  } catch (e) {
    toast(t("knowledge.rerank.saveFailed", { message: e.message }), true);
  }
  await refreshRerankPanel();
}

if ($("kb-rerank")) {
  $("kb-rerank").onchange = () => saveRerankSetting({ rag_rerank: $("kb-rerank").checked });
}

async function applyEmbeddingModel(model) {
  const log = $("kb-embed-log");
  const btn = $("kb-embed-apply");
  log.style.display = "block";
  paintLeftOutLine("", []);
  log.textContent = t("knowledge.embed.checking", { model }) + "\n";
  if (btn) btn.disabled = true;
  try {
    // Dry run first: no config write, no embedder reset. The confirm below is
    // shown only when it reports collections that would drop to BM25.
    const dry = await fetch("/api/rag/embedding", {
      method: "POST", headers: authHeaders(),
      body: JSON.stringify({ model }),
    });
    const dryData = await dry.json();
    if (!dry.ok) throw new Error(dryData.detail || dry.statusText);
    if ((dryData.collections || []).length
        && !(await kbConfirmEmbeddingSwitch(model, dryData))) {
      log.textContent += t("knowledge.cancelled");
      return;   // declined - nothing was written
    }

    log.textContent += t("knowledge.embed.settingUp", { model });
    const r = await fetch("/api/rag/embedding", {
      method: "POST", headers: authHeaders(),
      body: JSON.stringify({ model, confirm: true }),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || r.statusText);
    const end = await streamJobToLog(data.job_id, log);
    // The job's own lines carry the outcome (a leading "error:" means it failed).
    const failed = /(^|\n)error:/i.test(log.textContent) || end.status !== "done";
    toast(failed ? t("knowledge.embed.setupFailed") : t("knowledge.embed.ready"), failed);
    // On failure, offer a one-click switch to the internal default, unless
    // that is what was tried.
    if (failed && model !== INTERNAL_DEFAULT) offerInternalFallback();
    else clearInternalFallback();
    refreshEmbeddingPanel();
    refreshKnowledgePage();
  } catch (e) {
    log.textContent += t("knowledge.failedPrefix", { message: e.message }) + "\n";
    toast(t("knowledge.embed.setupFailedMsg", { message: e.message }), true);
  } finally {
    if (btn) btn.disabled = false;
  }
}

/** In-page confirm before a model switch that would invalidate existing
 *  collections' semantic search. */
export function kbConfirmEmbeddingSwitch(model, report) {
  return new Promise((resolve) => {
    let settled = false;
    let watch = null;
    const finish = (value) => {
      if (settled) return;
      settled = true;
      if (watch) clearInterval(watch);
      $("modal").style.display = "none";
      resolve(value);
    };
    openModal(t("knowledge.embedSwitch.title", { model }), (body) => {
      body.appendChild(el("p", "", pageText(report.note)));
      const list = el("ul", "kb-addroots");
      for (const c of report.collections) {
        list.appendChild(el("li", "",
          c.name + (c.built_with ? t("knowledge.embedSwitch.builtWith", { model: c.built_with }) : "")
          + (c.n_chunks != null ? " - " + tn("knowledge.chunksCount", c.n_chunks) : "")));
      }
      body.appendChild(list);
      body.appendChild(el("p", "sub", t("knowledge.embedSwitch.reembedHint")));
      const row = el("div", "actions");
      const cancel = el("button", "btn-secondary", t("knowledge.cancel"));
      cancel.onclick = () => finish(false);
      const ok = el("button", "btn-primary", t("knowledge.embedSwitch.confirm"));
      ok.onclick = () => finish(true);
      row.append(cancel, ok);
      body.appendChild(row);
    });
    // The shared modal chrome (x / Escape) only sets display:none; treat that
    // as a decline.
    watch = setInterval(() => {
      if ($("modal").style.display === "none") finish(false);
    }, 200);
  });
}

function offerInternalFallback() {
  if ($("kb-embed-fallback")) return;
  const btn = el("button", "btn-secondary",
    t("knowledge.embed.useInternalInstead", { model: INTERNAL_DEFAULT }));
  btn.id = "kb-embed-fallback";
  btn.style.marginTop = "8px";
  btn.onclick = () => {
    const sel = $("kb-embed-model");
    if (sel) sel.value = INTERNAL_DEFAULT;
    clearInternalFallback();
    applyEmbeddingModel(INTERNAL_DEFAULT);
  };
  $("kb-embed-log").insertAdjacentElement("afterend", btn);
}

function clearInternalFallback() {
  const b = $("kb-embed-fallback");
  if (b) b.remove();
}

if ($("kb-embed-apply")) {
  $("kb-embed-apply").onclick = () => {
    const sel = $("kb-embed-model");
    const model = sel && sel.value;
    if (!model) { toast(t("knowledge.embed.pickModel"), true); return; }
    warnOnModelPick(model, null, sel);
    applyEmbeddingModel(model);
  };
}

/** One-time download of the configured embedding model. Writes nothing: no
 *  model switch and no config change. */
async function downloadEmbeddingModel() {
  const log = $("kb-embed-log");
  const btn = $("kb-embed-download");
  log.style.display = "block";
  paintLeftOutLine("", []);
  log.textContent = t("knowledge.embed.download.requesting");
  if (btn) btn.disabled = true;
  try {
    const r = await fetch("/api/rag/embedding/download",
                          { method: "POST", headers: authHeaders() });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || r.statusText);
    if (data.job_id) {
      const end = await streamJob(data.job_id, (line) => {
        log.textContent += line + "\n";
        log.scrollTop = log.scrollHeight;
      });
      const failed = /(^|\n)error:/i.test(log.textContent) || end.status !== "done";
      toast(failed ? t("knowledge.embed.download.failed") : t("knowledge.embed.ready"), failed);
    } else {
      log.textContent += t("knowledge.embed.alreadyInstalled");
    }
    refreshEmbeddingPanel();
    refreshKnowledgePage();
  } catch (e) {
    log.textContent += t("knowledge.failedPrefix", { message: e.message }) + "\n";
    toast(t("knowledge.embed.downloadFailedMsg", { message: e.message }), true);
  } finally {
    if (btn) btn.disabled = false;
  }
}

if ($("kb-embed-download")) {
  $("kb-embed-download").onclick = downloadEmbeddingModel;
}

$("kb-create").onclick = async () => {
  const name = $("kb-name").value.trim();
  if (!name) { toast(t("knowledge.enterName"), true); return; }
  let r, data;
  try {
    r = await fetch("/api/rag/collections", {
      method: "POST", headers: authHeaders(),
      body: JSON.stringify({ name }),
    });
    data = await r.json().catch(() => ({}));
  } catch (e) {
    toast(t("knowledge.createFailedMsg", { message: e.message }), true);
    return;
  }
  if (!r.ok) {
    toast(data.detail ? data.detail : t("knowledge.createFailedMsg", { message: r.statusText || r.status }), true);
    return;
  }
  $("kb-name").value = "";
  toast(t("knowledge.created", { name: data.name || name }));
  refreshKnowledgePage();
};
if ($("kb-name")) {
  $("kb-name").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.isComposing) { e.preventDefault(); $("kb-create").click(); }
  });
}

export async function kbAddDocs(name) {
  // Host access browses the SERVER disk through the host-gated /api/fs/*;
  // without it, upload from the caller's own device instead.
  if (caps.fsAccess !== "host" || caps.knowledge !== "all") return kbUploadDocs(name);
  // In-page file/folder picker (multi-select). /add takes a paths[] array, so
  // several files and folders index in one job.
  const paths = await pickPath({
    mode: "multi",
    title: t("knowledge.addDocs.pickerTitle", { name }),
    startPath: localStorage.getItem("localm.kbAddPath") || "",
    exts: RAG_EXTS,
    hint: t("knowledge.addDocs.pickerHint"),
    confirmLabel: t("knowledge.addDocs.pickerConfirm"),
  });
  if (!paths || !paths.length) return;
  // Reopen near the last add next time (the containing folder of the first pick).
  const m = paths[0].match(/^(.*)[\\/][^\\/]+[\\/]?$/);
  lsSetScoped("localm.kbAddPath", m ? m[1] : paths[0]);
  // Embeddings are opt-out: the server defaults embed=true and indexes
  // BM25-only when unchecked.
  const embed = $("kb-embed") ? $("kb-embed").checked : true;
  const log = $("kb-log");
  log.style.display = "block";
  const label = paths.length === 1 ? paths[0] : t("knowledge.itemsCount", { count: paths.length });
  paintLeftOutLine("", []);
  log.textContent = t("knowledge.indexing.into", { label, name })
    + (embed ? "" : t("knowledge.bm25OnlySuffix")) + "…\n";
  await kbRunAdd(name, paths, embed, log);
}

/** POST the add job. On a 409 needs_consent reply, offer to add the folders to
 *  the allowed list and retry ONCE. reindex=true forces re-embedding of files
 *  that already look unchanged (mtime/size/hash match), which a plain add
 *  skips. keyFiles=true takes the key files too. more=true: another part follows, so a
 *  good end is not announced. Returns whether the job ended well. */
export async function kbRunAdd(name, paths, embed, log, retried = false, reindex = false, keyFiles = false, more = false) {
  try {
    const r = await fetch(
      `/api/rag/collections/${encodeURIComponent(name)}/add`, {
        method: "POST", headers: authHeaders(),
        body: JSON.stringify({ paths, embed, reindex, key_files: keyFiles }),
      });
    // Read the body ONCE: every reply carries JSON, and a second r.json() on
    // the same Response throws "body stream already read".
    const data = await r.json().catch(() => ({}));
    if (r.status === 409 && !retried && data.needs_consent) {
      const folders = data.addable || [];
      if (!(await kbConfirmAddRoots(folders))) {
        log.textContent += t("knowledge.addRoots.cancelled");
        return false;
      }
      if (!(await kbAppendAllowedRoots(folders))) return false;   // PATCH failed (toasted)
      log.textContent += t("knowledge.addRoots.addedIndexing");
      return kbRunAdd(name, paths, embed, log, true, reindex, keyFiles, more);   // retry once
    }
    if (!r.ok) throw new Error(data.detail || r.statusText);
    const end = await streamIndexJob(data.job_id, log, name);
    if (more && end.status === "done") return true;
    toast(end.status === "done" ? t("knowledge.indexing.finished")
                                : t("knowledge.indexing.status", { status: jobStatusWord(end.status) }),
          end.status !== "done");
    refreshKnowledgePage();
    return end.status === "done";
  } catch (e) {
    log.textContent += t("knowledge.failedPrefix", { message: e.message }) + "\n";
    toast(t("knowledge.indexing.failedMsg", { message: e.message }), true);
    return false;
  }
}

/** Recompute this collection's vectors with the CURRENT embedding model, from
 *  the chunk text already stored in the collection.
 *
 *  POSTs to /api/rag/collections/<name>/reembed, which works from
 *  chunks.jsonl: no source file has to exist, uploaded documents are included,
 *  and an interrupted run leaves the previous index intact. There is no
 *  `embed` toggle. */
export async function kbReembedCollection(name) {
  if (!(await kbConfirmReembed(name))) return;
  const log = $("kb-log");
  log.style.display = "block";
  paintLeftOutLine("", []);
  log.textContent = t("knowledge.reembed.log.start", { name });
  try {
    const r = await fetch(
      `/api/rag/collections/${encodeURIComponent(name)}/reembed`,
      { method: "POST", headers: authHeaders() });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || r.statusText);
    const end = await streamJobToLog(data.job_id, log);
    toast(end.status === "done" ? t("knowledge.reembed.finished")
                                : t("knowledge.reembed.status", { status: jobStatusWord(end.status) }),
          end.status !== "done");
    refreshKnowledgePage();
  } catch (e) {
    log.textContent += t("knowledge.failedPrefix", { message: e.message }) + "\n";
    toast(t("knowledge.reembed.failedMsg", { message: e.message }), true);
  }
}

/** In-page confirm before a full re-embed. */
export function kbConfirmReembed(name) {
  return new Promise((resolve) => {
    let settled = false;
    let watch = null;
    const finish = (value) => {
      if (settled) return;
      settled = true;
      if (watch) clearInterval(watch);
      $("modal").style.display = "none";
      resolve(value);
    };
    openModal(t("knowledge.reembedConfirm.title", { name }), (body) => {
      body.appendChild(el("p", "", t("knowledge.reembedConfirm.body1", { name })));
      body.appendChild(el("p", "sub", t("knowledge.reembedConfirm.body2")));
      const row = el("div", "actions");
      const cancel = el("button", "btn-secondary", t("knowledge.cancel"));
      cancel.onclick = () => finish(false);
      const ok = el("button", "btn-primary", t("knowledge.reembedConfirm.confirm"));
      ok.onclick = () => finish(true);
      row.append(cancel, ok);
      body.appendChild(row);
    });
    // The shared modal chrome (x / Escape) only sets display:none; treat that
    // as a decline.
    watch = setInterval(() => {
      if ($("modal").style.display === "none") finish(false);
    }, 200);
  });
}

/** In-page confirm before a repair, shown with the `needs_confirm` reason the
 *  repair route returns instead of starting a job. */
function kbConfirmRepair(name, detail) {
  return new Promise((resolve) => {
    let settled = false;
    let watch = null;
    const finish = (value) => {
      if (settled) return;
      settled = true;
      if (watch) clearInterval(watch);
      $("modal").style.display = "none";
      resolve(value);
    };
    openModal(t("knowledge.repairConfirm.title", { name }), (body) => {
      body.appendChild(el("p", "", pageText(detail)));
      const row = el("div", "actions");
      const cancel = el("button", "btn-secondary", t("knowledge.cancel"));
      cancel.onclick = () => finish(false);
      const ok = el("button", "btn-primary", t("knowledge.repairConfirm.confirm"));
      ok.onclick = () => finish(true);
      row.append(cancel, ok);
      body.appendChild(row);
    });
    // The shared modal chrome (x / Escape) only sets display:none; treat that
    // as a decline.
    watch = setInterval(() => {
      if ($("modal").style.display === "none") finish(false);
    }, 200);
  });
}

/** Whether a repair started right now would actually re-embed: a fresh read of
 *  embedder status, never the page's last-rendered snapshot. Stays true (the
 *  server decides) unless the status is a CONFIRMED "not_installed" - "ready"
 *  and "unknown" (withheld for a non-owner key) both keep the prior default,
 *  since declaring false here would force the server to skip embedding even
 *  when it is in fact available. */
async function repairWillEmbed() {
  try {
    const r = await fetch("/api/rag/embedding", { headers: authHeaders() });
    const st = await r.json().catch(() => ({}));
    return !(r.ok && st.status === "not_installed");
  } catch {
    return true;
  }
}

export async function kbRepairCollection(name) {
  const log = $("kb-log");
  log.style.display = "block";
  paintLeftOutLine("", []);
  log.textContent = t("knowledge.repair.log.start", { name });
  try {
    const post = (body) => fetch(
      `/api/rag/collections/${encodeURIComponent(name)}/repair`,
      { method: "POST", headers: authHeaders(), body: JSON.stringify(body) });
    const embed = await repairWillEmbed();
    let r = await post({ embed });
    let data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || r.statusText);
    if (data.needs_confirm) {
      if (!(await kbConfirmRepair(name, data.detail))) {
        log.textContent += t("knowledge.cancelled");
        return;
      }
      r = await post({ embed, confirm: true });
      data = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(data.detail || r.statusText);
    }
    const end = await streamIndexJob(data.job_id, log, name);
    toast(end.status === "done" ? t("knowledge.repair.finished")
                                : t("knowledge.repair.status", { status: jobStatusWord(end.status) }),
          end.status !== "done");
    refreshKnowledgePage();
  } catch (e) {
    log.textContent += t("knowledge.failedPrefix", { message: e.message }) + "\n";
    toast(t("knowledge.repair.failedMsg", { message: e.message }), true);
  }
}

/** In-page confirm asking whether to add the out-of-whitelist folders to the
 *  allowed list and continue. */
export function kbConfirmAddRoots(folders) {
  return new Promise((resolve) => {
    let settled = false;
    let watch = null;
    const finish = (value) => {
      if (settled) return;
      settled = true;
      if (watch) clearInterval(watch);
      $("modal").style.display = "none";
      resolve(value);
    };
    openModal(t("knowledge.addRoots.title"), (body) => {
      body.appendChild(el("p", "", tn("knowledge.addRoots.intro", folders.length)));
      const list = el("ul", "kb-addroots");
      for (const f of folders) list.appendChild(el("li", "", f));
      body.appendChild(list);
      body.appendChild(el("p", "sub", tn("knowledge.addRoots.confirm", folders.length)));
      const row = el("div", "actions");
      const cancel = el("button", "btn-secondary", t("knowledge.cancel"));
      cancel.onclick = () => finish(false);
      const ok = el("button", "btn-primary", t("knowledge.addRoots.confirmButton"));
      ok.onclick = () => finish(true);
      row.append(cancel, ok);
      body.appendChild(row);
    });
    // The shared modal chrome (x / Escape) only sets display:none; treat that
    // as a decline.
    watch = setInterval(() => {
      if ($("modal").style.display === "none") finish(false);
    }, 200);
  });
}

/** Append *folders* to rag_allowed_roots (owner-only) via the config API, merging
 *  with the current list. Returns true on success. */
export async function kbAppendAllowedRoots(folders) {
  try {
    const cur = await fetch("/v1/config", { headers: authHeaders() });
    const cfg = cur.ok ? await cur.json() : {};
    const existing = Array.isArray(cfg.rag_allowed_roots) ? cfg.rag_allowed_roots : [];
    const merged = [...new Set([...existing, ...folders])];
    const pr = await fetch("/v1/config", {
      method: "PATCH", headers: authHeaders(),
      body: JSON.stringify({ rag_allowed_roots: merged }),
    });
    if (!pr.ok) {
      const e = await pr.json().catch(() => ({}));
      toast(e.detail || t("knowledge.addRoots.updateFailed"), true);
      return false;
    }
    return true;
  } catch (e) {
    toast(t("knowledge.addRoots.updateFailedMsg", { message: e.message }), true);
    return false;
  }
}

/** The server's per-file cap for an uploaded document, in bytes (the same
 *  number as localm.rag.attachment.MAX_DECODED_BYTES). See
 *  test_kb_upload_cap_matches_the_server. */
export const KB_UPLOAD_MAX_BYTES = 30000000;

/** POST the bytes of files picked from the user's own device to /upload for
 *  indexing. Reads no server path. keyFiles=true takes the key files inside
 *  archives too. *into*: the document the one file is meant for. Returns whether the
 *  job ended well. */
export async function uploadAndIndexFiles(name, files, keyFiles = false, into = null) {
  const MAX = KB_UPLOAD_MAX_BYTES;
  const tooBig = files.filter((f) => f.size > MAX);
  if (tooBig.length) {
    toast(t("knowledge.upload.tooLarge", { names: tooBig.map((f) => f.name).join(", ") }), true);
    return;
  }
  const embed = $("kb-embed") ? $("kb-embed").checked : true;
  const log = $("kb-log");
  log.style.display = "block";
  const label = files.length === 1 ? files[0].name : t("knowledge.filesCount", { count: files.length });
  if (!keyFiles) paintLeftOutLine("", []);
  log.textContent = t("knowledge.uploading.to", { label, name })
    + (embed ? "" : t("knowledge.bm25OnlySuffix")) + "…\n";
  let payload;
  try {
    payload = await Promise.all(files.map(async (f) => ({
      filename: f.name, content_b64: await fileToB64(f),
    })));
  } catch (e) {
    log.textContent += t("knowledge.upload.readFailed", { message: e.message }) + "\n";
    toast(t("knowledge.upload.readFailedToast"), true);
    return;
  }
  try {
    let r, data, answer = {};
    for (;;) {
      r = await fetch(
        `/api/rag/collections/${encodeURIComponent(name)}/upload`, {
          method: "POST", headers: authHeaders(),
          body: JSON.stringify({ files: payload, embed, key_files: keyFiles, ...(into && { into }), ...answer }),
        });
      data = await r.json();
      if (r.status !== 409 || data.reason !== "same_name") break;
      const same_name = await askSameName(data.names);
      if (!same_name) {
        log.textContent += t("knowledge.sameName.cancelled") + "\n";
        return false;
      }
      answer = { same_name, seen: data.seen };
    }
    if (data.reason === "other_document") {
      const said = t("knowledge.leftOut.otherDocument", { name: fileName(into) });
      log.textContent += said + "\n";
      toast(said, true);
      return false;
    }
    if (!r.ok) throw new Error(data.detail || r.statusText);
    const end = await streamIndexJob(data.job_id, log, name, files);
    toast(end.status === "done" ? t("knowledge.upload.indexed")
                                : t("knowledge.upload.status", { status: jobStatusWord(end.status) }),
          end.status !== "done");
    refreshKnowledgePage();
    return end.status === "done";
  } catch (e) {
    log.textContent += t("knowledge.failedPrefix", { message: e.message }) + "\n";
    toast(t("knowledge.upload.failedMsg", { message: e.message }), true);
  }
}

/** Ask what becomes of the documents *names* that an upload has another text for:
 *  "keep", "replace", or null for no upload. */
function askSameName(names) {
  const shown = names.slice(0, 5).join(", ")
    + (names.length > 5 ? `, ${t("knowledge.leftOut.more", { count: names.length - 5 })}` : "");
  return chooseAsync(tn("knowledge.sameName.title", names.length, { name: names[0] }),
    tn("knowledge.sameName.body", names.length, { names: shown }), [
      { key: "keep", label: t("knowledge.sameName.keep") },
      { key: "replace", label: t("knowledge.sameName.replace"), danger: true },
    ]);
}

export async function kbUploadDocs(name) {
  // Relax picker to allow all files; let the server's sniffer decide.
  const files = await pickDeviceFiles();
  if (!files.length) return;
  await uploadAndIndexFiles(name, files);
}

/** Open the browser's native file picker (multi-select, filtered to the RAG
 *  extensions) and resolve the chosen File objects, or [] if cancelled. */
export function pickDeviceFiles(exts) {
  return new Promise((resolve) => {
    const input = document.createElement("input");
    input.type = "file";
    input.multiple = true;
    if (Array.isArray(exts) && exts.length) input.accept = exts.join(",");
    input.style.display = "none";
    let done = false;
    const finish = (files) => {
      if (done) return;
      done = true;
      input.remove();
      resolve(files);
    };
    input.addEventListener("change", () => finish(Array.from(input.files || [])));
    // A cancelled dialog fires no 'change', only a window focus: resolve empty
    // on the next focus, after a beat so a real 'change' wins.
    window.addEventListener("focus",
      () => setTimeout(() => finish([]), 300), { once: true });
    document.body.appendChild(input);
    input.click();
  });
}

/** Read a File as base64 (without the data: URL prefix). */
export function fileToB64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",", 2)[1] || "");
    reader.onerror = () => reject(new Error(t("knowledge.upload.fileReadErrorReason", { filename: file.name })));
    reader.readAsDataURL(file);
  });
}

/** A "sub" line prefixed with the warning icon, tinted `color`. */
function warnLine(text, color) {
  const warn = el("div", "sub");
  warn.appendChild(iconEl("warning", "btn-ic"));
  warn.appendChild(document.createTextNode(text));
  warn.style.color = color;
  return warn;
}

const fileName = (path) => (path.startsWith("upload:")
  ? path.slice("upload:".length) : path.split(/[\\/]/).pop());
const folderName = (path) => (path.startsWith("upload:")
  ? t("knowledge.leftOut.uploaded") : path.replace(/[\\/][^\\/]*$/, ""));
const countKeys = (keys) => keys.reduce((n, k) => n + (k.members ? k.members.length : 1), 0);

/** The names of left-out key files *keys*: at most five, then how many more. */
function leftOutNames(keys) {
  const names = keys.slice(0, 5).map((k) => (k.members
    ? t("knowledge.leftOut.inside", { name: fileName(k.path), count: k.members.length })
    : fileName(k.path)));
  if (keys.length > 5) names.push(t("knowledge.leftOut.more", { count: countKeys(keys.slice(5)) }));
  return names.join(", ");
}

/** What the line under the log shows: the collection, its key files and the uploaded
 *  files they are in. */
let leftOutShown = ["", [], []];

/** The line under the log: which key files the last add into *name* left out, with
 *  the way to add them. Hidden when there are none. */
function paintLeftOutLine(name, keys, files = []) {
  leftOutShown = [name, keys, files];
  const box = $("kb-left-out");
  box.replaceChildren();
  if (!keys.length) return;
  const n = countKeys(keys);
  const add = el("button", "btn-primary", tn("knowledge.leftOut.addAll", n));
  add.onclick = () => kbAddLeftOut(name, keys, box, files);
  const show = el("button", "btn-secondary", t("knowledge.leftOut.showList"));
  show.onclick = () => kbInfoModal(name);
  box.append(el("span", "", tn("knowledge.leftOut.line", n, { names: leftOutNames(keys) })), add, show);
}

/** Read an add or upload job into *log*, then show the key files it left out of *name*.
 *  *files*: the ones it uploaded. */
async function streamIndexJob(jobId, log, name, files = []) {
  let keys = [];
  paintLeftOutLine(name, keys);
  const end = await streamJobToLog(jobId, log, (ev, line) => {
    if (ev.type === "left_out") keys = ev.keys;
    if (ev.type === "saved_as") {
      line("  " + t(ev.taken ? "knowledge.savedBeside" : "knowledge.savedAs", { name: ev.name, saved: ev.saved }));
    }
  });
  paintLeftOutLine(name, keys, files);
  return end;
}

/** Add the left-out files *keys* to the collection *name*, 50 paths at a time, those
 *  of an uploaded archive from *files* or the file the person picks. The buttons in *box*
 *  rest meanwhile. *keyFiles* false leaves the key files inside an archive out. */
async function kbAddLeftOut(name, keys, box, files = [], keyFiles = true) {
  const shown = leftOutShown;
  const added = new Set();
  const buttons = [...box.querySelectorAll("button")];
  buttons.forEach((b) => { b.disabled = true; });
  box.inert = true;   // also the buttons of a folder opened meanwhile
  const uploads = keys.filter((k) => k.path.startsWith("upload:"));
  const paths = keys.filter((k) => !k.path.startsWith("upload:")).map((k) => k.path);
  const embed = $("kb-embed") ? $("kb-embed").checked : true;
  const log = $("kb-log");
  log.style.display = "block";
  log.textContent = t("knowledge.indexing.into", { label: leftOutNames(keys), name }) + "…\n";
  toast(log.textContent);
  for (let i = 0; i < paths.length; i += 50) {
    const part = paths.slice(i, i + 50);
    if (!(await kbRunAdd(name, part, embed, log, false, false, keyFiles, i + 50 < paths.length))) break;
    part.forEach((path) => added.add(path));
  }
  for (const k of uploads) {
    if (!(await kbAddFromUpload(name, k, files))) break;
    added.add(k.path);
  }
  if (shown[0] === name) paintLeftOutLine(name, shown[1].filter((k) => !added.has(k.path)), shown[2]);
  buttons.forEach((b) => { b.disabled = false; });
  box.inert = false;
  // The question of kbAddFromUpload takes the place of the Info window.
  const open = $("modal").style.display !== "none";
  if (box !== $("kb-left-out") && (open ? box.isConnected : uploads.length)) kbInfoModal(name);
}

/** Upload the archive of *key* again with its key files: the only one of *files* with its
 *  name, else the one the person picks. Returns whether it went in. */
async function kbAddFromUpload(name, key, files) {
  const wanted = key.sent_as || fileName(key.path);
  const named = files.filter((f) => f.name.trim() === wanted);
  let file = named[0];
  if (named.length !== 1) {
    if (!(await confirmDangerAsync(t("knowledge.leftOut.chooseAgain.title", { name: wanted }),
      t("knowledge.leftOut.chooseAgain.body", { name: wanted }),
      t("knowledge.leftOut.chooseAgain.button"), "btn-primary"))) return false;
    file = (await pickDeviceFiles())[0];
    if (!file) return false;
    if (file.name.trim() !== wanted) {
      toast(t("knowledge.leftOut.chooseAgain.other", { name: wanted }), true);
      return false;
    }
  }
  return uploadAndIndexFiles(name, [file], true, key.path);
}

/** One row of the Info window: a file, its folder, *notes* and a button. A note with the
 *  class kb-file-note stands on a line of its own under the name. */
function kbFileRow(path, inside, notes, button, onclick) {
  const row = el("div", "log-entry kb-file");
  const label = el("span", "kb-file-name");
  const under = (note) => note.classList.contains("kb-file-note");
  label.append(el("b", "", fileName(path) + (inside ? `: ${inside.join(", ")}` : "")),
    el("span", "", ` ${folderName(path)}`), ...notes.filter(under));
  row.append(iconEl("file", "ic ic-doc log-ic"), label, ...notes.filter((n) => !under(n)));
  if (!button) return row;
  const b = el("button", "btn-secondary btn-small", button);
  b.setAttribute("aria-label", `${button}: ${fileName(path)}, ${folderName(path)}`);
  b.onclick = onclick;
  row.append(b);
  return row;
}

/** A fold-out box like the one for a model's thinking: *title*, and the nodes *fill*
 *  returns once it is opened. */
function foldOut(title, fill) {
  const det = el("details", "think-block");
  const inner = el("div");
  det.append(el("summary", "", title), inner);
  det.ontoggle = () => { if (det.open && !inner.childNodes.length) inner.append(...fill()); };
  return det;
}

/** The part of the Info window about the files that were left out; nothing for a key
 *  the server sends no list to. *data*: the answer of the detail route. */
function paintLeftOut(body, name, data) {
  const left = data.left_out;
  if (!left) return;
  const box = el("div", "kb-left");
  body.appendChild(box);
  const adder = (label, keys) => {
    const b = el("button", "btn-secondary btn-small", label);
    b.onclick = () => kbAddLeftOut(name, keys, box);
    return b;
  };
  const row = (k) => kbFileRow(k.path, k.members, [], t("knowledge.leftOut.add"),
    () => kbAddLeftOut(name, [k], box));
  if (left.keys.length) {
    const n = countKeys(left.keys);
    const head = el("div", "kb-left-head");
    head.append(el("b", "", tn("knowledge.leftOut.title", n)),
      adder(tn("knowledge.leftOut.addAll", n), left.keys));
    box.appendChild(head);
  }
  if (left.keys.length <= 20) box.append(...left.keys.map(row));
  else {
    const folders = new Map();
    for (const k of left.keys) {
      const f = folderName(k.path);
      if (!folders.has(f)) folders.set(f, []);
      folders.get(f).push(k);
    }
    for (const [folder, keys] of folders) {
      const n = countKeys(keys);
      const line = el("div", "kb-folder");
      line.append(foldOut(`${folder} (${n})`, () => keys.map(row)),
        adder(tn("knowledge.leftOut.addThese", n), keys));
      line.lastChild.setAttribute("aria-label", `${line.lastChild.textContent}: ${folder}`);
      box.appendChild(line);
    }
  }
  if (left.other.length || left.removed.length) box.appendChild(el("b", "", t("knowledge.leftOut.otherTitle")));
  if (left.removed.length) {
    box.appendChild(foldOut(`${left.removed.length} × ${t("knowledge.leftOut.removed")}`, () => left.removed.map(
      (path) => kbFileRow(path, null, [], t("knowledge.leftOut.add"), () => kbAddLeftOut(name, [{ path }], box, [], false)))));
  }
  for (const g of left.other) {
    box.appendChild(foldOut(`${g.n} × ${reasonText(g.reason)}`, () => {
      const names = g.names.map((path) => el("div", "log-entry", path));
      const more = g.n - g.names.length;
      if (more > 0) names.push(el("div", "sub", t("knowledge.leftOut.more", { count: more })));
      return names;
    }));
  }
  if (data.n_roots) box.appendChild(lookedRow(box, name, left));
}

/** The server's *reason* for leaving a file out, in the interface language. The English
 *  texts of knowledge.reason.* are the server's own; one not among them stays as it came. */
function reasonText(reason) {
  for (const [key, text] of Object.entries(I18N_EN)) {
    if (!key.startsWith("knowledge.reason.")) continue;
    const pattern = text.replace(/[.*+?^$()|[\]\\]/g, "\\$&").replace(/\{(\w+)\}/g, "(?<$1>.+)");
    const found = reason.match(new RegExp(`^${pattern}$`));
    if (!found) continue;
    const params = { ...found.groups };
    // "a PNG image" is shown as "PNG".
    if (params.what) params.what = params.what.replace(/^an? /, "").replace(/ .*/, "");
    return t(key, params);
  }
  return reason;
}

/** When the folders were looked at, with a link to look again; a button when a folder
 *  was not looked at yet. */
function lookedRow(box, name, left) {
  const when = left.at ? t("knowledge.leftOut.lookedAt", {
    when: new Date(left.at * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) }) : "";
  const said = el("span", "", left.recorded ? when : t("knowledge.leftOut.notRecorded"));
  said.setAttribute("role", "status");
  const look = el("button", left.recorded ? "kb-link" : "btn-secondary btn-small",
    left.recorded ? t("knowledge.leftOut.lookAgain") : t("knowledge.leftOut.lookNow"));
  look.onclick = async () => {
    look.disabled = true;
    const before = said.textContent;
    said.textContent = t("knowledge.leftOut.looking");
    try {
      const r = await fetch(`/api/rag/collections/${encodeURIComponent(name)}/look`,
        { method: "POST", headers: authHeaders() });
      const data = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(data.detail || r.statusText);
      const lines = [];
      const end = await streamJob(data.job_id, (line) => lines.push(line));
      if (end.status !== "done") throw new Error(lines.pop() || jobStatusWord(end.status));
      const missed = lines.filter((line) => /^(skipping|could not look into) /.test(line));
      if (missed.length) toast(missed.slice(0, 5).join("\n"), true);
      if (box.isConnected && $("modal").style.display !== "none") kbInfoModal(name);
    } catch (e) {
      look.disabled = false;
      said.textContent = before;
      toast(t("knowledge.leftOut.lookFailed", { message: e.message }), true);
    }
  };
  const row = el("div", "sub kb-looked");
  row.append(said, " ", look);
  return row;
}

let removingGone = false;

/** Fills *box* with what *name* holds that is no longer on this computer: a line to fold out for each
 *  drive that is not there, each folder and for single files, with a button that removes exactly that list. */
/** *own*: the documents of the collection this key may remove, *all*: whether it may remove
 *  the folders too. */
async function paintGone(box, name, own, all) {
  const url = `/api/rag/collections/${encodeURIComponent(name)}/`;
  const ask = async (what, body) => {
    const r = await fetch(url + what, { method: body ? "POST" : "GET", headers: authHeaders(), body: body && JSON.stringify(body) });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(r.status === 409 ? t("knowledge.gone.busy") : data.detail || r.statusText || r.status);
    return data;
  };
  const line = (said, docs, folders) => {
    const away = docs.filter((path) => all || own.has(path));
    const row = el("div", "kb-folder");
    row.append(foldOut(said, () => docs.map((path) => el("div", "log-entry", path))));
    box.appendChild(row);
    if (!away.length && !all) return;
    docs = away;
    const label = docs.length ? tn("knowledge.gone.remove", docs.length) : t("knowledge.gone.removeFolder");
    const remove = el("button", "btn-secondary btn-small", label);
    remove.onclick = async () => {
      if (removingGone) return;
      if (await confirmDangerAsync(said, t("knowledge.gone.ask"), label)) {
        removingGone = true;
        try {
          const { kept } = await ask("remove-gone", { docs, folders });
          toast(kept.length ? tn("knowledge.gone.kept", kept.length) : t("knowledge.removed"), kept.length > 0);
        } catch (e) { toast(t("knowledge.removeFailedMsg", { message: e.message }), true); }
        removingGone = false;
        refreshKnowledgePage();
      }
      if ($("modal").style.display === "none" && $("view-knowledge").classList.contains("active")) kbInfoModal(name);
    };
    row.append(remove);
  };
  const { folders = [], docs: files = [], drives = [], empty = [], unsure = [], error } = await ask("gone").catch((e) => ({ error: e.message }));
  if (error) box.appendChild(el("div", "sub", pageText(error)));
  for (const drive of drives) {
    const away = folders.filter((f) => f.folder.startsWith(drive));
    const docs = [...away.flatMap((f) => f.docs), ...files.filter((path) => path.startsWith(drive))];
    if (away.length || docs.length) line(tn("knowledge.gone.drive", docs.length, { drive: drive.replace(/[\\/]+$/, "") }), docs, away.map((f) => f.folder));
  }
  const here = (path) => !drives.some((drive) => path.startsWith(drive));
  for (const { folder, docs } of folders.filter((f) => here(f.folder))) line(tn("knowledge.gone.folder", docs.length, { folder }), docs, [folder]);
  for (const { folder, docs, folders: inside } of empty) line(tn("knowledge.gone.empty", docs.length, { folder }), docs, inside);
  const single = files.filter(here);
  if (single.length) line(tn("knowledge.gone.files", single.length), single, []);
  for (const folder of unsure) box.appendChild(el("div", "sub", t("knowledge.gone.unsure", { folder })));
  if (box.childNodes.length) box.className = "kb-left";
}

/** Fills *box* with who may use the collection *name*, *access* of the server's answer. Each
 *  change is sent at once with what the box showed, which the server refuses when that has
 *  changed elsewhere, and the box shows what the server has afterwards. */
function paintAccess(box, name, access, pick = access.who) {
  const send = async (who, keys = {}) => {
    for (const field of box.querySelectorAll("input, select")) field.disabled = true;
    let now;
    try {
      const r = await fetch(`/api/rag/collections/${encodeURIComponent(name)}/access`,
        { method: "PUT", headers: authHeaders(), body: JSON.stringify({ who, keys, before: access }) });
      const data = await r.json().catch(() => ({}));
      if (!r.ok) {
        throw new Error(data.reason === "changed_elsewhere" ? t("knowledge.access.elsewhere")
          : data.detail || r.statusText || r.status);
      }
      now = data.access;
      refreshKnowledgePage();
    } catch (e) {
      toast(t("knowledge.access.failed", { message: e.message }), true);
      if (box.isConnected && $("modal").style.display !== "none") kbInfoModal(name);
      return;
    }
    if (now) paintAccess(box, name, now, who);
    else box.replaceChildren();
  };
  const line = (type, label, on, change) => {
    const row = el("label", "key-scope"), field = el("input");
    Object.assign(field, { type, name: type === "radio" ? "kb-access" : "", checked: on });
    field.onchange = change;
    row.append(field, " ", label);
    return row;
  };
  const others = (id) => Object.fromEntries(access.keys.filter((k) => k.may && k.id !== id).map((k) => [k.id, k.may]));
  box.className = "kb-left";
  box.replaceChildren(el("b", "", t("knowledge.access.title")),
    line("radio", t("knowledge.access.all"), pick === "all", () => send("all")),
    line("radio", t("knowledge.access.owner"), pick === "owner", () => send("owner")),
    line("radio", t("knowledge.access.keys"), pick === "keys", () => send("keys", others())));
  if (pick === "keys") {
    const list = box.appendChild(el("div", "kb-access-keys"));
    for (const k of access.keys) {
      const searches = k.right === "rag:search", row = list.appendChild(el("div", "kb-access-key"));
      const give = (may) => send("keys", may ? { ...others(k.id), [k.id]: may } : others(k.id));
      row.appendChild(line("checkbox", k.name, !!k.may, (e) => give(e.target.checked && (searches ? "read" : "write"))));
      if (!k.may) continue;
      if (k.right && !searches) {
        const choice = row.appendChild(el("select"));
        choice.setAttribute("aria-label", t("knowledge.access.choice", { name: k.name }));
        for (const may of ["read", "write"]) choice.add(new Option(t(`knowledge.access.${may}`), may, false, k.may === may));
        choice.onchange = () => give(choice.value);
      }
      const note = searches ? "searches" : !k.right ? "noRight" : k.right === "rag:add" && k.may === "write" ? "adds" : "";
      if (note) row.appendChild(el("span", "", t(`knowledge.access.${note}`)));
    }
    box.appendChild(el("div", "sub", t("knowledge.access.writeMeans")));
  }
  if (pick !== "all") box.appendChild(el("div", "sub", t("knowledge.access.others")));
}

export async function kbInfoModal(name) {
  let r, data;
  try {
    r = await fetch("/api/rag/collections/" + encodeURIComponent(name),
                    { headers: authHeaders() });
    data = await r.json().catch(() => ({}));
  } catch (e) {
    toast(t("knowledge.info.loadFailedMsg", { message: e.message }), true);
    return;
  }
  if (!r.ok) {
    toast(data.detail || t("knowledge.info.loadFailedMsg", { message: r.statusText || r.status }), true);
    return;
  }
  openModal(t("knowledge.info.title", { name }), (body) => {
    body.appendChild(el("div", "sub",
      tn("knowledge.docsCount", data.n_docs) + " · " + tn("knowledge.chunksCount", data.n_chunks) + " · " +
      (data.has_vectors ? t("knowledge.retrieval.hybridFull") : t("knowledge.retrieval.lexicalFull"))));
    // On-disk index damage: meta.json, chunks.jsonl, or the roots map. Names
    // the malformed-line count when the server reports one (chunks.jsonl
    // only), generic wording otherwise.
    if (data.corrupt) {
      body.appendChild(warnLine(data.chunks_bad_lines > 0
        ? t("knowledge.corrupt.counted", { count: data.chunks_bad_lines })
        : t("knowledge.corrupt.generic"),
        "var(--red)"));
      const repair = el("button", "btn-secondary btn-danger", t("knowledge.info.repairButton"));
      repair.style.marginTop = "4px";
      repair.onclick = () => kbRepairCollection(name);
      if (mayChangeAll(data)) body.appendChild(repair);
    }
    // The server sets this when vectors are corrupt, stale or mismatched.
    if (data.vector_degrade_reason) {
      body.appendChild(warnLine(
        t("knowledge.info.vectorDegrade", { reason: data.vector_degrade_reason }),
        "var(--yellow)"));
    }
    // Stored vectors were built under a different embedding model than the
    // active one, the same signal as the table's "re-embed needed" badge.
    if (data.dim_mismatch === true && mayChangeAll(data)) {
      body.appendChild(warnLine(t("knowledge.info.dimMismatch"), "var(--yellow)"));
    }
    // A re-sync flags documents whose source file has vanished rather than
    // deleting them, so the index can be ahead of the disk.
    if (data.n_missing) {
      body.appendChild(warnLine(tn("knowledge.info.missingDocs", data.n_missing), "var(--yellow)"));
    }
    if (data.n_missing || data.n_roots) {
      paintGone(body.appendChild(el("div")), name,
        new Set(data.docs.filter((d) => mayChange(d, data)).map((d) => d.path)), mayChangeAll(data));
    }
    paintLeftOut(body, name, data);
    if (data.access) paintAccess(body.appendChild(el("div")), name, data.access);
    if (data.docs.length && data.left_out) body.appendChild(el("b", "", t("knowledge.info.documents")));
    for (const d of data.docs) {
      const kind = { key: "keyFile", localm: "localmFile" }[d.only_for_owner] || "keysInside";
      const notes = [!d.only_for_owner ? el("span", "t", tn("knowledge.chunksCount", d.chunks))
        : el("span", "kb-file-note", t(`knowledge.info.${kind}${d.sent_by ? "Sent" : ""}`))];
      if (d.missing) {
        const tag = el("span", "t", t("knowledge.info.fileMissing"));
        tag.style.color = "var(--yellow)";
        notes.push(tag);
      }
      body.appendChild(kbFileRow(d.path, null, notes, mayChange(d, data) ? t("knowledge.removeButton") : null, async () => {
        let rr;
        try {
          rr = await fetch(
            `/api/rag/collections/${encodeURIComponent(name)}/remove-doc`, {
              method: "POST", headers: authHeaders(),
              body: JSON.stringify({ path: d.path }),
            });
        } catch (e) {
          toast(t("knowledge.removeFailedMsg", { message: e.message }), true);
          return;
        }
        if (rr.ok) {
          toast(t(d.path.startsWith("upload:") ? "knowledge.removed" : "knowledge.removedStaysOut"));
          kbInfoModal(name);
          refreshKnowledgePage();
        }
        else toast((await rr.json().catch(() => ({}))).detail
                   || t("knowledge.removeFailedMsg", { message: rr.statusText || rr.status }), true);
      }));
    }
    if (!data.docs.length) {
      body.appendChild(emptyState("file", t("knowledge.info.empty.title"),
        mayAdd(data) && t("knowledge.info.empty.hint")));
    }
  });
}

export function kbSearchModal(name) {
  openModal(t("knowledge.search.title", { name }), (body) => {
    const row = el("div", "row");
    const input = document.createElement("input");
    input.type = "text";
    input.className = "kb-search-input";
    input.placeholder = t("knowledge.search.placeholder");
    input.style.flex = "1";
    const go = el("button", "btn-primary", t("knowledge.search.button"));
    row.appendChild(input);
    row.appendChild(go);
    body.appendChild(row);
    const results = el("div");
    body.appendChild(results);
    const run = async () => {
      const q = input.value.trim();
      if (!q) return;
      results.replaceChildren(el("div", "sub", t("knowledge.search.searching")));
      try {
        const r = await fetch(
          `/api/rag/collections/${encodeURIComponent(name)}/query`, {
            method: "POST", headers: authHeaders(),
            body: JSON.stringify({ query: q, k: 5 }),
          });
        const data = await r.json();
        if (!r.ok) throw new Error(data.detail || r.statusText);
        results.replaceChildren();
        if (!data.hits.length) {
          results.appendChild(emptyState("search", t("knowledge.search.empty.title"),
            t("knowledge.search.empty.hint")));
          return;
        }
        for (const h of data.hits) {
          const entry = el("div", "log-entry");
          // A reranked hit shows its rerank score first, then the search score.
          const score = typeof h.rerank_score === "number"
            ? t("knowledge.search.rerankScore", { rerank: h.rerank_score, score: h.score })
            : `${h.score}`;
          entry.appendChild(el("span", "t",
            `${score}  ${h.source.split(/[\\/]/).pop()}:${h.pos}`));
          entry.appendChild(document.createTextNode(h.text.slice(0, 400)));
          results.appendChild(entry);
        }
      } catch (e) {
        results.replaceChildren(el("div", "sub", t("knowledge.failedPrefix", { message: e.message })));
      }
    };
    go.onclick = run;
    input.onkeydown = (e) => { if (e.key === "Enter") run(); };
    input.focus();
  });
}

$("gui-clear-convs").onclick = () => {
  const where = chat.privacy
    ? t("knowledge.clearConvs.scope.browserOnly") : t("knowledge.clearConvs.scope.persisted");
  confirmDanger(t("knowledge.clearConvs.confirm.title", { where }),
    t("knowledge.clearConvs.confirm.body"), t("knowledge.deleteConfirm.confirm"), async () => {
      if (!chat.privacy) {
        // Clear the server store as well as this browser's copy. On a failure the
        // page stays, listing what is still stored and any chat started meanwhile
        // that was not deleted, and says so.
        const before = new Set(chat.conversations.map((c) => c.id));
        const out = await deleteAllServerConversations();
        if (out.listFailed || out.failed.length) {
          const deleted = new Set(out.deleted);
          const failed = new Set(out.failed);
          retainConversations((c) => !deleted.has(c.id) &&
            (out.listFailed || failed.has(c.id) || !before.has(c.id)));
          toast(out.listFailed ? t("knowledge.clearConvs.listFailed")
                               : tn("knowledge.clearConvs.failed", out.failed.length), true);
          return;
        }
      }
      localStorage.removeItem("localm.conversations");
      reloadApp();
    });
};

// The collections table and embedding panel are painted from fetched data, so
// both are re-fetched and redrawn when the interface language changes.
onLanguageReload(() => {
  if (pluginReadable("rag")) refreshKnowledgePage();
  paintLeftOutLine(...leftOutShown);
});
