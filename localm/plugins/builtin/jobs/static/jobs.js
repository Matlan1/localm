// SPDX-License-Identifier: AGPL-3.0-or-later
// Jobs plugin client entry (ES module).
//
// loadClientPlugins() in the GUI (localm/plugins/gui/static/app.js) imports this
// module for the active jobs plugin and calls register(ctx) with
//   ctx = { registerTTS, toast, authHeaders, voicesChanged, fitTable,
//           modelOptionText, warnOnModelPick }.
// We use ctx.toast(msg, isError) for notifications and ctx.authHeaders() (bearer
// + content-type) on every fetch.
//
// The GUI's view sections live inside <main id="main">. The kernel sections are
// hardcoded in index.html; a plugin tab's section is NOT created for us, so this
// module builds its own #view-jobs section into #main (idempotently) and chains
// window.onViewShown so the list refreshes whenever the Jobs tab is shown.
//
// SECURITY: every server/job-originating string reaches the DOM only via
// textContent (or value), never innerHTML. Mirrors app.js's XSS rule.

const API = "/api/jobs";
// Milliseconds between two reads of the list while the page is in view: while a
// run is shown, and otherwise (a scheduled run may start at any time).
const RUNNING_POLL_MS = 3000;
const IDLE_POLL_MS = 10000;

// --- texts -------------------------------------------------------------------
// The GUI's translation of key (app/i18n.js, on window through app/main.js).
function tr(key, params) {
  return window.t(key, params);
}
// The interface language.
function language() {
  return typeof window.currentLanguage === "function" ? window.currentLanguage() : "en";
}
// Writes key's translation into node and marks it, so a language switch repaints it.
function i18n(node, key) {
  node.dataset.i18n = key;
  node.textContent = tr(key);
  return node;
}
function i18nPlaceholder(node, key) {
  node.dataset.i18nPlaceholder = key;
  node.placeholder = tr(key);
}
// The three-letter or short name of a weekday, 0 = Sunday.
function weekdayName(day) {
  return new Intl.DateTimeFormat(language(), { weekday: "short", timeZone: "UTC" })
    .format(new Date(Date.UTC(2023, 0, 1 + day)));
}

// --- tiny DOM helpers (self-contained; app.js's `el` is not in this module's
//     scope, and we want this testable in a bare jsdom document) ---
function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined && text !== null) n.textContent = String(text);
  return n;
}
function clear(node) {
  node.replaceChildren();
}

// A colored run-status pill (.job-state st-<status>). Unknown statuses fall back to
// the neutral base pill. Real backend statuses are ok / error / skipped / stopped / tests fail;
// running is a transient UI state, pending / paused round out the vocabulary.
const JOB_STATUS_CLASS = {
  ok: "st-ok", done: "st-done", error: "st-error", failed: "st-failed",
  skipped: "st-skipped", stopped: "st-stopped", running: "st-running", pending: "st-pending",
  paused: "st-paused", "tests fail": "st-failed",
};
// The statuses the server reports, by the key that names each.
const JOB_STATUS_TEXT = {
  ok: "jobs.statusOk", error: "jobs.statusError", skipped: "jobs.statusSkipped",
  stopped: "jobs.stoppedStatus", "tests fail": "jobs.statusTestsFail",
};
function statusText(status) {
  const key = String(status || "").toLowerCase();
  return JOB_STATUS_TEXT[key] ? tr(JOB_STATUS_TEXT[key]) : status;
}
function statusPill(status) {
  const cls = JOB_STATUS_CLASS[String(status || "").toLowerCase()];
  return el("span", "job-state" + (cls ? " " + cls : ""), statusText(status));
}

// A designed empty state, reusing the GUI's shared window.emptyState (icon + text +
// hint) when present. The isolated jsdom unit test imports this module without the
// GUI shell, so window.emptyState is absent there; fall back to a text-only
// .empty-state so both paths render something intentional rather than a bare line.
function emptyStateEl(iconName, text, hint) {
  if (typeof window !== "undefined" && typeof window.emptyState === "function") {
    return window.emptyState(iconName, text, hint);
  }
  const box = el("div", "empty-state");
  box.appendChild(el("div", "empty-state-text", text));
  if (hint) box.appendChild(el("div", "empty-state-hint", hint));
  return box;
}

// A .card-head (category-hued icon + heading), matching every other GUI card
// (docs/gui-design.md rule 4). Reuses the shared window.iconEl when present; the
// isolated jsdom unit test loads this module without the GUI shell (no
// window.iconEl), same blind spot as emptyStateEl above, so the heading still
// renders on its own without an icon there.
function cardHead(iconName, cat, tag, key) {
  const head = el("div", "card-head");
  if (typeof window !== "undefined" && typeof window.iconEl === "function") {
    head.appendChild(window.iconEl(iconName, "ic cat-ic " + cat));
  }
  const txt = el("div", "card-head-text");
  txt.appendChild(i18n(el(tag), key));
  head.appendChild(txt);
  return head;
}

// --- GUI shell helpers ------------------------------------------------------
// app/main.js defines window.<name> as a live getter for every export of the GUI
// modules, so a client plugin reaches iconEl (app/icons.js) and confirmDanger
// (app/helpers.js) through window rather than importing across the GUI's own file
// layout - helpers.js wires the shared modal at import time and would throw in a
// document that has none. Each bridge below degrades the same way emptyStateEl
// does: the isolated jsdom unit test loads this module with no GUI shell, and the
// fallback keeps the affordance real there instead of silently dropping it.

// A row's leading content-type icon. Without the shell there is no SVG to draw, so
// the placeholder keeps the .name-cell layout identical and the name still renders.
function iconElFor(name, cls) {
  if (typeof window !== "undefined" && typeof window.iconEl === "function") {
    return window.iconEl(name, cls);
  }
  return el("span", cls);
}

// Confirm a destructive action with the app's own themed modal. Without the
// shell, a minimal in-page dialog asks instead; the action runs only on its
// confirm button.
function confirmDangerous(title, message, confirmLabel, onConfirm) {
  if (typeof window !== "undefined" && typeof window.confirmDanger === "function") {
    window.confirmDanger(title, message, confirmLabel, onConfirm);
    return;
  }
  const box = el("div", "jobs-confirm");
  box.setAttribute("role", "dialog");
  box.appendChild(el("p", null, `${title} ${message}`));
  const cancel = el("button", "secondary", tr("common.modal.cancel"));
  cancel.type = "button";
  cancel.onclick = () => box.remove();
  const ok = el("button", "danger", confirmLabel);
  ok.type = "button";
  ok.onclick = () => { box.remove(); onConfirm(); };
  box.append(cancel, ok);
  document.body.appendChild(box);
}

// --- schedule / time formatting -------------------------------------------
// The cell with the times of a job, in the words of the coder's card.
function scheduleCell(job) {
  const cell = el("td", "shrink-cell when-cell", window.scheduleText(job.when));
  if (job.schedule_kind === "cron") cell.title = tr("jobs.cron", { expression: job.schedule });
  return cell;
}
function fmtDuration(seconds) {
  const s = Math.max(0, Math.round(Number(seconds) || 0));
  if (s < 60) return `${s} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min`;
  return `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min`;
}
function fmtTime(epoch) {
  if (!epoch) return tr("jobs.never");
  try {
    // English keeps the browser's own date format.
    return new Date(epoch * 1000).toLocaleString(language() === "en" ? undefined : language());
  } catch {
    return String(epoch);
  }
}

export function register(ctx) {
  ctx = ctx || {};
  const toast = typeof ctx.toast === "function" ? ctx.toast : () => {};
  const authHeaders =
    typeof ctx.authHeaders === "function" ? ctx.authHeaders : () => ({});
  const fitTable = typeof ctx.fitTable === "function" ? ctx.fitTable : () => {};
  const modelOptionText =
    typeof ctx.modelOptionText === "function" ? ctx.modelOptionText : (m, tail) => m.name + (tail || "");
  const warnOnModelPick =
    typeof ctx.warnOnModelPick === "function" ? ctx.warnOnModelPick : () => {};

  // Build (or find) the #view-jobs section inside the GUI views container.
  const main = document.getElementById("main") || document.body;
  let view = document.getElementById("view-jobs");
  if (!view) {
    view = el("section", "view");
    view.id = "view-jobs";
    main.appendChild(view);
  }

  const page = el("div", "page");
  view.replaceChildren(page);
  page.appendChild(i18n(el("h2"), "plugins.label.jobs"));
  page.appendChild(i18n(el("div", "sub"), "jobs.intro"));
  const schedWarnEl = el("div", "key-warn");
  schedWarnEl.hidden = true;
  page.appendChild(schedWarnEl);

  // Add-job form card.
  // Draws the form's line about web search again.
  let paintWeb = null;
  page.appendChild(buildForm());
  // Jobs list card.
  const listCard = el("div", "card");
  listCard.appendChild(cardHead("clock", "cat-teal", "h3", "jobs.listTitle"));
  const listEl = el("div", "jobs-list");
  listCard.appendChild(listEl);
  page.appendChild(listCard);

  // Results panel (a simple inline panel, hidden until opened).
  const panel = el("div", "card jobs-results");
  panel.style.display = "none";
  page.appendChild(panel);

  // --- networking --------------------------------------------------------
  async function api(path, opts = {}) {
    const r = await fetch(API + path, { ...opts, headers: authHeaders() });
    let data = null;
    try {
      data = await r.json();
    } catch {
      data = null;
    }
    if (!r.ok) {
      const failed = (message) => Object.assign(new Error(message), { status: r.status });
      let msg = (data && (data.detail || data.error)) || `HTTP ${r.status}`;
      // FastAPI validation errors give detail as a list of {loc,msg,...}; join
      // them into something readable instead of falling back to "HTTP 422".
      if (Array.isArray(msg)) {
        msg = msg.map((d) => d && d.msg ? d.msg : "").filter(Boolean).join("; ")
              || `HTTP ${r.status}`;
      }
      throw failed(typeof msg === "string" ? msg : `HTTP ${r.status}`);
    }
    return data;
  }

  // The last list read; the ids whose stop was asked here and not yet seen to
  // end; the ids this page started with Run now and still waits for.
  let lastJobs = [];
  const stopAsked = new Set();
  const ownRuns = new Set();
  let pollTimer = null;
  let shownList = "";
  // Draws the list, or why it could not be read, again.
  let paintList = null;
  let schedulerWarning = "";
  // The job whose results the panel shows: {job, results (null while loading), error}.
  let shownResults = null;

  function paintWarning() {
    schedWarnEl.hidden = !schedulerWarning;
    schedWarnEl.textContent = schedulerWarning
      ? tr("jobs.schedulerStopped", { warning: schedulerWarning }) : "";
  }

  // Read the list again after a while, as long as the page is in view. A hidden
  // browser tab is not read; the timer keeps waiting for it to come back.
  function schedulePoll() {
    clearTimeout(pollTimer);
    if (!view.classList.contains("active")) return;
    const running = ownRuns.size > 0 || lastJobs.some((j) => j.running);
    pollTimer = setTimeout(() => {
      if (!view.classList.contains("active")) return;
      if (document.hidden) schedulePoll();
      else refresh();
    }, running ? RUNNING_POLL_MS : IDLE_POLL_MS);
  }

  async function refresh() {
    try {
      const data = await api("");
      lastJobs = (data && data.jobs) || [];
      for (const id of [...stopAsked]) {
        const job = lastJobs.find((j) => j.id === id);
        if (job && job.running) continue;
        // A run started here says it itself when its request returns.
        if (ownRuns.has(id)) continue;
        stopAsked.delete(id);
        if (job && job.last_status === "stopped") {
          toast(tr("jobs.stoppedToast", { name: job.name }));
        }
      }
      // An unchanged list is not rebuilt.
      const list = JSON.stringify(lastJobs);
      paintList = () => renderList(lastJobs);
      if (list !== shownList) {
        shownList = list;
        paintList();
      }
      schedulerWarning = (data && data.scheduler_warning) || "";
      paintWarning();
    } catch (e) {
      shownList = "";
      paintList = () => {
        clear(listEl);
        listEl.appendChild(emptyStateEl("warning", tr("jobs.loadFailed"), e.message));
      };
      paintList();
      schedulerWarning = "";
      paintWarning();
    }
    schedulePoll();
  }

  // The jobs list is a <table class="data-table">, the same primitive Models,
  // Knowledge and Plugins use, so it inherits that pattern's row hover, name-cell
  // icon layout and mobile card stacking instead of restating them (JOBS-DATA-TABLE).
  const JOB_COLUMNS = ["jobs.colName", "jobs.colState", "jobs.colSchedule", "jobs.colTask",
    "jobs.colLastRun", ""];

  function renderList(jobs) {
    clear(listEl);
    if (!jobs.length) {
      listEl.appendChild(emptyStateEl("clock", tr("jobs.emptyTitle"), tr("jobs.emptyHint")));
      return;
    }
    if (jobs.some((job) => window.otherClock?.(job))) listEl.appendChild(el("div", "sub", tr("jobs.clock")));
    const table = el("table", "data-table");
    const thead = el("thead");
    const hr = el("tr");
    for (const key of JOB_COLUMNS) hr.appendChild(el("th", "", key ? tr(key) : ""));
    thead.appendChild(hr);
    table.appendChild(thead);
    const tbody = el("tbody");
    for (const job of jobs) tbody.appendChild(renderJob(job));
    table.appendChild(tbody);
    listEl.appendChild(table);
    fitTable(listEl);
  }

  // A row action button. Inside a dense .data-table the compact `.data-table
  // button` styling wins, so the tier is spelled .primary / .secondary / .danger
  // rather than .btn-* (docs/gui-design.md rule 3). data-action / data-id state
  // the row's intent for tests and for anything reading the DOM.
  function rowBtn(action, job, cls, label) {
    const b = el("button", cls, label);
    b.dataset.action = action;
    b.dataset.id = job.id;
    return b;
  }

  function renderJob(job) {
    const row = el("tr");

    // Name cell: content-type icon then the name (gui-design.md rule 1). `clock`
    // is the jobs surface's own icon (plugin.toml), so a row leads with the same
    // mark as the tab it lives under.
    const nameTd = el("td", "name-cell");
    // The flex line lives on this inner span, never on the td: a display:flex td
    // stops being a table-cell, so its border-bottom draws under its own content
    // instead of at the row's foot and breaks the separator (style.css).
    const nameLine = el("span", "cell-line");
    nameTd.appendChild(nameLine);
    nameLine.appendChild(iconElFor("clock", "ic ic-job"));
    nameLine.appendChild(el("span", "name", job.name));
    row.appendChild(nameTd);

    // Whether the schedule is armed, then the last run's outcome as a colored
    // pill (green ok / red error / amber skipped) - two independent facts, so
    // two pills rather than one merged word.
    const stateTd = el("td");
    const waits = !job.enabled && job.waiting;
    stateTd.appendChild(el("span", "job-state " + (job.enabled ? "on" : waits ? "st-pending" : "off"),
      tr(job.enabled ? "jobs.enabled" : waits ? "jobs.waiting" : "jobs.disabled")));
    if (job.running) {
      stateTd.appendChild(el("span", "job-state st-running",
        tr("jobs.running", { time: fmtDuration(job.running.seconds) })));
    } else if (job.last_status) {
      stateTd.appendChild(statusPill(job.last_status));
    }
    row.appendChild(stateTd);

    row.appendChild(scheduleCell(job));

    // Which collection a rag job re-syncs is the one thing that distinguishes
    // two otherwise identical rows, so show it rather than making the user open
    // the job to find out.
    const taskTd = el("td", "grow-cell", job.task_kind);
    if (job.task_kind === "rag" && job.collection) {
      taskTd.appendChild(el("div", "sub", tr("jobs.collectionLine", { name: job.collection })));
    }
    if (job.by_coder) taskTd.appendChild(el("div", "sub", tr("jobs.byCoder", { folder: job.cwd })));
    if ((job.prompt || "").trim()) {
      const task = el("div", "sched-task", job.prompt.trim().split(/\s+/).join(" "));
      task.title = job.prompt;
      taskTd.appendChild(task);
    }
    if (job.may) taskTd.appendChild(el("div", "sub", window.jobRightsText(job.may)));
    if (job.allow_web) taskTd.appendChild(el("div", "sub", tr("jobs.mayUseWeb")));
    row.appendChild(taskTd);

    row.appendChild(el("td", "mono shrink-cell", fmtTime(job.last_run)));

    const actionsTd = el("td", "actions-cell");
    let run;
    if (job.running) {
      const stopping = job.running.stopping || stopAsked.has(job.id);
      run = rowBtn("stop", job, "danger", tr(stopping ? "jobs.stopping" : "jobs.stop"));
      run.title = tr("jobs.stopTitle");
      run.disabled = stopping;
      run.onclick = (e) => stopRun(job, e.currentTarget);
    } else {
      run = rowBtn("run", job, "primary", tr("jobs.runNow"));
      run.onclick = (e) => runNow(job, e.currentTarget);
    }
    const toggle = rowBtn("toggle", job, "secondary", tr(job.enabled ? "jobs.disable" : "jobs.enable"));
    toggle.onclick = () => setEnabled(job, !job.enabled);
    const results = rowBtn("results", job, "secondary", tr("jobs.results"));
    results.onclick = () => showResults(job);
    const del = rowBtn("delete", job, "danger", tr("jobs.delete"));
    del.onclick = () => remove(job);
    for (const b of [run, toggle, results, del]) actionsTd.appendChild(b);
    row.appendChild(actionsTd);

    return row;
  }

  async function runNow(job, btn) {
    // A cold "Run now" can take 10-60s while the server loads the model. Disable
    // the button and show progress so it never looks hung (which invites a
    // second click -> a 409 "already in progress" that reads as a failure).
    const prev = btn ? btn.textContent : "";
    if (btn) { btn.disabled = true; btn.textContent = tr("jobs.runningButton"); }
    ownRuns.add(job.id);
    // Shortly after, the list shows the run with its Stop button.
    const shown = setTimeout(refresh, 500);
    try {
      const res = await api(`/${encodeURIComponent(job.id)}/run`, { method: "POST" });
      if (res && res.status === "stopped") {
        stopAsked.delete(job.id);
        toast(tr("jobs.stoppedToast", { name: job.name }));
      } else if (res && res.status === "error") {
        toast(tr("jobs.jobFailed", { name: job.name, error: res.error || tr("jobs.statusError") }), true);
      } else if (res && res.status === "tests fail") {
        toast(tr("jobs.testsFail", { name: job.name }), true);
      } else {
        toast(tr("jobs.ran", { name: job.name, status: statusText((res && res.status) || "ok") }));
      }
    } catch (e) {
      const busy = e.status === 409 && lastJobs.find((j) => j.running);
      toast(busy ? tr("jobs.busy", { name: busy.name })
        : tr("jobs.runFailed", { error: e.message }), true);
    } finally {
      clearTimeout(shown);
      ownRuns.delete(job.id);
      if (btn) { btn.disabled = false; btn.textContent = prev; }
      refresh();
    }
  }

  // Run a chat job again for its web search; with how.offer the person first
  // chooses who gets the search words.
  async function searchAgain(job, how) {
    if (how.offer && !await askForServices(job.name, true)) return;
    panel.style.display = "none";
    await runNow(job);
  }

  // Ask who gets the search words of the job called name when no choice was made
  // yet, or, with again, when it is Wikipedia alone. False when the question was
  // closed without an answer.
  async function askForServices(name, again = false) {
    if (!window.askWebServices) return true;
    const info = await window.webServices();
    if (!info || info.net_off || info.own_server || !info.can_change) return true;
    if (info.chosen && !(again && !info.services.length)) return true;
    return await window.askWebServices([{ name: "web_search", target: name, job: true }], info) !== "deny";
  }

  // Ask the server to end the run. It says "stopped" only once the list no
  // longer shows the run.
  async function stopRun(job, btn) {
    if (btn) { btn.disabled = true; btn.textContent = tr("jobs.stopping"); }
    stopAsked.add(job.id);
    shownList = "";
    try {
      await api(`/${encodeURIComponent(job.id)}/stop`, { method: "POST" });
    } catch (e) {
      stopAsked.delete(job.id);
      toast(e.message, true);
    }
    refresh();
  }

  async function setEnabled(job, enabled) {
    try {
      await api(`/${encodeURIComponent(job.id)}`, {
        method: "PUT",
        body: JSON.stringify({ enabled }),
      });
      toast(tr(enabled ? "jobs.enabledToast" : "jobs.disabledToast", { name: job.name }));
    } catch (e) {
      toast(tr("jobs.updateFailed", { error: e.message }), true);
    }
    refresh();
  }

  // Deleting is confirmed in the in-page dialog, like every other destructive
  // action in the GUI.
  function remove(job) {
    confirmDangerous(tr("jobs.deleteTitle", { name: job.name }), tr("jobs.deleteBody"),
      tr("jobs.delete"), async () => {
        try {
          await api(`/${encodeURIComponent(job.id)}`, { method: "DELETE" });
          toast(tr("jobs.deleted", { name: job.name }));
        } catch (e) {
          toast(tr("jobs.deleteFailed", { error: e.message }), true);
        }
        refresh();
      });
  }

  async function showResults(job) {
    const state = { job, results: null, error: null };
    shownResults = state;
    panel.style.display = "block";
    paintResults();
    try {
      const data = await api(`/${encodeURIComponent(job.id)}/results`);
      state.results = (data && data.results) || [];
    } catch (e) {
      state.error = e.message;
    }
    if (shownResults === state) paintResults();
  }

  function paintResults() {
    const { job, results, error } = shownResults;
    clear(panel);
    const header = el("div", "row");
    header.appendChild(el("h3", null, tr("jobs.resultsTitle", { name: job.name })));
    const close = el("button", "btn-secondary", tr("jobs.close"));
    close.onclick = () => { panel.style.display = "none"; };
    header.appendChild(close);
    panel.appendChild(header);

    const body = el("div", "jobs-results-body");
    panel.appendChild(body);
    if (error !== null) {
      body.appendChild(emptyStateEl("warning", tr("jobs.resultsFailed"), error));
      return;
    }
    if (results === null) {
      body.appendChild(el("div", "sub", tr("jobs.loading")));
      return;
    }
    if (!results.length) {
      body.appendChild(emptyStateEl("clock", tr("jobs.noRunsTitle"), tr("jobs.noRunsHint")));
      return;
    }
    for (const [at, r] of results.entries()) {
      const item = el("div", "job-result");
      const line = el("div", "job-meta sub");
      line.appendChild(el("span", null, fmtTime(r.finished || r.started)));
      line.appendChild(statusPill(r.status || "?"));
      item.appendChild(line);
      if (r.status === "stopped") {
        item.appendChild(el("div", "job-meta sub",
          tr("jobs.stoppedResult", { time: fmtDuration(r.finished - r.started) })));
      }
      const pre = el("pre", "job-log");
      pre.textContent = r.status === "error"
        ? (window.pageText(r.error) || tr("jobs.noDetail"))
        : ((job.task_kind === "rag" ? window.pageText(r.output)
          : r.output?.replace(/(\[turn limit: )([^\]\n]*)/, (_all, mark, said) => mark + window.pageText(said))) || tr("jobs.noOutput"));
      item.appendChild(pre);
      // Who answered the run's web searches; the newest run has the buttons for
      // the first search that needs them.
      const notices = (window.appendSearchOffer && r.web_notices) || [];
      const help = at === 0 ? notices.find((n) => window.searchTrouble(n)) : null;
      for (const notice of notices) {
        const search = { tool: "search", status: notice.answered ? "done" : "failed", notice };
        if (notice === help) {
          window.appendSearchOffer(item, search, (how) => searchAgain(job, how));
        } else {
          item.appendChild(el("div", "search-offer", window.webSearchLines(search).join(" ")));
        }
      }
      if (r.answered_by) {
        item.appendChild(el("div", "job-meta sub", tr("jobs.answeredBy", { model: r.answered_by })));
      }
      if (r.no_web) item.appendChild(el("div", "job-meta sub", tr("jobs.noWebRight")));
      if (["quiet", "again", "ended"].includes(r.repeated)) {
        item.appendChild(el("div", "job-meta sub", tr(`jobs.repeated.${r.repeated}`)));
      }
      if (r.routing) item.appendChild(el("div", "job-meta sub job-routing", r.routing));
      body.appendChild(item);
    }
  }

  // --- add-job form ------------------------------------------------------
  function buildForm() {
    const card = el("div", "card");
    card.appendChild(cardHead("plus", "cat-teal", "h3", "jobs.addTitle"));

    const name = inputRow("jobs.colName", "text", "jobs-name");
    i18nPlaceholder(name.querySelector("input"), "jobs.namePlaceholder");
    const taskKind = selectRow("jobs.colTask", "jobs-task", [
      ["chat", "jobs.taskChat"],
      ["coder", "jobs.taskCoder"],
      ["rag", "jobs.taskRag"],
    ]);
    const prompt = el("div", "");
    prompt.appendChild(i18n(el("label"), "jobs.promptLabel"));
    const promptTa = el("textarea");
    promptTa.id = "jobs-prompt";
    promptTa.rows = 3;
    i18nPlaceholder(promptTa, "jobs.promptPlaceholder");
    prompt.appendChild(promptTa);

    // Human-friendly schedule picker
    const schedContainer = el("div", "jobs-sched-container");
    const schedKind = selectRow("jobs.colSchedule", "jobs-sched-preset", [
      ["hours", "jobs.presetHours"],
      ["day", "jobs.presetDay"],
      ["week", "jobs.presetWeek"],
      ["interval", "jobs.presetInterval"],
      ["cron", "jobs.presetCron"],
    ]);
    const schedDetails = el("div", "jobs-sched-details");
    const schedHint = el("div", "sub");
    
    function updateSchedDetails() {
      clear(schedDetails);
      const val = schedKind.querySelector("select").value;
      i18n(schedHint, val === "hours" || val === "interval" ? "jobs.hintSoon" : "jobs.hintClock");
      // A label beside an input, with the spaces that separate the two.
      const word = (key, before, after) => {
        const span = i18n(el("span"), key);
        span.textContent = before + span.textContent + after;
        return span;
      };
      if (val === "hours") {
        const wrap = el("div", "");
        wrap.appendChild(word("jobs.every", "", " "));
        const inp = document.createElement("input");
        inp.type = "number"; inp.min = "1"; inp.value = "6"; inp.id = "jobs-sched-hours";
        inp.style.width = "4em";
        wrap.appendChild(inp);
        wrap.appendChild(word("jobs.hours", " ", ""));
        schedDetails.appendChild(wrap);
      } else if (val === "day") {
        const wrap = el("div", "");
        wrap.appendChild(word("jobs.atTime", "", " "));
        const inp = document.createElement("input");
        inp.type = "time"; inp.value = "08:00"; inp.id = "jobs-sched-time";
        wrap.appendChild(inp);
        schedDetails.appendChild(wrap);
      } else if (val === "week") {
        const wrap = el("div", "");
        wrap.appendChild(word("jobs.on", "", " "));
        const daySel = document.createElement("select");
        daySel.id = "jobs-sched-day";
        for (let i = 0; i < 7; i++) {
          const opt = document.createElement("option");
          opt.value = i;
          opt.textContent = weekdayName(i);
          if (i === 1) opt.selected = true;
          daySel.appendChild(opt);
        }
        wrap.appendChild(daySel);
        wrap.appendChild(word("jobs.atTimeInline", " ", " "));
        const inp = document.createElement("input");
        inp.type = "time"; inp.value = "08:00"; inp.id = "jobs-sched-time";
        wrap.appendChild(inp);
        schedDetails.appendChild(wrap);
      } else if (val === "interval") {
        schedDetails.appendChild(inputRow("jobs.secondsLabel", "text", "jobs-sched-interval", "3600"));
      } else if (val === "cron") {
        schedDetails.appendChild(inputRow("jobs.cronLabel", "text", "jobs-sched-cron", "0 8 * * *"));
        schedDetails.appendChild(i18n(el("div", "sub"), "jobs.cronHint"));
      }
    }
    schedKind.querySelector("select").onchange = updateSchedDetails;
    updateSchedDetails();
    schedContainer.appendChild(schedKind);
    schedContainer.appendChild(schedDetails);
    schedContainer.appendChild(schedHint);

    // Model is a dropdown of installed models (blank = active/default). It is
    // populated asynchronously from /api/models so the form renders immediately.
    const model = selectRow("jobs.modelLabel", "jobs-model", [
      ["", "jobs.modelDefault"],
    ]);
    populateModels(model.querySelector("select"));
    const cwd = inputRow("jobs.cwdLabel", "text", "jobs-cwd");
    i18nPlaceholder(cwd.querySelector("input"), "jobs.cwdPlaceholder");
    const scope = inputRow("jobs.scopeLabel", "text", "jobs-scope");
    i18nPlaceholder(scope.querySelector("input"), "jobs.scopePlaceholder");
    const collection = inputRow("jobs.collectionLabel", "text", "jobs-collection");
    i18nPlaceholder(collection.querySelector("input"), "jobs.collectionPlaceholder");

    // Where the searches of a chat job go, with the button that opens the list.
    const web = el("div", "search-offer");
    web.id = "jobs-web";
    paintWeb = async () => {
      const info = window.webServices ? await window.webServices() : null;
      clear(web);
      if (!info || info.net_off || taskKind.querySelector("select").value !== "chat") return;
      web.appendChild(el("span", null, tr("chat.tool.search") + ": " + (info.own_server
        ? tr("web.services.ownOnly")
        : window.webAskServicesLine(info) || tr("web.services.wikipediaOnly"))));
      if (!info.can_change) return;
      const choose = el("button", "btn-secondary", tr("web.services.choose"));
      choose.type = "button";
      choose.onclick = () => window.openServicesWindow({ saved: paintWeb });
      web.appendChild(choose);
    };
    taskKind.querySelector("select").onchange = paintWeb;
    paintWeb();

    const actions = el("div", "actions");
    const add = i18n(el("button", "btn-primary"), "jobs.addTitle");
    add.id = "jobs-add";
    actions.appendChild(add);

    [name, taskKind, prompt, schedContainer, model, cwd, scope, collection,
      web, actions].forEach((n) => card.appendChild(n));

    add.onclick = async () => {
      const preset = schedKind.querySelector("select").value;
      let kind = "interval";
      let schedule = "";
      if (preset === "hours") {
        const h = parseInt(document.getElementById("jobs-sched-hours").value, 10);
        if (Number.isNaN(h) || h < 1) { toast(tr("jobs.hoursInvalid"), true); return; }
        schedule = h * 3600;
      } else if (preset === "day") {
        kind = "cron";
        const t = document.getElementById("jobs-sched-time").value || "08:00";
        const [hh, mm] = t.split(":");
        schedule = `${parseInt(mm, 10)} ${parseInt(hh, 10)} * * *`;
      } else if (preset === "week") {
        kind = "cron";
        const d = document.getElementById("jobs-sched-day").value;
        const t = document.getElementById("jobs-sched-time").value || "08:00";
        const [hh, mm] = t.split(":");
        schedule = `${parseInt(mm, 10)} ${parseInt(hh, 10)} * * ${d}`;
      } else if (preset === "interval") {
        kind = "interval";
        let raw = document.getElementById("jobs-sched-interval").value.trim();
        if (!/^\d+$/.test(raw)) raw = "";
        schedule = parseInt(raw, 10);
        if (Number.isNaN(schedule) || schedule < 1) {
          toast(tr("jobs.intervalInvalid"), true);
          return;
        }
      } else if (preset === "cron") {
        kind = "cron";
        schedule = document.getElementById("jobs-sched-cron").value.trim();
        if (!schedule) {
          toast(tr("jobs.cronMissing"), true);
          return;
        }
      }
      const payload = {
        name: name.querySelector("input").value.trim(),
        task_kind: taskKind.querySelector("select").value,
        prompt: promptTa.value,
        schedule_kind: kind,
        schedule,
        model: model.querySelector("select").value.trim() || null,
        cwd: cwd.querySelector("input").value.trim() || null,
        scope: scope.querySelector("input").value.trim() || null,
        collection: collection.querySelector("input").value.trim() || null,
      };
      if (!payload.name) { toast(tr("jobs.nameRequired"), true); return; }
      // A rag job re-syncs a named collection against the folders it was indexed
      // from, so it is fully specified without a prompt (same as the backend's
      // memory kind). Every other kind still needs one.
      if (payload.task_kind === "rag") {
        if (!payload.collection) {
          toast(tr("jobs.ragNeedsCollection"), true);
          return;
        }
      } else if (!String(payload.prompt).trim()) {
        toast(tr("jobs.promptRequired"), true); return;
      }
      if (payload.task_kind === "chat" && !await askForServices(payload.name)) return;
      paintWeb();
      try {
        await api("", { method: "POST", body: JSON.stringify(payload) });
        toast(tr("jobs.added", { name: payload.name }));
        // Reset the text fields so the form is ready for the next job.
        name.querySelector("input").value = "";
        promptTa.value = "";
        collection.querySelector("input").value = "";
        refresh();
      } catch (e) {
        toast(tr("jobs.addFailed", { error: e.message }), true);
      }
    };

    return card;
  }

  // Fill a <select> with the installed models (from /api/models). Best-effort:
  // on any failure the field keeps just its "active / default" option and stays
  // usable. Uses raw fetch (not api(), which is namespaced to /api/jobs).
  async function populateModels(sel) {
    try {
      const r = await fetch("/api/models?type=llm", { headers: authHeaders() });
      if (!r.ok) return;
      const data = await r.json();
      for (const m of (data && data.models) || []) {
        const name = m && m.name;
        if (!name) continue;
        const opt = document.createElement("option");
        opt.value = name;
        opt.model = m;
        opt.textContent = modelText(m);
        sel.appendChild(opt);
      }
      sel.onchange = () => warnOnModelPick(sel.value, (data.models || []).find((m) => m.name === sel.value) || null, sel);
    } catch {
      /* leave just the default option */
    }
  }

  function modelText(m) {
    return modelOptionText(m, m.active ? " " + tr("jobs.modelActive") : "");
  }

  function inputRow(labelKey, type, id, placeholder) {
    const wrap = el("div", "");
    wrap.appendChild(i18n(el("label"), labelKey));
    const inp = document.createElement("input");
    inp.type = type;
    inp.id = id;
    if (placeholder) inp.placeholder = placeholder;
    wrap.appendChild(inp);
    return wrap;
  }
  function selectRow(labelKey, id, options) {
    const wrap = el("div", "");
    wrap.appendChild(i18n(el("label"), labelKey));
    const sel = document.createElement("select");
    sel.id = id;
    for (const [value, key] of options) {
      const opt = i18n(document.createElement("option"), key);
      opt.value = value;
      sel.appendChild(opt);
    }
    wrap.appendChild(sel);
    return wrap;
  }

  // A language switch: the texts marked data-i18n repaint themselves; the rest is
  // written again here. The form keeps what was typed into it.
  function repaint() {
    shownList = "";
    if (paintList) paintList();
    paintWarning();
    if (shownResults) paintResults();
    if (paintWeb) paintWeb();
    for (const opt of view.querySelectorAll("#jobs-sched-day option")) {
      opt.textContent = weekdayName(Number(opt.value));
    }
    for (const opt of view.querySelectorAll("#jobs-model option")) {
      if (opt.model) opt.textContent = modelText(opt.model);
    }
  }
  if (view.jobsRepaint) document.removeEventListener("localm:language", view.jobsRepaint);
  view.jobsRepaint = repaint;
  document.addEventListener("localm:language", repaint);

  // Refresh whenever the Jobs tab is shown. Chain, do not clobber, the existing
  // window.onViewShown (pages.js installs its own; other plugins may too).
  const prev = window.onViewShown;
  window.onViewShown = (name) => {
    if (prev) prev(name);
    if (name === "jobs") { refresh(); if (paintWeb) paintWeb(); }
  };

  // If the Jobs tab is already the active view at load (e.g. restored), populate
  // it now. Otherwise the first showView("jobs") triggers the refresh above.
  if (view.classList.contains("active")) refresh();
}
