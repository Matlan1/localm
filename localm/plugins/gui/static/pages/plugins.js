// SPDX-License-Identifier: AGPL-3.0-or-later
/* localm GUI - Plugins page. */
"use strict";

// --- ES module imports ---
import { $, authHeaders, confirmDanger, confirmDangerAsync, el, readSSE, toast, whileBusy } from "../app/helpers.js";
import { onLanguageReload, pluginLabel, t, tn, tOr } from "../app/i18n.js";
import { emptyState, iconEl } from "../app/icons.js";
import { fitTable } from "../app/table-fit.js";
import { caps, refreshPluginCommands } from "../app/settings-perf.js";
import { mayDo, pageText } from "../app/remedies.js";

/* ================================================================ */
/*  Plugins page                                                     */
/* ================================================================ */

/* First-party catalog plugins, driven by the engine (/api/plugins). Each row
   shows install/enable/disable/uninstall depending on its state; chat is the
   protected #0 and has no actions. After any change the catalog table and the
   slash-command hint cache re-derive from one fetch. */
// Each render call supersedes the previous one; the staggered populate below
// checks the token and stops a stale render. The per-row delay is a module var.
export let _catalogRenderToken = 0;
export let _catalogStaggerMs = 24;
// Mirrors the auto_install_plugin_deps setting from the last /api/plugins fetch.
export let _autoInstallDeps = true;

/** The name a plugin is shown by: its label, followed by its plugin name
 *  (the one the CLI and the docs use) when the two differ, e.g. "Knowledge (rag)". */
export function pluginTitle(p) {
  const label = (p && pluginLabel(p)) || "";
  const name = (p && p.name) || "";
  if (!label) return name;
  return label.toLowerCase() === name.toLowerCase() ? label : `${label} (${name})`;
}

/** True when a plugin is installed and enabled but did not load. */
export function pluginFailed(p) {
  return !!(p && p.installed && p.enabled && p.error && !p.loaded);
}

/** A "sub" line reporting a plugin load error, prefixed with the warning icon. */
function pluginErrorLine(name, err) {
  const line = el("div", "sub");
  line.appendChild(iconEl("warning", "btn-ic"));
  line.appendChild(document.createTextNode(`${name}: ${err}`));
  return line;
}

/** A plugin's description in the interface language: a first-party plugin's from
 *  the catalog, any other plugin's own text. */
function pluginDescription(p) {
  return p.builtin ? tOr(`plugins.desc.${p.name}`, p.description) : p.description;
}

export function _catalogRow(p) {
  const tr = el("tr");
  const nameTd = el("td", "name-cell shrink-cell");
  // The icon/name/badge flex line goes on this inner span, never on the td.
  const nameLine = el("span", "cell-line");
  nameTd.appendChild(nameLine);
  nameLine.appendChild(iconEl("plugins", "ic ic-plugin"));
  nameLine.appendChild(el("span", "name", pluginTitle(p)));
  tr.appendChild(nameTd);
  const failed = pluginFailed(p);
  const status = failed ? t("plugins.pill.failed")
    : p.protected ? t("plugins.pill.protected")
    : p.active ? t("plugins.pill.active")
    : p.installed ? t("plugins.pill.installedOff")
    : t("plugins.pill.available");
  // State renders as a .job-state pill: failed -> st-failed, protected -> on,
  // active -> st-ok, installed-but-off -> st-pending, available -> the base pill.
  const statusCls = failed ? "st-failed" : p.protected ? "on" : p.active ? "st-ok"
    : p.installed ? "st-pending" : "";
  const statusTd = el("td", "shrink-cell");
  statusTd.appendChild(el("span", ("job-state " + statusCls).trim(), status));
  tr.appendChild(statusTd);
  const descTd = el("td", "grow-cell", pluginDescription(p));
  // Warn when a plugin needs other plugins that are not installed.
  const missing = Array.isArray(p.missing_requires) ? p.missing_requires : [];
  if (missing.length) {
    descTd.appendChild(el("div", "sub plugin-missing-req",
      t("plugins.missingRequires",
        { requires: (p.requires || []).join(", "), missing: missing.join(", ") })));
  }
  // Warn when an installed plugin is missing its pip extras (Python packages).
  const missingDeps = Array.isArray(p.missing_deps) ? p.missing_deps : [];
  if (p.installed && missingDeps.length) {
    descTd.appendChild(el("div", "sub plugin-missing-dep",
      t("plugins.missingDeps", { missing: missingDeps.join(", ") })));
  }
  // The server's reason this first-party plugin cannot run on this machine.
  if (p.not_runnable_reason) {
    descTd.appendChild(el("div", "sub plugin-not-runnable", pageText(p.not_runnable_reason)));
  }
  tr.appendChild(descTd);
  const actions = el("td", "actions-cell");
  const title = pluginTitle(p);
  if (!p.protected) {
    if (!p.installed) {
      actions.appendChild(_catalogBtn("install", p.name, "primary", t("plugins.install"), title));
    } else {
      actions.appendChild(p.enabled
        ? _catalogBtn("disable", p.name, "", t("plugins.disable"), title)
        : _catalogBtn("enable", p.name, "primary", t("plugins.enable"), title));
      // Re-copy this builtin from the bundled store. Only builtins refresh
      // from the store; a third-party install is never a target.
      if (p.builtin) actions.appendChild(_catalogBtn("refresh", p.name, "", t("plugins.refresh"), title));
      actions.appendChild(_catalogBtn("uninstall", p.name, "danger", t("plugins.uninstall"), title));
    }
  }
  // One-click install of any missing requirements.
  if (missing.length) {
    const req = el("button", "btn-primary", t("plugins.installRequirements"));
    req.style.marginLeft = "6px";
    req.dataset.reqfor = p.name;
    req.onclick = () => installRequirements(p.name, missing, req);
    actions.appendChild(req);
  }
  // One-click install of missing pip extras, for whoever the server lets install them.
  if (p.installed && missingDeps.length && mayDo("packages")) {
    const dep = el("button", "btn-primary", t("plugins.installDependencies"));
    dep.style.marginLeft = "6px";
    dep.dataset.depsfor = p.name;
    dep.onclick = () => installPluginDeps(p.name, { btn: dep, ..._depsOf(p) });
    actions.appendChild(dep);
  }
  tr.appendChild(actions);
  return tr;
}

export async function renderCatalogPlugins() {
  const box = $("catalog-table");
  if (!box) return;
  const myToken = ++_catalogRenderToken;
  const loading = el("div", "sub catalog-status", t("plugins.loading"));
  box.replaceChildren(loading);
  let data;
  try {
    const r = await fetch("/api/plugins", { headers: authHeaders() });
    if (!r.ok) throw new Error(r.statusText);
    data = await r.json();
  } catch (e) {
    if (myToken !== _catalogRenderToken) return;
    loading.remove();
    box.appendChild(emptyState("warning", t("plugins.loadFailed"), e.message));
    return;
  }
  if (myToken !== _catalogRenderToken) return;   // superseded while fetching
  loading.remove();
  _autoInstallDeps = data.auto_install_plugin_deps !== false;
  // Protected (chat) first, then installed, then available; each group in the
  // order of the names shown.
  const plugins = (data.plugins || []).filter((p) => p.builtin)
    .sort((a, b) => (Number(!!b.protected) - Number(!!a.protected))
      || (Number(!!b.installed) - Number(!!a.installed))
      || pluginTitle(a).localeCompare(pluginTitle(b)));

  // A status line naming what is loading and what loaded.
  const status = el("div", "sub catalog-status");
  box.appendChild(status);

  const table = el("table", "data-table");
  const thead = el("thead");
  const hr = el("tr");
  for (const h of [t("plugins.col.name"), t("plugins.col.status"), t("plugins.col.description"), ""])
    hr.appendChild(el("th", "", h));
  thead.appendChild(hr);
  table.appendChild(thead);
  const tbody = el("tbody");
  table.appendChild(tbody);
  box.appendChild(table);
  fitTable(box);

  // Populate the rows one after another. The token guard cancels a stale
  // populate if a newer refresh started or the user left the page mid-fill.
  for (let i = 0; i < plugins.length; i++) {
    if (myToken !== _catalogRenderToken) return;
    tbody.appendChild(_catalogRow(plugins[i]));
    status.textContent = t("plugins.loadingProgress", { current: i + 1, total: plugins.length });
    await new Promise((r) => setTimeout(r, _catalogStaggerMs));
  }
  if (myToken !== _catalogRenderToken) return;

  const active = plugins.filter((p) => p.active && !pluginFailed(p)).length;
  const failed = plugins.filter((p) => p.error).length;
  status.textContent =
    t("plugins.summary.active", { active, total: plugins.length })
    + (failed ? " · " + tn("plugins.summary.failed", failed) : "");

  if (data.errors) {
    // First-party errors only; the External plugins card renders the rest.
    const names = new Set(plugins.map((p) => p.name));
    for (const [name, err] of Object.entries(data.errors)) {
      if (!names.has(name)) continue;
      box.appendChild(pluginErrorLine(name, err));
    }
  }
}

export function _catalogBtn(action, name, cls, label, title = name) {
  const b = el("button", cls, label);
  b.style.marginLeft = "6px";
  b.onclick = () => pluginCatalogAction(action, name, b, title);
  return b;
}

/** What a plugin action did, as a sentence, with the note the server sent along. */
function actionDone(action, name, data) {
  const done = data.status === "up-to-date" ? "upToDate" : action;
  return t("plugins.done." + done, { name }) + (data.note ? ` ${pageText(data.note)}` : "");
}

/** That a plugin action did not work and why, as a sentence, without the
 *  "Install failed: " the server's own message starts with. */
function actionFailed(action, name, message) {
  return t("plugins.failed." + action,
    { name, message: message.replace(/^(?:Install|Uninstall|Refresh|Enable|Disable) failed: /, "") });
}

// Install every plugin a given plugin requires but that is not yet installed.
// Sequential; each result is toasted, then the catalog re-renders.
export async function installRequirements(name, missing, btn = null) {
  await whileBusy(btn, t("plugins.working.install"), async () => {
    for (let i = 0; i < missing.length; i++) {
      const dep = missing[i];
      if (btn) {
        btn.textContent = t("plugins.installingRequirement",
          { name: dep, current: i + 1, total: missing.length });
      }
      try {
        const r = await fetch(`/api/plugins/${encodeURIComponent(dep)}/install`,
                              { method: "POST", headers: authHeaders() });
        const d = await r.json().catch(() => ({}));
        if (!r.ok) {
          toast(actionFailed("install", dep, d.detail || r.statusText), true);
        } else {
          toast(actionDone("install", dep, d));
        }
      } catch (e) {
        toast(actionFailed("install", dep, e.message), true);
      }
    }
  });
  renderCatalogPlugins();
  refreshPluginCommands();
}

/** What installPluginDeps is told of the plugin *p*. */
const _depsOf = (p) => ({ environment: p.environment, packages: p.missing_deps,
  shared: (p.requires_extras || []).length > 0 });

/** Ask before the packages of *name* are installed: always while other devices can reach
 *  LocaLM or that is not known yet, else only for a download of the plugin's own (`environment`). True when nothing
 *  is to be asked. */
function _mayInstallDeps(name, { environment, packages, shared }) {
  const size = environment ? t("plugins.download.text", { download: environment.download, disk: environment.disk }) : "";
  if (caps.networkBind === false) {
    return !environment || confirmDangerAsync(t("plugins.download.title", { name }), size,
      t("plugins.download.confirm"), "btn-primary");
  }
  const text = [t("plugins.deps.ask", { name, packages: (packages || []).join(", ") }), t("packages.where"), size,
    caps.container && shared ? t("packages.container") : ""];
  return confirmDangerAsync(t("plugins.deps.askTitle", { name }), text.filter(Boolean).join(" "),
    t("models.packages.confirmLabel"), "btn-primary");
}

// Install a plugin's missing pip extras on the HOST, streaming progress, after
// _mayInstallDeps. The server refuses (403) whoever may not install packages;
// `opts.silent` suppresses the note about it. `opts.environment` ({download, disk})
// names packages of the plugin's own, `opts.packages` what is missing, and
// `opts.shared` says whether some of it goes into LocaLM's own environment.
// `opts.btn` shows that it installs, from the yes until the end.
export async function installPluginDeps(name, opts = {}) {
  if (!mayDo("packages")) {
    if (!opts.silent) toast(t("remedy.packagesElsewhere"), true);
    return;
  }
  if (!await _mayInstallDeps(name, opts)) return;
  await whileBusy(opts.btn, t("plugins.working.install"), () => _runDepsInstall(name, opts));
}

/** Start the install of the packages of *name* and follow it to its end. With `silent`
 *  nothing is said when it does not start. */
async function _runDepsInstall(name, { silent }) {
  const box = $("catalog-table");
  let r;
  try {
    r = await fetch(`/api/plugins/${encodeURIComponent(name)}/install-deps`,
                    { method: "POST", headers: authHeaders() });
  } catch (e) {
    if (!silent) toast(t("plugins.deps.failedToast", { message: e.message }), true);
    return;
  }
  if (r.status === 403) {
    // The server's reason: not the owner key while other devices can reach
    // LocaLM, or a key that lacks the plugins:admin scope.
    const refused = await r.json().catch(() => ({}));
    if (!silent) {
      toast(refused.detail
        ? t("plugins.deps.refusedToast", { detail: pageText(refused.detail) })
        : t("plugins.deps.failedPlain"), true);
    }
    return;
  }
  const started = await r.json().catch(() => ({}));
  if (!r.ok) {
    if (!silent) toast(started.detail
      ? t("plugins.deps.refusedToast", { detail: started.detail })
      : t("plugins.deps.failedPlain"), true);
    return;
  }
  // A small progress panel that updates with the latest installer line.
  const panel = el("div", "dep-install-progress");
  panel.dataset.plugin = name;
  panel.appendChild(el("div", "sub", t("plugins.deps.installing", { name })));
  const lineEl = el("div", "mono dep-install-line", "");
  panel.appendChild(lineEl);
  if (box) box.prepend(panel);

  let end = null;
  try {
    const stream = await fetch(
      `/api/plugins/${encodeURIComponent(name)}/install-deps/events`,
      { headers: authHeaders() });
    if (stream.ok) {
      await readSSE(stream, (payload) => {
        let ev;
        try { ev = JSON.parse(payload); } catch { return; }
        if (ev.type === "log") lineEl.textContent = pageText(ev.line);
        if (ev.type === "end") end = ev;
      });
    }
  } catch { /* stream ended or dropped; fall through to a re-render */ }
  panel.remove();
  if (end && end.ok) {
    toast(t("plugins.deps.installed", { name }));
  } else {
    toast(end
      ? t("plugins.deps.installFailed", { name, message: pageText(end.error) || t("plugins.deps.unknownError") })
      : t("plugins.deps.installIncomplete", { name }),
          true);
  }
  renderCatalogPlugins();
  refreshPluginCommands();
}

// After an install/enable, kick the host-side dependency install when the
// setting is on and the plugin is still missing packages. Silent.
export async function _maybeAutoInstallDeps(name) {
  if (!_autoInstallDeps) return;
  try {
    const r = await fetch("/api/plugins", { headers: authHeaders() });
    if (!r.ok) return;
    const data = await r.json();
    if (data.auto_install_plugin_deps === false) return;
    const p = (data.plugins || []).find((x) => x.name === name);
    if (p && Array.isArray(p.missing_deps) && p.missing_deps.length) {
      await installPluginDeps(name, { silent: true, ..._depsOf(p) });
    }
  } catch { /* best-effort */ }
}

export function pluginCatalogAction(action, name, btn = null, title = name) {
  const run = () => whileBusy(btn, t("plugins.working." + action), async () => {
    try {
      const r = await fetch(`/api/plugins/${encodeURIComponent(name)}/${action}`,
                            { method: "POST", headers: authHeaders() });
      const d = await r.json().catch(() => ({}));
      if (!r.ok) {
        const msg = d.detail || (r.status === 404 ? t("plugins.error.noSuchPlugin")
                   : r.status === 409 ? t("plugins.error.notAllowed")
                   : t("plugins.error.failed"));
        toast(actionFailed(action, title, msg), true);
        return;
      }
      // An install's note is the plugin's own on_install outcome (voice: the
      // speech model download, or why it did not start).
      toast(actionDone(action, title, d));
    } catch (e) {
      toast(actionFailed(action, title, e.message), true);
      return;
    }
    // Re-derive from one place: the catalog table and the slash-hint cache.
    renderCatalogPlugins();
    refreshPluginCommands();
    // Tell other open tabs to re-sync, so one parked on this plugin's page
    // leaves a now-disabled view instead of calling its dead routes.
    if (window.bumpPluginsRev) window.bumpPluginsRev();
    // Auto-install the plugin's pip extras when the setting is on (host-only).
    if (action === "install" || action === "enable") _maybeAutoInstallDeps(name);
  });
  if (action === "uninstall") {
    confirmDanger(t("plugins.uninstallConfirm.title", { name: title }),
      t("plugins.uninstallConfirm.body"), t("plugins.uninstall"), run);
    return Promise.resolve();
  }
  return run();
}

/* External (third-party) plugins, from the same engine API as the catalog
   above: /api/plugins lists every INSTALLED plugin, and an external one is an
   installed plugin that is not first-party (builtin = installed from the bundled
   store, or a store or catalog entry not installed yet). */
export async function refreshPluginsPage() {
  const box = $("plugins-table");
  const loading = el("div", "sub", t("plugins.loading"));
  box.replaceChildren(loading);
  try {
    const r = await fetch("/api/plugins", { headers: authHeaders() });
    if (!r.ok) throw new Error(r.statusText);
    const all = await r.json();
    loading.remove();
    const builtins = new Set((all.plugins || []).filter((p) => p.builtin)
      .map((p) => p.name));
    const data = {
      plugins: (all.plugins || []).filter((p) => p.installed && !p.builtin),
      // errors is keyed by plugin name, or by directory name for a broken
      // external plugin folder; anything not first-party belongs to this card.
      errors: Object.entries(all.errors || {})
        .filter(([name]) => !builtins.has(name)),
    };
    if (!data.plugins.length) {
      box.appendChild(emptyState("plugins", t("plugins.external.empty.text"),
        t("plugins.external.empty.hint")));
    } else {
      const table = el("table", "data-table");
      const thead = el("thead");
      const hr = el("tr");
      for (const h of [t("plugins.col.name"), t("plugins.col.status"), t("plugins.col.version"),
                       t("plugins.col.description"), t("plugins.col.tools"), ""])
        hr.appendChild(el("th", "", h));
      thead.appendChild(hr);
      table.appendChild(thead);
      const tbody = el("tbody");
      for (const p of data.plugins) {
        const tr = el("tr");
        const nameTd = el("td", "name-cell shrink-cell");
        const nameLine = el("span", "cell-line");
        nameTd.appendChild(nameLine);
        nameLine.appendChild(iconEl("plugins", "ic ic-plugin"));
        nameLine.appendChild(el("span", "name", pluginTitle(p)));
        tr.appendChild(nameTd);
        const failed = pluginFailed(p);
        const stateTd = el("td", "shrink-cell");
        stateTd.appendChild(el("span",
          "job-state " + (failed ? "st-failed" : p.active ? "st-ok" : "st-pending"),
          failed ? t("plugins.pill.failed") : p.active ? t("plugins.pill.active")
            : t("plugins.pill.installedOff")));
        tr.appendChild(stateTd);
        tr.appendChild(el("td", "mono shrink-cell", p.version));
        tr.appendChild(el("td", "grow-cell", pluginDescription(p)));
        tr.appendChild(el("td", "mono",
          (p.tool_exports || []).length ? p.tool_exports.join(", ") : ""));
        const actions = el("td", "actions-cell");
        const toggleAction = p.enabled ? "disable" : "enable";
        const toggle = el("button", p.enabled ? "" : "primary",
          t(p.enabled ? "plugins.disable" : "plugins.enable"));
        toggle.onclick = () => pluginCatalogAction(toggleAction, p.name, toggle, pluginTitle(p))
          .then(() => refreshPluginsPage());
        actions.appendChild(toggle);
        const rm = el("button", "danger", t("plugins.removeButton"));
        rm.style.marginLeft = "6px";
        rm.onclick = () => {
          confirmDanger(t("plugins.removeConfirm.title", { name: pluginTitle(p) }),
            t("plugins.removeConfirm.body"),
            t("plugins.remove"), () => whileBusy(rm, t("plugins.working.remove"), async () => {
              try {
                const rr = await fetch(
                  `/api/plugins/${encodeURIComponent(p.name)}/uninstall`,
                  { method: "POST", headers: authHeaders() });
                const dd = await rr.json().catch(() => ({}));
                if (rr.ok) { toast(t("plugins.removed", { name: pluginTitle(p) })); refreshPluginsPage(); }
                else toast(dd.detail || t("plugins.removeFailed"), true);
              } catch (e) {
                toast(t("plugins.removeFailedMsg", { name: pluginTitle(p), message: e.message }), true);
              }
            }));
        };
        actions.appendChild(rm);
        tr.appendChild(actions);
        tbody.appendChild(tr);
      }
      table.appendChild(tbody);
      box.appendChild(table);
      fitTable(box);
    }
    for (const [name, err] of data.errors) {
      box.appendChild(pluginErrorLine(name, err));
    }
  } catch (e) {
    loading.remove();
    box.appendChild(emptyState("warning", t("plugins.loadFailed"), e.message));
  }
}

$("plugin-install").onclick = async () => {
  const source = $("plugin-source").value.trim();
  if (!source) { toast(t("plugins.enterSourcePath"), true); return; }
  await whileBusy($("plugin-install"), t("plugins.working.install"), async () => {
    try {
      const r = await fetch("/api/plugins/install-external", {
        method: "POST", headers: authHeaders(),
        body: JSON.stringify({ source }),
      });
      const data = await r.json().catch(() => ({}));
      if (r.ok) {
        toast(t("plugins.installedRestartHint", { name: data.name, version: data.version })
              + (data.note ? `. ${data.note}` : ""));
        $("plugin-source").value = "";
        refreshPluginsPage();
      } else {
        toast(data.detail || t("plugins.installFailed"), true);
      }
    } catch (e) {
      toast(t("plugins.installFailedMsg", { message: e.message }), true);
    }
  });
};

// The catalog and external tables are painted from fetched data, not marked
// up in index.html, so both are re-fetched and redrawn when the interface
// language changes.
onLanguageReload(() => {
  if (!mayDo("readPlugins")) return;
  renderCatalogPlugins();
  refreshPluginsPage();
});

