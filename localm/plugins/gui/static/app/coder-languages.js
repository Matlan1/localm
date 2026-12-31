// SPDX-License-Identifier: AGPL-3.0-or-later
/* localm GUI - coder setup form: the project's language and version, and the
   interpreter or compiler to use for it. Shows what the server detects for
   the chosen folder (GET /api/coder/languages), reads the version of a
   toolchain path the user gives (POST /api/coder/languages/probe), and offers
   to install a missing Python (POST /api/coder/languages/install-python). */
"use strict";

import { $, authHeaders, toast } from "./helpers.js";
import { t, tn } from "./i18n.js";
import { pickFile } from "./picker.js";
import { pageText } from "./remedies.js";

const languageState = { project: {}, detected: [], toolchainOk: true, missing: null, timer: null, seq: 0 };

/** The first project-wide language typed in the language field (entries
 *  for one folder, ``frontend/=typescript``, are skipped), else the first
 *  detected one; "" when there is neither. */
function primaryLanguage() {
  const typed = ($("setup-language")?.value || "").split(",")
    .map((one) => one.trim()).find((one) => one && !one.includes("/="));
  if (typed) return typed.split("@")[0].trim().toLowerCase();
  return languageState.detected.find((one) => one.toolchain !== false)?.name || "";
}

function renderToolchainLabel() {
  const label = $("setup-toolchain-label");
  if (!label) return;
  const lang = primaryLanguage();
  label.textContent = lang
    ? t("coder.setup.toolchainLabelFor", { language: lang })
    : t("coder.setup.toolchainLabel");
}

/** Re-read what the server detects for the folder in the setup form. Never
 *  throws; on any failure the field keeps its plain "auto" placeholder. */
export async function refreshLanguages() {
  const cwd = ($("setup-cwd")?.value || "").trim();
  const input = $("setup-language");
  const info = $("setup-language-detected");
  const list = $("setup-language-list");
  const install = $("setup-install-python");
  if (!input || !info || !list) return;
  const seq = ++languageState.seq;
  languageState.detected = [];
  renderParts([]);
  renderProjectValues({});
  languageState.missing = null;
  if (install) install.style.display = "none";
  info.textContent = "";
  input.placeholder = t("coder.setup.languagePlaceholder");
  if (!cwd) { renderToolchainLabel(); return; }
  let d;
  try {
    const r = await fetch("/api/coder/languages?cwd=" + encodeURIComponent(cwd),
                          { headers: authHeaders() });
    if (!r.ok) return;
    d = await r.json();
  } catch {
    return;
  }
  if (seq !== languageState.seq || !d || !d.authorized) return;
  languageState.detected = Array.isArray(d.detected) ? d.detected : [];
  list.replaceChildren(...(d.suggestions || []).map((value) => {
    const opt = document.createElement("option");
    opt.value = value;
    return opt;
  }));
  if (languageState.detected.length) {
    const first = languageState.detected[0];
    input.placeholder = t("coder.setup.languageDetected", {
      value: first.version ? `${first.name}@${first.version}` : first.name });
    info.textContent = t("coder.setup.languageDetectedList", {
      list: detectedText(languageState.detected) });
  } else {
    info.textContent = t("coder.setup.languageNoneDetected");
  }
  renderProjectValues(d.project || {});
  for (const note of d.notes || []) info.textContent += " " + pageText(note);
  renderParts(Array.isArray(d.parts) ? d.parts : []);
  if (d.missing_python && install) {
    languageState.missing = d.missing_python;
    install.textContent = t("coder.setup.installPython", { version: d.missing_python });
    install.disabled = !d.install_allowed;
    install.title = d.install_allowed ? "" : t("coder.setup.installPythonOff");
    install.style.display = "";
  }
  renderToolchainLabel();
}

/** Show in the empty fields of the form what the project's settings say. */
function renderProjectValues(project = languageState.project) {
  languageState.project = project;
  for (const [id, key, fallback] of [
    ["setup-max-turns", "max_turns", "coder.setup.maxTurnsPlaceholder"],
    ["setup-temperature", "temperature", "coder.setup.temperaturePlaceholder"],
    ["setup-seed", "seed", "coder.setup.seedPlaceholder"]]) {
    const field = $(id);
    if (!field) continue;
    field.placeholder = project[key] === undefined ? t(fallback)
      : t("coder.setup.fromProject", { value: project[key] });
  }
}

/** Where the language *l* was read: a build file, or the source files of a folder without one. */
function sourceText(l) {
  if (typeof l.files !== "number") return l.source;
  return l.files ? tn("coder.setup.languageFiles", l.files) : t("coder.setup.languageManyFiles");
}

function detectedText(entries) {
  return entries.length
    ? entries.map((l) => `${l.label} (${sourceText(l)})`).join("; ")
    : t("coder.setup.languageNothing");
}

/** One Language field per part of the project with its own build files,
 *  labelled with what was detected there (empty = auto). */
function renderParts(parts) {
  const box = $("setup-language-parts");
  if (!box) return;
  box.replaceChildren(...parts.map((part) => {
    const row = document.createElement("div");
    row.className = "setup-lang-part";
    const label = document.createElement("label");
    const id = "setup-language-part-" + part.folder.replace(/[^A-Za-z0-9]/g, "-");
    label.htmlFor = id;
    label.textContent = t("coder.setup.languagePartLabel", {
      folder: part.folder + "/", detected: detectedText(part.detected || []) });
    const input = document.createElement("input");
    input.type = "text";
    input.id = id;
    input.dataset.folder = part.folder;
    input.className = "setup-language-part";
    input.spellcheck = false;
    input.setAttribute("list", "setup-language-list");
    input.placeholder = t("coder.setup.languagePlaceholder");
    row.append(label, input);
    return row;
  }));
}

async function probeToolchain() {
  const path = ($("setup-toolchain")?.value || "").trim();
  const out = $("setup-toolchain-version");
  if (!out) return;
  out.textContent = "";
  out.classList.remove("warn");
  languageState.toolchainOk = true;
  if (!path) return;
  const language = primaryLanguage();
  if (!language) {
    languageState.toolchainOk = false;
    out.textContent = t("coder.setup.toolchainNeedsLanguage");
    out.classList.add("warn");
    return;
  }
  try {
    const r = await fetch("/api/coder/languages/probe", {
      method: "POST",
      headers: { ...authHeaders(), "Content-Type": "application/json" },
      body: JSON.stringify({ language, path }),
    });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) {
      languageState.toolchainOk = false;
      out.textContent = pageText(d.detail) || t("coder.setup.toolchainFailed");
      out.classList.add("warn");
      return;
    }
    out.textContent = t("coder.setup.toolchainVersion", { language: d.language, version: d.version });
  } catch (e) {
    languageState.toolchainOk = false;
    out.textContent = t("coder.setup.toolchainFailed") + " " + pageText(e.message);
    out.classList.add("warn");
  }
}

/** The language fields of the create-session request: ``language`` and
 *  ``toolchains`` when the user set them, else nothing (auto). */
export function languageRequestFields() {
  const fields = {};
  const values = [];
  const language = ($("setup-language")?.value || "").trim();
  if (language) values.push(language);
  for (const input of document.querySelectorAll("#setup-language-parts .setup-language-part")) {
    const value = input.value.trim();
    if (!value) continue;
    for (const one of value.split(",")) {
      if (one.trim()) values.push(`${input.dataset.folder}/=${one.trim()}`);
    }
  }
  if (values.length) fields.language = values.join(",");
  const path = ($("setup-toolchain")?.value || "").trim();
  const lang = primaryLanguage();
  if (path && lang) fields.toolchains = { [lang]: path };
  return fields;
}

async function installPython() {
  const button = $("setup-install-python");
  if (!button || !languageState.missing) return;
  const version = languageState.missing;
  button.disabled = true;
  button.textContent = t("coder.setup.installingPython", { version });
  try {
    const r = await fetch("/api/coder/languages/install-python", {
      method: "POST",
      headers: { ...authHeaders(), "Content-Type": "application/json" },
      body: JSON.stringify({ version }),
    });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) {
      toast(d.detail || t("coder.setup.installPythonFailed"), true);
    } else {
      toast(t("coder.setup.installedPython", { version: d.version }));
    }
  } catch (e) {
    toast(t("coder.setup.installPythonFailed") + " " + e.message, true);
  }
  await refreshLanguages();
}

export function initCoderLanguages() {
  const input = $("setup-language");
  if (!input) return;
  input.addEventListener("input", () => {
    renderToolchainLabel();
    clearTimeout(languageState.timer);
    languageState.timer = setTimeout(probeToolchain, 400);
  });
  document.addEventListener("localm:language", () => renderProjectValues());
  $("setup-toolchain")?.addEventListener("change", probeToolchain);
  $("setup-toolchain-browse")?.addEventListener("click", async () => {
    const path = await pickFile(t("coder.setup.toolchainPickTitle"),
                                ($("setup-toolchain").value || "").trim());
    if (path) {
      $("setup-toolchain").value = path;
      probeToolchain();
    }
  });
  $("setup-install-python")?.addEventListener("click", installPython);
  renderToolchainLabel();
}
