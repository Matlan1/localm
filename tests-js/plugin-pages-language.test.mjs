// SPDX-License-Identifier: AGPL-3.0-or-later
// The Jobs and Browser plugin pages in the interface language, run against the
// real GUI scripts, catalogs and language switch.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { loadAppWithPages, runScript } from "./harness.mjs";
import { I18N_EN } from "../localm/plugins/gui/static/app/i18n-en.js";

const file = (path) => new URL("../localm/plugins/" + path, import.meta.url);
const PAGES = ["builtin/jobs/static/jobs.js", "builtin/browser/static/browser.js"];
const settle = async () => { for (let i = 0; i < 12; i++) await new Promise((r) => setTimeout(r, 0)); };

const JOB = { id: "j1", name: "Digest", schedule_kind: "interval", schedule: 7200,
  when: { kind: "minutes", minutes: 120 }, task_kind: "rag",
  collection: "docs", enabled: true, last_status: "ok", last_run: 1700000000 };

function reply(body, status = 200) {
  return { ok: status < 400, status, json: async () => body, text: async () => "" };
}

/** The GUI in English with one plugin page registered in its window. */
async function page(path) {
  const { window: win } = loadAppWithPages({
    fetchImpl: async (url, opts = {}) => {
      const u = String(url);
      const cat = /\/i18n\/(\w+)\.json/.exec(u);
      if (cat) return reply(JSON.parse(readFileSync(file(`gui/static/i18n/${cat[1]}.json`), "utf-8")));
      if (u.endsWith("/api/jobs")) return reply({ jobs: [JOB] });
      if (u.includes("/api/models")) return reply({ models: [{ name: "m1", active: true }] });
      if (u.endsWith("/api/browser/session") && opts.method === "POST") return reply({}, 409);
      return reply({ plugins: [], conversations: [] });
    },
  });
  globalThis.window = win;
  globalThis.document = win.document;
  globalThis.fetch = win.fetch;
  const mod = await import(file(path).href + "?t=" + Math.random());
  mod.register({ toast: () => {}, authHeaders: () => ({}) });
  return win;
}

async function switchTo(win, lang) {
  runScript(win, `setLanguage("${lang}");`);
  await settle();
}

const texts = (root, selector) => [...root.querySelectorAll(selector)].map((n) => n.textContent);

test("the Jobs page follows a language switch and keeps what was typed", async () => {
  const win = await page(PAGES[0]);
  win.onViewShown("jobs");
  await settle();
  const view = win.document.getElementById("view-jobs");
  const preset = view.querySelector("#jobs-sched-preset");
  preset.value = "week";
  preset.onchange();
  view.querySelector("#jobs-sched-day").value = "3";
  view.querySelector("#jobs-name").value = "My job";
  assert.deepEqual(texts(view, "thead th").slice(0, 2), ["Name", "State"]);

  await switchTo(win, "de");

  assert.deepEqual(texts(view, "thead th"),
    ["Name", "Status", "Zeitplan", "Aufgabe", "Letzter Lauf", ""]);
  assert.equal(view.querySelector('button[data-action="run"]').textContent, "Jetzt ausführen");
  assert.match(view.querySelector("tbody").textContent, /aktiv.*ok.*Alle 2 Stunden\..*Sammlung: docs/);
  assert.equal(view.querySelector("#jobs-add").textContent, "Job hinzufügen");
  assert.equal(view.querySelector("#jobs-name").placeholder, "Nächtliche Zusammenfassung");
  assert.equal(view.querySelector('#jobs-model option[value="m1"]').textContent, "m1 (aktiv)");
  assert.equal(view.querySelector("#jobs-name").value, "My job");
  const days = [...view.querySelectorAll("#jobs-sched-day option")];
  assert.deepEqual(days.map((o) => o.value), ["0", "1", "2", "3", "4", "5", "6"]);
  assert.match(days[0].textContent, /^So/);
  assert.equal(view.querySelector("#jobs-sched-day").value, "3");
});

test("the Browser page's buttons and status line follow a language switch", async () => {
  const win = await page(PAGES[1]);
  const view = win.document.getElementById("view-browser");
  const status = view.querySelector(".browser-status");
  const go = view.querySelector(".browser-bar .btn-primary");
  assert.equal(status.textContent, "No browser open.");

  go.onclick();
  await settle();
  assert.equal(status.textContent, "Could not open a browser.");

  await switchTo(win, "de");

  assert.equal(status.textContent, "Es konnte kein Browser geöffnet werden.");
  assert.ok(status.classList.contains("browser-status-error"), "still shown as a refusal");
  assert.equal(go.textContent, "Öffnen");
  assert.equal(go.title, "Einen Browser mit dieser Adresse öffnen");
  assert.equal(view.querySelector("img.browser-frame").alt, "Live-Ansicht des automatisierten Browsers");
});

test("a sidebar group name follows a language switch", async () => {
  const win = await page(PAGES[1]);
  runScript(win, `{ const slot = document.createElement("div"); slot.id = "probe";
    document.body.appendChild(slot);
    renderNavGroup(slot, "coder", [{ tab: "coder", name: "coder", label: "Coder", builtin: true },
                                   { tab: "browser", name: "browser", label: "Browser", builtin: true }]); }`);
  const name = () => win.document.querySelector("#probe .nav-group-parent").textContent;
  assert.equal(name(), "Agent");
  await switchTo(win, "es");
  assert.equal(name(), "Agente");
});

test("every key the two plugin pages name is in the English catalog", () => {
  const missing = [];
  let seen = 0;
  for (const path of PAGES) {
    const src = readFileSync(file(path), "utf-8");
    for (const [, key] of src.matchAll(/"((?:jobs|browser|plugins|common)\.[A-Za-z]+(?:\.[A-Za-z]+)*)"/g)) {
      seen++;
      if (typeof I18N_EN[key] !== "string") missing.push(`${path}: ${key}`);
    }
  }
  assert.ok(seen > 100, `expected the pages' keys, found ${seen}`);
  assert.deepEqual(missing, []);
});

test("a language switch asks no knowledge route while the plugin is off", async () => {
  for (const active of [false, true]) {
    const asked = [];
    const { window: win } = loadAppWithPages({
      fetchImpl: async (url) => {
        const u = String(url);
        asked.push(u);
        const cat = /\/i18n\/(\w+)\.json/.exec(u);
        if (cat) return reply(JSON.parse(readFileSync(file(`gui/static/i18n/${cat[1]}.json`), "utf-8")));
        if (u.includes("/api/capabilities")) return reply({ plugins: [{ name: "rag", active }] });
        return reply({ plugins: [], conversations: [], collections: [] });
      },
    });
    runScript(win, "refreshPluginCommands();");
    await settle();
    asked.length = 0;
    await switchTo(win, "de");
    assert.equal(asked.some((u) => u.includes("/api/rag/")), active, `rag active: ${active}`);
  }
});
