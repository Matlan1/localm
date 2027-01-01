// SPDX-License-Identifier: AGPL-3.0-or-later
// The question before a download that the person's own ComfyUI would not find: from the box
// about a missing workflow model and from the Models page. A choice is saved as the setting
// first; a refusal or Cancel downloads nothing.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { loadApp, loadAppWithPages } from "./harness.mjs";

const PLACE = {
  ask: true, exists: false, ways: ["link", "comfyui", "localm"], filename: "ae.safetensors", size_bytes: 335304388,
  localm_dir: "D:\\data\\comfyui-models\\vae", comfyui_dir: "D:\\comfy\\models\\vae",
};
const THERE = { ...PLACE, exists: true, ways: ["link", "comfyui"] };
const HIDDEN = { ...PLACE, ways: ["localm"], localm_dir: null, comfyui_dir: null };
const MISSING = [{
  class_type: "VAELoader", input_name: "vae_name", filename: "ae.safetensors",
  source: { repo: "o/r", file: "ae.safetensors", size_bytes: 335304388, model_type: "vae" },
  dest_dir: "D:\\data\\comfyui-models\\vae",
}];

const json = (body, status = 200) => ({ ok: status < 400, status, statusText: "error",
  json: async () => body, text: async () => "" });

function makeFetch(calls, { place = PLACE, saved = json({}) } = {}) {
  return async (url, opts = {}) => {
    const path = String(url), method = opts.method || "GET";
    if (method !== "GET" && /comfy-place|\/v1\/config$|\/api\/models\/pull/.test(path)) {
      calls.push([path, JSON.parse(opts.body)]);
    }
    if (path === "/api/media/image/preflight") return json({ status: "verified", missing: MISSING, warning: "" });
    if (path === "/api/models/comfy-place") return json(place);
    if (path === "/v1/config" && method === "PATCH") return saved;
    if (path === "/api/models/pull-comfy-source" || path === "/api/models/pull") return json({ job_id: "j" });
    return json({});
  };
}

const ticks = async (n = 8) => { for (let i = 0; i < n; i++) await new Promise((r) => setTimeout(r, 0)); };
const buttons = (win) => [...win.document.querySelectorAll("#modal-body button")];
const press = (win, name) => buttons(win).find((b) => b.textContent === name).click();
const paths = (calls) => calls.map(([path]) => path);
const said = (win) => win.document.querySelector("#modal-body").textContent;

async function openQuestion(calls, options) {
  const { window: win } = loadApp({ fetchImpl: makeFetch(calls, options) });
  await ticks();
  win.checkModelsBeforeGenerate("image", null);
  await ticks();
  press(win, "Download");
  await ticks();
  return win;
}

test("the question comes before the download and says size and folders, with nothing preselected", async () => {
  const calls = [];
  const win = await openQuestion(calls);
  assert.deepEqual(calls, [["/api/models/comfy-place", {
    filename: "ae.safetensors", plugin: "image", class_type: "VAELoader", input_name: "vae_name" }]]);
  assert.match(said(win), /\d [MG]B/);
  for (const folder of [PLACE.localm_dir, PLACE.comfyui_dir]) assert.ok(said(win).includes(folder), folder);
  assert.deepEqual(buttons(win).map((b) => b.textContent),
    ["Cancel", "Add the link", "Save into ComfyUI", "Download anyway"]);
  assert.ok(buttons(win).every((b) => b.className === "btn-secondary"), "no way stands out");
});

test("a file that is in LocaLM's folder already is not offered for another download there", async () => {
  const win = await openQuestion([], { place: THERE });
  assert.match(win.document.getElementById("modal-title").textContent, /ae\.safetensors is already downloaded/);
  assert.deepEqual(buttons(win).map((b) => b.textContent), ["Cancel", "Add the link", "Save into ComfyUI"]);
  assert.match(said(win), /Without a new download/);
  assert.match(said(win), /downloaded again \([\d.]+ [MG]B\)/);
});

test("Download anyway changes no setting", async () => {
  const calls = [];
  const win = await openQuestion(calls);
  press(win, "Download anyway");
  await ticks();
  assert.deepEqual(paths(calls), ["/api/models/comfy-place", "/api/models/pull-comfy-source"]);
});

for (const [name, value] of [["Add the link", "link"], ["Save into ComfyUI", "comfyui"]]) {
  test(`${name} saves the setting and then downloads`, async () => {
    const calls = [];
    const win = await openQuestion(calls);
    press(win, name);
    await ticks();
    assert.deepEqual(paths(calls), ["/api/models/comfy-place", "/v1/config", "/api/models/pull-comfy-source"]);
    assert.deepEqual(calls[1][1], { comfy_downloads: value });
  });
}

test("a link that was added is said to count from the next start", async () => {
  const win = await openQuestion([], { saved: json({ comfy_link_added: true }) });
  const heard = [];
  const box = win.document.getElementById("toast");
  new win.MutationObserver(() => heard.push(box.textContent)).observe(box, { childList: true, subtree: true });
  press(win, "Add the link");
  await ticks();
  assert.match(heard.join("\n"), /from its next start/);
});

test("a setting that was not saved is said and nothing is downloaded", async () => {
  const calls = [];
  const why = "The setting was not saved: There is no custom_nodes folder in D:\\comfy, so no link was added there.";
  const win = await openQuestion(calls, { saved: json({ detail: why }, 400) });
  press(win, "Add the link");
  await ticks();
  assert.deepEqual(paths(calls), ["/api/models/comfy-place", "/v1/config"]);
  assert.match(win.document.getElementById("toast").textContent, /custom_nodes folder in D:\\comfy/);
});

test("Cancel downloads nothing", async () => {
  const calls = [];
  const win = await openQuestion(calls);
  press(win, "Cancel");
  await ticks();
  assert.deepEqual(paths(calls), ["/api/models/comfy-place"]);
});

test("a key that is not the owner's sees no folder and only the download itself", async () => {
  const win = await openQuestion([], { place: HIDDEN });
  assert.deepEqual(buttons(win).map((b) => b.textContent), ["Cancel", "Download anyway"]);
  assert.ok(said(win).includes("It goes to LocaLM's folder,") && said(win).includes("The owner of this LocaLM"));
  assert.doesNotMatch(said(win), /null|undefined/);
});

test("without a question the download starts as before", async () => {
  const calls = [];
  await openQuestion(calls, { place: { ask: false } });
  assert.deepEqual(paths(calls), ["/api/models/comfy-place", "/api/models/pull-comfy-source"]);
});

test("Models page: a CivitAI download asks first, any other does not", async () => {
  const calls = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(calls) });
  await ticks();
  const add = async (spec) => {
    win.document.getElementById("pull-spec").value = spec;
    win.document.getElementById("pull-start").click();
    await ticks();
  };
  await add("civitai:7:70");
  assert.deepEqual(calls, [["/api/models/comfy-place", { spec: "civitai:7:70", legacy_formats: false }]]);
  press(win, "Cancel");
  await ticks();
  assert.equal(calls.length, 1, "Cancel starts no download");
  await add("owner/repo:file.gguf");
  assert.deepEqual(paths(calls).slice(1), ["/api/models/pull"]);
});

test("what a download says when ComfyUI does not find it is in the page's words, without the key", async () => {
  const { window: win } = loadApp({ fetchImpl: makeFetch([]) });
  await ticks();
  const source = readFileSync(new URL("../localm/media/comfy_own.py", import.meta.url), "utf8");
  for (const name of ["NOT_FOUND_THERE", "NOT_FOUND_ELSEWHERE"]) {
    const pieces = new RegExp(`${name} = \\(([\\s\\S]*?")\\)`).exec(source)[1].matchAll(/"((?:[^"\\]|\\.)*)"/g);
    const written = [...pieces].map(([, piece]) => piece.replaceAll('\\"', '"')).join("");
    const page = win.pageText(written);
    assert.ok(written.includes("comfy_downloads") && !page.includes("comfy_downloads"), page);
    assert.match(page, /Downloaded models for your ComfyUI/);
  }
});

test("what a download says of a file their ComfyUI has is in the page's language", async () => {
  const { window: win } = loadApp({ fetchImpl: async (url) => json(
    String(url).includes("i18n/de.json") ? JSON.parse(readFileSync(
      new URL("../localm/plugins/gui/static/i18n/de.json", import.meta.url), "utf8")) : {}) });
  await ticks();
  await win.applyLanguage("de");
  assert.equal(win.pageText("Already downloaded: x.safetensors is in D:\\a b\\loras."),
    "Schon heruntergeladen: x.safetensors liegt in D:\\a b\\loras.");
  assert.equal(win.pageText("Your ComfyUI finds them when LocaLM starts it. If you start it yourself, it does not find them."),
    "Ihr ComfyUI findet sie, wenn LocaLM es startet. Starten Sie es selbst, findet es sie nicht.");
  assert.match(win.pageText("This file was recognised by its name and size only, so it was not added to the model list."),
    /^Diese Datei wurde nur an Name und Größe erkannt/);
  assert.equal(win.pageText("The setting was not saved: The ComfyUI in D:\\comfy runs on another computer and does not "
    + "find files in LocaLM's folder."), "Die Einstellung wurde nicht gespeichert: Das ComfyUI in D:\\comfy läuft auf "
    + "einem anderen Computer und findet Dateien im Ordner von LocaLM nicht.");
});
