// SPDX-License-Identifier: AGPL-3.0-or-later
// The card "ComfyUI is not running": each reason with its sentence and only the buttons that
// help, the setup and the folder on the spot, and the same job again afterwards.
import { test as nodeTest } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { loadAppWithPages, runScript } from "./harness.mjs";

const test = (name, fn) => nodeTest(name, { timeout: 20000 }, fn);
const DE = JSON.parse(readFileSync(new URL("../localm/plugins/gui/static/i18n/de.json", import.meta.url), "utf-8"));
const AGAIN = DE["loadNotice.action.tryAgain"];
const ALL = { owner: true, settings: true, models: true, plugins: true };
const URL_ = "http://127.0.0.1:8188";
const NO_START = { reason: "noStart", starters: ["comfyui.bat", "run.bat"] };
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const until = async (holds) => { for (let i = 0; i < 1000 && !holds(); i++) await wait(5); };

function sse(events) {
  let sent = false;
  const bytes = new TextEncoder().encode(events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join(""));
  return { ok: true, status: 200, body: { getReader: () => ({ read: async () => {
    if (sent) return { done: true, value: undefined };
    sent = true;
    return { done: false, value: bytes };
  } }) } };
}

/** The page with *own* as the state of LocaLM's own ComfyUI, installed once the setup job s1 has
 *  ended; what the page sends is in `sent`. */
async function page({ may = ALL, own = { state: "not_installed", installed: false, target: "own" }, files = [], dirs = [], answers = {} } = {}) {
  const { window } = loadAppWithPages();
  const sent = [];
  const json = (data, status = 200) => ({ ok: status < 400, status, statusText: "", text: async () => "", json: async () => data });
  window.fetch = async (url, opts = {}) => {
    const u = String(url);
    if (opts.method && opts.method !== "GET") sent.push([opts.method, u, opts.body ? JSON.parse(opts.body) : null]);
    if (u in answers) return answers[u](json);
    if (u.endsWith("/i18n/de.json")) return json(DE);
    if (u === "/api/comfy/managed-status") return json(own);
    if (u === "/api/comfy/setup" || u === "/api/comfy/repair") return json({ job_id: "s1" });
    if (u === "/api/activity") return json({ operations: own.state === "installing" ? [{ id: "s1", kind: "comfy-setup", status: "running" }] : [] });
    if (u === "/api/jobs/s1/events") own = { ...own, state: "installed", installed: true };
    if (u === "/api/jobs/s1/events") return sse([{ type: "line", seq: 1, text: "Installing PyTorch" }, { type: "end", seq: 2, status: "done" }]);
    if (u.startsWith("/api/fs/dirs")) return json({ path: "D:\\c", dirs, files });
    return json({});
  };
  await runScript(window, "window.__c = { applyLanguage, setRights, createComfyCard, resumeComfySetup }; pickDirectory = async () => 'D:\\\\c';");
  await window.__c.applyLanguage("de");
  window.__c.setRights({ may, network_bind: false });
  const log = window.document.getElementById("img-log");
  const jobs = [];
  return { window, sent, log, jobs, installing: () => { own = { ...own, state: "installing" }; },
    finished: () => { own = { ...own, state: "installed", installed: true }; }, broken: () => { own = { ...own, state: "corrupt", installed: false }; },
    card: () => window.document.querySelector(".comfy-card"),
    says: () => [...window.document.querySelectorAll(".comfy-card > h4, .comfy-card > p")].map((p) => p.textContent).filter(Boolean),
    buttons: () => [...window.document.querySelectorAll(".comfy-card button")].map((b) => b.textContent),
    async press(label) {
      [...window.document.querySelectorAll(".comfy-card button")].find((b) => b.textContent === label).click();
      await wait(120);
    },
    async show(event, again = () => jobs.push("again")) {
      const card = window.__c.createComfyCard("image", log, again);
      card.onEvent({ type: "comfy_missing", api_url: URL_, text: "the text", ...event });
      await card.offer();
      return card;
    } };
}

test("each reason has its sentence and only the buttons that help", async () => {
  const p = await page();
  const cases = [
    [NO_START, /^LocaLM weiß nicht, wo Ihr ComfyUI liegt/, ["ComfyUI-Ordner wählen", DE["settings.comfy.setup"], AGAIN]],
    [{ ...NO_START, folder: "D:\\x" }, /^Der Ordner D:\\x enthält keine Datei/, ["ComfyUI-Ordner wählen", DE["settings.comfy.setup"], AGAIN]],
    [{ reason: "held", holder: "python.exe", pid: 7 }, /^Die Adresse http:\/\/127\.0\.0\.1:8188 ist von einem Programm belegt/, [AGAIN]],
    [{ reason: "redirect" }, /leitet auf eine andere Adresse um/, ["Einstellungen öffnen"]],
    [{ reason: "ended", code: 3, detail: "no module" }, /Code 3/, ["Einstellungen öffnen", AGAIN]],
    [{ reason: "ended", own: true, code: 1 }, /^Das eigene ComfyUI von LocaLM wurde beim Starten mit einem Fehler beendet/, ["Einstellungen öffnen", AGAIN]],
    [{ reason: "stopped" }, /^ComfyUI wurde gestoppt, bevor es fertig gestartet war\.$/, [AGAIN]],
    [{ reason: "tooSlow", own: true, seconds: 300 }, /innerhalb von 300 Sekunden/, [AGAIN, "Einstellungen öffnen"]],
    [{ reason: "cannotStart", command: "x.bat" }, /: x\.bat\./, ["Einstellungen öffnen"]],
    [{ reason: "tooSlow", seconds: 300 }, /innerhalb von 300 Sekunden/, [AGAIN, "Einstellungen öffnen"]],
  ];
  for (const [event, sentence, buttons] of cases) {
    await p.show(event);
    assert.equal(p.says()[0], "Es wurde kein Bild erstellt: ComfyUI läuft nicht");
    assert.match(p.says()[1], sentence);
    assert.deepEqual(p.buttons(), buttons, event.reason);
  }
  await p.show({ reason: "ended", code: 3, detail: "no module" });
  assert.equal(p.card().querySelector("details div").textContent, "no module");
  await p.show({ reason: "held", holder: "python.exe", pid: 7 });
  assert.equal(p.card().querySelector("details div").textContent, "python.exe, PID 7");
  assert.equal(p.window.document.querySelectorAll(".comfy-card").length, 1);
});

test("the text line is hidden only when there is a card, and an unknown reason keeps it", async () => {
  const p = await page();
  assert.equal((await p.show(NO_START)).show("the text"), false);
  const other = await p.show({ reason: "something new" });
  assert.equal(other.show("the text"), true);
  assert.equal(p.card() === null, true);
});

test("a person without the right for settings sees the sentence and no button that would refuse", async () => {
  const p = await page({ may: { owner: false, settings: false, models: false, plugins: false } });
  await p.show(NO_START);
  assert.deepEqual(p.buttons(), [AGAIN]);
  assert.ok(p.says().includes(DE["loadNotice.askOwner"]));
  assert.match(p.says()[1], /^LocaLM weiß nicht, wo ComfyUI liegt/);
  assert.doesNotMatch(p.card().textContent, /Einstellungen/);
  await p.show({ reason: "redirect" });
  assert.deepEqual(p.buttons(), []);
});

test("a person who may change settings but is not the owner gets no button for the owner's fields", async () => {
  const p = await page({ may: { owner: false, settings: true, models: true, plugins: false } });
  const opened = [];
  p.window.gotoSetting = (key, plugin) => opened.push([key, plugin]);
  for (const event of [{ reason: "redirect" }, { reason: "cannotStart", command: "x" }]) {
    await p.show(event);
    assert.deepEqual(p.buttons(), []);
    assert.ok(p.says().includes(DE["loadNotice.askOwner"]));
  }
  // Without the owner's facts a searched folder is still said, without its path.
  await p.show({ ...NO_START, no_file: true });
  assert.equal(p.says()[1], DE["comfyCard.why.noFileHidden"]);
  // Without the owner's facts there is no command to show.
  await p.show({ reason: "cannotStart" });
  assert.equal(p.says()[1], DE["comfyCard.why.cannotStartHidden"]);
  assert.ok(p.says().includes(DE["loadNotice.askOwner"]));
  await p.show(NO_START);
  assert.deepEqual(p.buttons(), [DE["settings.comfy.setup"], AGAIN]);
  assert.doesNotMatch(p.card().textContent, /Einstellungen >/);
  await p.show({ reason: "tooSlow", seconds: 30 });
  await p.press("Einstellungen öffnen");
  p.window.__c.setRights({ may: ALL, network_bind: false });
  await p.show({ reason: "redirect" });
  await p.press("Einstellungen öffnen");
  assert.deepEqual(opened, [["comfy_launch_timeout", ""], ["api_url", "image"]]);
});

test("the setup runs on the spot, changes which ComfyUI is used, then the same job starts again", async () => {
  const p = await page({ own: { state: "not_installed", installed: false, target: "user" } });
  await p.show(NO_START);
  assert.ok(p.says().includes(DE["comfyCard.switches"]) && p.says().includes(DE["comfyCard.download"]));
  await p.press(DE["settings.comfy.setup"]);
  assert.deepEqual(p.sent, [["POST", "/api/comfy/setup", null], ["PATCH", "/v1/config", { comfy_target: "own" }]]);
  assert.match(p.log.textContent, /Installing PyTorch/);
  assert.deepEqual(p.jobs, ["again"]);
  assert.equal(p.window.sessionStorage.getItem("localm.comfySetup"), null);
});

test("a setup that runs already is followed, not started a second time", async () => {
  const p = await page({ answers: { "/api/comfy/setup": (json) => {
    p.installing();
    return json({ detail: "A ComfyUI setup is already running." }, 409);
  },
  // The sidebar reads the lines too; the setup goes on until the card follows it.
  "/api/jobs/s1/events": async () => {
    await until(() => p.says().includes(DE["comfyCard.download"]) && !p.buttons().length);
    p.finished();
    return sse([{ type: "line", seq: 1, text: "Installing PyTorch" }, { type: "end", seq: 2, status: "done" }]);
  } } });
  await p.show(NO_START);
  await p.press(DE["settings.comfy.setup"]);
  await until(() => p.jobs.length);
  assert.match(p.log.textContent, /Installing PyTorch/);
  assert.deepEqual(p.jobs, ["again"]);
});

test("an incomplete install is repaired, an unused one is only switched to", async () => {
  const p = await page({ own: { state: "corrupt", installed: false, target: "own" } });
  await p.show({ reason: "unsettled" });
  assert.deepEqual(p.buttons(), [DE["settings.comfy.repair"], AGAIN]);
  assert.ok(p.says().includes(DE["settings.comfy.repairBody"]));
  await p.press(DE["settings.comfy.repair"]);
  assert.deepEqual(p.sent, [["POST", "/api/comfy/repair", null]]);
  const q = await page({ own: { state: "installed", installed: true, target: "user" } });
  await q.show(NO_START);
  await q.press("Eigenes ComfyUI von LocaLM benutzen");
  assert.deepEqual(q.sent, [["PATCH", "/v1/config", { comfy_target: "own" }]]);
  assert.deepEqual(q.jobs, ["again"]);
});

test("a folder without ComfyUI is named and not saved, a right one is saved for this page", async () => {
  const empty = await page({ files: ["readme.txt"] });
  await empty.show(NO_START);
  await empty.press("ComfyUI-Ordner wählen");
  assert.ok(empty.says().some((line) => line.startsWith("D:\\c enthält kein ComfyUI, das LocaLM starten kann. Es wurde nichts gespeichert.")));
  assert.deepEqual([empty.sent, empty.jobs], [[], []]);
  for (const [dirs, saved] of [[[], 0], [["models", ".venv"], 1]]) {
    const source = await page({ files: ["main.py"], dirs });
    await source.show(NO_START);
    await source.press("ComfyUI-Ordner wählen");
    assert.equal(source.sent.length, saved);
  }
  const right = await page({ files: ["Run.bat"] });
  await right.show(NO_START);
  await right.press("ComfyUI-Ordner wählen");
  assert.deepEqual(right.sent, [["POST", "/v1/media/config/image", { workdir: "D:\\c" }]]);
  assert.deepEqual(right.jobs, ["again"]);
});

test("after a reload the setup is shown to its end on the page that began it, and no job starts", async () => {
  const p = await page();
  const cards = () => ["img", "music", "video"].filter((name) =>
    p.window.document.getElementById(`${name}-log`).parentElement.querySelector(".comfy-card"));
  p.installing();
  p.window.sessionStorage.setItem("localm.comfySetup", "image");
  p.window.__c.resumeComfySetup("music", p.window.document.getElementById("music-log"));
  p.window.__c.resumeComfySetup("image", p.log);
  p.window.__c.resumeComfySetup("image", p.log);
  await wait(150);
  assert.deepEqual(cards(), ["img"]);
  assert.match(p.log.textContent, /Installing PyTorch/);
  assert.deepEqual(p.says(), [DE["comfyCard.ready"], DE["comfyCard.pressGenerate"]]);
  assert.deepEqual([p.buttons(), p.sent], [[], []]);
});

test("a setup that another page has finished is used, a lost connection and a failure are said", async () => {
  const done = await page({ answers: { "/api/comfy/setup": (json) => {
    done.finished();
    return json({ detail: "A managed ComfyUI already exists." }, 409);
  } } });
  await done.show(NO_START);
  await done.press(DE["settings.comfy.setup"]);
  assert.deepEqual(done.jobs, ["again"]);
  const lost = await page({ answers: { "/api/jobs/s1/events": () => ({ ok: false, status: 404 }) } });
  await lost.show(NO_START);
  await lost.press(DE["settings.comfy.setup"]);
  assert.ok(lost.says().includes(DE["settings.comfy.noLiveOutput"]));
  assert.deepEqual([lost.jobs, lost.window.sessionStorage.getItem("localm.comfySetup")], [[], "image"]);
  const failed = await page({ answers: { "/api/jobs/s1/events": () => {
    failed.broken();
    return sse([{ type: "line", seq: 1, text: "no space left" }, { type: "end", seq: 2, status: "failed" }]);
  } } });
  await failed.show(NO_START);
  await failed.press(DE["settings.comfy.setup"]);
  assert.deepEqual(failed.buttons(), [DE["settings.comfy.repair"], AGAIN]);
  assert.match(failed.log.textContent, /no space left/);
  const later = await page();
  later.broken();
  later.window.sessionStorage.setItem("localm.comfySetup", "image");
  later.window.__c.resumeComfySetup("image", later.log);
  await wait(120);
  assert.deepEqual(later.buttons(), [DE["settings.comfy.repair"]]);
});

/** The Images page after a job that found no ComfyUI; *extra* are further answers. */
async function failedImage(extra = {}, own = undefined) {
  const p = await page({ own, answers: { "/api/imagine": (json) => json({ job_id: "j1" }),
    "/api/jobs/j1/events": () => sse([{ type: "line", seq: 1, text: "job line" }, { type: "comfy_missing", seq: 2, api_url: URL_, text: "the text", ...NO_START },
      { type: "line", seq: 3, text: "the text" }, { type: "end", seq: 4, status: "failed" }]), ...extra } });
  p.generate = async (prompt) => {
    p.window.document.getElementById("img-prompt").value = prompt;
    p.window.document.getElementById("img-generate").click();
    await wait(250);
  };
  p.made = () => p.sent.filter(([, url]) => url === "/api/imagine").map(([, , body]) => body);
  await p.generate("one");
  return p;
}

test("a new job while the setup runs keeps its own log, and the setup switches and starts nothing later", async () => {
  const gate = {};
  const hold = (name) => new Promise((resolve) => { gate[name] = resolve; });
  const setup = hold("setup");
  let checks = 0;
  const check = hold("check");
  const p = await failedImage({
    "/api/jobs/s1/events": () => {
      const rest = sse([{ type: "line", seq: 1, text: "late setup line" }, { type: "end", seq: 2, status: "done" }]).body.getReader();
      return { ok: true, status: 200, body: { getReader: () => ({ read: async () => { await setup; return rest.read(); } }) } };
    },
    "/api/media/image/preflight": async (json) => { if (++checks === 2) await check; return json({ missing: [] }); },
  }, { state: "not_installed", installed: false, target: "user" });
  await p.press(DE["settings.comfy.setup"]);
  assert.equal(p.says()[0], DE["comfyCard.settingUp"]);
  await p.generate("two");
  gate.setup();
  await wait(150);
  gate.check();
  await wait(300);
  assert.doesNotMatch(p.log.textContent, /late setup line/);
  assert.match(p.log.textContent, /job line/);
  assert.deepEqual(p.made().map((body) => body.prompt), ["one", "two"]);
  assert.ok(!p.sent.some(([method]) => method === "PATCH"));
  assert.equal(p.window.sessionStorage.getItem("localm.comfySetup"), null);
});

test("the same job again does not take a model that was chosen later", async () => {
  const p = await page({ answers: { "/api/imagine": (json) => json({ job_id: "j1" }),
    "/api/jobs/j1/events": () => sse([{ type: "comfy_missing", seq: 1, api_url: URL_, text: "the text", ...NO_START }, { type: "end", seq: 2, status: "failed" }]) } });
  await runScript(p.window, "modelOverrides.image = { 4: { ckpt_name: 'first' } };");
  p.window.document.getElementById("img-prompt").value = "one";
  p.window.document.getElementById("img-generate").click();
  await wait(250);
  await runScript(p.window, "modelOverrides.image[4].ckpt_name = 'later';");
  await p.press(AGAIN);
  await wait(200);
  const models = p.sent.filter(([, url]) => /imagine$|preflight$/.test(url)).map(([, , body]) => body.model_overrides[4].ckpt_name);
  assert.deepEqual(models, ["first", "first", "first", "first"]);
});

test("the three pages hand the reason to the card and start the same job again", async () => {
  for (const [view, press, field, route] of [["img", "img-generate", "img-prompt", "/api/imagine"],
    ["music", "music-generate", "music-tags", "/api/music"], ["video", "video-generate", "video-prompt", "/api/video"]]) {
    const p = await page({ answers: { [route]: (json) => json({ job_id: "j1" }),
      "/api/jobs/j1/events": () => sse([{ type: "comfy_missing", seq: 1, api_url: URL_, text: "the text", ...NO_START },
        { type: "line", seq: 2, text: "the text" }, { type: "end", seq: 3, status: "failed" }]) } });
    const doc = p.window.document;
    doc.getElementById(field).value = "one";
    doc.getElementById(press).click();
    await wait(250);
    assert.ok(p.card(), view);
    assert.doesNotMatch(doc.getElementById(`${view}-log`).textContent, /the text/);
    doc.getElementById(field).value = "two";
    await p.press(AGAIN);
    await wait(200);
    const made = p.sent.filter(([, url]) => url === route).map(([, , body]) => body);
    assert.equal(made.length, 2, view);
    assert.deepEqual(made[1], made[0]);
  }
});

test("without the address no sentence shows one", async () => {
  const p = await page({ may: { ...ALL, owner: false, settings: false } });
  for (const [reason, key] of [["held", "comfyCard.why.heldHidden"], ["redirect", "comfyCard.why.redirectHidden"]]) {
    await p.show({ reason, api_url: undefined, starters: [] });
    assert.ok(p.says().includes(DE[key]), p.says().join(" | "));
  }
  await p.show({ ...NO_START, api_url: undefined });
  assert.ok(!/\{url\}|undefined/.test(p.card().textContent), p.card().textContent);
});
