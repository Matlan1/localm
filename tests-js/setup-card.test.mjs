// SPDX-License-Identifier: AGPL-3.0-or-later
// The setup for another graphics card on the page (app/setup-card.js): one card above the
// failed loads in Chat and Models, a line in Settings and the words of an answer that failed
// for it, all from GET /api/setup-card.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { loadAppWithPages, runScript } from "./harness.mjs";

const NEEDED = { made_for: "an NVIDIA card", effect: "runs on the processor", torch_for: "",
  parts: [{ part: "runtime", gb: 0.6, backend: "amd-rocm" }, { part: "pytorch", gb: 2 }],
  back_to_automatic: ["main_gpu_index"] };
const state = (extra) => ({ owner: true, judged: true, card: "RX 9070 XT", later: false,
  needed: NEEDED, running: null, ready: [], exchanging: false,
  ends: { replies: 0, coder: 0, jobs: 0 }, last: null, ...extra });

/** The page with the server's answer *s*; `.s` changes it, `.posts` has what was sent;
 *  *also* maps other addresses to their answers. */
async function page(s, posted = { status: "started" }, also = {}) {
  const out = { s, posts: [], answer: posted, ok: true };
  const reply = (body, ok = true) => ({ ok, status: ok ? 200 : 503, statusText: "",
    json: async () => body, text: async () => JSON.stringify(body), headers: new Map() });
  out.w = loadAppWithPages({ fetchImpl: async (url, init) => {
    if (also[url]) return reply(typeof also[url] === "function" ? await also[url](init) : also[url]);
    if (String(url) !== "/api/setup-card") return reply({ notices: [] });
    if (init?.method !== "POST") return reply(out.s);
    out.posts.push(JSON.parse(init.body));
    out.onPost?.();
    return reply(out.answer, out.ok);
  } }).window;
  await out.w.pollSetupCard();
  out.box = (id = "chat-load-notice") => out.w.document.getElementById(id);
  out.press = async (label, box = out.box()) => {
    [...box.querySelectorAll("button")].find((b) => b.textContent === label).click();
    for (let i = 0; i < 20; i++) await new Promise((r) => setTimeout(r, 1));
  };
  return out;
}
const buttons = (box) => [...box.querySelectorAll("button")].map((b) => b.textContent);

test("a card that is not used: why, what the setup costs, and one button", async () => {
  const p = await page(state());
  for (const id of ["chat-load-notice", "models-load-notice"]) {
    const text = p.box(id).textContent;
    assert.equal(p.box(id).hidden, false);
    assert.match(text, /Your RX 9070 XT is not used/);
    assert.match(text, /LocaLM was set up for an NVIDIA card\. Models run on the processor, which is much slower\./);
    assert.match(text, /the runtime for models \(about 0\.6 GB\) and PyTorch for HuggingFace models \(2 GB or more\)\./);
    assert.match(text, /Main GPU goes back to "Automatic"\. Models, chats and all other settings stay\./);
    assert.deepEqual(buttons(p.box(id)), ["Set up for this card", "Not now"]);
  }
  await p.press("Set up for this card");
  await p.press("Not now");
  assert.deepEqual(p.posts, [{}, { later: true }]);
});

test("every other case has its own words", async () => {
  const words = async (extra) => (await page(state({ needed: { ...NEEDED, ...extra } }))).box().textContent;
  assert.match(await words({ made_for: "RX 6000 cards", effect: "models stop at the first answer" }),
    /set up for RX 6000 cards\. Models stop at the first answer\./);
  assert.match(await words({ made_for: "the processor", effect: "" }), /set up for the processor\.Setting it up/);
  const torch = { made_for: "", effect: "", torch_for: "an NVIDIA card", back_to_automatic: [] };
  const hf = await words({ ...torch, parts: [{ part: "pytorch", gb: 2 }] });
  assert.match(hf, /not used by HuggingFace models.*installed PyTorch was made for an NVIDIA card/);
  assert.doesNotMatch(hf, /back to automatic/);
  assert.match(await words({ ...torch, parts: [{ part: "comfyui", gb: 2 }] }), /not used by ComfyUI/);
});

test("a card that ran with Vulkan and can have CUDA now", async () => {
  const s = state({ card: "RTX 3060", needed: { ...NEEDED, made_for: "Vulkan", effect: "", back_to_automatic: [],
    parts: [{ part: "runtime", gb: 0.8, backend: "cuda" }] } });
  const p = await page(s);
  assert.match(p.box().textContent, /^LocaLM can now use your RTX 3060 with CUDAIt then usually reads long texts.*ran with Vulkan\.Setting it up downloads the runtime for models \(about 0\.8 GB\)/);
  assert.doesNotMatch(p.box().textContent, /not used|set up for Vulkan/);
  assert.deepEqual(buttons(p.box()), ["Set up for this card", "Not now"]);
  for (const [lang, words] of [["de", /^LocaLM kann Ihre RTX 3060 jetzt mit CUDA nutzenDamit liest LocaLM lange Texte/],
    ["es", /^LocaLM ya puede usar tu RTX 3060 con CUDAAsí suele leer/],
    ["fr", /^LocaLM peut maintenant utiliser votre RTX 3060 avec CUDAIl lit alors/]]) {
    const texts = JSON.parse(readFileSync(new URL(`../localm/plugins/gui/static/i18n/${lang}.json`, import.meta.url), "utf8"));
    const q = await page(s, undefined, { [`/i18n/${lang}.json`]: texts, [`i18n/${lang}.json`]: texts });
    runScript(q.w, "setLanguageReloadOpen(true);");
    await q.w.applyLanguage(lang);
    assert.match(q.box().textContent, words);
  }
});

test("every reason the server can give has words on the page", async () => {
  const { w } = await page(state());
  const src = readFileSync(new URL("../localm/card_fit.py", import.meta.url), "utf8");
  const said = [...src.matchAll(/"((?:an?|the|another) [\w ]*(?:cards?|processor)|Intel graphics)"/g)].map((m) => m[1]);
  assert.ok(said.length >= 6, String(said));
  for (const text of new Set(said)) {
    assert.ok(w.hasKey(`setupCard.madeFor.${text.replace(/\W+/g, "_")}`), text);
  }
});

test("while it runs the card says the step and stays still while its lines change", async () => {
  const running = { part: "runtime", number: 1, of: 2, log: "12 of 598 MB" };
  const p = await page(state({ running }));
  const card = p.box().firstChild;
  assert.match(card.textContent, /Step 1 of 2: the runtime for models\. You can go on using LocaLM meanwhile\./);
  assert.deepEqual(buttons(p.box()), []);
  p.s = state({ running: { ...running, log: "300 of 598 MB" } });
  await p.w.pollSetupCard();
  assert.equal(p.box().firstChild, card);
  assert.match(card.textContent, /300 of 598 MB/);
  p.s = state({ ready: ["runtime", "pytorch"] });
  await p.w.pollSetupCard();
  assert.match(p.box().textContent, /unavailable for a few minutes while it replaces PyTorch/);
  assert.deepEqual(buttons(p.box()), ["Restart now", "Later"]);
  p.s = state({ ready: ["runtime"], later: true });
  await p.w.pollSetupCard();
  assert.equal(p.box().hidden, true);
});

test("a restart names what it ends and asks first", async () => {
  const p = await page(state({ ready: ["runtime"], ends: { replies: 1, coder: 1, jobs: 2 } }),
    { status: "restarting" });
  assert.match(p.box().textContent, /unavailable for a few seconds/);
  const waits = [];
  Object.defineProperty(p.w, "onServerUnreachable", { value: (o) => waits.push(o) });
  await p.press("Restart now");
  const modal = p.w.document.getElementById("modal");
  assert.match(modal.textContent, /This ends what is running now: a reply, a coding task, 2 jobs\./);
  assert.deepEqual(p.posts, []);
  await p.press("Restart now", modal);
  assert.deepEqual(p.posts, [{ restart: true }]);
  assert.equal(waits.length, 1);
});

test("a runtime that is ready without PyTorch is used, and the rest offered again", async () => {
  const last = { status: "left", when: "prepare", part: "pytorch", code: "space", backend: "cuda",
    detail: "the setup needs 10 GB, and 8 GB are free" };
  const p = await page(state({ last, ready: ["runtime"] }));
  assert.match(p.box().textContent, /The runtime for your RX 9070 XT is downloaded, PyTorch for HuggingFace models is not\./);
  assert.match(p.box().textContent, /8 GB are free/);
  assert.deepEqual(buttons(p.box()), ["Restart now", "Later"]);
  p.s = state({ needed: { ...NEEDED, made_for: "", parts: [NEEDED.parts[1]] }, last: { ...last, status: "failed" } });
  await p.w.pollSetupCard();
  assert.match(p.box().textContent, /could not be downloaded\. The runtime for models is done and uses your card\..*8 GB are free/);
  assert.deepEqual(buttons(p.box()), ["Try again", "Not now"]);
});

test("a failure says what was changed, the reason and offers another try", async () => {
  const last = { status: "failed", when: "prepare", part: "pytorch", code: "other", detail: "No connection to repo.amd.com." };
  const p = await page(state({ last }));
  assert.match(p.box().textContent, /PyTorch for HuggingFace models could not be downloaded\. Nothing was changed.*No connection to repo\.amd\.com\./);
  assert.deepEqual(buttons(p.box()), ["Try again", "Not now"]);
  p.s = state({ last: { ...last, when: "exchange", backend: "amd-rocm", detail: "AMD's PyTorch cannot be fetched again: what is left of it "
    + "does not say which AMD cards it was made for; These Python packages are not complete: rocm 7.13.0. Run localm's setup again, which repairs that." } });
  await p.w.pollSetupCard();
  assert.match(p.box().textContent, /could not be exchanged\. The runtime for models is done/);
  assert.match(p.box().textContent, /AMD's PyTorch cannot be downloaded again: .* These packages are not complete: rocm 7\.13\.0\. If LocaLM shows "Repair" in Settings/);
  p.s = state({ last: { ...last, part: "runtime", code: "unusable" } });
  await p.w.pollSetupCard();
  assert.match(p.box().textContent, /The runtime for models could not be exchanged\. Everything is as it was/);
  p.s = state({ last: { ...last, when: "exchange", backend: "" } });
  await p.w.pollSetupCard();
  assert.match(p.box().textContent, /PyTorch for HuggingFace models could not be exchanged\. Everything is as it was/);
  p.s = state({ last: { ...last, when: "exchange", part: "runtime" } });
  await p.w.pollSetupCard();
  assert.match(p.box().textContent, /The runtime for models could not be exchanged\. Everything is as it was/);
  for (const when of ["prepare", "exchange"]) {
    p.s = state({ last: { ...last, when, part: "comfyui" } });
    await p.w.pollSetupCard();
    assert.match(p.box().textContent, /PyTorch of ComfyUI could not be exchanged\. Everything else is done\./);
  }
});

const BRINGS = "Your RX 9070 XT needs another runtime than the one installed. The update brings it along.";
const brings = (yes) => state({ needed: { ...NEEDED, update_brings: yes } });

test("an update that brings the runtime for the card says so below", async () => {
  const check = { available: true, newer: true, latest: "0.3.7", current: "0.3.6", asset: { id: 1 } };
  const also = { "/api/update/check": check };
  const p = await page(brings(true), undefined, also);
  const line = () => p.box("update-card-line")?.textContent;
  assert.equal(line(), undefined);
  await p.w.updateCheck();
  assert.match(p.box("update-status").textContent, /^Update available: 0\.3\.7 \(you have 0\.3\.6\)\.$/);
  assert.equal(line(), BRINGS);
  p.s = brings(false);
  await p.w.pollSetupCard();
  assert.equal(line(), undefined);
  p.s = brings(true);
  await p.w.pollSetupCard();
  assert.equal(line(), BRINGS);
  also["/api/update/check"] = { ...check, newer: false, comparable: true };
  await p.w.updateCheck();
  assert.equal(line(), undefined);
});

test("Choose a version says it too, but not before a downgrade", async () => {
  const rel = (version, direction) => ({ version, direction, installable: true, warnings: [] });
  const p = await page(brings(true), undefined, { "/api/update/releases": { available: true, current: "0.3.6",
    releases: [rel("0.3.7", "newer"), rel("0.3.6", "same"), rel("0.3.5", "older")] } });
  await p.w.updateListVersions();
  const select = p.box("update-version-select");
  for (const [version, said] of [["0.3.7", true], ["0.3.6", true], ["0.3.5", false]]) {
    select.value = version;
    select.onchange();
    assert.equal(p.box("update-version-info").textContent.includes(BRINGS), said, version);
  }
});

const KEPT = "The runtime for models (cuda, b13361) was not updated: LocaLM did not find its graphics card.";
const NOTE = "kept the cuda runtime b13361: no graphics card it can use is in this PC now. "
  + "When the card is back: localm setup-llama --backend cuda --force";
const parts = (note, back) => ({ consistent: true, problems: [], last_steps: note ? [{ part: "update", note }] : [],
  runtime_to_update: back ? { backend: "cuda", build: "b13361" } : null });

test("a runtime kept without its card is updated here once the card is back", async () => {
  const sent = [];
  const also = { "/api/update/parts": parts(NOTE + "\nkept your PyTorch 2.9", false) };
  const p = await page(state(), undefined, also);
  const steps = p.box("update-parts-steps");
  await p.w.updatePartsCheck();
  assert.equal(steps.textContent, `${KEPT} Once the card is back, update it here.\nkept your PyTorch 2.9`);
  assert.deepEqual(buttons(steps), []);
  for (const note of [NOTE, ""]) {
    also["/api/update/parts"] = parts(note, true);
    await p.w.updatePartsCheck();
    assert.equal(p.box("app-parts-block").hidden, false);
    assert.equal(steps.textContent, `${KEPT} Once the card is back, update it here.Update the runtime`);
  }
  let end;
  also["/api/runtime/update"] = (init) => { sent.push(JSON.parse(init.body)); return new Promise((_ok, no) => { end = no; }); };
  await p.press("Update the runtime", steps);
  await p.w.updatePartsCheck();
  await p.press("Update the runtime", steps);
  assert.deepEqual(sent, [{}]);
  end(new Error("not started"));
  for (let i = 0; i < 50 && steps.querySelector("button").disabled; i++) await new Promise((r) => setTimeout(r, 5));
  assert.equal(steps.querySelector("button").disabled, false);
  p.w.setRights({ may: { settings: false } });
  await p.w.updatePartsCheck();
  assert.deepEqual(buttons(steps), []);
  also["/api/update/parts"] = parts("", false);
  await p.w.updatePartsCheck();
  assert.equal(p.box("app-parts-block").hidden, true);
});

test("a runtime kept beside another maker's card names no command", async () => {
  const p = await page(state());
  assert.equal(p.w.pageText(NOTE.replace("When the card is back", "For the card that is here")
    .replace("--backend cuda", "--backend amd-rocm")).trim(), KEPT);
});

test("parts another program held are still there, and Try again restarts", async () => {
  const p = await page(state({ ready: ["pytorch"], last: { status: "failed", when: "exchange",
    part: "pytorch", code: "held", detail: "python (pid 7)" } }), { status: "nothing" });
  assert.match(p.box().textContent, /could not be exchanged.*python \(pid 7\)/);
  await p.press("Try again");
  assert.deepEqual(p.posts, [{ restart: true }]);
});

test("who may not set it up sees why, and no button", async () => {
  const p = await page(state({ owner: false, ends: null }));
  assert.deepEqual(buttons(p.box()), []);
  const asks = /Only the person who runs this LocaLM can fix this/;
  assert.match(p.box().textContent, asks);
  assert.match(p.box("runtime-setup-card").textContent, asks);
  p.s = state({ owner: false, ends: null, running: { part: "pytorch", number: 2, of: 2, log: "" } });
  await p.w.pollSetupCard();
  assert.match(p.box().textContent, /Step 2 of 2/);
  assert.doesNotMatch(p.box().textContent, asks);
});

test("what the card does not show redraws nothing", async () => {
  const p = await page(state());
  const card = p.box().firstChild;
  p.s = state({ ends: { replies: 3, coder: 0, jobs: 1 }, last: { status: "stale" } });
  await p.w.pollSetupCard();
  assert.equal(p.box().firstChild, card);
});

test("a click that fails says why and can be repeated", async () => {
  const p = await page(state());
  p.ok = false;
  p.answer = { detail: "Its log says why." };
  await p.press("Set up for this card");
  assert.match(p.w.document.body.textContent, /The setup did not start: Its log says why\./);
  assert.equal(p.box().querySelector("button").disabled, false);
});

test("a card without a clear name is called graphics card", async () => {
  const p = await page(state({ card: "graphics card" }));
  assert.match(p.box().textContent, /Your graphics card is not used/);
});

test("nothing to say shows nothing, also with a failed load beside it", async () => {
  for (const s of [state({ needed: null }), state({ judged: false }), state({ later: true }), { odd: 1 }]) {
    const p = await page(s);
    assert.equal(p.box().hidden, true, JSON.stringify(s));
  }
  const p = await page(state());
  p.w.applyLoadNotices([{ model: "Big", code: "refused", reason: "ran out of memory", at: 1, owner: true }]);
  assert.equal(p.box().children.length, 2);
  assert.match(p.box().firstChild.textContent, /is not used/);
});

test("Settings keeps the line and the button after Not now", async () => {
  const p = await page(state({ later: true }));
  const line = p.box("runtime-setup-card");
  assert.equal(line.hidden, false);
  assert.match(line.textContent, /Your RX 9070 XT is not used: LocaLM was set up for an NVIDIA card and runs on the processor\./);
  assert.deepEqual(buttons(line), ["Set up for this card"]);
});

test("an answer that failed for the card says so and offers the setup", async () => {
  const p = await page(state({ needed: { ...NEEDED, made_for: "RX 6000 cards", effect: "models stop at the first answer" } }));
  const failed = "[inference error: Native inference fault. Your RX 9070 XT is not used: LocaLM was set up for RX 6000 cards and models stop at the first answer. Set it up for this card: localm setup-card Native fault: Aborted.]";
  const messages = [{ role: "user", content: "hi" }, { role: "assistant", content: failed, failed: true },
    { role: "assistant", content: "[inference error: other]", failed: true }];
  p.w.eval(`chat.conversations = [${JSON.stringify({ id: "c1", title: "t", messages })}]; chat.activeId = "c1"; renderChat();`);
  const rows = [...p.w.document.querySelectorAll("#chat-messages .msg-row")];
  assert.match(rows[1].textContent, /No answer: your RX 9070 XT is not used\. LocaLM was set up for RX 6000 cards, and models stop at the first answer\./);
  assert.doesNotMatch(rows[1].textContent, /inference error|setup-card/);
  assert.ok(buttons(rows[1]).includes("Set up for this card"));
  assert.match(rows[2].textContent, /inference error: other/);
});

test("the page says once that the setup is done", async () => {
  const p = await page(state({ needed: null, last: { status: "done", backend: "amd-rocm" } }));
  const toasts = () => (p.w.document.body.textContent.match(/LocaLM is set up for your RX 9070 XT\./g) || []).length;
  assert.equal(toasts(), 0);
  const done = p.s;
  p.s = state();
  await p.w.pollSetupCard();
  const running = { running: { part: "comfyui", number: 1, of: 1, log: "" } };
  p.onPost = () => { p.s = state(running); };
  await p.press("Set up for this card");
  for (const between of [running, { ready: ["runtime"] }]) {
    p.s = state({ ...between, last: done.last });
    await p.w.pollSetupCard();
    assert.equal(toasts(), 0);
  }
  p.s = done;
  await p.w.pollSetupCard();
  await p.w.pollSetupCard();
  assert.equal(toasts(), 1);
});

// ---------------------------------------------------------------- a card without its driver
const DRIVER = "There is an NVIDIA card in this PC, but Windows has no working driver for it. "
  + "Install its driver and start LocaLM again, then LocaLM can use the card.";
const RESTART = "There is an AMD card in this PC, but Windows uses its driver only after a restart. "
  + "Restart the PC, then LocaLM can use the card.";
const bare = (extra) => state({ card: "graphics card", needed: null, driver: DRIVER, ...extra });

test("a card without its driver is named, and no setup is offered", async () => {
  const p = await page(bare(), { status: "later" });
  for (const id of ["chat-load-notice", "models-load-notice"]) {
    assert.equal(p.box(id).querySelector("h4").textContent, "A graphics card is not used yet");
    assert.equal(p.box(id).querySelector(".load-notice-reason").textContent, DRIVER);
    assert.deepEqual(buttons(p.box(id)), ["Not now"]);
  }
  assert.equal(p.box("runtime-setup-card").textContent, `A graphics card is not used yet: ${DRIVER}`);
  p.onPost = () => { p.s = bare({ later: true }); };
  await p.press("Not now");
  assert.deepEqual(p.posts, [{ later: true }]);
  assert.equal(p.box().hidden, true);
  assert.equal(p.box("runtime-setup-card").hidden, false);
});

test("somebody who is not the owner reads it without a button", async () => {
  const p = await page(bare({ owner: false }));
  assert.deepEqual(buttons(p.box()), []);
  assert.equal(p.box().querySelector("p.sub"), null);
});

test("a card that can be set up comes first", async () => {
  assert.match((await page(state({ driver: DRIVER }))).box().textContent, /Your RX 9070 XT is not used/);
});

test("both sentences are in the language of the page", async () => {
  const p = await page(bare());
  assert.equal(p.w.pageText(RESTART), RESTART);
  for (const [lang, missing, restart] of [
    ["de", /Grafikkarte von NVIDIA.*keinen funktionierenden Treiber/, /Grafikkarte von AMD.*erst nach einem Neustart/],
    ["es", /tarjeta gráfica de NVIDIA.*controlador/, /tarjeta gráfica de AMD.*hasta reiniciar/],
    ["fr", /carte graphique NVIDIA.*pilote/, /carte graphique AMD.*redémarrage/]]) {
    const words = JSON.parse(readFileSync(new URL(`../localm/plugins/gui/static/i18n/${lang}.json`, import.meta.url), "utf8"));
    const q = await page(bare(), undefined, { [`/i18n/${lang}.json`]: words, [`i18n/${lang}.json`]: words });
    runScript(q.w, "setLanguageReloadOpen(true);");
    await q.w.applyLanguage(lang);
    assert.match(q.w.pageText(DRIVER), missing);
    assert.match(q.w.pageText(RESTART), restart);
    assert.match(q.box().textContent, missing);
  }
});

test("a runtime kept because the driver was missing says that", async () => {
  const note = "kept the cuda runtime b1: Linux has no working driver for its graphics card. "
    + "Once it has one: localm setup-llama --backend cuda --force";
  const kept = "The runtime for models (cuda, b1) was not updated: its graphics card had no working driver. "
    + "Once the driver is installed, update it here.";
  const answer = (steps, driver) => ({ consistent: true, problems: [], last_steps: steps,
    runtime_to_update: driver ? { backend: "cuda", build: "b1", driver } : null });
  const also = { "/api/update/parts": answer([{ part: "update", state: "", note }], false) };
  const p = await page(state(), undefined, also);
  await p.w.updatePartsCheck();
  assert.equal(p.box("update-parts-steps").textContent, kept);
  also["/api/update/parts"] = answer([], true);
  await p.w.updatePartsCheck();
  assert.equal(p.box("update-parts-steps").textContent, `${kept}Update the runtime`);
});

const MOVED = [{ number: 0, card: "RTX 3060", before: 1 }];
const quiet = (extra) => state({ needed: null, ...extra });

test("a chosen card with another number is said until it was read", async () => {
  const p = await page(quiet({ moved: MOVED }));
  assert.match(p.box().textContent, /other numbers now.*still uses the card you chose: RTX 3060\. Its number is now 0, before it was 1\.Under Settings > Model/);
  assert.deepEqual(buttons(p.box("models-load-notice")), ["OK"]);
  p.s = quiet({ moved: [{ number: 1, card: "RTX 4090", was: "RTX 3060" }] });
  await p.w.pollSetupCard();
  assert.match(p.box().textContent, /Number 1, which you chose, is now your RTX 4090\. Before it was your RTX 3060\.Under Settings > Model/);
  p.onPost = () => { p.s = quiet({ moved: [] }); };
  await p.press("OK");
  assert.equal(p.box().hidden, true);
  assert.deepEqual(p.posts, [{ moved: true }]);
});

test("the news about numbers waits for the setup of a card, not for one that was put off", async () => {
  assert.equal((await page(state({ moved: MOVED }))).box().firstElementChild.dataset.setup, "offer");
  assert.equal((await page(state({ moved: MOVED, later: true }))).box().firstElementChild.dataset.setup, "moved");
});

test("the news about numbers is in the language of the page", async () => {
  for (const lang of ["de", "es", "fr"]) {
    const table = JSON.parse(readFileSync(new URL(`../localm/plugins/gui/static/i18n/${lang}.json`, import.meta.url), "utf-8"));
    for (const key of ["gpuMoved.card", "gpuMoved.number"]) {
      assert.match(table[key], /\{number\}/);
      assert.match(table[key], /\{card\}/);
      assert.match(table[key], key.endsWith("card") ? /\{before\}/ : /\{was\}/);
    }
  }
});

const GONE = [{ number: 2, card: "RTX A4000", missing: 1 }];
const THERE = [{ number: 0, name: "RTX 4090", total: 24 * 2 ** 30 }, { number: 3, name: "", total: 0 }];

test("without any chosen card the page offers another one or all, and starts nothing by itself", async () => {
  const p = await page(quiet({ moved: GONE, choose: THERE }));
  for (const id of ["chat-load-notice", "models-load-notice"]) {
    assert.match(p.box(id).textContent, /^Your chosen graphics card is missing.*your RTX A4000 \(GPU 1\) and cannot find it\./);
    assert.deepEqual([...p.box(id).querySelectorAll("option")].map((o) => o.textContent), ["GPU 0: RTX 4090 (24 GB)", "GPU 3"]);
    assert.deepEqual(buttons(p.box(id)), ["Use this card", "Use all cards"]);
  }
  assert.deepEqual(p.posts, []);
  let shown = 0;
  p.w.document.addEventListener("cardschosen", () => { shown += 1; });
  p.box().querySelector("select").value = "3";
  await p.press("Use this card");
  await p.press("Use all cards");
  assert.deepEqual(p.posts, [{ card: 3 }, { all_cards: true }]);
  assert.equal(shown, 2, "the settings page is told");
});

test("chosen cards that cannot be told right now are not called missing", async () => {
  const unclear = (...numbers) => numbers.map((n) => ({ number: n, card: "RTX A4000", missing: n, unclear: true }));
  const p = await page(quiet({ moved: unclear(1), choose: THERE }));
  assert.match(p.box().textContent, /^LocaLM cannot tell right now which graphics card is GPU 1LocaLM uses another card only if you choose it here\./);
  assert.deepEqual(buttons(p.box()), ["Use this card", "Use all cards"]);
  assert.match((await page(quiet({ moved: unclear(0, 1), choose: THERE }))).box().textContent, /which graphics cards are GPU 0 and GPU 1/);
});

test("a single card that is there is offered by its name, none leaves the way to all", async () => {
  const one = await page(quiet({ moved: [...GONE, { number: 4, card: "", missing: 4 }], choose: THERE.slice(0, 1) }));
  assert.match(one.box().textContent, /^Your chosen graphics cards are missing.*your RTX A4000 \(GPU 1\) and GPU 4 and cannot find them\./);
  assert.deepEqual(buttons(one.box()), ["Use GPU 0 (RTX 4090)"]);
  await one.press("Use GPU 0 (RTX 4090)");
  assert.deepEqual(one.posts, [{ card: 0 }]);
  assert.deepEqual(buttons((await page(quiet({ moved: GONE, choose: [] }))).box()), ["Use all cards"]);
});

test("a choice that cannot be saved is said, and the notice stays", async () => {
  const p = await page(quiet({ moved: GONE, choose: THERE }), { detail: "GPU 0 is not there." });
  p.ok = false;
  await p.press("Use this card");
  assert.match(p.w.document.body.textContent, /The choice was not saved: GPU 0 is not there\./);
  assert.equal(p.box().firstElementChild.dataset.setup, "missing");
});

test("one of several chosen cards is missing: said once, with OK", async () => {
  const p = await page(quiet({ moved: [...GONE, { number: 0, card: "RTX 3060", before: 1 }], choose: null, others: [0, 3] }));
  assert.match(p.box().textContent, /^One of your chosen graphics cards is missing.*your RTX A4000 \(GPU 1\) and goes on with the others you chose: GPU 0 and GPU 3\..*other numbers now/);
  assert.deepEqual(buttons(p.box()), ["OK"]);
  await p.press("OK");
  assert.deepEqual(p.posts, [{ moved: true }]);
});

test("the notice about a missing card goes before the setup for another card", async () => {
  assert.equal((await page(state({ moved: GONE, choose: THERE }))).box().firstElementChild.dataset.setup, "missing");
});

test("the page asks again while the numbers of the cards are compared", async () => {
  const p = await page(quiet({ comparing: true, moved: [] }));
  const waits = [];
  p.w.setTimeout = (f, ms) => (f.name === "pollSetupCard" && waits.push(ms), 0);
  await p.w.pollSetupCard();
  assert.equal(waits.at(-1), 2000);
  p.s = quiet({ comparing: false, moved: [] });
  await new Promise((r) => setTimeout(r, 30));
  waits.length = 0;
  await p.w.pollSetupCard();
  assert.deepEqual(waits, [30000]);
});
