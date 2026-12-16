// SPDX-License-Identifier: AGPL-3.0-or-later
// The Music page's ACE-Step v1 controls whose value the sampler would ignore are disabled with
// their reason, left out of the request, and "reuse" of a past track restores every option.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { loadAppWithPages, runScript } from "./harness.mjs";

const CASES = JSON.parse(readFileSync(
  fileURLToPath(new URL("./fixtures/acestep-v1-inert-cases.json", import.meta.url)), "utf8"));
const V1 = { name: "ace_step_v1_3.5b", file: "ace_step_v1_3.5b.safetensors", engine: "acestep-v1", whole: true };
const DIT15 = { name: "dit15", file: "dit15.gguf" };

function setup({ current = {}, currentEngine = "" } = {}) {
  const calls = [];
  const fetchImpl = async (url, opts = {}) => {
    const u = String(url);
    calls.push({ url: u, opts });
    const ok = (body) => ({ ok: true, status: 200, json: async () => body, text: async () => "" });
    if (u.startsWith("/api/music/native-models")) {
      return ok({ components: { dit: [V1, DIT15], text_encoder: [], vae: [], lm: [] }, unsupported: [], current,
        current_engine: currentEngine });
    }
    if (u.startsWith("/api/music/backend")) {
      return ok({ choice: "auto", active: "native", native: { models: {}, missing: [], runtime: {} } });
    }
    if (u.startsWith("/api/music/native-workflows")) return ok({ workflows: [] });
    if (u === "/api/music") return ok({ job_id: "j1" });
    return ok({});
  };
  const app = loadAppWithPages({ fetchImpl });
  const win = app.window;
  const $ = (id) => win.document.getElementById(id);
  const pick = async (dit) => {
    runScript(win, `globalThis.__p = (async () => { await refreshMusicBackend(); await musicModelPicker.setModels({ dit: '${dit}' }); })();`);
    await win.__p;
  };
  const set = (id, value) => {
    const node = $(id);
    if (node.type === "checkbox") node.checked = value; else node.value = value;
    node.dispatchEvent(new win.Event("input", { bubbles: true }));
  };
  const fields = () => { runScript(win, "globalThis.__f = JSON.stringify(musicV1Fields());"); return JSON.parse(win.__f); };
  const reuse = (meta) => runScript(win, `reuseMusicItem({ meta: ${JSON.stringify(meta)} });`);
  return { win, calls, $, pick, set, fields, reuse };
}

const tick = () => new Promise((r) => setTimeout(r, 0));

test("the page's rules give the same ignored inputs as the engine's for every shared case", async () => {
  const { win } = setup();
  for (const c of CASES) {
    runScript(win, `globalThis.__r = JSON.stringify(v1InertFields(${JSON.stringify(c.given)}, false, ${!!c.lyrics_blank}));`);
    assert.deepEqual(JSON.parse(win.__r), c.inert, c.name);
  }
});

test("a step list disables the step count, which then stays out of the request", async () => {
  const { win, calls, $, pick, set, fields } = setup();
  await pick("ace_step_v1_3.5b");
  set("music-steps", "20");
  assert.equal($("music-steps").disabled, false);
  set("music-v1-oss-steps", "4, 8, 12");
  assert.equal($("music-steps").disabled, true);
  assert.match($("music-steps").title, /step count is ignored while a step list is set/);
  assert.match($("music-v1-inert-note").textContent, /step count is ignored while a step list is set/);
  assert.equal($("music-v1-inert-note").hidden, false);
  assert.deepEqual(fields().acestep_v1, { oss_steps: "4, 8, 12" });
  $("music-tags").value = "lofi";
  $("music-generate").click();
  await tick(); await tick();
  const body = JSON.parse(calls.find((c) => c.url === "/api/music").opts.body);
  assert.equal(body.steps, undefined);
  assert.equal(body.acestep_v1.oss_steps, "4, 8, 12");
  set("music-v1-oss-steps", "");
  assert.equal($("music-steps").disabled, false);
  assert.equal($("music-v1-inert-note").hidden, true);
});

test("text and lyric guidance above 1 disable the scale, type, decay and minimum", async () => {
  const { $, pick, set, fields } = setup();
  await pick("ace_step_v1_3.5b");
  set("music-cfg", "9");
  set("music-v1-guidance-type", "cfg");
  set("music-v1-text-guidance", "2.5");
  assert.equal($("music-cfg").disabled, false, "one of the two scales does not make the double condition");
  assert.match($("music-v1-inert-note").textContent, /work together/);
  assert.equal($("music-v1-text-guidance").disabled, false);
  set("music-v1-lyric-guidance", "3");
  for (const id of ["music-cfg", "music-v1-guidance-type", "music-v1-decay", "music-v1-min-guidance"]) {
    assert.equal($(id).disabled, true, id);
    assert.match($(id).title, /text and lyric guidance are both above 1/, id);
  }
  for (const id of ["music-v1-interval", "music-v1-text-guidance", "music-v1-lyric-guidance", "music-v1-omega"]) {
    assert.equal($(id).disabled, false, id);
  }
  assert.deepEqual(fields().acestep_v1, { text_guidance: 2.5, lyric_guidance: 3 });
});

test("pingpong disables omega, a decay of zero disables the minimum, lyric weakening off disables the tag one", async () => {
  const { $, pick, set, fields } = setup();
  await pick("ace_step_v1_3.5b");
  set("music-v1-omega", "5");
  assert.equal($("music-v1-omega").disabled, false);
  set("music-v1-sampler", "pingpong");
  assert.equal($("music-v1-omega").disabled, true);
  assert.equal(fields().acestep_v1, undefined);
  set("music-v1-sampler", "heun");
  assert.equal($("music-v1-omega").disabled, false);
  assert.equal($("music-v1-min-guidance").disabled, true, "no decay set");
  set("music-v1-decay", "0.4");
  assert.equal($("music-v1-min-guidance").disabled, false);
  set("music-v1-erg-lyric", false);
  assert.equal($("music-v1-erg-tag").disabled, true);
  set("music-v1-erg-tag", false);
  assert.deepEqual(fields().acestep_v1, { omega: 5, guidance_decay: 0.4, erg_lyric: false });
});

test("a guidance scale of 1 disables the other guidance controls and another engine enables everything", async () => {
  const { $, pick, set } = setup();
  await pick("ace_step_v1_3.5b");
  set("music-cfg", "1");
  for (const id of ["music-v1-guidance-type", "music-v1-interval", "music-v1-decay", "music-v1-min-guidance",
    "music-v1-text-guidance", "music-v1-lyric-guidance", "music-v1-erg-diffusion"]) {
    assert.equal($(id).disabled, true, id);
  }
  assert.equal($("music-cfg").disabled, false);
  await pick("dit15");
  for (const id of ["music-steps", "music-cfg", "music-v1-guidance-type", "music-v1-interval", "music-v1-omega"]) {
    assert.equal($(id).disabled, false, id);
    assert.equal($(id).title, "", id);
  }
  assert.equal($("music-v1-inert-note").hidden, true);
});

const PAST = {
  tags: "lofi", lyrics: "la", duration_seconds: 20, seed: 11, steps: 24, cfg: 7, shift: 2, lyrics_strength: 1,
  acestep_v1: {},
};
const REUSE_CASES = [
  ["no option", {}, {}],
  ["the heun sampler", { scheduler: "heun" }, { "music-v1-sampler": "heun" }],
  ["the cfg guidance type", { guidance_type: "cfg" }, { "music-v1-guidance-type": "cfg" }],
  ["an omega scale", { omega: 6 }, { "music-v1-omega": "6" }],
  ["a guidance interval", { guidance_interval: 0.7 }, { "music-v1-interval": "0.7" }],
  ["a guidance decay with a minimum", { guidance_decay: 0.4, min_guidance: 2 },
   { "music-v1-decay": "0.4", "music-v1-min-guidance": "2" }],
  ["text and lyric guidance", { text_guidance: 2.5, lyric_guidance: 3 },
   { "music-v1-text-guidance": "2.5", "music-v1-lyric-guidance": "3" }],
  ["the tag weakening off", { erg_tag: false }, { "music-v1-erg-tag": false }],
  ["the lyric weakening off", { erg_lyric: false }, { "music-v1-erg-lyric": false }],
  ["the attention weakening off", { erg_diffusion: false }, { "music-v1-erg-diffusion": false }],
  ["a step list", { oss_steps: [4, 8, 12] }, { "music-v1-oss-steps": "4, 8, 12", "music-steps": "" }],
];
const BLANK = { "music-v1-sampler": "", "music-v1-guidance-type": "", "music-v1-omega": "",
  "music-v1-interval": "", "music-v1-decay": "", "music-v1-min-guidance": "", "music-v1-text-guidance": "",
  "music-v1-lyric-guidance": "", "music-v1-lyrics-strength": "", "music-v1-erg-tag": true,
  "music-v1-erg-lyric": true, "music-v1-erg-diffusion": true, "music-v1-oss-steps": "", "music-steps": "24" };

function reading($, id) { return $(id).type === "checkbox" ? $(id).checked : $(id).value; }

for (const [name, options, expected] of REUSE_CASES) {
  test(`reuse of a track made with ${name} fills that option and leaves every other one at its default`, async () => {
    const { $, pick, reuse } = setup();
    await pick("ace_step_v1_3.5b");
    reuse({ ...PAST, acestep_v1: { scheduler: "euler", guidance_type: "apg", omega: 10, ...options } });
    for (const [id, want] of Object.entries({ ...BLANK, ...expected })) {
      assert.equal(reading($, id), want, `${name}: ${id}`);
    }
    assert.equal($("music-tags").value, "lofi");
    assert.equal($("music-seed").value, "11");
    assert.equal($("music-cfg").value, "7");
  });
}

test("reuse of a track with a lyrics strength fills it, and reuse of a plain track after it clears every option", async () => {
  const { $, pick, set, reuse } = setup();
  await pick("ace_step_v1_3.5b");
  reuse({ ...PAST, lyrics_strength: 1.5, acestep_v1: { scheduler: "heun", omega: 6, guidance_interval: 0.7,
    guidance_decay: 0.4, min_guidance: 2, erg_tag: false, oss_steps: [4, 8] } });
  assert.equal($("music-v1-lyrics-strength").value, "1.5");
  assert.equal($("music-steps").disabled, true);
  reuse({ ...PAST, acestep_v1: {} });
  for (const [id, want] of Object.entries(BLANK)) assert.equal(reading($, id), want, id);
  for (const id of ["music-steps", "music-v1-omega", "music-v1-min-guidance"]) {
    assert.equal($(id).disabled, id === "music-v1-min-guidance", id);
  }
  set("music-v1-decay", "0.2");
  assert.equal($("music-v1-min-guidance").disabled, false);
});

test("a reused track generates the same request values as the track recorded", async () => {
  const { calls, $, pick, reuse } = setup();
  await pick("ace_step_v1_3.5b");
  const recorded = { scheduler: "heun", guidance_type: "cfg_star", omega: 6, guidance_interval: 0.7,
    guidance_decay: 0.4, min_guidance: 2, erg_tag: false, erg_diffusion: false };
  reuse({ ...PAST, acestep_v1: recorded });
  $("music-generate").click();
  await tick(); await tick();
  const body = JSON.parse(calls.find((c) => c.url === "/api/music").opts.body);
  assert.equal(body.sampler_name, "heun");
  assert.deepEqual(body.acestep_v1, { guidance_type: "cfg_star", omega: 6, guidance_interval: 0.7,
    guidance_decay: 0.4, min_guidance: 2, erg_tag: false, erg_diffusion: false });
  assert.equal(body.steps, 24);
  assert.equal(body.cfg, 7);
});

test("the lyrics strength is greyed while the lyrics are empty and enabled once they have words", async () => {
  const { $, pick, set, fields } = setup();
  await pick("ace_step_v1_3.5b");
  set("music-v1-lyrics-strength", "1.5");
  assert.equal($("music-v1-lyrics-strength").disabled, true);
  assert.match($("music-v1-lyrics-strength").title, /lyrics strength is ignored without lyrics/);
  assert.equal(fields().lyrics_strength, undefined);
  set("music-lyrics", "[verse]\nneon lights");
  assert.equal($("music-v1-lyrics-strength").disabled, false);
  assert.equal(fields().lyrics_strength, 1.5);
});

test("the page takes the engine from the server when the settings name the checkpoint by path, and from the pick otherwise", async () => {
  const byPath = setup({ current: { dit: "ace_step_v1_3.5b.safetensors" }, currentEngine: "acestep-v1" });
  runScript(byPath.win, "globalThis.__p = refreshMusicBackend().then(() => musicModelPicker.refresh());");
  await byPath.win.__p;
  assert.equal(byPath.win.document.getElementById("music-v1-sampler").closest(".music-v1-only").hidden, false);
  runScript(byPath.win, "globalThis.__v = musicModelPicker.isV1();");
  assert.equal(byPath.win.__v, true);

  const picked = setup();
  await picked.pick("ace_step_v1_3.5b");
  runScript(picked.win, "globalThis.__v = musicModelPicker.isV1();");
  assert.equal(picked.win.__v, true);

  const none = setup({ current: { dit: "dit15" }, currentEngine: "" });
  runScript(none.win, "globalThis.__p = refreshMusicBackend().then(() => musicModelPicker.refresh());");
  await none.win.__p;
  runScript(none.win, "globalThis.__v = musicModelPicker.isV1();");
  assert.equal(none.win.__v, false);
});
