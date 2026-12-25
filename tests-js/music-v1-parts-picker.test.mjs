// SPDX-License-Identifier: AGPL-3.0-or-later
// The Music page's model picker for ACE-Step v1 from parts and ACE-Step 1.5 from
// .safetensors: which slots take a model for each kind of diffusion model, which models
// each slot lists, the notes it shows, and what a job sends.
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

const AIO = { name: "aio", file: "aio.safetensors", engine: "acestep-v1", whole: true };
const PARTS = { name: "transformer", file: "ace_step_transformer", engine: "acestep-v1" };
const LONELY = { name: "lonely", file: "t.safetensors", engine: "acestep-v1",
  missing: ["DCAE autoencoder", "vocoder"] };
const DIT15 = { name: "dit15", file: "dit15.gguf" };
const ST15 = { name: "st15", file: "acestep-v15-turbo", convert: true };
const NOCFG = { name: "nocfg", file: "acestep_v1.5_turbo.safetensors", convert: true,
  variant_needed: true, variant_guess: "turbo" };
const BLANK = { name: "blank", file: "dit.safetensors", convert: true, variant_needed: true,
  variant_guess: null };
const COMPONENTS = {
  dit: [AIO, PARTS, LONELY, DIT15, ST15, NOCFG, BLANK],
  text_encoder: [{ name: "umt5", file: "umt5-base", engine: "acestep-v1" }, { name: "qwen", file: "qwen.gguf" }],
  vae: [{ name: "dcae", file: "music_dcae_f8c8", engine: "acestep-v1" }, { name: "vae15", file: "vae.gguf" }],
  lm: [{ name: "planner", file: "lm.gguf" }],
  vocoder: [{ name: "voc", file: "music_vocoder", engine: "acestep-v1" }],
};

function setup(extra = {}) {
  const fetchImpl = async (url) => {
    const u = String(url);
    const ok = (body) => ({ ok: true, status: 200, json: async () => body, text: async () => "" });
    if (u.startsWith("/api/music/native-models")) {
      return ok({ components: COMPONENTS, unsupported: [], current: {}, current_engine: "",
        current_kind: "", ...extra });
    }
    if (u.startsWith("/api/music/backend")) {
      return ok({ choice: "auto", active: "native", native: { models: {}, missing: [], runtime: {} } });
    }
    if (u.startsWith("/api/music/native-workflows")) return ok({ workflows: [] });
    return ok({});
  };
  const app = loadAppWithPages({ fetchImpl });
  return app.window;
}

async function pick(win, models) {
  runScript(win, `globalThis.__p = (async () => { await refreshMusicBackend(); await musicModelPicker.setModels(${JSON.stringify(models)}); })();`);
  await win.__p;
}

function slots(win) {
  const out = {};
  for (const sel of win.document.querySelectorAll("#music-native-models select[data-slot]")) {
    out[sel.dataset.slot] = {
      disabled: sel.disabled,
      options: [...sel.options].map((o) => o.value).filter(Boolean),
    };
  }
  return out;
}

const text = (win, cls) => [...win.document.querySelectorAll(`#music-native-models .${cls}`)]
  .map((n) => n.textContent).join(" ");

test("a v1 transformer enables its part slots with the v1 parts only and greys out the planner", async () => {
  const win = setup();
  await pick(win, { dit: "transformer", text_encoder: "umt5", vae: "dcae", vocoder: "voc", lm: "planner" });
  const s = slots(win);
  assert.deepEqual(s.text_encoder, { disabled: false, options: ["umt5"] });
  assert.deepEqual(s.vae, { disabled: false, options: ["dcae"] });
  assert.deepEqual(s.vocoder, { disabled: false, options: ["voc"] });
  assert.equal(s.lm.disabled, true);
  runScript(win, "globalThis.__c = musicModelPicker.choice(); globalThis.__v = musicModelPicker.isV1();");
  assert.deepEqual(JSON.parse(JSON.stringify(win.__c)),
    { native_models: { dit: "transformer", text_encoder: "umt5", vae: "dcae", vocoder: "voc" } });
  assert.equal(win.__v, true);
});

test("the all-in-one checkpoint greys out every other slot and sends only the DiT", async () => {
  const win = setup();
  await pick(win, { dit: "aio", vocoder: "voc" });
  const s = slots(win);
  for (const key of ["text_encoder", "vae", "lm", "vocoder"]) assert.equal(s[key].disabled, true, key);
  runScript(win, "globalThis.__c = musicModelPicker.choice();");
  assert.deepEqual(JSON.parse(JSON.stringify(win.__c)), { native_models: { dit: "aio" } });
});

test("an ACE-Step 1.5 model lists the 1.5 parts, greys out the vocoder and leaves it out of the job", async () => {
  const win = setup();
  await pick(win, { dit: "dit15", text_encoder: "qwen", vocoder: "voc" });
  const s = slots(win);
  assert.deepEqual(s.text_encoder, { disabled: false, options: ["qwen"] });
  assert.deepEqual(s.vae.options, ["vae15"]);
  assert.equal(s.vocoder.disabled, true);
  runScript(win, "globalThis.__c = musicModelPicker.choice(); globalThis.__v = musicModelPicker.isV1();");
  assert.deepEqual(JSON.parse(JSON.stringify(win.__c)), { native_models: { dit: "dit15", text_encoder: "qwen" } });
  assert.equal(win.__v, false);
});

test("a transformer that lacks parts names them, and a 1.5 safetensors says it is converted once", async () => {
  const win = setup();
  await pick(win, { dit: "lonely" });
  assert.match(text(win, "native-models-v1-missing"), /DCAE autoencoder, vocoder/);
  assert.equal(text(win, "native-models-convert"), "");
  await pick(win, { dit: "st15" });
  assert.match(text(win, "native-models-convert"), /converts it once/);
  assert.equal(text(win, "native-models-v1-missing"), "");
  assert.equal(slots(win).vocoder.disabled, true);
});

test("a v1 transformer saved in the settings is a part set without a pick, and its missing parts show", async () => {
  const win = setup({ current: { dit: "lonely" }, current_engine: "acestep-v1", current_kind: "parts",
    current_missing: ["vocoder"] });
  await pick(win, {});
  assert.equal(slots(win).vocoder.disabled, false);
  assert.equal(slots(win).lm.disabled, true);
  assert.match(text(win, "native-models-v1-missing"), /needs: vocoder/);
});

test("a slot value of the other engine is dropped when the diffusion model changes engine", async () => {
  const win = setup();
  await pick(win, { dit: "dit15", text_encoder: "qwen", vae: "vae15" });
  runScript(win, `globalThis.__p = (async () => { const s = document.querySelector('#music-native-models select[data-slot="dit"]'); s.value = "transformer"; s.dispatchEvent(new Event("change")); })();`);
  await win.__p;
  runScript(win, "globalThis.__c = musicModelPicker.choice();");
  assert.deepEqual(JSON.parse(JSON.stringify(win.__c)), { native_models: { dit: "transformer" } });
  const s = slots(win);
  assert.deepEqual(s.text_encoder.options, ["umt5"]);
});

test("a 1.5 safetensors saved in the settings shows the conversion note without a pick", async () => {
  const win = setup({ current: { dit: "st15" }, current_convert: true });
  await pick(win, {});
  assert.match(text(win, "native-models-convert"), /converts it once/);
});

test("a 1.5 safetensors without its config asks for the variant, preselected from its name", async () => {
  const win = setup();
  await pick(win, { dit: "nocfg" });
  const sel = win.document.querySelector('#music-native-models select[data-slot="variant"]');
  assert.ok(sel, "the variant field is shown");
  assert.equal(sel.value, "turbo");
  runScript(win, "globalThis.__c = musicModelPicker.choice();");
  assert.deepEqual(JSON.parse(JSON.stringify(win.__c)), { native_models: { dit: "nocfg", variant: "turbo" } });
  sel.value = "base";
  sel.dispatchEvent(new win.Event("change"));
  runScript(win, "globalThis.__c = musicModelPicker.choice();");
  assert.equal(win.__c.native_models.variant, "base");
  await pick(win, { dit: "st15" });
  assert.equal(win.document.querySelector('#music-native-models select[data-slot="variant"]'), null);
  runScript(win, "globalThis.__c = musicModelPicker.choice();");
  assert.deepEqual(JSON.parse(JSON.stringify(win.__c)), { native_models: { dit: "st15" } });
});

test("a name that says nothing leaves the variant to the user, and a saved variant is not overridden", async () => {
  const win = setup();
  await pick(win, { dit: "blank" });
  const sel = win.document.querySelector('#music-native-models select[data-slot="variant"]');
  assert.equal(sel.value, "");
  runScript(win, "globalThis.__c = musicModelPicker.choice();");
  assert.deepEqual(JSON.parse(JSON.stringify(win.__c)), { native_models: { dit: "blank" } });
  const saved = setup({ current: { dit: "nocfg" }, current_variant: "base" });
  await pick(saved, {});
  assert.equal(saved.document.querySelector('#music-native-models select[data-slot="variant"]').value, "");
});

test("a rename moves the music slots that hold it and never the variant", async () => {
  const win = setup();
  await pick(win, { dit: "transformer", vocoder: "voc" });
  win.dispatchEvent(new win.CustomEvent("localm:model-renamed", { detail: { from: "voc", to: "voc2" } }));
  assert.equal(JSON.parse(win.localStorage.getItem("localm.nativeModels.music")).vocoder, "voc2");
  await pick(win, { dit: "nocfg", variant: "turbo" });
  win.dispatchEvent(new win.CustomEvent("localm:model-renamed", { detail: { from: "turbo", to: "x" } }));
  assert.equal(JSON.parse(win.localStorage.getItem("localm.nativeModels.music")).variant, "turbo");
});

const VALUES = { turbo: { steps: 8, cfg: 1, shift: 3 }, base: { steps: 50, cfg: 7, shift: 3 } };

test("the empty boxes show the steps, CFG and shift of the picked model", async () => {
  const dit = [AIO, { ...DIT15, name: "fast", turbo: true }, { ...DIT15, name: "full", turbo: false }, BLANK];
  const win = setup({ components: { ...COMPONENTS, dit }, values: VALUES, current_turbo: false });
  const shown = () => ["steps", "cfg", "shift"].map((k) => win.document.getElementById(`music-${k}`).placeholder);
  const full = ["default (50)", "default (7)", "default (3)"];
  const fast = ["default (8)", "default (1)", "default (3)"];
  await pick(win, {});
  assert.deepEqual(shown(), full);
  await pick(win, { dit: "fast" });
  assert.deepEqual(shown(), fast);
  await pick(win, { dit: "full" });
  assert.deepEqual(shown(), full);
  await pick(win, { dit: "aio" });
  assert.deepEqual(shown().slice(0, 2), ["default (60)", "default (15.0)"]);
  await pick(win, { dit: "blank" });
  const variant = win.document.querySelector('#music-native-models select[data-slot="variant"]');
  variant.value = "base";
  variant.onchange();
  assert.deepEqual(shown(), full);
  variant.value = "turbo";
  variant.onchange();
  assert.deepEqual(shown(), fast);
});
