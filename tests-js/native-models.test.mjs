// SPDX-License-Identifier: AGPL-3.0-or-later
// The native media model pickers (app/native-models.js) on the Images, Video
// and Music pages, and the registered-model dropdowns Settings puts in front of
// the native model fields (pages/settings.js enhanceNativeModelFields).
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

const IMAGE_OPTIONS = {
  models: [
    { name: "fluxunchained", file: "fluxunchained-dev-q8-0-v2.gguf", kind: "diffusion",
      family: "flux", family_label: "FLUX.1" },
    { name: "sd-turbo", file: "sd_turbo-f16-q8_0.gguf", kind: "checkpoint", family: "sd2",
      family_label: "Stable Diffusion 2.x" },
  ],
  slots: {
    clip_l: [{ name: "clip_l", file: "clip_l.safetensors", kind: "clip_l" },
             { name: "ViT-L-14-TEXT", file: "ViT-L-14-TEXT.safetensors", kind: "clip_l" }],
    clip_g: [], llm: [],
    t5xxl: [{ name: "t5xxl_fp8", file: "t5xxl_fp8.safetensors", kind: "t5xxl" }],
    vae: [{ name: "ae", file: "ae.safetensors", kind: "vae", family: "flux", family_label: "FLUX.1" }],
  },
  loras: [{ name: "aidma-flux", file: "aidma.safetensors", kind: "lora", family: "flux" }],
  current: { model: "", clip_l: "", clip_g: "", t5xxl: "", llm: "", vae: "" },
};

function preview(model, extra = {}) {
  if (!model) return null;
  if (model === "sd-turbo") {
    return { model, kind: "checkpoint", family: "sd2", family_label: "Stable Diffusion 2.x",
             needs: [], components: {}, missing: [], notes: [], error: null };
  }
  return { model, kind: "diffusion", family: "flux", family_label: "FLUX.1",
           needs: ["clip_l", "t5xxl", "vae"],
           components: {
             clip_l: { name: extra.clip_l || "clip_l", auto: !extra.clip_l },
             t5xxl: { name: "t5xxl_fp8", auto: true }, vae: { name: "ae", auto: true } },
           missing: [], notes: [], error: null };
}

function makeFetch(calls, { status = 200, previewOver = null, pulls = null } = {}) {
  return async (url, opts = {}) => {
    const u = String(url);
    calls.push(u);
    if (u === "/api/models/pull" && pulls) {
      pulls.push(JSON.parse(opts.body));
      return { ok: true, status: 200, json: async () => ({ job_id: "job-1" }) };
    }
    if (u === "/api/jobs/job-1/events" && pulls) {
      const bytes = new TextEncoder().encode('data: {"type":"end","status":"done"}\n\n');
      let sent = false;
      return { ok: true, status: 200, body: { getReader: () => ({ async read() {
        if (sent) return { done: true, value: undefined };
        sent = true;
        return { done: false, value: bytes };
      } }) } };
    }
    if (u.includes("/native-models")) {
      const q = new URL(u, "http://x").searchParams;
      if (status === 400 && q.get("model") === "gone") {
        return { ok: false, status: 400, json: async () => ({ detail: "'gone' is not a registered model." }) };
      }
      const body = { ...IMAGE_OPTIONS, preview: (previewOver && previewOver(q.get("model")))
        || preview(q.get("model"), { clip_l: q.get("clip_l") }) };
      if (u.includes("/api/music/")) {
        return { ok: true, status: 200, json: async () => ({
          components: { dit: [{ name: "acestep-dit", file: "dit.gguf" }], text_encoder: [],
                        vae: [{ name: "ace-vae", file: "vae.gguf" }], lm: [] },
          current: { dit: "", text_encoder: "", vae: "", lm: "" } }) };
      }
      return { ok: true, status: 200, json: async () => body };
    }
    if (u.includes("/api/imagine/backend")) {
      return { ok: true, status: 200, json: async () => ({ choice: "auto", active: "native",
        native: { model: null, runtime: "vulkan", recommended: { name: "sd-turbo" } } }) };
    }
    return { ok: true, status: 200, text: async () => "",
             json: async () => ({ models: [], active: "", conversations: [], plugins: [] }) };
  };
}

async function settle(win, code) {
  runScript(win, `globalThis.__p = (async () => { ${code} })();`);
  await win.__p;
}

function app(opts = {}) {
  const calls = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(calls, opts), ...opts });
  return { win, calls, $: (id) => win.document.getElementById(id) };
}

test("native image backend shows the picker; a Flux model lists its companion slots", async () => {
  const { win, $ } = app();
  await settle(win, "await refreshImageBackend(); await imageModelPicker.refresh();");
  const mount = $("img-native-models");
  assert.equal(mount.hidden, false);
  const selects = mount.querySelectorAll("select");
  assert.equal(selects.length, 1);
  const model = selects[0];
  assert.deepEqual([...model.querySelectorAll("optgroup")].map((g) => g.label),
                   ["FLUX.1", "Stable Diffusion 2.x"]);
  model.value = "fluxunchained";
  model.dispatchEvent(new win.Event("change"));
  await settle(win, "await imageModelPicker.refresh();");
  const slots = [...mount.querySelectorAll("select[data-slot]")].map((s) => s.dataset.slot);
  assert.deepEqual(slots, ["clip_l", "t5xxl", "vae"]);
  const clip = mount.querySelector('select[data-slot="clip_l"]');
  assert.equal(clip.options[0].textContent, "Automatic (clip_l)");
  assert.match(mount.textContent, /FLUX\.1 model: uses CLIP-L text encoder, T5 text encoder, VAE\./);
});

test("the choice sends only what was picked, and persists per page", async () => {
  const { win, $ } = app();
  await settle(win, "await imageModelPicker.setModels({ model: 'fluxunchained', clip_l: 'ViT-L-14-TEXT' });");
  await settle(win, "imageModelPicker.setLoras([{ name: 'aidma-flux', strength: 0.7 }, { name: '' }]);");
  runScript(win, "globalThis.__c = JSON.stringify(imageModelPicker.choice());");
  assert.deepEqual(JSON.parse(win.__c), {
    native_models: { model: "fluxunchained", clip_l: "ViT-L-14-TEXT" },
    loras: [{ name: "aidma-flux", strength: 0.7 }],
  });
  const saved = JSON.parse(win.localStorage.getItem("localm.nativeModels.image"));
  assert.equal(saved.models.clip_l, "ViT-L-14-TEXT");
  const clip = $("img-native-models").querySelector('select[data-slot="clip_l"]');
  assert.equal(clip.value, "ViT-L-14-TEXT");
});

test("choosing Automatic clears a slot and Settings default clears the model", async () => {
  const { win, $ } = app();
  await settle(win, "await imageModelPicker.setModels({ model: 'fluxunchained', clip_l: 'ViT-L-14-TEXT' });");
  const clip = $("img-native-models").querySelector('select[data-slot="clip_l"]');
  clip.value = "";
  clip.dispatchEvent(new win.Event("change"));
  runScript(win, "globalThis.__c = JSON.stringify(imageModelPicker.choice());");
  assert.deepEqual(JSON.parse(win.__c), { native_models: { model: "fluxunchained" } });
  const model = $("img-native-models").querySelector("select");
  model.value = "";
  model.dispatchEvent(new win.Event("change"));
  runScript(win, "globalThis.__c = JSON.stringify(imageModelPicker.choice());");
  assert.deepEqual(JSON.parse(win.__c), {});
});

test("a saved choice the server refuses is dropped instead of breaking the page", async () => {
  const { win, $ } = app({ status: 400,
    seedLocalStorage: { "localm.nativeModels.image": JSON.stringify({ models: { model: "gone" }, loras: [] }) } });
  await settle(win, "await imageModelPicker.refresh();");
  runScript(win, "globalThis.__c = JSON.stringify(imageModelPicker.choice());");
  assert.deepEqual(JSON.parse(win.__c), {});
  assert.ok($("img-native-models").querySelector("select"));
});

test("unreadable stored state falls back to an empty choice", async () => {
  const { win } = app({ seedLocalStorage: { "localm.nativeModels.image": "{not json" } });
  runScript(win, "globalThis.__c = JSON.stringify(imageModelPicker.choice());");
  assert.deepEqual(JSON.parse(win.__c), {});
});

test("music picker offers each ACE-Step component and sends the picks", async () => {
  const { win, $ } = app();
  await settle(win, "await musicModelPicker.refresh();");
  const dit = $("music-native-models").querySelector('select[data-slot="dit"]');
  assert.deepEqual([...dit.options].map((o) => o.value), ["", "acestep-dit"]);
  dit.value = "acestep-dit";
  dit.dispatchEvent(new win.Event("change"));
  runScript(win, "globalThis.__c = JSON.stringify(musicModelPicker.choice());");
  assert.deepEqual(JSON.parse(win.__c), { native_models: { dit: "acestep-dit" } });
});

test("Settings puts a registered-model dropdown in front of a native model field", async () => {
  const { win } = app();
  runScript(win, `
    globalThis.__ctrl = buildSettingControl({ key: "native_model", widget: "text", label: "Native model",
                                              default: "" });
    globalThis.__path = buildSettingControl({ key: "native_vae", widget: "text", label: "VAE",
                                              default: "D:/m/my_vae.safetensors" });
    document.body.append(__ctrl.node, __path.node);`);
  await settle(win, "await enhanceNativeModelFields('image', [__ctrl, __path]);");
  const sel = win.__ctrl.node.querySelector("select.native-model-select");
  const input = win.__ctrl.node.querySelector("input");
  assert.ok(sel && input.hidden);
  sel.value = "fluxunchained";
  sel.dispatchEvent(new win.Event("change"));
  assert.equal(input.value, "fluxunchained");
  assert.equal(win.__ctrl.read(), "fluxunchained");
  const psel = win.__path.node.querySelector("select.native-model-select");
  const pinput = win.__path.node.querySelector("input");
  assert.equal(psel.value, "__custom_path__");
  assert.equal(pinput.hidden, false);
  assert.equal(win.__path.read(), "D:/m/my_vae.safetensors");
});

test("a model missing companion files offers their download instead of a command", async () => {
  const VAE = { filename: "ae.safetensors", native: true, searchable: false, slot: "vae",
    source: { repo: "black-forest-labs/FLUX.1-schnell", file: "ae.safetensors",
              spec: "black-forest-labs/FLUX.1-schnell:ae.safetensors", sha256: "ab".repeat(32),
              name: null, size_bytes: 335304388, model_type: "vae", origin: "curated" } };
  const pulls = [];
  const { win, $ } = app({
    pulls,
    previewOver: (model) => (model === "fluxunchained" ? {
      model, kind: "diffusion", family: "flux", family_label: "FLUX.1",
      needs: ["vae"], components: {}, notes: [],
      missing: [{ slot: "vae", label: "VAE", download: VAE.source }], offer: [VAE],
      error: "fluxunchained is a FLUX.1 model and needs a VAE (download it with 'localm pull "
        + "black-forest-labs/FLUX.1-schnell:ae.safetensors --type vae')." } : null),
  });
  await settle(win, "await refreshImageBackend(); await imageModelPicker.refresh();");
  const mount = $("img-native-models");
  const model = mount.querySelector("select");
  model.value = "fluxunchained";
  model.dispatchEvent(new win.Event("change"));
  await settle(win, "await imageModelPicker.refresh();");
  assert.match(mount.textContent, /cannot run/);
  assert.match(mount.textContent, /This model also needs: VAE\./);
  assert.doesNotMatch(mount.textContent, /localm pull/);
  const button = [...mount.querySelectorAll("button")].find((b) => /^Download/.test(b.textContent));
  assert.ok(button, "a Download button");
  assert.match(button.textContent, /\(\d+(\.\d+)? MB\)/);
  button.click();
  for (let i = 0; i < 100 && !win.document.querySelector("#modal-body button"); i++) {
    await new Promise((r) => setTimeout(r, 10));
  }
  assert.match(win.document.getElementById("modal-body").textContent, /ae\.safetensors/);
  [...win.document.querySelectorAll("#modal-body button")]
    .find((b) => b.textContent === "Download").click();
  for (let i = 0; i < 100 && !pulls.length; i++) await new Promise((r) => setTimeout(r, 10));
  assert.equal(pulls.length, 1);
  assert.equal(pulls[0].sha256, VAE.source.sha256);
  assert.equal(pulls[0].model_type, "vae");
});

test("the picker shows a set high-noise model as its own line, with the preview's notes", async () => {
  const over = (model) => model && ({
    model, kind: "diffusion", family: "wan2.2", family_label: "Wan 2.2", needs: [],
    components: { high_noise_model: { name: "Wan-HighNoise", auto: false } },
    missing: [], notes: ["They look swapped."], error: null });
  const { win, $ } = app({ previewOver: over });
  await settle(win, "await refreshImageBackend(); imageModelPicker.state.models = { model: 'fluxunchained' }; await imageModelPicker.refresh();");
  const mount = $("img-native-models");
  const line = mount.querySelector(".native-high-noise");
  assert.ok(line, "a line for the high-noise model");
  assert.equal(line.textContent, "Extra model for the first steps (high noise): Wan-HighNoise");
  assert.match(mount.textContent, /They look swapped\./);
  assert.equal(mount.querySelector("select[data-slot='high_noise_model']"), null);
});
