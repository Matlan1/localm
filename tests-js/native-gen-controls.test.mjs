// SPDX-License-Identifier: AGPL-3.0-or-later
// The native generation controls on the Images and Video pages (app/native-models.js
// createNativeGenControls): batch count, sampler, scheduler and hires fix, how they
// reach the request body, how "reuse settings" restores them, the gallery
// "Upscale" action, and the per-image result stream.
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

const tick = () => new Promise((r) => setTimeout(r, 0));

const SAMPLING = {
  sample_methods: ["euler", "euler_a", "dpm++2m"],
  schedulers: ["discrete", "karras"],
  hires_upscalers: [
    { id: "latent", label: "Latent" }, { id: "latent-bicubic", label: "Latent (bicubic)" },
    { id: "lanczos", label: "Lanczos" }, { id: "model", label: "Model" }],
};
const OPTIONS = {
  models: [{ name: "sd-turbo", file: "sd_turbo.gguf", kind: "checkpoint", family: "sd2",
             family_label: "Stable Diffusion 2.x" }],
  slots: { clip_l: [], clip_g: [], t5xxl: [], llm: [], vae: [] },
  loras: [{ name: "style", file: "style.safetensors", kind: "lora", family: "sd2" }],
  current: { model: "", clip_l: "", clip_g: "", t5xxl: "", llm: "", vae: "" },
  sampling: SAMPLING,
  upscalers: [{ name: "real-esrgan", file: "RealESRGAN_x4plus.safetensors" }],
};

function sseResponse(events) {
  const body = events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join("");
  const bytes = new TextEncoder().encode(body);
  let sent = false;
  return {
    ok: true, status: 200,
    body: { getReader() { return { async read() {
      if (sent) return { done: true, value: undefined };
      sent = true;
      return { done: false, value: bytes };
    } }; } },
  };
}

function setup({ active = "native", importReply = null, jobEvents = [{ type: "end", status: "done", result: "a.png" }],
                 options = OPTIONS, preview = null, videoPreview = null } = {}) {
  const calls = [];
  const fetchImpl = async (url, opts = {}) => {
    const u = String(url);
    calls.push({ url: u, opts });
    if (u.startsWith("/api/imagine/native-models")) {
      return { ok: true, status: 200, json: async () => ({ ...options, preview }) };
    }
    if (u.startsWith("/api/video/native-models")) {
      return { ok: true, status: 200, json: async () => ({ ...options, preview: videoPreview }) };
    }
    if (u === "/api/imagine/import-params") {
      return { ok: true, status: 200, json: async () => importReply };
    }
    if (u === "/api/imagine/backend") {
      return { ok: true, status: 200, json: async () => ({
        choice: "auto", active, native: { model: "sd-turbo", runtime: "vulkan", recommended: {} } }) };
    }
    if (u === "/api/video/backend") {
      return { ok: true, status: 200, json: async () => ({
        choice: "auto", active, native: { model: "wan", runtime: "vulkan", recommended: {} } }) };
    }
    if (u === "/api/imagine" || u === "/api/video" || u.endsWith("/upscale")) {
      return { ok: true, status: 200, json: async () => ({ job_id: "j1" }) };
    }
    if (u === "/api/jobs/j1/events") return sseResponse(jobEvents);
    if (u.startsWith("/api/imagine/file/")) {
      return { ok: true, status: 200, blob: async () => ({}), json: async () => ({}),
               text: async () => "" };
    }
    return { ok: true, status: 200, json: async () => ({ models: [], images: [] }), text: async () => "" };
  };
  const { window: win } = loadAppWithPages({ fetchImpl });
  return { win, calls, $: (id) => win.document.getElementById(id) };
}

async function settle(win, code) {
  runScript(win, `globalThis.__p = (async () => { ${code} })();`);
  await win.__p;
}

const imagineBody = (calls) => JSON.parse(calls.find((c) => c.url === "/api/imagine").opts.body);

test("the native controls show for the native backend and stay hidden for ComfyUI", async () => {
  const native = setup();
  await settle(native.win, "await refreshImageBackend();");
  const nodes = [...native.win.document.querySelectorAll("#view-images .img-native-gen")];
  assert.ok(nodes.length >= 4);
  assert.ok(nodes.every((n) => n.hidden === false));
  const comfy = setup({ active: "comfy" });
  await settle(comfy.win, "await refreshImageBackend();");
  assert.ok([...comfy.win.document.querySelectorAll("#view-images .img-native-gen")]
    .every((n) => n.hidden === true));
});

test("the dropdowns are filled from the server's names; hires offers every upscaler after the suggestion", async () => {
  const { win, $ } = setup();
  await settle(win, "await refreshImageBackend();");
  await tick(); await tick();
  const opts = (id) => [...$(id).options].map((o) => o.value);
  assert.deepEqual(opts("img-sampler"), ["", "euler", "euler_a", "dpm++2m"]);
  assert.deepEqual(opts("img-scheduler"), ["", "discrete", "karras"]);
  assert.deepEqual(opts("img-hires-upscaler"), ["", "latent", "latent-bicubic", "lanczos", "model"]);
  assert.equal($("img-hires-upscaler").options[0].textContent, "Suggested for the model");
  assert.deepEqual(opts("img-hires-model"), ["", "real-esrgan"]);
  assert.equal($("img-sampler").options[0].textContent, "Model default");
});

test("untouched controls send nothing extra", async () => {
  const { win, $, calls } = setup();
  await settle(win, "await refreshImageBackend();");
  await tick(); await tick();
  $("img-prompt").value = "a fox";
  $("img-generate").onclick();
  await tick(); await tick(); await tick();
  const body = imagineBody(calls);
  for (const key of ["batch", "sample_method", "scheduler", "hires"]) {
    assert.ok(!(key in body), `${key} must not be sent when untouched`);
  }
});

test("batch, sampler, scheduler and hires are sent when set", async () => {
  const { win, $, calls } = setup();
  await settle(win, "await refreshImageBackend();");
  await tick(); await tick();
  $("img-prompt").value = "a fox";
  $("img-batch").value = "4";
  $("img-sampler").value = "euler_a";
  $("img-scheduler").value = "karras";
  $("img-hires").checked = true;
  $("img-hires-upscaler").value = "model";
  $("img-hires-upscaler").dispatchEvent(new win.Event("change"));
  assert.equal($("img-hires-model-row").hidden, false, "the model row shows for the model upscaler");
  $("img-hires-model").value = "real-esrgan";
  $("img-hires-scale").value = "1.5";
  $("img-hires-steps").value = "8";
  $("img-hires-denoise").value = "0.4";
  $("img-generate").onclick();
  await tick(); await tick(); await tick();
  const body = imagineBody(calls);
  assert.equal(body.batch, 4);
  assert.equal(body.sample_method, "euler_a");
  assert.equal(body.scheduler, "karras");
  assert.deepEqual(body.hires, { upscaler: "model", scale: 1.5, steps: 8, denoise: 0.4,
                                 model: "real-esrgan" });
});

test("a hires fix with only the checkbox ticked sends no values, so the server uses the model's suggestion", async () => {
  const { win, $, calls } = setup();
  await settle(win, "await refreshImageBackend();");
  await tick(); await tick();
  $("img-prompt").value = "a fox";
  $("img-hires").checked = true;
  $("img-generate").onclick();
  await tick(); await tick(); await tick();
  assert.deepEqual(imagineBody(calls).hires, {});
});

test("a hires fix sends only the fields the user set", async () => {
  const { win, $, calls } = setup();
  await settle(win, "await refreshImageBackend();");
  await tick(); await tick();
  $("img-prompt").value = "a fox";
  $("img-hires").checked = true;
  $("img-hires-upscaler").value = "latent";
  $("img-hires-steps").value = "0";
  $("img-generate").onclick();
  await tick(); await tick(); await tick();
  assert.deepEqual(imagineBody(calls).hires, { upscaler: "latent", steps: 0 });
});

const HIRES_SUGGESTION = { upscaler: "lanczos", scale: 1.5, steps: 0, denoise: 0.35,
                           latent_denoise: 0.55 };

test("the selected model's hires suggestion is shown as the default option and placeholders", async () => {
  const { win, $ } = setup({ preview: { model: "sd-turbo", family: "sd2", defaults: { steps: 2 },
                                        hires: HIRES_SUGGESTION } });
  await settle(win, "await refreshImageBackend();");
  await tick(); await tick();
  assert.equal($("img-hires-upscaler").options[0].textContent, "Suggested: Lanczos");
  assert.equal($("img-hires-scale").placeholder, "1.5");
  assert.equal($("img-hires-denoise").placeholder, "0.35");
  $("img-hires-upscaler").value = "latent-bicubic";
  $("img-hires-upscaler").dispatchEvent(new win.Event("change"));
  assert.equal($("img-hires-denoise").placeholder, "0.55");
  $("img-hires-upscaler").value = "";
  $("img-hires-upscaler").dispatchEvent(new win.Event("change"));
  assert.equal($("img-hires-denoise").placeholder, "0.35");
});

test("a language switch keeps the model's hires suggestion in the placeholders and the default option", async () => {
  const { win, $ } = setup({ preview: { model: "sd-turbo", family: "sd2", defaults: { steps: 2 },
                                        hires: HIRES_SUGGESTION } });
  await settle(win, "await refreshImageBackend();");
  await tick(); await tick();
  assert.equal($("img-hires-scale").placeholder, "1.5");
  await settle(win, 'await applyLanguage("en");');
  assert.equal($("img-hires-scale").placeholder, "1.5",
    "applyI18n resets the placeholder to the generic text; the suggestion must be re-applied");
  assert.equal($("img-hires-denoise").placeholder, "0.35");
  assert.equal($("img-hires-upscaler").options[0].textContent, "Suggested: Lanczos");
});

test("a suggestion that arrives before the upscaler labels shows the generic option, never the raw id", async () => {
  const { win, $ } = setup();
  await settle(win, "await refreshImageBackend();");
  await tick(); await tick();
  runScript(win, `window.__ngc = createNativeGenControls({ prefix: "img" });
    window.__ngc.suggest({ upscaler: "lanczos", scale: 1.5, denoise: 0.35, latent_denoise: 0.55 });`);
  assert.equal($("img-hires-upscaler").options[0].textContent, "Suggested for the model",
    "the id 'lanczos' must not stand in for the label before the labels are known");
});

test("a new suggestion never changes entered hires values; the button replaces them", async () => {
  const { win, $, calls } = setup({ preview: { model: "sd-turbo", family: "sd2",
                                               defaults: { steps: 2 }, hires: HIRES_SUGGESTION } });
  await settle(win, "await refreshImageBackend();");
  await tick(); await tick();
  $("img-hires").checked = true;
  $("img-hires-upscaler").value = "latent";
  $("img-hires-scale").value = "3";
  $("img-hires-denoise").value = "0.7";
  await settle(win, "await refreshImageBackend();");
  await tick(); await tick();
  assert.equal($("img-hires-upscaler").value, "latent");
  assert.equal($("img-hires-scale").value, "3");
  assert.equal($("img-hires-denoise").value, "0.7");
  $("img-hires-suggested").click();
  assert.equal($("img-hires-upscaler").value, "lanczos");
  assert.equal($("img-hires-scale").value, "1.5");
  assert.equal($("img-hires-steps").value, "");
  assert.equal($("img-hires-denoise").value, "0.35");
  $("img-prompt").value = "a fox";
  $("img-generate").onclick();
  await tick(); await tick(); await tick();
  assert.deepEqual(imagineBody(calls).hires, { upscaler: "lanczos", scale: 1.5, denoise: 0.35 });
});

test("without a suggestion the button empties the hires fields so the server's suggestion applies", async () => {
  const { win, $ } = setup();
  await settle(win, "await refreshImageBackend();");
  await tick(); await tick();
  $("img-hires-upscaler").value = "latent";
  $("img-hires-scale").value = "3";
  $("img-hires-suggested").click();
  assert.equal($("img-hires-upscaler").value, "");
  assert.equal($("img-hires-scale").value, "");
});

test("without a model preview the hires fields say the model's suggestion applies", async () => {
  const { win, $ } = setup();
  await settle(win, "await refreshImageBackend();");
  await tick(); await tick();
  assert.equal($("img-hires-scale").placeholder, "suggested");
  assert.equal($("img-hires-denoise").placeholder, "suggested");
});

test("the controls are not sent while the backend is ComfyUI", async () => {
  const { win, $, calls } = setup({ active: "comfy" });
  await settle(win, "await refreshImageBackend();");
  $("img-prompt").value = "a fox";
  $("img-batch").value = "3";
  $("img-hires").checked = true;
  $("img-generate").onclick();
  await tick(); await tick(); await tick();
  const body = imagineBody(calls);
  assert.ok(!("batch" in body) && !("hires" in body));
});

test("reuse settings restores sampler, scheduler, hires, size, model and LoRAs", async () => {
  const { win, $ } = setup();
  await settle(win, "await refreshImageBackend();");
  await tick(); await tick();
  const meta = {
    prompt: "p", seed: 5, backend: "native", model: "sd-turbo", size: "512x768",
    sample_method: "dpm++2m", scheduler: "karras",
    hires: { upscaler: "model", model: "real-esrgan", scale: 1.5, steps: 6, denoise: 0.4 },
    loras: [{ name: "style", strength: 0.6 }], components: {},
  };
  runScript(win, `reuseImageSettings({ meta: ${JSON.stringify(meta)} });`);
  await tick(); await tick();
  assert.equal($("img-prompt").value, "p");
  assert.equal($("img-size").value, "512x768");
  assert.equal($("img-sampler").value, "dpm++2m");
  assert.equal($("img-scheduler").value, "karras");
  assert.equal($("img-hires").checked, true);
  assert.equal($("img-hires-upscaler").value, "model");
  assert.equal($("img-hires-model").value, "real-esrgan");
  assert.equal($("img-hires-scale").value, "1.5");
  assert.equal($("img-hires-steps").value, "6");
  assert.equal($("img-hires-denoise").value, "0.4");
  assert.equal($("img-hires-model-row").hidden, false);
  runScript(win, "globalThis.__c = JSON.stringify(imageModelPicker.choice());");
  assert.deepEqual(JSON.parse(win.__c), {
    native_models: { model: "sd-turbo" }, loras: [{ name: "style", strength: 0.6 }] });
  assert.equal($("img-advanced").open, true, "the fold opens so the restored values are visible");
});

test("reusing an image made without hires clears the hires fields", async () => {
  const { win, $ } = setup();
  await settle(win, "await refreshImageBackend();");
  await tick(); await tick();
  $("img-hires").checked = true;
  $("img-hires-scale").value = "3";
  $("img-sampler").value = "euler";
  runScript(win, `reuseImageSettings({ meta: { prompt: "p", backend: "native", model: "sd-turbo" } });`);
  assert.equal($("img-hires").checked, false);
  assert.equal($("img-hires-scale").value, "");
  assert.equal($("img-sampler").value, "");
});

test("a restored sampler the server no longer lists is kept, not dropped", async () => {
  const { win, $ } = setup();
  await settle(win, "await refreshImageBackend();");
  await tick(); await tick();
  runScript(win, `reuseImageSettings({ meta: { backend: "native", sample_method: "retired_sampler" } });`);
  assert.equal($("img-sampler").value, "retired_sampler");
});

test("each saved image of a batch appears as its event arrives", async () => {
  const { win, $, calls } = setup({ jobEvents: [
    { type: "line", text: "Generating image 1/2" },
    { type: "image", name: "a.png" },
    { type: "image", name: "a_2.png" },
    { type: "end", status: "done", result: "a.png" }] });
  await settle(win, "await refreshImageBackend();");
  await tick(); await tick();
  $("img-prompt").value = "a fox";
  $("img-batch").value = "2";
  $("img-generate").onclick();
  for (let i = 0; i < 8; i++) await tick();
  const fetched = calls.map((c) => c.url).filter((u) => u.startsWith("/api/imagine/file/"));
  assert.deepEqual([...new Set(fetched)].sort(), ["/api/imagine/file/a.png", "/api/imagine/file/a_2.png"]);
  assert.equal($("img-result").querySelectorAll("img").length, 2,
    "the end event's result repeats the first image and must not add a third");
  assert.match($("img-log").textContent, /Generating image 1\/2/);
});

test("a cancelled batch still shows the images it saved", async () => {
  const { win, $ } = setup({ jobEvents: [
    { type: "image", name: "a.png" },
    { type: "line", text: "Cancelled. 1 of 3 images were saved." },
    { type: "end", status: "cancelled", result: "a.png" }] });
  await settle(win, "await refreshImageBackend();");
  await tick(); await tick();
  $("img-prompt").value = "a fox";
  $("img-generate").onclick();
  for (let i = 0; i < 8; i++) await tick();
  assert.equal($("img-result").querySelectorAll("img").length, 1);
});

test("the gallery Upscale action posts the chosen upscaler for that image", async () => {
  const { win, $, calls } = setup({ jobEvents: [
    { type: "image", name: "up.png" }, { type: "end", status: "done", result: "up.png" }] });
  await settle(win, "await refreshImageBackend();");
  await tick(); await tick();
  runScript(win, `globalThis.__row = buildUpscaleAction({ name: "src one.png" }, { closeModal() {} });`);
  const row = win.__row;
  for (let i = 0; i < 4; i++) await tick();
  const sel = row.querySelector("select");
  const btn = row.querySelector("button");
  assert.equal(btn.disabled, false);
  assert.deepEqual([...sel.options].map((o) => o.value), ["real-esrgan"]);
  btn.onclick();
  for (let i = 0; i < 8; i++) await tick();
  const post = calls.find((c) => c.url.endsWith("/upscale"));
  assert.ok(post, "the upscale route was called");
  assert.equal(post.url, "/api/imagine/file/src%20one.png/upscale");
  assert.deepEqual(JSON.parse(post.opts.body), { upscaler: "real-esrgan" });
  assert.equal($("img-result").querySelectorAll("img").length, 1);
});

test("with no registered upscaler the Upscale button stays disabled and says why", async () => {
  const { win } = setup({ options: { ...OPTIONS, upscalers: [] } });
  await settle(win, "await refreshImageBackend();");
  await tick(); await tick();
  runScript(win, `globalThis.__row = buildUpscaleAction({ name: "a.png" }, { closeModal() {} });`);
  const row = win.__row;
  for (let i = 0; i < 4; i++) await tick();
  const btn = row.querySelector("button");
  assert.equal(btn.disabled, true);
  assert.match(btn.title, /No upscaler model is registered/);
});

test("the video page offers a sampler and scheduler for native and sends them", async () => {
  const { win, $, calls } = setup();
  await settle(win, "await refreshVideoBackend();");
  await tick(); await tick();
  assert.deepEqual([...$("video-sampler").options].map((o) => o.value),
    ["", "euler", "euler_a", "dpm++2m"]);
  assert.equal($("video-sampler").closest(".video-native-only").hidden, false);
  $("video-prompt").value = "waves";
  $("video-sampler").value = "euler";
  $("video-scheduler").value = "karras";
  $("video-generate").onclick();
  await tick(); await tick(); await tick();
  const body = JSON.parse(calls.find((c) => c.url === "/api/video").opts.body);
  assert.equal(body.sample_method, "euler");
  assert.equal(body.scheduler, "karras");
});

test("the video page sends no sampler when ComfyUI generates", async () => {
  const { win, $, calls } = setup({ active: "comfy" });
  await settle(win, "await refreshVideoBackend();");
  $("video-prompt").value = "waves";
  $("video-generate").onclick();
  await tick(); await tick(); await tick();
  const body = JSON.parse(calls.find((c) => c.url === "/api/video").opts.body);
  assert.ok(!("sample_method" in body) && !("scheduler" in body));
});

test("a job that only reports its result (ComfyUI) still shows that image", async () => {
  const { win, $ } = setup({ active: "comfy", jobEvents: [
    { type: "line", text: "Submitting workflow" },
    { type: "end", status: "done", result: "comfy.png" }] });
  await settle(win, "await refreshImageBackend();");
  $("img-prompt").value = "a fox";
  $("img-generate").onclick();
  for (let i = 0; i < 8; i++) await tick();
  assert.equal($("img-result").querySelectorAll("img").length, 1);
});

test("the image detail view offers Upscale for the native backend only", async () => {
  const labels = async (active) => {
    const { win } = setup({ active });
    await settle(win, "await refreshImageBackend();");
    await tick(); await tick();
    runScript(win, `showImageDetail({ name: "a.png", path: "a.png", meta: {} });`);
    for (let i = 0; i < 4; i++) await tick();
    return [...win.document.querySelectorAll("#modal button")].map((b) => b.textContent);
  };
  assert.ok((await labels("native")).includes("Upscale"));
  assert.ok(!(await labels("comfy")).includes("Upscale"));
});

test("a failed or superseded options fetch leaves the filled dropdowns alone", async () => {
  const { win, $ } = setup();
  await settle(win, "await refreshImageBackend();");
  await tick(); await tick();
  const before = $("img-sampler").options.length;
  assert.ok(before > 1);
  runScript(win, "try { imageGen.populate(null); globalThis.__err = ''; } catch (e) { globalThis.__err = String(e); }");
  assert.equal(win.__err, "", "populate(null) must not throw");
  assert.equal($("img-sampler").options.length, before);
});

test("importing an A1111 image fills clip skip and reports the settings it cannot carry over", async () => {
  const importReply = { source: "a1111", params: { prompt: "q", clip_skip: 2 }, notes: [],
                        unsupported: ["Hires fix"] };
  const { win, $ } = setup({ importReply });
  await settle(win, "await refreshImageBackend();");
  await tick(); await tick();
  runScript(win, `globalThis.__r = importParamsFromFile(new Blob(["x"]));`);
  await win.__r;
  assert.equal($("img-clip-skip").value, "2");
  assert.match(win.document.getElementById("toast").textContent, /Not applied: Hires fix/);
});

test("importing a localm image restores sampler, scheduler and hires; a foreign sampler name is reported", async () => {
  const { win, $ } = setup();
  await settle(win, "await refreshImageBackend();");
  await tick(); await tick();
  const own = { source: "localm", params: { prompt: "p", sample_method: "dpm++2m", scheduler: "karras",
    hires: { upscaler: "model", model: "real-esrgan", scale: 1.5, steps: 4, denoise: 0.4 } } };
  runScript(win, `globalThis.__sk = applyImportedParams(${JSON.stringify(own)});`);
  await win.__sk;
  assert.equal($("img-sampler").value, "dpm++2m");
  assert.equal($("img-scheduler").value, "karras");
  assert.equal($("img-hires").checked, true);
  assert.equal($("img-hires-model").value, "real-esrgan");
  const foreign = { source: "a1111", params: { prompt: "q", sampler: "Euler a", scheduler: "Karras" } };
  runScript(win, `globalThis.__sk = applyImportedParams(${JSON.stringify(foreign)});`);
  const skipped = await win.__sk;
  assert.deepEqual([...skipped].sort(), ["Sampler", "Scheduler"]);
  assert.equal($("img-sampler").value, "dpm++2m", "an unmatched foreign name leaves the dropdown alone");
  const exact = { source: "a1111", params: { prompt: "q", sampler: "euler_a" } };
  runScript(win, `globalThis.__sk = applyImportedParams(${JSON.stringify(exact)});`);
  assert.deepEqual([...(await win.__sk)], []);
  assert.equal($("img-sampler").value, "euler_a");
});

const WAN_VALUES = { steps: 30, cfg_scale: 3.5, width: 832, height: 480, flow_shift: 5, fps: 16 };

test("the video page shows the picked model's values in the empty boxes and sends none of them", async () => {
  const { win, $, calls } = setup({ videoPreview: { defaults: WAN_VALUES } });
  await settle(win, "await refreshVideoBackend();");
  await tick(); await tick();
  for (const [id, value] of [["fps", 16], ["steps", 30], ["cfg", 3.5], ["width", 832],
                             ["height", 480], ["flow-shift", 5]]) {
    assert.equal($(`video-${id}`).value, "");
    assert.equal($(`video-${id}`).placeholder, `default (${value})`);
  }
  $("video-prompt").value = "waves";
  $("video-generate").onclick();
  await tick(); await tick(); await tick();
  const body = JSON.parse(calls.find((c) => c.url === "/api/video").opts.body);
  for (const key of ["fps", "steps", "cfg", "width", "height", "flow_shift"]) assert.ok(!(key in body));
});

test("a model without known values shows no numbers of another model", async () => {
  const { win, $ } = setup({ videoPreview: { defaults: null } });
  await settle(win, "await refreshVideoBackend();");
  await tick(); await tick();
  assert.equal($("video-fps").placeholder, "model default");
  assert.equal($("video-width").placeholder, "model default");
});

test("with ComfyUI the frame rate box names the workflow's own rate", async () => {
  const { win, $ } = setup({ active: "comfy" });
  await settle(win, "await refreshVideoBackend();");
  assert.equal($("video-fps").placeholder, "the workflow's own");
  assert.equal($("video-fps").value, "");
});
