// SPDX-License-Identifier: AGPL-3.0-or-later
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

function ok(j) {
  return { ok: true, status: 200, json: async () => j, text: async () => "" };
}

const FLF_INPUTS = {
  media_inputs: [
    { node_id: "1", class_type: "LoadImage", kind: "image", title: "Start image", role: "start_image",
      feeds: [{ node_id: "10", title: "FLF", input_name: "start_image" }], filled: false, required: true },
    { node_id: "17", class_type: "LoadImage", kind: "image", title: "End image", role: "end_image",
      feeds: [{ node_id: "10", title: "FLF", input_name: "end_image" }], filled: false, required: true },
    { node_id: "30", class_type: "LoadImage", kind: "image", title: "Style ref", role: null,
      feeds: [{ node_id: "31", title: "IPAdapter", input_name: "image" }], filled: false, required: true },
  ],
  roles: { start_image: true, end_image: true },
  fields: [
    { key: "6.shift", node_id: "6", title: "HighNoise shift", class_type: "ModelSamplingSD3",
      input_name: "shift", type: "FLOAT", current: 5, min: 0, max: 100, step: 0.01, owner_only: false },
    { key: "11.sampler_name", node_id: "11", title: "1 - HIGH NOISE", class_type: "KSamplerAdvanced",
      input_name: "sampler_name", type: "COMBO", current: "euler", options: ["euler", "uni_pc"],
      owner_only: false },
  ],
  shown: [],
  workflow: "flf.json", reachable: true,
};

function makeFetch(calls, inputs) {
  return async (url, opts = {}) => {
    const method = opts.method || "GET";
    if (url === "/api/video/backend") return ok({ active: "comfy", choice: "comfy" });
    if (url === "/api/video/comfy-inputs") return ok(inputs);
    if (url === "/api/video/comfy-inputs/shown" && method === "PUT") {
      const b = JSON.parse(opts.body);
      calls.push(["shown", b.keys]);
      return ok({ shown: b.keys });
    }
    if (url === "/api/video" && method === "POST") {
      calls.push(["generate", JSON.parse(opts.body)]);
      return ok({ job_id: "j1" });
    }
    return ok({ models: [], active: "", conversations: [], plugins: [], workflows: [] });
  };
}

async function drain() {
  for (let i = 0; i < 12; i++) await new Promise((r) => setTimeout(r, 0));
}

test("video page shows a field per uncovered loader, keeps start/end on the page fields", async () => {
  const calls = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(calls, structuredClone(FLF_INPUTS)) });
  runScript(win, "refreshVideoBackend();");
  await drain();
  const mount = win.document.querySelector("#video-workflow-fields");
  assert.equal(mount.hidden, false);
  const loaders = [...mount.querySelectorAll("[data-wf-loader]")].map((i) => i.dataset.wfLoader);
  assert.deepEqual(loaders, ["30"], "start and end image go through the page's own fields");
  assert.match(mount.textContent, /Style ref -> image \*/);
  assert.equal(win.document.querySelector("#video-end-image").disabled, false);
});

test("Add field lists the workflow's fields and saves the choice", async () => {
  const calls = [];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(calls, structuredClone(FLF_INPUTS)) });
  runScript(win, "refreshVideoBackend();");
  await drain();
  const mount = win.document.querySelector("#video-workflow-fields");
  mount.querySelector(".wf-add").click();
  const items = [...mount.querySelectorAll(".wf-picker-item")];
  assert.deepEqual(items.map((i) => i.dataset.wfKey), ["6.shift", "11.sampler_name"]);
  items[0].click();
  await drain();
  assert.deepEqual(calls.find((c) => c[0] === "shown"), ["shown", ["6.shift"]]);
  const control = mount.querySelector('input[data-wf-key="6.shift"]');
  assert.ok(control, "the added field is shown");
  assert.equal(control.type, "number");
  assert.equal(control.max, "100");
});

test("Generate is refused naming an empty required image input, then sends every file", async () => {
  const calls = [];
  const inputs = structuredClone(FLF_INPUTS);
  inputs.shown = ["6.shift"];
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(calls, inputs) });
  runScript(win, "refreshVideoBackend();");
  await drain();
  const doc = win.document;
  doc.querySelector("#video-prompt").value = "a fox";
  doc.querySelector("#video-image").value = "start.png";
  doc.querySelector("#video-generate").click();
  await drain();
  assert.equal(calls.filter((c) => c[0] === "generate").length, 0);
  assert.match(doc.body.textContent, /needs a file for End image/);

  doc.querySelector("#video-end-image").value = "end.png";
  doc.querySelector('[data-wf-loader="30"]').value = "style.png";
  doc.querySelector('input[data-wf-key="6.shift"]').value = "7.5";
  runScript(win, 'window.__wf = JSON.stringify(collectWorkflowFields("video", {start_image: "start.png", end_image: "end.png"}));');
  assert.deepEqual(JSON.parse(win.__wf), { images: { 30: "style.png" }, workflow_inputs: { 6: { shift: 7.5 } } });
});

test("end image field is disabled with a reason when the workflow has no end image input", async () => {
  const calls = [];
  const inputs = structuredClone(FLF_INPUTS);
  inputs.media_inputs = inputs.media_inputs.filter((m) => m.role !== "end_image");
  inputs.roles = { start_image: true, end_image: false };
  const { window: win } = loadAppWithPages({ fetchImpl: makeFetch(calls, inputs) });
  runScript(win, "refreshVideoBackend();");
  await drain();
  const doc = win.document;
  assert.equal(doc.querySelector("#video-end-image").disabled, true);
  assert.match(doc.querySelector("#video-end-image-hint").textContent, /no end image input/);
});

test("ComfyUI video shows the LoRA rows and Generate sends each LoRA with its stage", async () => {
  const calls = [];
  const base = makeFetch(calls, structuredClone(FLF_INPUTS));
  const fetchImpl = async (url, opts = {}) => {
    if (String(url).startsWith("/api/video/native-models")) {
      return ok({ models: [], slots: {}, current: {}, preview: null,
                  loras: [{ name: "style", file: "style.safetensors" }] });
    }
    return base(url, opts);
  };
  const { window: win } = loadAppWithPages({ fetchImpl });
  runScript(win, "localStorage.removeItem('localm.nativeModels.video'); refreshVideoBackend();");
  await drain();
  const mount = win.document.querySelector("#video-comfy-loras");
  assert.equal(mount.hidden, false, "the LoRA rows show on ComfyUI");
  const add = [...mount.querySelectorAll("button")].find((b) => /Add LoRA/.test(b.textContent));
  assert.ok(add, "an Add LoRA button");
  add.click();
  await drain();
  const stage = mount.querySelector(".native-lora-row select.native-lora-stage");
  assert.deepEqual([...stage.options].map((o) => o.value), ["both", "high", "low"]);
  stage.value = "high";
  stage.dispatchEvent(new win.Event("change"));
  runScript(win, "window.__mf = JSON.stringify(videoModelFields(false));");
  assert.deepEqual(JSON.parse(win.__mf), { loras: [{ name: "style", strength: 1, stage: "high" }] });
});
