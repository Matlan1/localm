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
    if (url.split("?")[0] === "/api/video/comfy-inputs") return ok(inputs);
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

/* A media page on ComfyUI whose ComfyUI model check never answers (a slow
   /object_info): the Workflow card's ComfyUI model list stays pending, the
   Generate card must still follow the active workflow. */
const PAGE = {
  image: { gen: "imagine", backend: "refreshImageBackend", mount: "#img-workflow-fields" },
  music: { gen: "music", backend: "refreshMusicBackend", mount: "#music-workflow-fields" },
  video: { gen: "video", backend: "refreshVideoBackend", mount: "#video-workflow-fields" },
};
const BUILTIN = { media_inputs: [], roles: { start_image: true, end_image: false }, fields: [], shown: [], reachable: true };
const STYLE_REF = { node_id: "30", class_type: "LoadImage", kind: "image", title: "Style ref", role: null,
  feeds: [{ node_id: "31", title: "IPAdapter", input_name: "image" }], filled: false, required: true };
const UPLOADED = { ...BUILTIN, media_inputs: [STYLE_REF], roles: { start_image: true, end_image: true },
  workflow: "flf.json", revision: "r1" };

function slowComfyPage(media, state, reads) {
  const { gen } = PAGE[media];
  return async (url, opts = {}) => {
    const method = opts.method || "GET";
    const list = () => ok({ selected: state.selected,
      workflows: state.names.map((name) => ({ name, is_active: name === state.selected })) });
    if (url === `/api/${gen}/backend`) return ok({ active: "comfy", choice: "comfy" });
    if (url === `/api/${gen}/comfy-models`) return new Promise(() => {});
    if (url.split("?")[0] === `/api/${gen}/comfy-inputs`) {
      if (!url.includes("?")) reads.push(state.selected);
      return ok(structuredClone(state.selected ? UPLOADED : BUILTIN));
    }
    if (url === `/api/${media}/workflows` && method === "GET") return list();
    if (url === `/api/${media}/workflows` && method === "POST") {
      const b = JSON.parse(opts.body);
      state.names = [...state.names, b.name];
      state.selected = b.name;
      return list();
    }
    if (url === `/api/${media}/workflows/select` && method === "POST") {
      state.selected = JSON.parse(opts.body).name;
      return list();
    }
    if (url.startsWith(`/api/${media}/workflows/`) && method === "DELETE") {
      const name = decodeURIComponent(url.split("/").pop());
      state.names = state.names.filter((n) => n !== name);
      return list();
    }
    return ok({ models: [], active: "", conversations: [], plugins: [], workflows: [] });
  };
}

function loaderIds(doc, media) {
  return [...doc.querySelector(PAGE[media].mount).querySelectorAll("[data-wf-loader]")]
    .map((i) => i.dataset.wfLoader);
}

for (const media of ["image", "music", "video"]) {
  test(`${media}: the Generate card follows upload, select and delete while ComfyUI's model check is pending`, async () => {
    const state = { names: ["other.json"], selected: null };
    const reads = [];
    const { window: win } = loadAppWithPages({ fetchImpl: slowComfyPage(media, state, reads) });
    runScript(win, `${PAGE[media].backend}(); refreshWorkflowPanel("${media}");`);
    await drain();
    const doc = win.document;
    const box = doc.querySelector(`[data-media="${media}"]`);
    assert.deepEqual(loaderIds(doc, media), []);
    if (media === "video") {
      assert.equal(doc.querySelector("#video-end-image").disabled, true);
    }

    const file = box.querySelector(".workflow-upload input[type=file]");
    Object.defineProperty(file, "files", { value: [{ name: "flf.json", text: async () => "{}" }] });
    box.querySelector(".workflow-upload button").click();
    await drain();
    assert.equal(reads.at(-1), "flf.json", "upload: the inputs of the new workflow are read");
    assert.deepEqual(loaderIds(doc, media), ["30"]);
    if (media === "video") {
      assert.equal(doc.querySelector("#video-end-image").disabled, false);
      assert.equal(doc.querySelector("#video-end-image-hint").textContent, "");
    }

    const builtin = [...box.querySelectorAll(".workflow-pick")].find((b) => /Built-in default/.test(b.textContent));
    builtin.click();
    await drain();
    assert.equal(reads.at(-1), null, "select: the built-in workflow's inputs are read");
    assert.deepEqual(loaderIds(doc, media), []);
    if (media === "video") {
      assert.equal(doc.querySelector("#video-end-image").disabled, true);
    }

    const before = reads.length;
    const del = [...box.querySelectorAll(".workflow-row")]
      .find((r) => /other\.json/.test(r.textContent)).querySelector(".workflow-del");
    del.click();
    const confirm = [...doc.querySelectorAll("#modal button")].find((b) => b.textContent === "Delete");
    confirm.click();
    await drain();
    assert.ok(reads.length > before, "delete: the active workflow's inputs are read again");
  });
}

test("video: an older inputs answer arriving last does not undo the newer one", async () => {
  const state = { names: [], selected: null };
  const reads = [];
  const base = slowComfyPage("video", state, reads);
  let releaseFirst;
  let first = true;
  const fetchImpl = async (url, opts = {}) => {
    if (url.split("?")[0] === "/api/video/comfy-inputs" && url.includes("?")) return failed(503, "not now");
    if (url === "/api/video/comfy-inputs" && first) {
      first = false;
      const answer = await base(url, opts);
      await new Promise((r) => { releaseFirst = r; });
      return answer;
    }
    return base(url, opts);
  };
  const { window: win } = loadAppWithPages({ fetchImpl });
  runScript(win, "refreshVideoBackend();");
  await drain();
  state.selected = "flf.json";
  runScript(win, "refreshVideoWorkflowFields();");
  await drain();
  const doc = win.document;
  assert.equal(doc.querySelector("#video-end-image").disabled, false);
  releaseFirst();
  await drain();
  assert.equal(doc.querySelector("#video-end-image").disabled, false,
    "the built-in workflow's answer, read first, is not painted over the uploaded one");
  assert.deepEqual(loaderIds(doc, "video"), ["30"]);
});

/* A video page on ComfyUI or the built-in backend whose /comfy-inputs reads are
   answered by *answer(n)* for the n-th read, so a test decides when and how
   each one comes back. */
function scriptedPage(backend, answer, fromFile = () => failed(503, "not now")) {
  let reads = 0;
  return async (url, opts = {}) => {
    if (url === "/api/video/backend") return ok({ active: backend.active, choice: backend.active });
    if (url === "/api/video/comfy-inputs?live=0") return fromFile();
    if (url === "/api/video/comfy-inputs") return answer(++reads);
    return ok({ models: [], active: "", conversations: [], plugins: [], workflows: [] });
  };
}

function held() {
  let release;
  const answer = new Promise((r) => { release = r; });
  return { answer, release };
}

const failed = (status, detail) => ({ ok: false, status, statusText: "failed", json: async () => ({ detail }), text: async () => "" });

test("video: a read overtaken by the switch to the built-in backend changes nothing", async () => {
  const backend = { active: "comfy" };
  const slow = held();
  const { window: win } = loadAppWithPages({ fetchImpl: scriptedPage(backend, () => slow.answer) });
  runScript(win, "refreshVideoBackend();");
  await drain();
  backend.active = "native";
  runScript(win, "refreshVideoBackend();");
  await drain();
  const doc = win.document;
  const native = doc.querySelector("#video-end-image-hint").textContent;
  assert.match(native, /first-last-frame/);
  slow.release(ok(structuredClone(BUILTIN)));
  await drain();
  assert.equal(doc.querySelector("#video-end-image").disabled, false);
  assert.equal(doc.querySelector("#video-end-image-hint").textContent, native);
  assert.equal(doc.querySelector("#video-workflow-fields").hidden, true);
});

test("video: a read overtaken by a newer one leaves the End image field alone", async () => {
  const older = held();
  const newer = held();
  const answers = [ok(structuredClone(BUILTIN)), failed(504, "timed out"), older.answer, newer.answer];
  const { window: win } = loadAppWithPages({ fetchImpl: scriptedPage({ active: "comfy" }, (n) => answers[n - 1]) });
  runScript(win, "refreshVideoBackend();");
  await drain();
  runScript(win, "refreshVideoWorkflowFields();");
  await drain();
  runScript(win, "refreshVideoWorkflowFields(); refreshVideoWorkflowFields();");
  const doc = win.document;
  older.release(ok(structuredClone(UPLOADED)));
  await drain();
  assert.equal(doc.querySelector("#video-end-image").disabled, true);
  newer.release(ok(structuredClone(UPLOADED)));
  await drain();
  assert.equal(doc.querySelector("#video-end-image").disabled, false);
});

for (const [name, first, disabled] of [["off", BUILTIN, true], ["on", UPLOADED, false]]) {
  test(`video: a failed read keeps the End image field ${name} and says the read failed`, async () => {
    const answers = [ok(structuredClone(first)), failed(400, "The active workflow cannot be read: bad")];
    const { window: win } = loadAppWithPages({ fetchImpl: scriptedPage({ active: "comfy" }, (n) => answers[n - 1]) });
    runScript(win, "refreshVideoBackend();");
    await drain();
    runScript(win, "refreshVideoWorkflowFields();");
    await drain();
    const doc = win.document;
    assert.equal(doc.querySelector("#video-end-image").disabled, disabled);
    assert.match(doc.querySelector("#video-end-image-hint").textContent, /Could not check/);
    const mount = doc.querySelector("#video-workflow-fields");
    assert.equal(mount.hidden, false);
    assert.match(mount.textContent, /Could not read the active workflow's inputs: The active workflow cannot be read: bad/);
    assert.deepEqual(loaderIds(doc, "video"), [], "the previous workflow's fields are not sent with this one");
  });
}

for (const media of ["image", "music"]) {
  test(`${media}: a read that cannot reach the server is shown on the panel`, async () => {
    const base = slowComfyPage(media, { names: [], selected: null }, []);
    const fetchImpl = async (url, opts = {}) => {
      if (url.split("?")[0] === `/api/${PAGE[media].gen}/comfy-inputs`) throw new TypeError("network down");
      return base(url, opts);
    };
    const { window: win } = loadAppWithPages({ fetchImpl });
    runScript(win, `${PAGE[media].backend}();`);
    await drain();
    const mount = win.document.querySelector(PAGE[media].mount);
    assert.equal(mount.hidden, false);
    assert.match(mount.textContent, /Could not read the active workflow's inputs: network down/);
  });
}

test("video: the Generate card stays right when a slow ComfyUI model check answers", async () => {
  const state = { names: ["flf.json"], selected: null };
  const base = slowComfyPage("video", state, []);
  const check = held();
  const fetchImpl = async (url, opts = {}) =>
    (url === "/api/video/comfy-models" ? check.answer : base(url, opts));
  const { window: win } = loadAppWithPages({ fetchImpl });
  runScript(win, "refreshVideoBackend();");
  await drain();
  state.selected = "flf.json";
  runScript(win, 'refreshWorkflowPanel("video");');
  await drain();
  const doc = win.document;
  const card = () => ({
    loaders: loaderIds(doc, "video"),
    end: doc.querySelector("#video-end-image").disabled,
    hint: doc.querySelector("#video-end-image-hint").textContent,
  });
  const before = card();
  assert.deepEqual(before, { loaders: ["30"], end: false, hint: "" });
  check.release(ok({ models: {} }));
  await drain();
  assert.deepEqual(card(), before);
});

test("video: the workflow file's inputs show while ComfyUI has not answered, then ComfyUI's", async () => {
  const live = held();
  const fromFile = () => ok({ ...structuredClone(UPLOADED), fields: null, reachable: false });
  const { window: win } = loadAppWithPages({
    fetchImpl: scriptedPage({ active: "comfy" }, () => live.answer, fromFile) });
  runScript(win, "refreshVideoBackend();");
  await drain();
  const doc = win.document;
  const mount = doc.querySelector("#video-workflow-fields");
  assert.deepEqual(loaderIds(doc, "video"), ["30"]);
  assert.equal(doc.querySelector("#video-end-image").disabled, false);
  assert.doesNotMatch(mount.textContent, /does not answer/, "ComfyUI has not been found missing yet");
  mount.querySelector('[data-wf-loader="30"]').value = "style.png";
  live.release(ok({ ...structuredClone(UPLOADED), fields: null, reachable: false }));
  await drain();
  assert.match(mount.textContent, /not running or does not answer/);
  assert.equal(mount.querySelector('[data-wf-loader="30"]').value, "style.png", "typed text stays");
});

test("video: the workflow file's inputs stay when the ComfyUI read fails", async () => {
  const fromFile = () => ok({ ...structuredClone(BUILTIN), fields: null, reachable: false });
  const { window: win } = loadAppWithPages({
    fetchImpl: scriptedPage({ active: "comfy" }, () => failed(504, "timed out"), fromFile) });
  runScript(win, "refreshVideoBackend();");
  await drain();
  const doc = win.document;
  assert.equal(doc.querySelector("#video-end-image").disabled, true);
  assert.match(doc.querySelector("#video-end-image-hint").textContent, /no end image input/);
  assert.match(doc.querySelector("#video-workflow-fields").textContent, /timed out/);
});

const FULL = { ...UPLOADED, workflow: "flf.json", revision: "r1", reachable: true,
  shown: ["6.shift"], fields: FLF_INPUTS.fields };
const FROM_FILE = { ...UPLOADED, workflow: "flf.json", revision: "r1", reachable: false, fields: null };

for (const fails of [false, true]) {
  test(`video: reading the same workflow again keeps the card while ComfyUI answers${fails ? " and when it fails" : ""}`, async () => {
    const again = held();
    const answers = [ok(structuredClone(FULL)), again.answer];
    const { window: win } = loadAppWithPages({ fetchImpl: scriptedPage(
      { active: "comfy" }, (n) => answers[n - 1], () => ok(structuredClone(FROM_FILE))) });
    runScript(win, "refreshVideoBackend();");
    await drain();
    const doc = win.document;
    const mount = doc.querySelector("#video-workflow-fields");
    mount.querySelector('[data-wf-loader="30"]').value = "style.png";
    runScript(win, "refreshVideoWorkflowFields();");
    await drain();
    assert.ok(mount.querySelector('[data-wf-key="6.shift"]'), "the chosen field stays");
    assert.equal(mount.querySelector('[data-wf-loader="30"]').value, "style.png");
    again.release(fails ? failed(504, "timed out") : ok(structuredClone(FULL)));
    await drain();
    assert.ok(mount.querySelector('[data-wf-key="6.shift"]'));
    assert.equal(mount.querySelector('[data-wf-loader="30"]').value, "style.png");
    assert.equal(/timed out/.test(mount.textContent), fails);
  });
}

test("video: a changed workflow of the same name is shown before ComfyUI answers", async () => {
  const again = held();
  const files = [FROM_FILE, { ...FROM_FILE, ...BUILTIN, revision: "r2" }];
  let file = 0;
  const answers = [ok(structuredClone(FULL)), again.answer];
  const { window: win } = loadAppWithPages({ fetchImpl: scriptedPage(
    { active: "comfy" }, (n) => answers[n - 1], () => ok(structuredClone(files[file++]))) });
  runScript(win, "refreshVideoBackend();");
  await drain();
  runScript(win, "refreshVideoWorkflowFields();");
  await drain();
  const doc = win.document;
  assert.deepEqual(loaderIds(doc, "video"), []);
  assert.equal(doc.querySelector("#video-end-image").disabled, true);
});

const CHOSEN = { ...structuredClone(FULL), shown: ["6.shift", "11.sampler_name", "7.tile"],
  fields: [...FLF_INPUTS.fields,
    { key: "7.tile", node_id: "7", title: "VAE", class_type: "VAEDecode", input_name: "tile",
      type: "BOOLEAN", current: false, owner_only: false }] };

async function chosenPage(second, fromFile = () => ok(structuredClone({ ...FROM_FILE, revision: second.revision }))) {
  const answers = [ok(structuredClone(CHOSEN)), ok(structuredClone(second))];
  const { window: win } = loadAppWithPages({ fetchImpl: scriptedPage(
    { active: "comfy" }, (n) => answers[n - 1], fromFile) });
  runScript(win, "refreshVideoBackend();");
  await drain();
  const mount = win.document.querySelector("#video-workflow-fields");
  const control = (key) => mount.querySelector(`[data-wf-key="${key}"]:not(.wf-picker-item)`);
  control("6.shift").value = "8";
  control("11.sampler_name").value = "uni_pc";
  control("7.tile").checked = true;
  return { win, mount, control };
}

const sent = (win) => {
  runScript(win, 'window.__wf = JSON.stringify(collectWorkflowFields("video", {start_image: "s.png", end_image: "e.png"}));');
  return JSON.parse(win.__wf).workflow_inputs;
};

test("video: typed values of chosen fields stay when the same workflow is read again", async () => {
  const { win, mount, control } = await chosenPage(CHOSEN);
  mount.querySelector('[data-wf-loader="30"]').value = "style.png";
  runScript(win, "refreshVideoWorkflowFields();");
  await drain();
  assert.equal(control("6.shift").value, "8");
  assert.equal(control("11.sampler_name").value, "uni_pc");
  assert.equal(control("7.tile").checked, true);
  assert.deepEqual(sent(win), { 6: { shift: 8 }, 11: { sampler_name: "uni_pc" }, 7: { tile: true } });
});

test("video: typed values of chosen fields stay when a field is added or removed", async () => {
  const { win, mount, control } = await chosenPage(CHOSEN);
  control("7.tile").closest(".wf-field").querySelector(".wf-remove").click();
  await drain();
  assert.equal(control("6.shift").value, "8");
  assert.equal(control("11.sampler_name").value, "uni_pc");
  assert.equal(control("7.tile"), null);
});

test("video: a changed workflow takes its own values", async () => {
  // No file-only answer, so the new one repaints straight over the old controls.
  const { win, control } = await chosenPage({ ...CHOSEN, revision: "r2" }, () => failed(503, "not now"));
  runScript(win, "refreshVideoWorkflowFields();");
  await drain();
  assert.equal(control("6.shift").value, "5");
  assert.equal(control("11.sampler_name").value, "euler");
  assert.equal(control("7.tile").checked, false);
});

const UNKNOWN = { ...FROM_FILE, roles: { start_image: true, end_image: null } };

for (const [name, live, said] of [
  ["ComfyUI is not there", () => ok(structuredClone(UNKNOWN)), /not running or does not answer, so it is unknown whether/],
  ["the ComfyUI read fails", () => failed(504, "timed out"), /Could not check/],
]) {
  test(`video: an end image role the file cannot show leaves the field on when ${name}`, async () => {
    const pending = held();
    const { window: win } = loadAppWithPages({ fetchImpl: scriptedPage(
      { active: "comfy" }, () => pending.answer, () => ok(structuredClone(UNKNOWN))) });
    runScript(win, "refreshVideoBackend();");
    await drain();
    const doc = win.document;
    const end = doc.querySelector("#video-end-image");
    const hint = doc.querySelector("#video-end-image-hint");
    assert.equal(end.disabled, false);
    assert.equal(hint.textContent, "", "nothing is said before ComfyUI has answered");
    pending.release(live());
    await drain();
    assert.equal(end.disabled, false);
    assert.match(hint.textContent, said);
    assert.doesNotMatch(hint.textContent, /no end image input/);
  });
}
