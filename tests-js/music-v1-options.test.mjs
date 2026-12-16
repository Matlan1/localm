// SPDX-License-Identifier: AGPL-3.0-or-later
// The Music page's ACE-Step v1 sampling controls: shown only while an ACE-Step v1
// checkpoint is the diffusion model, sent in the request, restored by "reuse".
import { test } from "node:test";
import assert from "node:assert/strict";
import { loadAppWithPages, runScript } from "./harness.mjs";

const V1 = { name: "ace_step_v1_3.5b", file: "ace_step_v1_3.5b.safetensors", engine: "acestep-v1", whole: true };
const DIT15 = { name: "dit15", file: "dit15.gguf" };

function setup({ current = {}, native = true } = {}) {
  const calls = [];
  const fetchImpl = async (url, opts = {}) => {
    const u = String(url);
    calls.push({ url: u, opts });
    const ok = (body) => ({ ok: true, status: 200, json: async () => body, text: async () => "" });
    if (u.startsWith("/api/music/native-models")) {
      return ok({ components: { dit: [V1, DIT15], text_encoder: [], vae: [], lm: [] }, unsupported: [], current,
        current_engine: current.dit === V1.name ? "acestep-v1" : "" });
    }
    if (u.startsWith("/api/music/backend")) {
      return ok({ choice: "auto", active: native ? "native" : "comfy", native: { models: {}, missing: [], runtime: {} } });
    }
    if (u.startsWith("/api/music/native-workflows")) return ok({ workflows: [] });
    if (u === "/api/music") return ok({ job_id: "j1" });
    return ok({});
  };
  const app = loadAppWithPages({ fetchImpl });
  return { ...app, win: app.window, calls };
}

const tick = () => new Promise((r) => setTimeout(r, 0));
const visible = (doc) => [...doc.querySelectorAll("#view-music .music-v1-only")].every((n) => !n.hidden);
const hidden = (doc) => [...doc.querySelectorAll("#view-music .music-v1-only")].every((n) => n.hidden);

test("the v1 controls are hidden for a 1.5 diffusion model and shown for a v1 checkpoint", async () => {
  const { win } = setup();
  runScript(win, "globalThis.__p = (async () => { await refreshMusicBackend(); await musicModelPicker.setModels({ dit: 'dit15' }); })();");
  await win.__p;
  assert.ok(hidden(win.document));
  runScript(win, "globalThis.__p = musicModelPicker.setModels({ dit: 'ace_step_v1_3.5b' });");
  await win.__p;
  assert.ok(visible(win.document));
  assert.equal(win.document.getElementById("music-steps").placeholder, "default (60)");
  assert.equal(win.document.getElementById("music-duration").max, "240");
  runScript(win, "globalThis.__p = musicModelPicker.setModels({ dit: 'dit15' });");
  await win.__p;
  assert.ok(hidden(win.document));
  assert.notEqual(win.document.getElementById("music-duration").max, "240");
});

test("a v1 default diffusion model in the settings shows the controls without a pick", async () => {
  const { win } = setup({ current: { dit: "ace_step_v1_3.5b" } });
  runScript(win, "globalThis.__p = refreshMusicBackend().then(() => musicModelPicker.refresh());");
  await win.__p;
  await tick();
  assert.ok(visible(win.document));
});

test("every v1 control reaches the request and defaults are left out", async () => {
  const { win, calls } = setup();
  runScript(win, "globalThis.__p = (async () => { await refreshMusicBackend(); await musicModelPicker.setModels({ dit: 'ace_step_v1_3.5b' }); })();");
  await win.__p;
  const $ = (id) => win.document.getElementById(id);
  runScript(win, "globalThis.__none = JSON.stringify(musicV1Fields());");
  assert.deepEqual(JSON.parse(win.__none), {});
  $("music-v1-sampler").value = "heun";
  $("music-v1-guidance-type").value = "cfg_star";
  const numbers = { "music-v1-lyrics-strength": "1.5", "music-v1-omega": "4", "music-v1-interval": "0.8",
    "music-v1-decay": "0.5", "music-v1-min-guidance": "2" };
  for (const [id, v] of Object.entries(numbers)) $(id).value = v;
  $("music-v1-erg-tag").checked = false;
  $("music-v1-erg-diffusion").checked = false;
  $("music-v1-oss-steps").value = "10, 20, 60";
  $("music-lyrics").value = "[verse]\nla";
  $("view-music").dispatchEvent(new win.Event("input", { bubbles: true }));
  runScript(win, "globalThis.__f = JSON.stringify(musicV1Fields());");
  assert.deepEqual(JSON.parse(win.__f), {
    sampler_name: "heun", lyrics_strength: 1.5,
    acestep_v1: { guidance_type: "cfg_star", omega: 4, guidance_interval: 0.8, guidance_decay: 0.5,
                  min_guidance: 2, erg_tag: false, erg_diffusion: false, oss_steps: "10, 20, 60" },
  });
  $("music-tags").value = "lofi";
  $("music-generate").click();
  await tick(); await tick();
  const post = calls.find((c) => c.url === "/api/music");
  const body = JSON.parse(post.opts.body);
  assert.equal(body.sampler_name, "heun");
  assert.equal(body.acestep_v1.guidance_type, "cfg_star");
  assert.deepEqual(body.native_models, { dit: "ace_step_v1_3.5b" });
});

test("a 1.5 model sends none of the v1 fields even when they hold values", async () => {
  const { win } = setup();
  runScript(win, "globalThis.__p = (async () => { await refreshMusicBackend(); await musicModelPicker.setModels({ dit: 'dit15' }); })();");
  await win.__p;
  win.document.getElementById("music-v1-sampler").value = "heun";
  runScript(win, "globalThis.__f = JSON.stringify(musicV1Fields());");
  assert.deepEqual(JSON.parse(win.__f), {});
});

test("the backend note names the v1 engine while a v1 checkpoint is picked and the 1.5 note returns after", async () => {
  const { win } = setup();
  const note = () => win.document.getElementById("music-backend-note").textContent;
  runScript(win, "globalThis.__p = (async () => { await refreshMusicBackend(); await musicModelPicker.setModels({ dit: 'dit15' }); })();");
  await win.__p;
  assert.match(note(), /native ACE-Step 1\.5/);
  runScript(win, "globalThis.__p = musicModelPicker.setModels({ dit: 'ace_step_v1_3.5b' });");
  await win.__p;
  assert.match(note(), /native ACE-Step v1 \(PyTorch worker\).*nothing to download/);
  runScript(win, "globalThis.__p = musicModelPicker.setModels({ dit: 'dit15' });");
  await win.__p;
  assert.match(note(), /native ACE-Step 1\.5/);
});

test("every v1 control carries its English label, not its translation key", async () => {
  const { win } = setup();
  const nodes = [...win.document.querySelectorAll("#view-music .music-v1-only")];
  assert.ok(nodes.length >= 12);
  for (const node of nodes) {
    assert.doesNotMatch(node.textContent, /musicV1\./);
    assert.ok(node.textContent.trim().length > 0);
  }
});
